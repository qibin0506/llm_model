import math
import torch
from typing import Optional, Tuple
from .model_config import Config


def _resolve_softmax_attn_dims(config: Config, is_hybrid_softmax: bool) -> Tuple[int, int, int, bool]:
    """
    解析 Softmax 注意力层的 (num_heads, num_key_value_heads, head_dim, is_gated)。
    Attention 与 RoPE 统一使用该函数，保证两者 head_dim 一致。
    混合架构下每个 hybrid_softmax_* 字段独立生效，未配置的字段回退到全局配置。
    """
    if is_hybrid_softmax:
        num_heads = config.hybrid_softmax_num_heads or config.num_attention_heads
        if config.hybrid_softmax_num_kv_heads is not None:
            num_kv_heads = config.hybrid_softmax_num_kv_heads
        elif config.hybrid_softmax_num_heads is not None and not getattr(config, "_num_kv_heads_explicit", False):
            num_kv_heads = num_heads
        else:
            num_kv_heads = config.num_key_value_heads or num_heads
        if config.hybrid_softmax_head_dim is None and config.head_dim is None and config.hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({config.hidden_size}) must be divisible by num_heads ({num_heads}) "
                f"when head_dim is not explicitly specified."
            )
        head_dim = config.hybrid_softmax_head_dim or config.head_dim or (config.hidden_size // num_heads)
        is_gated = config.hybrid_softmax_gated
    else:
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads or num_heads
        if config.head_dim is None and config.hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({config.hidden_size}) must be divisible by num_attention_heads ({num_heads}) "
                f"when head_dim is not explicitly specified."
            )
        head_dim = config.head_dim or (config.hidden_size // num_heads)
        is_gated = False

    return num_heads, num_kv_heads, head_dim, is_gated


def _compute_default_rope_parameters(
    config: Config,
    device: Optional["torch.device"] = None,
    seq_len: Optional[int] = None,
) -> Tuple["torch.Tensor", float]:
    """
    Computes the inverse frequencies according to the original RoPE implementation
    Args:
        config ([`~transformers.PretrainedConfig`]):
            The model configuration.
        device (`torch.device`):
            The device to use for initialization of the inverse frequencies.
        seq_len (`int`, *optional*):
            The current sequence length. Unused for this type of RoPE.
    Returns:
        Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
        post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
    """
    base = config.rope_config.rope_theta if config.rope_config is not None else 10000.0
    partial_rotary_factor = config.rope_config.partial_rotary_factor if config.rope_config is not None else 1.0

    _, _, head_dim, _ = _resolve_softmax_attn_dims(config, config.attention_type == 'hybrid')
    dim = int(head_dim * partial_rotary_factor)
    assert dim > 0 and dim % 2 == 0, f"RoPE rotary dim ({dim}) must be a positive even integer"

    attention_factor = 1.0  # Unused in this type of RoPE

    # Compute the inverse frequencies
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float().to(device) / dim))
    return inv_freq, attention_factor


def _compute_dynamic_ntk_parameters(
    config: Config,
    device: Optional["torch.device"] = None,
    seq_len: Optional[int] = None,
) -> Tuple["torch.Tensor", float]:
    """
    Computes the inverse frequencies with NTK scaling. Credits to the Reddit users /u/bloc97 and /u/emozilla
    Args:
        config ([`~transformers.PretrainedConfig`]):
            The model configuration.
        device (`torch.device`):
            The device to use for initialization of the inverse frequencies.
        seq_len (`int`, *optional*):
            The current sequence length, used to update the dynamic RoPE at inference time.
    Returns:
        Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
        post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
    """
    base = config.rope_config.rope_theta if config.rope_config is not None else 10000.0
    partial_rotary_factor = config.rope_config.partial_rotary_factor if config.rope_config is not None else 1.0
    _, _, head_dim, _ = _resolve_softmax_attn_dims(config, config.attention_type == 'hybrid')

    dim = int(head_dim * partial_rotary_factor)
    assert dim > 0 and dim % 2 == 0, f"RoPE rotary dim ({dim}) must be a positive even integer"
    max_position_embeddings = config.max_position_embeddings
    factor = config.rope_config.factor if config.rope_config is not None else 1.0
    assert factor > 0, f"RoPE factor ({factor}) must be > 0"

    attention_factor = 1.0  # Unused in this type of RoPE

    # seq_len: default to max_position_embeddings, e.g. at init time
    seq_len = seq_len if seq_len is not None and seq_len > max_position_embeddings else max_position_embeddings

    # Compute the inverse frequencies
    assert dim > 2, f"RoPE dim must be > 2, got {dim}"
    base = base * ((factor * seq_len / max_position_embeddings) - (factor - 1)) ** (dim / (dim - 2))
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float().to(device) / dim))
    return inv_freq, attention_factor


def _compute_yarn_parameters(
    config: Config,
    device: Optional["torch.device"] = None,
    seq_len: Optional[int] = None
) -> Tuple["torch.Tensor", float]:
    """
    Computes the inverse frequencies with NTK scaling. Please refer to the
    [original paper](https://arxiv.org/abs/2309.00071)
    Args:
        config ([`~transformers.PretrainedConfig`]):
            The model configuration.
        device (`torch.device`):
            The device to use for initialization of the inverse frequencies.
        seq_len (`int`, *optional*):
            The current sequence length. Unused for this type of RoPE.
    Returns:
        Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
        post-processing scaling factor applied to the computed cos/sin.
    """
    base = config.rope_config.rope_theta if config.rope_config is not None else 10000.0
    partial_rotary_factor = config.rope_config.partial_rotary_factor if config.rope_config is not None else 1.0
    _, _, head_dim, _ = _resolve_softmax_attn_dims(config, config.attention_type == 'hybrid')

    dim = int(head_dim * partial_rotary_factor)
    assert dim > 0 and dim % 2 == 0, f"RoPE rotary dim ({dim}) must be a positive even integer"
    rc = config.rope_config
    factor = rc.factor if rc is not None else 1.0
    attention_factor = rc.attention_factor if rc is not None else None
    mscale = rc.mscale if rc is not None else None
    mscale_all_dim = rc.mscale_all_dim if rc is not None else None
    original_max_position_embeddings = config.original_max_position_embeddings

    # NOTE: DeekSeek-V3 (and potentially other models) modify `max_position_embeddings` and have a
    # `original_max_position_embeddings` field containing the pretrained value. They use the ratio between these two
    # values to compute the default attention scaling factor, instead of using `factor`.
    assert base > 1.0, f"YaRN rope_theta ({base}) must be > 1.0"
    if original_max_position_embeddings is not None:
        assert original_max_position_embeddings > 0, (
            f"original_max_position_embeddings ({original_max_position_embeddings}) must be > 0"
        )
        factor = config.max_position_embeddings / original_max_position_embeddings
    else:
        assert factor > 0, f"YaRN RoPE factor ({factor}) must be > 0"
        original_max_position_embeddings = max(1, int(config.max_position_embeddings / factor))

    def get_mscale(scale, mscale=1.0):
        if scale <= 1:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    # Sets the attention factor as suggested in the paper
    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_factor = float(get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim))
        else:
            attention_factor = get_mscale(factor, mscale) if mscale is not None else get_mscale(factor)

    # Optional config options
    # beta_fast/beta_slow: as suggested in the paper, default to 32/1 (correspondingly)
    beta_fast = (rc.beta_fast if rc is not None else None) or 32
    beta_slow = (rc.beta_slow if rc is not None else None) or 1

    # Compute the inverse frequencies
    def find_correction_dim(num_rotations, dim, base, max_position_embeddings):
        """Inverse dimension formula to find the dimension based on the number of rotations"""
        return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_position_embeddings):
        """Find dimension range bounds based on rotations"""
        low = math.floor(find_correction_dim(low_rot, dim, base, max_position_embeddings))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_position_embeddings))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(min, max, dim):
        if min == max:
            max += 0.001  # Prevent singularity

        linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    # Note on variable naming: "interpolation" comes from the original technique, where we interpolate the position IDs
    # to expand the possible context length. In other words, interpolation = apply scaling factor.
    pos_freqs = base ** (torch.arange(0, dim, 2).to(device=device, dtype=torch.float) / dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)

    low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_max_position_embeddings)

    # Get n-dimensional rotational scaling corrected for extrapolation
    inv_freq_extrapolation_factor = 1 - linear_ramp_factor(low, high, dim // 2).to(device=device, dtype=torch.float)
    inv_freq = (
            inv_freq_interpolation * (1 - inv_freq_extrapolation_factor)
            + inv_freq_extrapolation * inv_freq_extrapolation_factor
    )

    return inv_freq, attention_factor


ROPE_INIT_FUNCTIONS = {
    "default": _compute_default_rope_parameters,
    "dynamic": _compute_dynamic_ntk_parameters,
    "yarn": _compute_yarn_parameters,
}


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    rot_dim = cos.shape[-1]

    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]

    q_rot_embed = (q_rot.float() * cos.float()) + (rotate_half(q_rot).float() * sin.float())
    k_rot_embed = (k_rot.float() * cos.float()) + (rotate_half(k_rot).float() * sin.float())

    q_rot_embed = q_rot_embed.to(q.dtype)
    k_rot_embed = k_rot_embed.to(k.dtype)

    q_embed = torch.cat((q_rot_embed, q_pass), dim=-1)
    k_embed = torch.cat((k_rot_embed, k_pass), dim=-1)

    return q_embed, k_embed
