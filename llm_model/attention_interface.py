import torch
from torch import nn
import torch.nn.functional as F
from packaging import version
from .model_config import Config
from .attention_masks import _make_causal_mask


if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
    _SUPPORT_SDPA = True
    try:
        _SDPA_SUPPORT_GQA = version.parse(torch.__version__).release >= version.parse("2.5").release
    except ValueError:
        _SDPA_SUPPORT_GQA = False
else:
    _SUPPORT_SDPA = False
    _SDPA_SUPPORT_GQA = False

_SUPPORT_ATTNS = ('sdpa', 'default')


def sdpa_attention_forward(
        module: nn.Module,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: torch.Tensor,
        num_key_value_groups: int,
        scale: float,
        drop_rate: float
):
    is_gqa = num_key_value_groups > 1
    seq_len = q.shape[-2]
    k_len = k.shape[-2]
    if attention_mask is None and seq_len > 1 and k_len > seq_len:
        # 当 KV Cache 非空且 q_len > 1 时，PyTorch SDPA 的 is_causal=True 使用左上三角掩码而非右下因果掩码，
        # 必须显式构造带 past_key_values_length 偏移的因果掩码。
        attention_mask = _make_causal_mask(
            (q.shape[0], seq_len),
            dtype=q.dtype,
            device=q.device,
            past_key_values_length=k_len - seq_len,
        )
    if attention_mask is not None and attention_mask.is_floating_point() and attention_mask.dtype != q.dtype:
        # 避免浮点 attention_mask 与 query dtype 不一致（如 fp16 mask 配 fp32 query）在 SDPA 中触发 RuntimeError
        min_val = torch.finfo(q.dtype).min
        src_masked = attention_mask <= (torch.finfo(attention_mask.dtype).min * 0.5)
        attention_mask = attention_mask.to(dtype=q.dtype).clamp(min=min_val).masked_fill(src_masked, min_val)
    is_causal = attention_mask is None and seq_len > 1 and k_len == seq_len

    if is_gqa and _SDPA_SUPPORT_GQA:
        attn = F.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            dropout_p=drop_rate if module.training else 0.0,
            attn_mask=attention_mask,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=True
        )
    else:
        if is_gqa:
            k = _repeat_kv(k, num_key_value_groups)
            v = _repeat_kv(v, num_key_value_groups)

        attn = F.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            dropout_p=drop_rate if module.training else 0.0,
            attn_mask=attention_mask,
            is_causal=is_causal,
            scale=scale
        )

    # (batch, num_heads, seq_len, head_size) -> (batch, seq_len, num_heads, head_size)
    attn = attn.transpose(1, 2)
    return attn


def default_attention_forward(
        module: nn.Module,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: torch.Tensor,
        num_key_value_groups: int,
        scale: float,
        drop_rate: float
):
    is_gqa = num_key_value_groups > 1
    if is_gqa:
        k = _repeat_kv(k, num_key_value_groups)
        v = _repeat_kv(v, num_key_value_groups)

    # (batch, num_heads, q_seq_len, k_seq_len)
    attn_scores = ((scale * q) @ k.transpose(-1, -2)).float()
    if attention_mask is not None:
        attn_scores = attn_scores + attention_mask.float()

    attn_weights = F.softmax(attn_scores, dim=-1).to(q.dtype)
    if module.training:
        attn_weights = F.dropout(attn_weights, p=drop_rate)

    # (batch, num_heads, seq_len, head_size)
    attn = attn_weights @ v
    # (batch, seq_len, num_heads, head_size)
    attn = attn.permute(0, 2, 1, 3)
    return attn


_ATTENTION_INTERFACE = {
    'sdpa': sdpa_attention_forward,
    'default': default_attention_forward
}

def get_attention_interface(config: Config):
    return _ATTENTION_INTERFACE[_get_attn_impl(config)]


def supports_fused_causal_mask(config: Config):
    return _get_attn_impl(config) == 'sdpa'


def _repeat_kv(hidden_states: torch.Tensor, num_key_value_groups: int):
    # (batch, num_key_value_heads, seq_len, head_size) ->
    # (batch, num_key_value_heads, 1, seq_len, head_size) ->
    # (batch, num_key_value_heads, num_key_value_groups=num_heads//num_key_value_heads, seq_len, head_size) ->
    # (batch, num_heads=num_key_value_heads*num_key_value_groups, seq_len, head_size)
    batch, num_key_value_heads, seq_len, head_size = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, num_key_value_groups, seq_len, head_size
    ).reshape(
        batch, num_key_value_heads * num_key_value_groups, seq_len, head_size
    )

    return hidden_states


def _get_attn_impl(config: Config):
    attn_impl = config.attention_implementation
    if attn_impl == 'auto':
        return 'sdpa' if _SUPPORT_SDPA else 'default'

    if attn_impl not in _SUPPORT_ATTNS:
        raise ValueError(
            f"Unsupported attention_implementation: '{attn_impl}'. "
            f"Expected one of {('auto',) + _SUPPORT_ATTNS}."
        )

    if attn_impl == 'sdpa' and not _SUPPORT_SDPA:
        raise RuntimeError(
            "attention_implementation='sdpa' requires PyTorch with "
            "torch.nn.functional.scaled_dot_product_attention support."
        )

    return attn_impl