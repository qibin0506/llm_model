from typing import Optional, Tuple, Dict, Any
from contextlib import nullcontext
import torch
from torch import nn

from .model_config import Config
from .attention_interface import get_attention_interface, supports_fused_causal_mask
from .rope import ROPE_INIT_FUNCTIONS, apply_rotary_pos_emb, _resolve_softmax_attn_dims
from .norm import RMSNorm
from .kv_cache import KVCache
from .attention_masks import prepare_decoder_attention_mask
from .sparse_moe import MoE, MoEGate
from .gated_deltanet import GatedDeltaNet, ShortConvolution


def _parse_hybrid_ratio(ratio: str) -> Tuple[int, int]:
    parts = ratio.split(':')
    if len(parts) == 2:
        gd_count, sa_count = int(parts[0]), int(parts[1])
        if gd_count < 0 or sa_count < 0 or (gd_count + sa_count) <= 0:
            raise ValueError("hybrid_ratio components must be non-negative integers with sum > 0")
        return gd_count, sa_count
    raise ValueError("hybrid_ratio must be set to x:y")


def _resolve_layer_attn_type(config: Config, layer_idx: int) -> str:
    if config.attention_type not in ('softmax', 'gated_deltanet', 'hybrid'):
        raise ValueError(
            f"Unsupported attention_type '{config.attention_type}'. "
            "Supported values: 'softmax', 'gated_deltanet', 'hybrid'."
        )
    if config.attention_type != 'hybrid':
        return config.attention_type

    gd_count, sa_count = _parse_hybrid_ratio(config.hybrid_ratio)
    cycle_len = gd_count + sa_count

    if cycle_len <= 0:
        return 'softmax'

    pos_in_cycle = layer_idx % cycle_len
    if pos_in_cycle < gd_count:
        return 'gated_deltanet'
    else:
        return 'softmax'


def _get_autocast_dtype(x: torch.Tensor) -> torch.dtype:
    device_type = x.device.type
    try:
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
    except TypeError:
        if device_type == 'cuda' and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
        if device_type == 'cpu' and torch.is_autocast_cpu_enabled():
            return torch.get_autocast_cpu_dtype()
    return x.dtype


def _cast_to_autocast_dtype(x: torch.Tensor) -> torch.Tensor:
    target_dtype = _get_autocast_dtype(x)
    return x if x.dtype == target_dtype else x.to(target_dtype)


def _disable_autocast(device_type: str):
    if not isinstance(device_type, str) or not device_type:
        return nullcontext()
    try:
        return torch.autocast(device_type=device_type, enabled=False)
    except (RuntimeError, ValueError, TypeError):
        return nullcontext()


class BlockAttnRes(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(config.hidden_size))
        self.norm = RMSNorm(config.hidden_size, config.norm_eps)

    def forward(self, blocks: list[torch.Tensor], partial_block: torch.Tensor):
        target_dtype = partial_block.dtype
        # [N+1, B, T, D]
        if len(blocks) > 0:
            aligned_blocks = [b if b.dtype == target_dtype else b.to(target_dtype) for b in blocks]
            V = torch.stack(aligned_blocks + [partial_block], dim=0)
        else:
            V = partial_block.unsqueeze(0)

        K = self.norm(V)

        # [N+1, B, T]
        logits = torch.einsum('d, n b t d -> n b t', self.weight.to(K.dtype), K)
        scores = logits.float().softmax(dim=0).to(V.dtype)
        # [B, T, D]
        h = torch.einsum('n b t, n b t d -> b t d', scores, V)
        return h


class MLP(nn.Module):
    def __init__(self, config: Config, intermediate_size: Optional[int] = None):
        super().__init__()
        config_intermediate_size = intermediate_size if intermediate_size else config.intermediate_size

        self.gate_proj = nn.Linear(config.hidden_size, config_intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(config.hidden_size, config_intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config_intermediate_size, config.hidden_size, bias=config.mlp_bias)
        self.activation = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.activation(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class RotaryEmbedding(nn.Module):
    def __init__(self, config: Config, device=None):
        super().__init__()
        if config is None:
            raise ValueError("config must not be None for RotaryEmbedding")

        if config.rope_config is not None and config.rope_config.rope_type is not None:
            self.rope_type = config.rope_config.rope_type
        else:
            self.rope_type = "default"

        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

    def _apply(self, fn, recurse=True):
        # 防止 model.to(bf16/fp16) / model.half() 截断 RoPE inv_freq 精度，同时正常响应设备迁移与 meta 实例化
        orig_inv_freq = self.inv_freq
        orig_original_inv_freq = self.original_inv_freq
        res = super()._apply(fn, recurse=recurse)
        for attr_name, orig_buf in (("inv_freq", orig_inv_freq), ("original_inv_freq", orig_original_inv_freq)):
            if orig_buf is None:
                continue
            cur_buf = getattr(self, attr_name, None)
            if cur_buf is None:
                continue
            if orig_buf.device.type == 'meta' and cur_buf.device.type != 'meta':
                seq_len = (
                    self.max_seq_len_cached
                    if (
                                attr_name == "inv_freq" and self.rope_type == "dynamic" and self.max_seq_len_cached > self.original_max_seq_len)
                    else None
                )
                recomputed, attn_scaling = self.rope_init_fn(self.config, cur_buf.device, seq_len=seq_len)
                if attr_name == "inv_freq":
                    self.attention_scaling = attn_scaling
                self.register_buffer(attr_name, recomputed.to(device=cur_buf.device, dtype=torch.float32),
                                     persistent=False)
            elif cur_buf.is_floating_point() and cur_buf.element_size() < 4:
                self.register_buffer(attr_name, orig_buf.to(device=cur_buf.device, dtype=torch.float32),
                                     persistent=False)
        return res

    def _dynamic_frequency_update(self, position_ids, device, is_new_sequence: bool = False):
        """
        dynamic RoPE layers should recompute `inv_freq` in the following situations:
        1 - growing beyond the cached sequence length (allow scaling)
        2 - starting a new sequence with intermediate length (> original_max_seq_len and != cached)
        3 - the current sequence length is in the original scale (avoid losing precision with small sequences)
        """
        if position_ids.numel() == 0:
            return
        seq_len = torch.max(position_ids).item() + 1
        if seq_len > self.max_seq_len_cached or (
            is_new_sequence and seq_len > self.original_max_seq_len and seq_len != self.max_seq_len_cached
        ):
            inv_freq, self.attention_scaling = self.rope_init_fn(
                self.config, device, seq_len=seq_len
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.max_seq_len_cached = seq_len

        if seq_len <= self.original_max_seq_len and self.max_seq_len_cached > self.original_max_seq_len:  # reset
            self.register_buffer("inv_freq", self.original_inv_freq.clone().to(device), persistent=False)
            self.max_seq_len_cached = self.original_max_seq_len

    @torch.no_grad()
    def forward(self, x, position_ids, is_new_sequence: bool = False):
        if "dynamic" == self.rope_type:
            self._dynamic_frequency_update(position_ids, device=x.device, is_new_sequence=is_new_sequence)

        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        with _disable_autocast(x.device.type):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

            cos = cos * self.attention_scaling
            sin = sin * self.attention_scaling

        # 保持 FP32 返回，避免 BF16/FP16 下截断精度后再在 apply_rotary_pos_emb 中升回 FP32
        return cos, sin


class Attention(nn.Module):
    def __init__(self, config: Config, layer_idx: int):
        super().__init__()

        self.use_qk_norm = config.use_qk_norm
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        is_hybrid_softmax = (
                    config.attention_type == 'hybrid' and _resolve_layer_attn_type(config, layer_idx) == 'softmax')

        self.num_heads, self.num_key_value_heads, self.head_size, self.is_gated = _resolve_softmax_attn_dims(
            config, is_hybrid_softmax
        )

        assert self.num_heads % self.num_key_value_heads == 0
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scale = self.head_size ** -0.5
        self.drop_rate = config.attention_dropout

        q_proj_out = self.num_heads * self.head_size
        if self.is_gated:
            q_proj_out *= 2

        self.q_proj = nn.Linear(self.hidden_size, q_proj_out, bias=config.attention_qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_size,
                                bias=config.attention_qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_size,
                                bias=config.attention_qkv_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_size, self.hidden_size, bias=config.attention_out_bias)
        self.attention_interface = get_attention_interface(config)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_size, config.norm_eps)
            self.k_norm = RMSNorm(self.head_size, config.norm_eps)

    def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            attention_mask: Optional[torch.Tensor] = None,
            past_key_values: Optional[KVCache] = None
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape

        # (batch, seq_len, num_heads*head_size)
        q_out = self.q_proj(hidden_states)
        if self.is_gated:
            q_out = q_out.view(batch, seq_len, self.num_heads, self.head_size * 2)
            query_states, gate = q_out.chunk(2, dim=-1)

            query_states = query_states.reshape(batch, seq_len, -1, self.head_size)
            gate = gate.reshape(batch, seq_len, -1)
        else:
            query_states = q_out.reshape(batch, seq_len, -1, self.head_size)
            gate = None

        # (batch, seq_len, num_key_value_heads*head_size)
        key_states = self.k_proj(hidden_states)
        # (batch, seq_len, num_key_value_heads*head_size)
        value_states = self.v_proj(hidden_states)

        # query_states (batch, seq_len, num_heads, head_size)
        # key_states (batch, seq_len, num_key_value_heads, head_size)
        # value_states (batch, seq_len, num_key_value_heads, head_size)
        key_states = key_states.reshape(batch, seq_len, -1, self.head_size)
        value_states = value_states.reshape(batch, seq_len, -1, self.head_size)

        if self.use_qk_norm:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)

        # query_states (batch, num_heads, seq_len, head_size)
        # key_states (batch, num_key_value_heads, seq_len, head_size)
        # value_states (batch, num_key_value_heads, seq_len, head_size)
        query_states = query_states.permute(0, 2, 1, 3)
        key_states = key_states.permute(0, 2, 1, 3)
        value_states = value_states.permute(0, 2, 1, 3)

        cos, sin = position_embeddings
        # query_states (batch, num_heads, seq_len, head_size)
        # key_states (batch, num_key_value_heads, seq_len, head_size)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
            if key_states.dtype != query_states.dtype:
                key_states = key_states.to(query_states.dtype)
                value_states = value_states.to(query_states.dtype)

        attn = self.attention_interface(
            module=self,
            q=query_states,
            k=key_states,
            v=value_states,
            attention_mask=attention_mask,
            num_key_value_groups=self.num_key_value_groups,
            scale=self.scale,
            drop_rate=self.drop_rate,
        )

        # (batch, seq_len, num_heads*head_size)
        attn = attn.reshape(batch, seq_len, -1)
        if gate is not None:
            attn = attn * torch.sigmoid(gate)

        # (batch, seq_len, hidden_size)
        out = self.o_proj(attn)
        return out


class DecoderLayer(nn.Module):
    def __init__(self, config: Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.hidden_size, config.norm_eps)

        if _resolve_layer_attn_type(config, layer_idx) == 'gated_deltanet':
            self.attn = GatedDeltaNet(config, layer_idx)
        else:
            self.attn = Attention(config, layer_idx)

        self.mlp_norm = RMSNorm(config.hidden_size, config.norm_eps)

        use_moe = (
                config.moe_config
                and config.moe_config.intermediate_size
                and config.moe_config.num_experts_per_tok
                and config.moe_config.n_routed_experts
                and (config.moe_config.n_dense_layer is None or layer_idx >= config.moe_config.n_dense_layer)
        )

        if use_moe:
            self.mlp = MoE(config=config, layer=MLP)
        else:
            self.mlp = MLP(config)

        self.attn_res_config = config.attn_res_config
        if self.attn_res_config is not None:
            # block_size = num_hidden_layers / attn_res_num_blocks
            self.layers_per_block = config.num_hidden_layers // self.attn_res_config.num_blocks
            self.attn_res_agg = BlockAttnRes(config) if layer_idx > 0 else None
            self.mlp_res_agg = BlockAttnRes(config)

    def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            attention_mask: Optional[torch.Tensor] = None,
            padding_mask: Optional[torch.Tensor] = None,
            past_key_values: Optional[KVCache] = None,
            blocks: Optional[list[torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[list[torch.Tensor]]]:
        def forward_attn(normed_x):
            if isinstance(self.attn, GatedDeltaNet):
                state_cache = past_key_values.get_recurrent_state(
                    self.layer_idx,
                    current_batch=normed_x.shape[0]
                ) if past_key_values is not None else None

                out, new_state_cache = self.attn(
                    hidden_states=normed_x,
                    padding_mask=padding_mask,
                    state_cache=state_cache,
                    use_cache=(past_key_values is not None)
                )
                if past_key_values is not None and new_state_cache is not None:
                    past_key_values.update_recurrent_state(self.layer_idx, new_state_cache)
                return out
            else:
                return self.attn(
                    hidden_states=normed_x,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values
                )

        if self.attn_res_config is not None:
            # Block Attention Residuals
            partial_block = hidden_states
            h = self.attn_res_agg(blocks, partial_block) if self.attn_res_agg is not None else partial_block
            if self.layer_idx % self.layers_per_block == 0:
                blocks.append(_cast_to_autocast_dtype(partial_block))
                partial_block = None

            attn_out = forward_attn(self.attn_norm(h))
            partial_block = partial_block + attn_out if partial_block is not None else attn_out

            h = self.mlp_res_agg(blocks, partial_block)
            if isinstance(self.mlp, MoE):
                mlp_states, aux_loss = self.mlp(self.mlp_norm(h), padding_mask)
            else:
                mlp_states = self.mlp(self.mlp_norm(h))
                aux_loss = None
            partial_block = partial_block + mlp_states

            return partial_block, aux_loss, blocks

        # standard residual
        residual = hidden_states
        attn_out = forward_attn(self.attn_norm(hidden_states))
        hidden_states = residual + attn_out

        if isinstance(self.mlp, MoE):
            mlp_states, aux_loss = self.mlp(self.mlp_norm(hidden_states), padding_mask)
        else:
            mlp_states = self.mlp(self.mlp_norm(hidden_states))
            aux_loss = None
        hidden_states = mlp_states + hidden_states

        return hidden_states, aux_loss, blocks


class LlmModel(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.is_gradient_checkpointing = False
        self._checkpoint_func = None

        if config.attn_res_config is not None:
            assert config.attn_res_config.num_blocks > 0, "attn_res_config.num_blocks must be > 0"
            assert config.num_hidden_layers % config.attn_res_config.num_blocks == 0

        has_softmax_layer = any(
            _resolve_layer_attn_type(config, idx) == 'softmax' for idx in range(config.num_hidden_layers)
        )
        self.rotary_emb = RotaryEmbedding(config=config) if has_softmax_layer else None

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(config, idx) for idx in range(config.num_hidden_layers)])
        self._has_gated_deltanet = any(isinstance(layer.attn, GatedDeltaNet) for layer in self.layers)

        self.final_res_agg = BlockAttnRes(config) if config.attn_res_config is not None else None
        self.head_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=config.lm_head_bias)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights(self, module: nn.Module):
        std = self.config.initializer_range

        def _with_gathered(params, fn):
            ds_params = [p for p in params if hasattr(p, "ds_id")]
            if ds_params:
                import deepspeed
                with deepspeed.zero.GatheredParameters(ds_params, modifier_rank=0):
                    if all(p.numel() > 0 for p in params):
                        fn()
            else:
                fn()

        if isinstance(module, nn.Linear):
            skip_weight = self.config.tie_word_embeddings and module is self.lm_head
            params = ([] if skip_weight else [module.weight]) + ([module.bias] if module.bias is not None else [])
            if params:
                def _init_linear():
                    if not skip_weight:
                        module.weight.data.normal_(mean=0.0, std=std)
                    if module.bias is not None:
                        module.bias.data.zero_()

                _with_gathered(params, _init_linear)
        elif isinstance(module, nn.Embedding):
            def _init_embedding():
                module.weight.data.normal_(mean=0.0, std=std)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()

            _with_gathered([module.weight], _init_embedding)
        elif isinstance(module, nn.MultiheadAttention):
            # This uses torch's original init
            _with_gathered(list(module.parameters()), module._reset_parameters)
        elif isinstance(module, GatedDeltaNet):
            def _init_gdn():
                nn.init.ones_(module.dt_bias)
                with torch.no_grad():
                    module.A_log.copy_(
                        torch.empty(module.num_heads, device=module.A_log.device).uniform_(0.01, 16).log_()
                    )

            _with_gathered([module.dt_bias, module.A_log], _init_gdn)
        elif isinstance(module, ShortConvolution):
            module._smooth_initialization()
        elif isinstance(module, MoEGate):
            def _init_moe_gate():
                module.weight.data.normal_(mean=0.0, std=std)

            _with_gathered([module.weight], _init_moe_gate)

    def gradient_checkpointing_enable(self, checkpoint_func=None):
        self.is_gradient_checkpointing = True

        if checkpoint_func is not None:
            self._checkpoint_func = checkpoint_func
        elif self._checkpoint_func is None:
            from functools import partial
            from torch.utils.checkpoint import checkpoint as torch_checkpoint
            self._checkpoint_func = partial(torch_checkpoint, use_reentrant=False)

    def gradient_checkpointing_disable(self):
        self.is_gradient_checkpointing = False

    def _create_custom_forward(self, module):
        def custom_forward(*inputs):
            # inputs: hidden_states, attention_mask, padding_mask, cos, sin, blocks
            hidden_states = inputs[0]
            attention_mask = inputs[1]
            padding_mask = inputs[2]
            cos = inputs[3]
            sin = inputs[4]

            if self.config.attn_res_config is not None:
                blocks = list(inputs[5:])
            else:
                blocks = None

            out_h, out_aux, _ = module(
                hidden_states=hidden_states,
                position_embeddings=(cos, sin) if (cos is not None and sin is not None) else None,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                past_key_values=None,
                blocks=blocks
            )

            if out_aux is not None:
                return out_h, out_aux
            return out_h

        return custom_forward

    def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            past_key_values: Optional[KVCache] = None,
            use_cache: bool = False,
            return_logits: bool = True,
            logits_to_keep: Optional[int] = None,
            has_padding: Optional[bool] = None,
            **kwargs,
    ) -> Dict[str, Any]:
        """
        Args:
            input_ids (`torch.Tensor`):
                input tokens
            attention_mask (`torch.Tensor`, *optional*, default is None)
                input mask for ignore padding, shape is (batch, seq_len),
                eg [[true, true, true, false], [true, true, true, true]]
            position_ids
                shape is (batch, seq_len)
            past_key_values (`KVCache`, *optional*, default is None):
                inference key value cache, when use_cache == True, will return KVCache on first forward
            use_cache (`bool`, default is False)
                use KVCache or not
            return_logits (`bool`, default is True):
                return logits if needed
            has_padding (`bool`, *optional*, default is None):
                Python bool flag computed on CPU (e.g. in DataCollator) indicating whether the batch contains padding,
                avoiding GPU-CPU sync (`attention_mask.all().item()`) during forward.

        Returns:
            logits
                the model logits output
            past_key_values:
                inference key value cache, when use_cache == True, will return KVCache on first forward
            aux_loss:
                aux loss when use MOE, else None
        """
        batch_size, seq_len = input_ids.shape

        if self.is_gradient_checkpointing and self.training and torch.is_grad_enabled():
            use_cache = False
            past_key_values = None

        if use_cache and past_key_values is None:
            past_key_values = KVCache()

        # seq_len
        if past_key_values is not None:
            past_key_values.check_and_reset_on_batch_shrink(batch_size)
        past_seen_tokens = past_key_values.get_seq_len() if past_key_values is not None else 0
        full_seq_len = past_seen_tokens + seq_len

        if (
                past_key_values is not None
                and past_key_values.max_capacity > 0
                and self.rotary_emb is not None
                and full_seq_len > past_key_values.max_capacity
        ):
            raise ValueError(
                f"KVCache capacity exceeded: max {past_key_values.max_capacity}, but trying to reach {full_seq_len}"
            )

        # (batch, seq_len, hidden_size)
        # for inference with past_key_values inputs_embeds.shape is (1, 1, hidden_size)
        inputs_embeds = self.get_input_embeddings(
            input_ids, attention_mask, past_seen_tokens=past_seen_tokens, **kwargs
        )

        is_4d_mask = False
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=inputs_embeds.device)
            is_4d_mask = (attention_mask.dim() == 4)
            assert attention_mask.shape[-1] == full_seq_len, (
                f"attention_mask last dim ({attention_mask.shape[-1]}) must match full_seq_len ({full_seq_len})"
            )
            if is_4d_mask:
                assert attention_mask.shape[-2] == seq_len, (
                    f"4D attention_mask query dim ({attention_mask.shape[-2]}) must match seq_len ({seq_len})"
                )

        if position_ids is None:
            if attention_mask is not None and (not is_4d_mask) and has_padding is not False:
                position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
                position_ids = position_ids[:, position_ids.shape[-1] - seq_len:]
            else:
                position_ids = torch.arange(
                    past_seen_tokens,
                    full_seq_len,
                    device=inputs_embeds.device
                ).unsqueeze(0).expand(batch_size, -1)
        else:
            position_ids = position_ids.to(device=inputs_embeds.device)

        if is_4d_mask and self._has_gated_deltanet:
            raise NotImplementedError(
                "4D packed attention_mask is not supported for GatedDeltaNet/hybrid models "
                "because recurrent and short-conv states cannot be reset across document boundaries."
            )

        no_padding = (attention_mask is None or has_padding is False) and (not is_4d_mask)
        # GatedDeltaNet / MoE 仅接受 2D padding mask；当传入方阵 4D 掩码时从对角线提取有效 token 掩码供 MoE 使用
        if is_4d_mask:
            if past_seen_tokens == 0 and attention_mask.shape[-2] == attention_mask.shape[-1]:
                diag_mask = attention_mask[:, 0].diagonal(dim1=-2, dim2=-1)
                if diag_mask.shape[0] == 1 and batch_size > 1:
                    diag_mask = diag_mask.expand(batch_size, -1)

                if attention_mask.dtype == torch.bool:
                    layer_padding_mask = diag_mask
                elif attention_mask.is_floating_point():
                    layer_padding_mask = diag_mask >= -1e-4
                else:
                    layer_padding_mask = diag_mask != 0
            else:
                layer_padding_mask = None
        else:
            layer_padding_mask = None if no_padding else attention_mask
        attn_mask_input = attention_mask if is_4d_mask else layer_padding_mask

        position_embeddings = (
            self.rotary_emb(inputs_embeds, position_ids, is_new_sequence=(past_seen_tokens == 0))
            if self.rotary_emb is not None
            else None
        )

        can_skip_causal_matrix = False
        if self.rotary_emb is None:
            can_skip_causal_matrix = True
        elif no_padding:
            if seq_len == 1:
                can_skip_causal_matrix = True
            elif past_seen_tokens == 0 and supports_fused_causal_mask(self.config):
                can_skip_causal_matrix = True

        if can_skip_causal_matrix:
            causal_mask = None
        else:
            # (bsz, 1, seq_len, full_seq_len)
            causal_mask = prepare_decoder_attention_mask(
                attention_mask=attn_mask_input,
                input_shape=(batch_size, seq_len),
                past_key_values_length=past_seen_tokens,
                dtype=_get_autocast_dtype(inputs_embeds),
                device=inputs_embeds.device
            )

        hidden_states = inputs_embeds
        if (
                self.is_gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and not hidden_states.requires_grad
        ):
            hidden_states = hidden_states.detach().requires_grad_(True)

        aux_losses = ()
        blocks = [] if self.config.attn_res_config is not None else None

        for layer in self.layers:
            if self.is_gradient_checkpointing and self.training and torch.is_grad_enabled():
                prev_hidden_states = hidden_states
                cos, sin = position_embeddings if position_embeddings is not None else (None, None)
                custom_forward = self._create_custom_forward(layer)
                if blocks is not None:
                    layer_outputs = self._checkpoint_func(
                        custom_forward,
                        hidden_states, causal_mask, layer_padding_mask, cos, sin, *blocks
                    )
                else:
                    layer_outputs = self._checkpoint_func(
                        custom_forward,
                        hidden_states, causal_mask, layer_padding_mask, cos, sin
                    )

                if isinstance(layer_outputs, tuple):
                    hidden_states, aux_loss = layer_outputs
                else:
                    hidden_states, aux_loss = layer_outputs, None

                if blocks is not None and layer.layer_idx % layer.layers_per_block == 0:
                    blocks.append(_cast_to_autocast_dtype(prev_hidden_states))
            else:
                hidden_states, aux_loss, blocks = layer(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask,
                    padding_mask=layer_padding_mask,
                    past_key_values=past_key_values,
                    blocks=blocks
                )

            if aux_loss is not None:
                aux_losses += (aux_loss,)

        if self.final_res_agg is not None:
            hidden_states = self.final_res_agg(blocks, hidden_states)

        # (batch, seq_len, hidden_size)
        hidden_states = self.head_norm(hidden_states)

        if return_logits:
            if logits_to_keep is not None and logits_to_keep > 0:
                head = self.lm_head(hidden_states[:, -logits_to_keep:])
            else:
                # (batch, seq_len, vocab_size)
                head = self.lm_head(hidden_states)
        else:
            head = None

        if past_key_values is not None:
            active_kv_idx = next(
                (idx for idx, k in enumerate(past_key_values.key_cache) if k is not None),
                None
            )
            if active_kv_idx is not None:
                if past_key_values.max_capacity > 0 and active_kv_idx < len(past_key_values.lengths):
                    past_key_values.seen_tokens = past_key_values.lengths[active_kv_idx]
                else:
                    past_key_values.seen_tokens = past_key_values.key_cache[active_kv_idx].shape[-2]
            else:
                past_key_values.seen_tokens = full_seq_len

        return {
            'logits': head,
            'hidden_states': hidden_states,
            'past_key_values': past_key_values,
            'aux_loss': None if len(aux_losses) == 0 else sum(aux_losses)
        }

    def get_input_embeddings(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            **kwargs,
    ):
        return self.embed_tokens(input_ids)