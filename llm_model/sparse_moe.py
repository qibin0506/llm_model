import math
from contextlib import nullcontext
from typing import Callable
import torch
from torch import nn
import torch.nn.functional as F
import torch.nn.init as init
from .model_config import Config


def _disable_autocast(device_type: str):
    if not isinstance(device_type, str) or not device_type:
        return nullcontext()
    try:
        return torch.autocast(device_type=device_type, enabled=False)
    except (RuntimeError, ValueError, TypeError):
        return nullcontext()


class MoEGate(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.top_k = config.moe_config.num_experts_per_tok
        self.n_routed_experts = config.moe_config.n_routed_experts
        if not self.n_routed_experts or self.n_routed_experts <= 0:
            raise ValueError(f"n_routed_experts must be > 0, got {self.n_routed_experts}")
        if not self.top_k or self.top_k <= 0 or self.top_k > self.n_routed_experts:
            raise ValueError(
                f"num_experts_per_tok ({self.top_k}) must satisfy 0 < num_experts_per_tok <= n_routed_experts ({self.n_routed_experts})"
            )
        if not config.moe_config.intermediate_size or config.moe_config.intermediate_size <= 0:
            raise ValueError(f"moe_config.intermediate_size must be > 0, got {config.moe_config.intermediate_size}")
        self.routed_scaling_factor = config.moe_config.routed_scaling_factor
        self.seq_aux = config.moe_config.seq_aux

        self.norm_topk_prob = config.moe_config.norm_topk_prob
        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(
            torch.empty((self.n_routed_experts, self.gating_dim))
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states, padding_mask=None):
        orig_shape = hidden_states.shape
        h = orig_shape[-1]

        if len(orig_shape) == 3:
            bsz, seq_len = orig_shape[0], orig_shape[1]
        elif len(orig_shape) == 2:
            bsz = 1
            seq_len = orig_shape[0]
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {len(orig_shape)}D")

        hidden_states = hidden_states.reshape(-1, h)
        is_grad_training = self.training
        with _disable_autocast(hidden_states.device.type):
            logits = F.linear(
                hidden_states.to(torch.float32), self.weight.to(torch.float32), None
            )

            clean_logits = logits
            if is_grad_training and self.config.moe_config.router_jitter_noise > 0:
                noise = (torch.rand_like(logits) - 0.5) * 2.0 * self.config.moe_config.router_jitter_noise
                logits = logits + noise

            scores = logits.softmax(dim=-1, dtype=torch.float32)

        ### select top-k experts
        topk_weight, topk_idx = torch.topk(
            scores, k=self.top_k, dim=-1, sorted=self.config.moe_config.drop_tokens
        )

        ### norm gate to sum 1
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator * self.routed_scaling_factor
        else:
            topk_weight = topk_weight * self.routed_scaling_factor

        ### expert-level computation auxiliary loss
        if is_grad_training:
            if padding_mask is not None:
                if padding_mask.shape[-1] > seq_len:
                    current_padding_mask = padding_mask[..., padding_mask.shape[-1] - seq_len:]
                else:
                    current_padding_mask = padding_mask

                valid_mask_2d = current_padding_mask.to(dtype=torch.bool, device=hidden_states.device).reshape(bsz, seq_len)

                valid_mask_flat = valid_mask_2d.reshape(-1)
            else:
                valid_mask_2d = torch.ones((bsz, seq_len), dtype=torch.bool, device=hidden_states.device)
                valid_mask_flat = torch.ones(bsz * seq_len, dtype=torch.bool, device=hidden_states.device)

            clean_logits_valid = clean_logits[valid_mask_flat]
            if clean_logits_valid.numel() > 0:
                # z_loss: log(sum(exp(x)))^2
                z_loss = torch.logsumexp(clean_logits_valid, dim=-1).pow(2).mean() * self.config.moe_config.z_loss_coef
            else:
                z_loss = (clean_logits.sum() * 0.0).to(torch.float32)

            if self.seq_aux:
                scores_for_seq_aux = scores.reshape(bsz, seq_len, -1)
                topk_idx_for_aux_loss = topk_idx.reshape(bsz, seq_len, self.top_k)

                # (bsz, seq_len, n_experts)
                mask_ce = F.one_hot(topk_idx_for_aux_loss, num_classes=self.n_routed_experts).sum(dim=2).float()

                mask_ce = mask_ce * valid_mask_2d.unsqueeze(-1).float()
                scores_for_seq_aux = scores_for_seq_aux * valid_mask_2d.unsqueeze(-1).float()

                actual_seq_lens = valid_mask_2d.sum(dim=1, keepdim=True).float().clamp(min=1.0)

                ce = mask_ce.sum(dim=1) / (actual_seq_lens * self.top_k / self.n_routed_experts)
                mean_scores = scores_for_seq_aux.sum(dim=1) / actual_seq_lens

                seq_valid = valid_mask_2d.any(dim=1)
                per_seq_aux = (ce * mean_scores).sum(dim=1)
                aux_loss = (
                        torch.where(seq_valid, per_seq_aux, torch.zeros_like(per_seq_aux)).sum()
                        / seq_valid.float().sum().clamp(min=1.0)
                )
            else:
                topk_idx_valid = topk_idx[valid_mask_flat]
                scores_valid = scores[valid_mask_flat]

                if topk_idx_valid.numel() > 0:
                    mask_ce = F.one_hot(topk_idx_valid.reshape(-1), num_classes=self.n_routed_experts)
                    ce = mask_ce.float().mean(0)
                    Pi = scores_valid.mean(0)
                    fi = ce * self.n_routed_experts
                    aux_loss = (Pi * fi).sum()
                else:
                    aux_loss = (scores.sum() * 0.0).to(torch.float32)

            aux_loss = aux_loss * self.config.moe_config.aux_loss_coef
            aux_loss += z_loss
        else:
            aux_loss = None

        return topk_idx, topk_weight, aux_loss


class MoE(nn.Module):
    """
    A mixed expert module containing shared experts.
    """

    def __init__(self, config: Config, layer: Callable):
        super().__init__()
        self.config = config
        self.num_experts_per_tok = config.moe_config.num_experts_per_tok
        self.experts_per_rank = config.moe_config.n_routed_experts

        self.experts = nn.ModuleList(
            layer(config, intermediate_size=config.moe_config.intermediate_size) for _ in range(config.moe_config.n_routed_experts)
        )

        self.gate = MoEGate(config)
        if config.moe_config.n_shared_experts is not None and config.moe_config.n_shared_experts > 0:
            intermediate_size = config.moe_config.intermediate_size * config.moe_config.n_shared_experts
            self.shared_experts = layer(config, intermediate_size=intermediate_size)

    def forward(self, hidden_states, padding_mask=None):
        identity = hidden_states
        orig_shape = hidden_states.shape

        topk_idx, topk_weight, aux_loss = self.gate(hidden_states, padding_mask)

        if self.config.moe_config.drop_tokens and self.training:
            if padding_mask is not None:
                seq_len = orig_shape[1] if len(orig_shape) == 3 else orig_shape[0]
                if padding_mask.shape[-1] > seq_len:
                    current_padding_mask = padding_mask[..., padding_mask.shape[-1] - seq_len:]
                else:
                    current_padding_mask = padding_mask

                valid_token_mask = current_padding_mask.to(
                    dtype=torch.bool, device=topk_idx.device
                ).reshape(-1, 1)
                topk_idx = topk_idx.masked_fill(~valid_token_mask, -1)
                topk_weight = topk_weight * valid_token_mask.to(topk_weight.dtype)

            tokens = (topk_idx >= 0).sum().clamp(min=1)
            capacity = torch.ceil(
                tokens.to(torch.float32) * (self.config.moe_config.capacity_factor / self.experts_per_rank)
            ).to(torch.long)

            # 按 k-major 顺序展平 (K, N) -> (K * N)，确保所有 token 的 top-1 主专家优先占用容量，
            # 避免靠前 token 的次选专家 (k >= 1) 挤占靠后 token 的首选专家 (k == 0)
            topk_idx_kmajor = topk_idx.transpose(0, 1).reshape(-1)
            valid_mask = topk_idx_kmajor >= 0

            safe_expert = topk_idx_kmajor.clamp(min=0)
            one_hot = F.one_hot(safe_expert, num_classes=self.experts_per_rank).to(torch.int32)
            one_hot[~valid_mask] = 0

            position_in_expert = torch.cumsum(one_hot, dim=0) - 1
            position_in_expert = position_in_expert.gather(1, safe_expert.unsqueeze(-1)).squeeze(-1)
            mask = (
                (valid_mask & (position_in_expert < capacity))
                .reshape(topk_idx.shape[1], topk_idx.shape[0])
                .transpose(0, 1)
            )

            topk_weight = topk_weight * mask.to(topk_weight.dtype)
            topk_idx = topk_idx.masked_fill(~mask, -1)

        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])

        if self.training or torch.is_grad_enabled():
            # 与 moe_infer 对齐：在 topk_weight.dtype (FP32) 下执行加权与跨 top-k 累加后再转回输入精度，
            # 消除 train/eval 数值偏差并避免半精度下小路由权重下溢
            y = torch.zeros(hidden_states.shape, dtype=topk_weight.dtype, device=hidden_states.device)

            for i, expert in enumerate(self.experts):
                batch_token_idx, k_idx = torch.where(topk_idx == i)

                if batch_token_idx.numel() > 0:
                    expert_input = hidden_states[batch_token_idx]
                    expert_output = expert(expert_input)

                    weights = topk_weight[batch_token_idx, k_idx].unsqueeze(-1)
                    weighted_output = expert_output.to(topk_weight.dtype) * weights

                    y.index_add_(0, batch_token_idx, weighted_output)
                else:
                    # 确保未被路由选中的专家在所有 Rank 上同样执行前向并挂载到 Autograd 图，防止 DDP / ZeRO-3 死锁
                    dummy_output = expert(hidden_states[:0])
                    y = y + (dummy_output.sum() * 0.0).to(y.dtype)

            y = y.to(hidden_states.dtype).reshape(*orig_shape)
        else:
            y = self.moe_infer(hidden_states, topk_idx, topk_weight).reshape(*orig_shape)

        if self.config.moe_config.n_shared_experts is not None and self.config.moe_config.n_shared_experts > 0:
            y = y + self.shared_experts(identity)

        return y, aux_loss

    @torch.no_grad()
    def moe_infer(self, x, topk_ids, topk_weight):
        flat_ids = topk_ids.reshape(-1)
        valid_mask = flat_ids >= 0
        tokens_per_expert = torch.bincount(
            flat_ids[valid_mask], minlength=len(self.experts)
        ).cpu().tolist()

        safe_ids = flat_ids.clone()
        safe_ids[~valid_mask] = self.experts_per_rank

        idxs = safe_ids.argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]

        outputs = []
        start_idx = 0
        for i, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + num_tokens
            expert = self.experts[i]
            if num_tokens == 0:
                _ = expert(sorted_tokens[:0])
                continue
            tokens_for_this_expert = sorted_tokens[start_idx:end_idx]
            expert_out = expert(tokens_for_this_expert)
            outputs.append(expert_out)
            start_idx = end_idx

        outs = torch.cat(outputs, dim=0) if len(outputs) else sorted_tokens.new_empty(0, sorted_tokens.shape[-1])
        new_x = x.new_zeros(topk_ids.numel(), x.shape[-1], dtype=outs.dtype)
        valid_count = outs.shape[0]
        if valid_count > 0:
            new_x[idxs[:valid_count]] = outs

        final_out = (
            new_x.reshape(*topk_ids.shape, -1)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )

        return final_out