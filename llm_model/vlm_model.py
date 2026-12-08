from typing import Optional
import torch
from torch import nn

from .llm_model import RMSNorm, LlmModel
from .model_config import VLMConfig


class MultiModalProjector(nn.Module):
    def __init__(self, config: VLMConfig):
        super().__init__()

        assert config.image_size % config.patch_size == 0, (
            f"image_size ({config.image_size}) must be divisible by patch_size ({config.patch_size})"
        )
        self.patches_per_image = int(config.image_size // config.patch_size)
        assert config.tokens_per_image > 0, (
            f"tokens_per_image ({config.tokens_per_image}) must be a positive perfect square"
        )
        self.tokens_per_side = int(config.tokens_per_image ** 0.5)
        assert self.tokens_per_side * self.tokens_per_side == config.tokens_per_image, (
            f"tokens_per_image ({config.tokens_per_image}) must be a perfect square"
        )

        self.avg_pool = nn.AdaptiveAvgPool2d((self.tokens_per_side, self.tokens_per_side))

        self.vision_norm = RMSNorm(config.vision_hidden_size, config.norm_eps)

        self.projector = nn.Sequential(
            nn.Linear(config.vision_hidden_size, config.hidden_size, bias=False),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size, bias=False),
            RMSNorm(config.hidden_size, config.norm_eps)
        )

    def forward(self, vision_outputs: torch.Tensor):
        num_images, _, vision_hidden_size = vision_outputs.shape

        # (num_images, vision_hidden_size, patches_per_image*patches_per_image)
        reshaped_vision_outputs = vision_outputs.transpose(1, 2)
        # (num_images, vision_hidden_size, patches_per_image, patches_per_image)
        reshaped_vision_outputs = reshaped_vision_outputs.reshape(
            num_images, vision_hidden_size, self.patches_per_image, self.patches_per_image
        ).contiguous()

        # (num_images, vision_hidden_size, tokens_per_side, tokens_per_side)
        if (
            reshaped_vision_outputs.device.type == "mps"
            and self.patches_per_image % self.tokens_per_side != 0
        ):
            pooled_vision_outputs = self.avg_pool(reshaped_vision_outputs.cpu()).to(
                reshaped_vision_outputs.device
            )
        else:
            pooled_vision_outputs = self.avg_pool(reshaped_vision_outputs)
        # (num_images, vision_hidden_size, tokens_per_side*tokens_per_side)
        pooled_vision_outputs = pooled_vision_outputs.flatten(2)
        # (num_images, tokens_per_side*tokens_per_side, vision_hidden_size)
        pooled_vision_outputs = pooled_vision_outputs.transpose(1, 2)

        normed_vision_outputs = self.vision_norm(pooled_vision_outputs)
        normed_vision_outputs = normed_vision_outputs.to(self.projector[0].weight.dtype)

        # (num_images, tokens_per_side*tokens_per_side, hidden_size)
        projected_vision_outputs = self.projector(normed_vision_outputs)

        return projected_vision_outputs


class VlmModel(LlmModel):
    def __init__(self, config: VLMConfig):
        super().__init__(config)
        self.vlm_config = config
        self.vision_tower = config.vision_tower
        self.multi_modal_projector = MultiModalProjector(config)
        self.multi_modal_projector.apply(self._init_weights)

    def get_image_features(
            self,
            pixel_values: torch.Tensor,
            target_device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if isinstance(self.vision_tower, nn.Module):
            vt_param = next(self.vision_tower.parameters(), None)
            if vt_param is not None:
                target_dtype = vt_param.dtype if pixel_values.is_floating_point() else pixel_values.dtype
                is_z3_cpu_offload = (
                    hasattr(vt_param, "ds_id")
                    and vt_param.device.type == "cpu"
                )
                if is_z3_cpu_offload:
                    vt_device = (
                        target_device
                        if (target_device is not None and target_device.type != "cpu")
                        else pixel_values.device
                    )
                else:
                    vt_device = vt_param.device
                if pixel_values.device != vt_device or pixel_values.dtype != target_dtype:
                    pixel_values = pixel_values.to(device=vt_device, dtype=target_dtype)
        # (batch_size, num_patches, vision_hidden_size)
        vision_outputs = self.vision_tower(pixel_values)
        proj_param = next(self.multi_modal_projector.parameters(), None)
        if proj_param is not None:
            proj_is_z3_cpu_offload = (
                hasattr(proj_param, "ds_id")
                and proj_param.device.type == "cpu"
            )
            if proj_is_z3_cpu_offload:
                if target_device is not None and target_device.type != "cpu":
                    proj_device = target_device
                elif vision_outputs.device.type != "cpu":
                    proj_device = vision_outputs.device
                else:
                    proj_device = proj_param.device
            else:
                proj_device = proj_param.device
            if vision_outputs.device != proj_device:
                vision_outputs = vision_outputs.to(device=proj_device)
        image_features = self.multi_modal_projector(vision_outputs)
        return image_features

    def get_input_embeddings(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            **kwargs,
    ):
        image_mask = (input_ids == self.vlm_config.image_tok) if input_ids is not None else None
        if input_ids is not None and (self.vlm_config.image_tok >= self.config.vocab_size or self.vlm_config.image_tok < 0):
            pad_tok = getattr(self.vlm_config, "padding_tok", 0)
            safe_pad_id = pad_tok if (pad_tok is not None and 0 <= pad_tok < self.config.vocab_size) else 0
            llm_input_ids = torch.where(
                image_mask,
                torch.tensor(safe_pad_id, dtype=input_ids.dtype, device=input_ids.device),
                input_ids
            )
        else:
            llm_input_ids = input_ids

        inputs_embeds = self.embed_tokens(llm_input_ids)

        # pixel_values shape: (num_total_images, channels, height, width)
        pixel_values: Optional[torch.Tensor] = kwargs.get('pixel_values', None)

        def _has_partitioned_zero3_params(module) -> bool:
            if not isinstance(module, nn.Module):
                return False
            for p in module.parameters():
                if hasattr(p, "ds_id"):
                    ds_status = getattr(p, "ds_status", None)
                    if ds_status is None or getattr(ds_status, "name", str(ds_status)) != "AVAILABLE":
                        return True
            return False

        has_images = False
        num_image_tokens_in_text = image_mask.sum().item() if image_mask is not None else 0

        # 在任意 rank 进入 get_image_features 触发 ZeRO-3 AllGather 之前跨 rank 同步是否含图，
        # 既覆盖 past_seen_tokens > 0 的多轮推理，又避免纯文本 decode 步额外运行视觉塔
        need_zero3_sync = False
        if (
            not self.training
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
            and (
                _has_partitioned_zero3_params(self.multi_modal_projector)
                or _has_partitioned_zero3_params(self.vision_tower)
            )
        ):
            has_img_flag = torch.tensor(
                1 if num_image_tokens_in_text > 0 else 0,
                dtype=torch.int32,
                device=inputs_embeds.device,
            )
            torch.distributed.all_reduce(has_img_flag, op=torch.distributed.ReduceOp.MAX)
            need_zero3_sync = bool(has_img_flag.item() > 0)

        if num_image_tokens_in_text > 0:
            if pixel_values is None:
                raise ValueError(
                    f"input_ids contains {num_image_tokens_in_text} image tokens, but pixel_values is None"
                )

            has_images = True
            if not isinstance(self.vision_tower, nn.Module) and pixel_values.device != inputs_embeds.device:
                pixel_values = pixel_values.to(device=inputs_embeds.device)
            # (num_total_images, tokens_per_image, hidden_size)
            image_features = self.get_image_features(pixel_values, target_device=inputs_embeds.device)
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)

            num_image_features = image_features.shape[0] * image_features.shape[1]

            if num_image_tokens_in_text != num_image_features:
                raise ValueError('num_image_tokens_in_text != num_image_features')

            special_image_mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(
                special_image_mask,
                image_features.reshape(-1, image_features.shape[-1])
            )

        if not has_images and (self.training or need_zero3_sync):
            vision_dtype = inputs_embeds.dtype
            if isinstance(self.vision_tower, nn.Module):
                vt_param = next(self.vision_tower.parameters(), None)
                if vt_param is not None:
                    vision_dtype = vt_param.dtype

            dummy_pixels = torch.zeros(
                (1, 3, self.vlm_config.image_size, self.vlm_config.image_size),
                device=inputs_embeds.device,
                dtype=vision_dtype,
            )
            dummy_features = self.get_image_features(dummy_pixels, target_device=inputs_embeds.device)
            inputs_embeds = inputs_embeds + dummy_features.sum().to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            ) * 0.0

        return inputs_embeds