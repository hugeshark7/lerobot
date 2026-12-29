# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

try:
    import timm
except ImportError:
    timm = None

from transformers import AutoConfig, AutoModel


class WristDinoEncoder(nn.Module):
    """Frozen DINOv2-reg encoder with 2x2 pixel-shuffle compression for wrist camera images.

    Pipeline:
        1. Independent preprocessing: resize wrist image [0, 1] to 224x224 and normalize with
           ImageNet mean/std (never reusing SigLIP normalization).
        2. Extract intermediate layer `dino_layer_idx` from frozen DINOv2-reg backbone, discarding
           CLS + register tokens to keep only the 256 (16x16) spatial patch tokens.
        3. 2x2 Pixel Shuffle spatial compression:
           [B, 16, 16, D_dino] -> [B, 8, 8, 4 * D_dino] -> [B, 64, 4 * D_dino].
        4. RMSNorm + Linear(4 * D_dino, d_proj) + learnable 2D positional embedding [1, 64, d_proj].
    """

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    IMAGE_SIZE = 224
    NUM_TOKENS = 64  # 8 x 8 after 2x2 pixel shuffle on 16x16 patch grid

    def __init__(
        self,
        dino_model_name: str = "vit_base_patch14_reg4_dinov2.lvd142m",
        d_proj: int = 720,
        dino_layer_idx: int = -2,
        load_dino_weights: bool = True,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.dino_model_name = dino_model_name
        self.d_proj = d_proj
        self.dino_layer_idx = dino_layer_idx

        self.backend, self.dino, self.dino_dim, self.num_blocks, self.num_prefix_tokens = (
            self._load_dino_backbone(dino_model_name, load_dino_weights)
        )

        # Resolve negative layer index to [0, num_blocks - 1]
        resolved_idx = dino_layer_idx if dino_layer_idx >= 0 else self.num_blocks + dino_layer_idx
        if not (0 <= resolved_idx < self.num_blocks):
            raise ValueError(
                f"dino_layer_idx={dino_layer_idx} resolves to {resolved_idx}, "
                f"which is out of range for {self.num_blocks} blocks."
            )
        self.resolved_layer_idx = resolved_idx

        # Completely freeze DINOv2 backbone and keep in eval mode
        self.dino.requires_grad_(False)
        self.dino.eval()

        # Register ImageNet normalization constants (not trainable)
        self.register_buffer(
            "imagenet_mean",
            torch.tensor(self.IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor(self.IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        # Trainable compression & projection head (kept in float32)
        self.norm = GemmaRMSNorm(4 * self.dino_dim, eps=rms_norm_eps)
        self.proj = nn.Linear(4 * self.dino_dim, d_proj)
        self.pos_embed = nn.Parameter(torch.randn(1, self.NUM_TOKENS, d_proj) * 0.02)

    @staticmethod
    def _load_dino_backbone(model_name: str, pretrained: bool):
        use_transformers = "/" in model_name or timm is None
        if not use_transformers:
            dino = timm.create_model( # vit
                model_name,
                pretrained=pretrained,
                img_size=WristDinoEncoder.IMAGE_SIZE,
            )
            dino_dim = dino.embed_dim
            num_blocks = len(dino.blocks)
            num_prefix_tokens = getattr(dino, "num_prefix_tokens", 1 + getattr(dino, "num_reg_tokens", 0))
            return "timm", dino, dino_dim, num_blocks, num_prefix_tokens

        # Fallback / HuggingFace transformers path (e.g. "facebook/dinov2-with-registers-base")
        if pretrained:
            dino = AutoModel.from_pretrained(model_name)
        else:
            cfg = AutoConfig.from_pretrained(model_name)
            dino = AutoModel.from_config(cfg)
        dino_dim = dino.config.hidden_size
        num_blocks = dino.config.num_hidden_layers
        num_prefix_tokens = 1 + getattr(dino.config, "num_register_tokens", 0)
        return "transformers", dino, dino_dim, num_blocks, num_prefix_tokens

    def train(self, mode: bool = True):
        super().train(mode)
        # Always keep the frozen DINOv2 backbone in eval mode
        self.dino.eval()
        return self

    def preprocess(self, img: Tensor) -> Tensor:
        """Resize wrist image [B, C, H, W] in [0, 1] to 224x224 and apply ImageNet normalization."""
        if img.ndim == 5:
            img = img[:, -1, :, :, :]
        if img.ndim != 4:
            raise ValueError(f"Expected wrist image of shape (B, C, H, W), got {tuple(img.shape)}")

        x = img.to(dtype=torch.float32)
        if x.shape[-2:] != (self.IMAGE_SIZE, self.IMAGE_SIZE):
            x = F.interpolate(
                x,
                size=(self.IMAGE_SIZE, self.IMAGE_SIZE),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            x = x.clamp(0.0, 1.0)

        mean = self.imagenet_mean.to(device=x.device, dtype=x.dtype)
        std = self.imagenet_std.to(device=x.device, dtype=x.dtype)
        return (x - mean) / std

    @torch.no_grad()
    def extract_patch_tokens(self, pixel_values: Tensor) -> Tensor:
        """Run frozen DINOv2-reg and return spatial patch tokens [B, 256, D_dino]."""
        dino_dtype = next(self.dino.parameters()).dtype
        with torch.amp.autocast(device_type=pixel_values.device.type, enabled=False):
            x = pixel_values.to(dtype=dino_dtype)
            if self.backend == "timm":
                # get_intermediate_layers slices off `num_prefix_tokens` (CLS + 4 register tokens)
                patch_tokens = self.dino.get_intermediate_layers(
                    x,
                    n=[self.resolved_layer_idx],
                    return_prefix_tokens=False,
                    norm=False,
                )[0]
            else:
                outputs = self.dino(pixel_values=x, output_hidden_states=True)
                # hidden_states[0] is patch embeddings; hidden_states[1..num_blocks] are block outputs
                hidden = outputs.hidden_states[self.resolved_layer_idx + 1]
                patch_tokens = hidden[:, self.num_prefix_tokens :, :]
        return patch_tokens.to(dtype=torch.float32)

    @staticmethod
    def pixel_shuffle_2x2(patch_tokens: Tensor) -> Tensor:
        """2x2 spatial compression: [B, 256, D] -> [B, 16, 16, D] -> [B, 8, 8, 4*D] -> [B, 64, 4*D]."""
        b, n, d = patch_tokens.shape
        grid_size = int(math.isqrt(n))
        if grid_size * grid_size != n or grid_size % 2 != 0:
            raise ValueError(
                f"Expected an even square number of patch tokens (e.g. 256=16x16), got {n}."
            )
        x = patch_tokens.reshape(b, grid_size, grid_size, d)
        x = x.reshape(b, grid_size // 2, 2, grid_size // 2, 2, d)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, (grid_size // 2) * (grid_size // 2), 4 * d)
        return x

    def forward(self, wrist_image: Tensor) -> Tensor:
        """Encode raw wrist image [B, C, H, W] (in [0, 1]) into [B, 64, d_proj] spatial tokens."""
        pixel_values = self.preprocess(wrist_image)
        patch_tokens = self.extract_patch_tokens(pixel_values)  # [B, 256, D_dino], detached
        compressed = self.pixel_shuffle_2x2(patch_tokens)  # [B, 64, 4 * D_dino]
        projected = self.proj(self.norm(compressed))  # [B, 64, d_proj]
        return projected + self.pos_embed.to(dtype=projected.dtype)
