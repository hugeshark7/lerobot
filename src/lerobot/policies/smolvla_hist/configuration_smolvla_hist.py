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

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import (
    CosineDecayWithWarmupSchedulerConfig,
)


@PreTrainedConfig.register_subclass("smolvla_hist")
@dataclass
class SmolVLAHistConfig(PreTrainedConfig):
    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 10

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Shorter state and action vectors will be padded
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Image preprocessing
    resize_imgs_with_padding: tuple[int, int] = (512, 512)

    # Add empty images. Used by smolvla_aloha_sim which adds the empty
    # left and right wrist cameras in addition to the top camera.
    empty_cameras: int = 0

    # Converts the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model.
    adapt_to_pi_aloha: bool = False

    # Converts joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions_aloha: bool = False

    # Tokenizer
    tokenizer_max_length: int = 48

    # Decoding
    num_steps: int = 10

    # Attention utils
    use_cache: bool = True

    # Finetuning settings
    freeze_vision_encoder: bool = True
    train_expert_only: bool = True
    train_state_proj: bool = True

    # Training presets.
    optimizer_lr: float = 1e-4
    optimizer_lr_connector: float = 1e-5
    optimizer_lr_text_model: float = 1e-6
    optimizer_lr_projection: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 10

    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 200_000
    scheduler_decay_lr: float = 2.5e-6

    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # Select the VLM backbone.
    load_vlm_weights: bool = False  # Set to True in case of training the expert from scratch.

    add_image_special_tokens: bool = False  # Whether to use special image tokens around image features.

    attention_mode: str = "self_attn"

    prefix_length: int = -1

    pad_language_to: str = "longest"  # "max_length"

    num_expert_layers: int = -1
    num_vlm_layers: int = 16
    self_attn_every_n_layers: int = -1  # Full-layer joint attention
    expert_width_multiplier: float = 0.75

    min_period: float = 4e-3
    max_period: float = 4.0

    # Head-camera real-time history frame context settings
    use_history_frames: bool = True
    history_frame_offsets: list[int] = field(default_factory=lambda: [-9, -6, -3])
    history_pool_stride: int = 2
    # Default adapted to the LIBERO agentview / head camera key in this codebase;
    # override via CLI (e.g. --policy.history_camera_key=observation.images.head) for other datasets.
    history_camera_key: str = "observation.images.image"

    @property
    def num_history_frames(self) -> int:
        return len(self.history_frame_offsets) if self.use_history_frames else 0

    def __post_init__(self):
        super().__post_init__()

        """Input validation (not exhaustive)."""
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.use_delta_joint_actions_aloha:
            raise NotImplementedError(
                "`use_delta_joint_actions_aloha` is used by smolvla for aloha real models. It is not ported yet in LeRobot."
            )
        if self.use_history_frames:
            if not self.history_frame_offsets:
                raise ValueError("`history_frame_offsets` must be a non-empty list when `use_history_frames=True`.")
            for off in self.history_frame_offsets:
                if isinstance(off, bool) or not isinstance(off, int):
                    raise ValueError(
                        f"`history_frame_offsets` must contain integers, got {off!r} ({type(off).__name__})."
                    )
                if not (-self.n_action_steps <= off <= -1):
                    raise ValueError(
                        f"Each offset in `history_frame_offsets` must satisfy "
                        f"-n_action_steps ({-self.n_action_steps}) <= offset <= -1, got {off}."
                    )
            if any(a >= b for a, b in zip(self.history_frame_offsets, self.history_frame_offsets[1:], strict=False)):
                raise ValueError(
                    f"`history_frame_offsets` must be strictly increasing, got {self.history_frame_offsets}."
                )
            if self.history_pool_stride < 1:
                raise ValueError(
                    f"`history_pool_stride` must be a positive integer, got {self.history_pool_stride}."
                )

    def validate_features(self) -> None:
        for i in range(self.empty_cameras):
            key = f"observation.images.empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, 480, 640),
            )
            self.input_features[key] = empty_camera

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list:
        return [0]

    @property
    def observation_delta_indices_by_key(self) -> dict[str, list[int]] | None:
        """Per-key observation delta indices used by `resolve_delta_timestamps`.

        Only the configured `history_camera_key` requests `history_frame_offsets + [0]`;
        all other observation keys continue to use `[0]`.
        """
        if self.use_history_frames and self.history_frame_offsets:
            return {self.history_camera_key: [*self.history_frame_offsets, 0]}
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
