#!/usr/bin/env python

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

"""SmolVLA-Hist: Joint-Attention SmolVLA with Head-Camera Real-Time History Context.

Key architectural properties:
- Reuses the existing SigLIP vision encoder + VLM connector (no extra vision backbone).
- Spatially pools history head-camera tokens via channel-safe `permute -> AvgPool2d -> transpose`
  and adds zero-initialized temporal position embeddings (`0..T_hist-1` for history, `T_hist` for current head).
- Prepends history tokens at the front of the VLM prefix:
  `Prefix = [Hist_Head_Tokens (0 : L_hist), Curr_Head_Tokens, Other_Cam_Tokens, Text_Tokens, State_Tokens]`.
- Enforces 2D attention mask:
  * VLM Prefix tokens (`Hist`, `Curr`, `Text`) attend bidirectionally to valid tokens (and cannot attend to `State` or `Action`).
  * `State` attends to `Hist`, `Curr`, `Text`, and itself (cannot attend to `Action`).
  * `Action` tokens attend to all valid Prefix tokens (including valid `Hist` tokens) and bidirectionally within the action chunk.
  * During inference denoising, the full Prefix KV cache (including `Hist`) is preserved to match training exactly.
- Performs per-chunk scheduled sampling in `select_action()` at `n_action_steps + offset` steps.
"""

import logging
import math
import os
from collections import deque

import safetensors
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from transformers import AutoProcessor

from lerobot.constants import ACTION, OBS_STATE
from lerobot.policies.normalize import Normalize, Unnormalize
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.smolvla.modeling_smolvla import (
    aloha_gripper_from_angular,
    aloha_gripper_from_angular_inv,
    aloha_gripper_to_angular,
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    pad_tensor,
    pad_vector,
    rename_checkpoint_keys,
    resize_with_pad,
    standardise_state_dict,
)
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel
from lerobot.policies.smolvla_hist.configuration_smolvla_hist import SmolVLAHistConfig
from lerobot.policies.utils import populate_queues


def load_smolvla_hist(
    model: torch.nn.Module,
    filename: str | os.PathLike,
    *,
    device: str = "cpu",
    checkpoint_keys_mapping: str = "",
) -> torch.nn.Module:
    state_dict = safetensors.torch.load_file(filename, device=device)

    if checkpoint_keys_mapping and "//" in checkpoint_keys_mapping:
        state_dict = rename_checkpoint_keys(state_dict, checkpoint_keys_mapping)

    state_dict, _ = standardise_state_dict(state_dict, set(model.state_dict().keys()))

    # Preserve dataset normalization parameters if already initialized (not inf),
    # otherwise load them from the checkpoint (e.g. during evaluation via from_pretrained).
    norm_keys = ("normalize_inputs", "normalize_targets", "unnormalize_outputs")
    model_state = model.state_dict()
    state_dict = {
        k: v
        for k, v in state_dict.items()
        if not (k.startswith(norm_keys) and k in model_state and not torch.isinf(model_state[k]).any())
    }

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    # Allow missing norm keys, and also allow warm-starting from a baseline smolvla checkpoint
    # where `model.temporal_pos_embed.weight` does not exist yet (kept zero-initialized).
    allowed_missing_prefixes = (
        *norm_keys,
        "model.temporal_pos_embed.",
    )
    if missing:
        hist_missing = [k for k in missing if k.startswith("model.temporal_pos_embed.")]
        if hist_missing:
            logging.warning(
                f"[load_smolvla_hist] {len(hist_missing)} history keys not found in checkpoint (kept zero-initialized)."
            )

    if not all(key.startswith(allowed_missing_prefixes) for key in missing) or unexpected:
        raise RuntimeError(
            "SmolVLAHist %d missing / %d unexpected keys",
            len(missing),
            len(unexpected),
        )

    return model


def make_hist_att_2d_masks(
    pad_masks: Tensor,
    att_masks: Tensor,
    prefix_len: int = 0,
    num_hist_tokens: int = 0,
) -> Tensor:
    """Construct 2D attention mask `[B, L_p + L_a, L_p + L_a]`.

    Uses the standard block attention mask from `pad_masks` and `att_masks`:
    - `Hist / Curr / Text` attend bidirectionally to each other (cannot attend to `State` or `Action`).
    - `State` attends to `Hist / Curr / Text` and itself (cannot attend to `Action`).
    - `Action` attends to all valid Prefix tokens (including valid `Hist` tokens) and bidirectionally
      within the action chunk.
    """
    return make_att_2d_masks(pad_masks, att_masks)


class SmolVLMWithExpertHistModel(SmolVLMWithExpertModel):
    """SmolVLMWithExpertModel with explicit `torch.no_grad()` guard for frozen vision encoder."""

    def embed_image(self, image: torch.Tensor):
        patch_attention_mask = None
        vision_model = self.get_vlm_model().vision_model # vit
        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            if self.freeze_vision_encoder:
                with torch.no_grad():
                    image_hidden_states = vision_model(
                        pixel_values=image.to(dtype=vision_model.dtype),
                        patch_attention_mask=patch_attention_mask,
                    ).last_hidden_state
            else:
                image_hidden_states = vision_model(
                    pixel_values=image.to(dtype=vision_model.dtype),
                    patch_attention_mask=patch_attention_mask,
                ).last_hidden_state
        connector = self.get_vlm_model().connector
        connector_dtype = next(connector.parameters()).dtype
        image_hidden_states = connector(image_hidden_states.to(dtype=connector_dtype))
        return image_hidden_states


class SmolVLAHistPolicy(PreTrainedPolicy):
    """Wrapper class around VLAFlowMatchingHist model to train and run inference within LeRobot."""

    config_class = SmolVLAHistConfig
    name = "smolvla_hist"

    def __init__(
        self,
        config: SmolVLAHistConfig,
        dataset_stats: dict[str, dict[str, Tensor]] | None = None,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.normalize_inputs = Normalize(config.input_features, config.normalization_mapping, dataset_stats)
        self.normalize_targets = Normalize(
            config.output_features, config.normalization_mapping, dataset_stats
        )
        self.unnormalize_outputs = Unnormalize(
            config.output_features, config.normalization_mapping, dataset_stats
        )

        self.language_tokenizer = AutoProcessor.from_pretrained(self.config.vlm_model_name).tokenizer
        self.model = VLAFlowMatchingHist(config)

        # Precompute per-chunk trigger step indices for scheduled history sampling.
        # E.g. n_action_steps=10, offsets=[-9, -6, -3] -> {1, 4, 7}
        #      n_action_steps=10, offsets=[-10, -6, -3] -> {0, 4, 7}
        if self.config.use_history_frames:
            self._sample_steps = {
                self.config.n_action_steps + off for off in self.config.history_frame_offsets
            }
        else:
            self._sample_steps = set()

        self.reset()

    def reset(self):
        """Reset action queue and per-chunk history sampling state at episode start."""
        self._queues = {
            ACTION: deque(maxlen=self.config.n_action_steps),
        }
        self._chunk_step = 0
        self._chunk_hist_feats: list[Tensor] = []

    @classmethod
    def _load_as_safetensor(
        cls,
        model: "SmolVLAHistPolicy",
        model_file: str,
        map_location: str,
        strict: bool,
    ):
        return load_smolvla_hist(
            model,
            model_file,
            device=map_location,
            checkpoint_keys_mapping="model._orig_mod.//model.",
        )

    def get_optim_params(self) -> list[dict]:
        """AdamW param groups with per-module learning rates.

        `temporal_pos_embed` is grouped with `projection` parameters (`optimizer_lr_projection`).
        """
        connector_params = []
        text_model_params = []
        action_expert_params = []
        projection_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if ".connector." in name:
                connector_params.append(param)
            elif ".text_model." in name:
                text_model_params.append(param)
            elif ".lm_expert." in name:
                action_expert_params.append(param)
            else:
                projection_params.append(param)

        groups = [
            ("connector", connector_params, self.config.optimizer_lr_connector),
            ("text_model", text_model_params, self.config.optimizer_lr_text_model),
            ("action_expert", action_expert_params, self.config.optimizer_lr),
            ("projection", projection_params, self.config.optimizer_lr_projection),
        ]
        param_groups = []
        for group_name, params, lr in groups:
            if not params:
                logging.info(f"[get_optim_params] skip empty group '{group_name}'")
                continue
            logging.info(f"[get_optim_params] {group_name}: {len(params)} tensors, lr={lr}")
            param_groups.append({"params": params, "lr": lr})

        if not param_groups:
            raise RuntimeError("SmolVLAHist optimizer received no trainable parameters.")
        return param_groups

    def _preprocess_image(self, img: Tensor) -> Tensor:
        """Resize/pad to configured resolution and map pixels [0, 1] -> [-1, 1] for SigLIP."""
        if self.config.resize_imgs_with_padding is not None:
            img = resize_with_pad(img, *self.config.resize_imgs_with_padding, pad_value=0)
        return img * 2.0 - 1.0

    def _build_chunk_hist_inputs(
        self, batch_size: int, device: torch.device
    ) -> tuple[Tensor | None, Tensor | None]:
        """Assemble cached `_chunk_hist_feats` into `(hist_feats, hist_is_pad)` for next VLM inference."""
        if not self.config.use_history_frames:
            return None, None

        num_hist = self.config.num_history_frames
        if len(self._chunk_hist_feats) == 0:
            hist_is_pad = torch.ones((batch_size, num_hist), dtype=torch.bool, device=device)
            return None, hist_is_pad

        if len(self._chunk_hist_feats) == num_hist:
            hist_feats = torch.stack(self._chunk_hist_feats, dim=1).to(device=device)
            hist_is_pad = torch.zeros((batch_size, num_hist), dtype=torch.bool, device=device)
            return hist_feats, hist_is_pad

        # Partial cache fallback: left-pad missing older slots with zeros and is_pad=True.
        cached = torch.stack(self._chunk_hist_feats, dim=1).to(device=device)
        n_cached = cached.shape[1]
        n_missing = num_hist - n_cached
        pad_feats = torch.zeros(
            (cached.shape[0], n_missing, cached.shape[2], cached.shape[3]),
            dtype=cached.dtype,
            device=device,
        )
        hist_feats = torch.cat([pad_feats, cached], dim=1)
        hist_is_pad = torch.zeros((batch_size, num_hist), dtype=torch.bool, device=device)
        hist_is_pad[:, :n_missing] = True
        return hist_feats, hist_is_pad

    def _get_action_chunk(
        self,
        batch: dict[str, Tensor],
        noise: Tensor | None = None,
        *,
        hist_feats: Tensor | None = None,
        hist_is_pad: Tensor | None = None,
        use_chunk_hist_cache: bool = False,
        return_curr_head_pooled: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        for k in batch:
            if k in self._queues and k != ACTION:
                batch[k] = torch.stack(list(self._queues[k]), dim=1)

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens, lang_masks = self.prepare_language(batch)

        hist_images = None
        if self.config.use_history_frames and not use_chunk_hist_cache:
            hist_images, hist_is_pad = self.prepare_history_images(batch)

        sample_out = self.model.sample_actions(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            noise=noise,
            hist_images=hist_images,
            hist_feats=hist_feats,
            hist_is_pad=hist_is_pad,
            return_curr_head_pooled=return_curr_head_pooled,
        )
        if return_curr_head_pooled:
            actions, curr_head_pooled = sample_out
        else:
            actions = sample_out
            curr_head_pooled = None

        # Unpad actions
        original_action_dim = self.config.action_feature.shape[0]
        actions = actions[:, :, :original_action_dim]
        actions = self.unnormalize_outputs({ACTION: actions})[ACTION]

        if self.config.adapt_to_pi_aloha:
            actions = self._pi_aloha_encode_actions(actions)

        if return_curr_head_pooled:
            return actions, curr_head_pooled
        return actions

    def _prepare_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])

        batch = self.normalize_inputs(batch)
        return batch

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        self.eval()
        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
        return self._get_action_chunk(batch, noise)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        """Select a single action with per-chunk scheduled head-camera history sampling."""
        self.eval()
        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        if len(self._queues[ACTION]) == 0:
            bsize = batch[OBS_STATE].shape[0]
            device = batch[OBS_STATE].device
            hist_feats, hist_is_pad = self._build_chunk_hist_inputs(bsize, device)
            sample_step_zero = self.config.use_history_frames and (0 in self._sample_steps)

            chunk_out = self._get_action_chunk(
                batch,
                noise,
                hist_feats=hist_feats,
                hist_is_pad=hist_is_pad,
                use_chunk_hist_cache=self.config.use_history_frames,
                return_curr_head_pooled=sample_step_zero,
            )
            if sample_step_zero:
                actions, curr_head_pooled = chunk_out
            else:
                actions, curr_head_pooled = chunk_out, None

            self._queues[ACTION].extend(actions.transpose(0, 1)[: self.config.n_action_steps])
            self._chunk_hist_feats = []
            self._chunk_step = 0

            if sample_step_zero and curr_head_pooled is not None:
                self._chunk_hist_feats.append(curr_head_pooled)

            action = self._queues[ACTION].popleft()
            self._chunk_step += 1
            return action

        # Intermediate execution steps (1 .. n_action_steps - 1)
        if self.config.use_history_frames and (self._chunk_step in self._sample_steps):
            head_key = self.config.history_camera_key
            if head_key not in batch:
                raise KeyError(
                    f"Configured history_camera_key '{head_key}' not found in observation batch. "
                    f"Available keys: {list(batch.keys())}"
                )
            raw_head = batch[head_key]
            head_img = raw_head[:, -1, :, :, :] if raw_head.ndim == 5 else raw_head
            head_img = self._preprocess_image(head_img)
            pooled_feat = self.model.encode_history_frame(head_img)
            self._chunk_hist_feats.append(pooled_feat)

        action = self._queues[ACTION].popleft()
        self._chunk_step += 1
        return action

    def forward(self, batch: dict[str, Tensor], noise=None, time=None) -> tuple[Tensor, dict[str, Tensor]]:
        """Do a full training forward pass to compute the loss."""
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
            batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])
        batch = self.normalize_inputs(batch)
        batch = self.normalize_targets(batch)

        images, img_masks = self.prepare_images(batch) # resize img and prepare masks
        hist_images, hist_is_pad = (
            self.prepare_history_images(batch) if self.config.use_history_frames else (None, None)
        )
        state = self.prepare_state(batch)
        lang_tokens, lang_masks = self.prepare_language(batch)
        actions = self.prepare_action(batch)
        actions_is_pad = batch.get("action_is_pad")

        loss_dict = {}
        losses = self.model.forward(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            actions,
            noise=noise,
            time=time,
            hist_images=hist_images,
            hist_is_pad=hist_is_pad,
        )
        loss_dict["losses_after_forward"] = losses.clone()

        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.clone()

        losses = losses[:, :, : self.config.max_action_dim]
        loss_dict["losses_after_rm_padding"] = losses.clone()

        loss = losses.mean()
        loss_dict["loss"] = loss.item()
        return loss, loss_dict

    def _ordered_present_img_keys(self, batch: dict[str, Tensor]) -> list[str]:
        """Return present image keys with `history_camera_key` placed first so Prefix order is
        strictly `[Hist_Head_Tokens, Curr_Head_Tokens, Other_Cam_Tokens, Text_Tokens, State_Tokens]`.
        """
        present_img_keys = [key for key in self.config.image_features if key in batch]
        head_key = self.config.history_camera_key
        if self.config.use_history_frames and head_key in present_img_keys:
            present_img_keys = [head_key] + [k for k in present_img_keys if k != head_key]
        return present_img_keys

    def prepare_images(self, batch: dict[str, Tensor]) -> tuple[list[Tensor], list[Tensor]]:
        """Preprocess current-step images for all cameras (head camera placed at index 0)."""
        images = []
        img_masks = []
        present_img_keys = self._ordered_present_img_keys(batch)
        missing_img_keys = [key for key in self.config.image_features if key not in batch]

        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features are missing from the batch. At least one expected. "
                f"(batch: {batch.keys()}) (image_features:{self.config.image_features})"
            )

        for key in present_img_keys:
            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]
            img = self._preprocess_image(img)

            bsize = img.shape[0]
            device = img.device
            if f"{key}_padding_mask" in batch:
                mask = batch[f"{key}_padding_mask"].bool()
            else:
                mask = torch.ones(bsize, dtype=torch.bool, device=device)
            images.append(img)
            img_masks.append(mask)

        for num_empty_cameras in range(len(missing_img_keys)):
            if num_empty_cameras >= self.config.empty_cameras:
                break
            img = torch.ones_like(img) * -1
            mask = torch.zeros_like(mask)
            images.append(img)
            img_masks.append(mask)
        return images, img_masks

    def prepare_history_images(self, batch: dict[str, Tensor]) -> tuple[Tensor | None, Tensor | None]:
        """Extract and preprocess history frames `[B, T_hist, C, H, W]` and `hist_is_pad [B, T_hist]`
        from `batch[history_camera_key]` (5D tensor `[B, T_hist + 1, C, H, W]`).
        """
        if not self.config.use_history_frames:
            return None, None

        head_key = self.config.history_camera_key
        if head_key not in batch:
            raise KeyError(
                f"Configured history_camera_key '{head_key}' not found in batch. "
                f"Available keys: {list(batch.keys())}"
            )

        raw = batch[head_key]
        num_hist = self.config.num_history_frames
        bsize = raw.shape[0]
        device = raw.device

        if raw.ndim == 4:
            # Single-frame batch (e.g. offline single-step call without temporal stack)
            return None, torch.ones((bsize, num_hist), dtype=torch.bool, device=device)

        if raw.ndim != 5:
            raise ValueError(f"Expected 4D or 5D tensor for '{head_key}', got shape {tuple(raw.shape)}.")

        if raw.shape[1] != num_hist + 1:
            raise ValueError(
                f"Expected '{head_key}' to have T={num_hist + 1} frames (num_history_frames + 1), "
                f"got shape {tuple(raw.shape)}."
            )

        hist_raw = raw[:, :-1, :, :, :]  # [B, T_hist, C, H, W]
        flat = hist_raw.reshape(bsize * num_hist, *hist_raw.shape[2:])
        flat = self._preprocess_image(flat)
        hist_imgs = flat.reshape(bsize, num_hist, *flat.shape[1:])

        is_pad_key = f"{head_key}_is_pad"
        if is_pad_key in batch:
            raw_is_pad = batch[is_pad_key].to(device=device, dtype=torch.bool)
            if raw_is_pad.ndim == 2 and raw_is_pad.shape[1] == num_hist + 1:
                hist_is_pad = raw_is_pad[:, :-1]
            elif raw_is_pad.ndim == 2 and raw_is_pad.shape[1] == num_hist:
                hist_is_pad = raw_is_pad
            else:
                raise ValueError(
                    f"Unexpected shape for '{is_pad_key}': {tuple(raw_is_pad.shape)}; "
                    f"expected ({bsize}, {num_hist + 1}) or ({bsize}, {num_hist})."
                )
        else:
            hist_is_pad = torch.zeros((bsize, num_hist), dtype=torch.bool, device=device)

        return hist_imgs, hist_is_pad

    def prepare_language(self, batch) -> tuple[Tensor, Tensor]:
        """Tokenize the text input."""
        device = batch[OBS_STATE].device
        tasks = batch["task"]
        if isinstance(tasks, str):
            tasks = [tasks]

        if len(tasks) == 1:
            tasks = [tasks[0] for _ in range(batch[OBS_STATE].shape[0])]

        tasks = [task if task.endswith("\n") else f"{task}\n" for task in tasks]

        tokenized_prompt = self.language_tokenizer.__call__(
            tasks,
            padding=self.config.pad_language_to,
            padding_side="right",
            max_length=self.config.tokenizer_max_length,
            return_tensors="pt",
        )
        lang_tokens = tokenized_prompt["input_ids"].to(device=device)
        lang_masks = tokenized_prompt["attention_mask"].to(device=device, dtype=torch.bool)
        return lang_tokens, lang_masks

    def _pi_aloha_decode_state(self, state):
        for motor_idx in [1, 2, 8, 9]:
            state[:, motor_idx] *= -1
        for motor_idx in [6, 13]:
            state[:, motor_idx] = aloha_gripper_to_angular(state[:, motor_idx])
        return state

    def _pi_aloha_encode_actions(self, actions):
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular(actions[:, :, motor_idx])
        return actions

    def _pi_aloha_encode_actions_inv(self, actions):
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular_inv(actions[:, :, motor_idx])
        return actions

    def prepare_state(self, batch):
        """Pad state."""
        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
        state = pad_vector(state, self.config.max_state_dim)
        return state

    def prepare_action(self, batch):
        """Pad action."""
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        return actions


class VLAFlowMatchingHist(nn.Module):
    """Joint-Attention SmolVLA Flow Matching model with Head-Camera History Context."""

    def __init__(self, config: SmolVLAHistConfig):
        super().__init__()
        self.config = config

        self.vlm_with_expert = SmolVLMWithExpertHistModel(
            model_id=self.config.vlm_model_name,
            freeze_vision_encoder=self.config.freeze_vision_encoder,
            train_expert_only=self.config.train_expert_only,
            load_vlm_weights=self.config.load_vlm_weights,
            attention_mode=self.config.attention_mode,
            num_expert_layers=self.config.num_expert_layers,
            num_vlm_layers=self.config.num_vlm_layers,
            self_attn_every_n_layers=self.config.self_attn_every_n_layers,
            expert_width_multiplier=self.config.expert_width_multiplier,
        )
        vlm_hidden_size = self.vlm_with_expert.config.text_config.hidden_size
        self.state_proj = nn.Linear(self.config.max_state_dim, vlm_hidden_size)
        self.action_in_proj = nn.Linear(self.config.max_action_dim, self.vlm_with_expert.expert_hidden_size)
        self.action_out_proj = nn.Linear(self.vlm_with_expert.expert_hidden_size, self.config.max_action_dim)

        self.action_time_mlp_in = nn.Linear(
            self.vlm_with_expert.expert_hidden_size * 2, self.vlm_with_expert.expert_hidden_size
        )
        self.action_time_mlp_out = nn.Linear(
            self.vlm_with_expert.expert_hidden_size, self.vlm_with_expert.expert_hidden_size
        )

        # History spatial pooling + zero-initialized temporal position embedding
        if self.config.use_history_frames:
            self.history_pool = nn.AvgPool2d(
                kernel_size=self.config.history_pool_stride,
                stride=self.config.history_pool_stride,
            )
            self.temporal_pos_embed = nn.Embedding(self.config.num_history_frames + 1, vlm_hidden_size)
            nn.init.zeros_(self.temporal_pos_embed.weight)
        else:
            self.history_pool = None
            self.temporal_pos_embed = None

        self.set_requires_grad()
        self.fake_image_token = self.vlm_with_expert.processor.tokenizer.fake_image_token_id
        self.global_image_token = self.vlm_with_expert.processor.tokenizer.global_image_token_id
        self.global_image_start_token = torch.tensor(
            [self.fake_image_token, self.global_image_token], dtype=torch.long
        )

        self.add_image_special_tokens = self.config.add_image_special_tokens
        self.image_end_token = torch.tensor([self.fake_image_token], dtype=torch.long)
        self.prefix_length = self.config.prefix_length

    def set_requires_grad(self):
        for params in self.state_proj.parameters():
            params.requires_grad = self.config.train_state_proj

    def sample_noise(self, shape, device):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, bsize, device):
        beta_dist = torch.distributions.Beta(concentration1=1.5, concentration0=1.0)
        time_beta = beta_dist.sample((bsize,)).to(device=device, dtype=torch.float32)
        return time_beta * 0.999 + 0.001

    def pool_history_tokens(self, x: Tensor) -> Tensor:
        """Spatially pool history visual tokens `[B, T_hist, N, D_vlm]` -> `[B, T_hist, N_pooled, D_vlm]`.

        Strictly transposes channel dimension before spatial reshape to avoid scrambling channels.
        """
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor [B, T_hist, N, D_vlm], got shape {tuple(x.shape)}.")
        bsize, t_hist, num_tokens, d_vlm = x.shape
        stride = self.config.history_pool_stride
        grid_size = math.isqrt(num_tokens)
        assert grid_size * grid_size == num_tokens, (
            f"Number of visual tokens N={num_tokens} must be a perfect square (got G={grid_size})."
        )
        assert grid_size % stride == 0, (
            f"Spatial grid size G={grid_size} must be divisible by history_pool_stride={stride}."
        )

        x = x.permute(0, 1, 3, 2).reshape(bsize * t_hist, d_vlm, grid_size, grid_size)
        x = self.history_pool(x)
        x = x.flatten(2).transpose(1, 2).reshape(bsize, t_hist, -1, d_vlm)
        return x

    def encode_history_images(self, hist_images: Tensor) -> Tensor:
        """Encode `[B, T_hist, C, H, W]` via SigLIP + connector, scale by sqrt(D), and spatially pool."""
        bsize, t_hist, channels, height, width = hist_images.shape
        flat_imgs = hist_images.reshape(bsize * t_hist, channels, height, width)
        raw_embs = self.vlm_with_expert.embed_image(flat_imgs)  # [B * T_hist, N, D_vlm]
        img_emb_dim = raw_embs.shape[-1]
        raw_embs = raw_embs * torch.tensor(img_emb_dim**0.5, dtype=raw_embs.dtype, device=raw_embs.device)
        raw_embs = raw_embs.reshape(bsize, t_hist, raw_embs.shape[1], img_emb_dim)
        return self.pool_history_tokens(raw_embs)

    @torch.no_grad()
    def encode_history_frame(self, image: Tensor) -> Tensor:
        """Encode a single preprocessed head-camera frame `[B, C, H, W]` -> `[B, N_pooled, D_vlm]`."""
        raw_emb = self.vlm_with_expert.embed_image(image)
        img_emb_dim = raw_emb.shape[-1]
        raw_emb = raw_emb * torch.tensor(img_emb_dim**0.5, dtype=raw_emb.dtype, device=raw_emb.device)
        return self.pool_history_tokens(raw_emb.unsqueeze(1)).squeeze(1)

    def embed_prefix(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state: torch.Tensor = None,
        hist_images: torch.Tensor | None = None,
        hist_feats: torch.Tensor | None = None,
        hist_is_pad: torch.Tensor | None = None,
        head_img_idx: int = 0,
        return_curr_head_pooled: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, int] | tuple[Tensor, Tensor, Tensor, int, Tensor | None]:
        """Embed `[Hist_Head_Tokens, Curr_Head_Tokens, Other_Cam_Tokens, Text_Tokens, State_Tokens]`."""
        embs = []
        pad_masks = []
        att_masks = []

        # Encode current images first so we can reuse `curr_head_emb_raw` (for step-0 pooling or shape inference)
        curr_img_blocks = []
        curr_head_emb_raw = None
        curr_head_pooled = None

        for img_idx, (img, img_mask) in enumerate(zip(images, img_masks, strict=False)):
            block_embs = []
            block_pad_masks = []
            block_att_masks = []

            if self.add_image_special_tokens:
                image_start_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.global_image_start_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_start_mask = torch.ones_like(
                    image_start_token[:, :, 0], dtype=torch.bool, device=image_start_token.device
                )
                block_att_masks += [0] * image_start_mask.shape[-1]
                block_embs.append(image_start_token)
                block_pad_masks.append(image_start_mask)

            img_emb = self.vlm_with_expert.embed_image(img)
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)

            if self.config.use_history_frames and img_idx == head_img_idx:
                curr_head_emb_raw = img_emb
                if return_curr_head_pooled:
                    with torch.no_grad():
                        curr_head_pooled = self.pool_history_tokens(curr_head_emb_raw.unsqueeze(1)).squeeze(1)
                curr_temp_idx = torch.tensor(self.config.num_history_frames, device=img_emb.device)
                curr_temp_emb = self.temporal_pos_embed(curr_temp_idx).to(dtype=img_emb.dtype)
                img_emb = img_emb + curr_temp_emb[None, None, :]

            bsize, num_img_embs = img_emb.shape[:2]
            expanded_img_mask = img_mask[:, None].expand(bsize, num_img_embs)

            block_embs.append(img_emb)
            block_pad_masks.append(expanded_img_mask)
            block_att_masks += [0] * num_img_embs

            if self.add_image_special_tokens:
                image_end_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.image_end_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_end_mask = torch.ones_like(
                    image_end_token[:, :, 0], dtype=torch.bool, device=image_end_token.device
                )
                block_embs.append(image_end_token)
                block_pad_masks.append(image_end_mask)
                block_att_masks += [0] * image_end_mask.shape[1]

            curr_img_blocks.append((block_embs, block_pad_masks, block_att_masks))

        # Build history token block and prepend to the very front of Prefix (0 : L_hist)
        num_hist_tokens = 0
        if self.config.use_history_frames and self.config.num_history_frames > 0:
            num_hist = self.config.num_history_frames
            assert curr_head_emb_raw is not None, "Head camera embedding is required when use_history_frames=True."
            bsize, num_head_tokens, d_vlm = curr_head_emb_raw.shape
            device = curr_head_emb_raw.device
            emb_dtype = curr_head_emb_raw.dtype

            if hist_feats is not None:
                hist_embs = hist_feats.to(device=device, dtype=emb_dtype)
                if hist_is_pad is None:
                    hist_is_pad = torch.zeros((bsize, num_hist), dtype=torch.bool, device=device)
            elif hist_images is not None:
                hist_embs = self.encode_history_images(hist_images).to(dtype=emb_dtype)
                if hist_is_pad is None:
                    hist_is_pad = torch.zeros((bsize, num_hist), dtype=torch.bool, device=device)
            else:
                grid_size = math.isqrt(num_head_tokens)
                stride = self.config.history_pool_stride
                assert grid_size * grid_size == num_head_tokens and grid_size % stride == 0
                n_pooled = (grid_size // stride) ** 2
                hist_embs = torch.zeros((bsize, num_hist, n_pooled, d_vlm), dtype=emb_dtype, device=device)
                hist_is_pad = torch.ones((bsize, num_hist), dtype=torch.bool, device=device)

            temp_ids = torch.arange(num_hist, device=device)
            temp_emb = self.temporal_pos_embed(temp_ids).to(dtype=hist_embs.dtype)  # [T_hist, D_vlm]
            hist_embs = hist_embs + temp_emb[None, :, None, :]

            hist_is_pad = hist_is_pad.to(device=device, dtype=torch.bool)
            head_cam_valid = img_masks[head_img_idx].to(device=device, dtype=torch.bool)
            valid_hist = (~hist_is_pad) & head_cam_valid[:, None]  # [B, T_hist]

            # Strictly zero out padded history tokens AFTER adding temporal_pos_embed
            hist_embs = torch.where(valid_hist[:, :, None, None], hist_embs, torch.zeros_like(hist_embs))

            n_pooled = hist_embs.shape[2]
            num_hist_tokens = num_hist * n_pooled
            hist_embs_flat = hist_embs.reshape(bsize, num_hist_tokens, d_vlm)
            hist_pad_mask = valid_hist[:, :, None].expand(bsize, num_hist, n_pooled).reshape(bsize, num_hist_tokens)

            embs.append(hist_embs_flat)
            pad_masks.append(hist_pad_mask)
            att_masks += [0] * num_hist_tokens

        # Append current head camera and other cameras
        for block_embs, block_pad_masks, block_att_masks in curr_img_blocks:
            embs.extend(block_embs)
            pad_masks.extend(block_pad_masks)
            att_masks.extend(block_att_masks)

        # Append language tokens
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        # Append state token
        state_emb = self.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        embs.append(state_emb)
        bsize = state_emb.shape[0]
        device = state_emb.device
        states_seq_len = state_emb.shape[1]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)
        att_masks += [1] * states_seq_len

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)[None, :]

        seq_len = pad_masks.shape[1]
        if seq_len < self.prefix_length:
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)

        att_masks = att_masks.expand(bsize, -1)

        if return_curr_head_pooled:
            return embs, pad_masks, att_masks, num_hist_tokens, curr_head_pooled
        return embs, pad_masks, att_masks, num_hist_tokens

    def embed_suffix(self, noisy_actions, timestep):
        """Embed noisy_actions + timestep for Action Expert."""
        embs = []
        pad_masks = []
        att_masks = []

        action_emb = self.action_in_proj(noisy_actions)
        device = action_emb.device
        bsize = action_emb.shape[0]
        dtype = action_emb.dtype

        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.vlm_with_expert.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=device,
        ).type(dtype=dtype)

        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)
        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        embs.append(action_time_emb)
        action_time_dim = action_time_emb.shape[1]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)

        # Bidirectional full attention within action chunk (prefix cannot attend to suffix)
        att_masks += [1] + [0] * (self.config.chunk_size - 1)
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks

    def forward(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        actions,
        noise=None,
        time=None,
        hist_images: Tensor | None = None,
        hist_feats: Tensor | None = None,
        hist_is_pad: Tensor | None = None,
    ) -> Tensor:
        """Full training forward pass where Action tokens can attend to valid History tokens."""
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks, num_hist_tokens = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state=state,
            hist_images=hist_images,
            hist_feats=hist_feats,
            hist_is_pad=hist_is_pad,
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, time)

        prefix_len = prefix_pad_masks.shape[1]
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_hist_att_2d_masks(
            pad_masks, att_masks, prefix_len=prefix_len, num_hist_tokens=num_hist_tokens
        )
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        losses = F.mse_loss(u_t, v_t, reduction="none")
        return losses

    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        hist_images: Tensor | None = None,
        hist_feats: Tensor | None = None,
        hist_is_pad: Tensor | None = None,
        return_curr_head_pooled: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        """Full inference forward with full Prefix KV Cache (including History tokens)."""
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        embed_out = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state=state,
            hist_images=hist_images,
            hist_feats=hist_feats,
            hist_is_pad=hist_is_pad,
            return_curr_head_pooled=return_curr_head_pooled,
        )
        if return_curr_head_pooled:
            prefix_embs, prefix_pad_masks, prefix_att_masks, num_hist_tokens, curr_head_pooled = embed_out
        else:
            prefix_embs, prefix_pad_masks, prefix_att_masks, num_hist_tokens = embed_out
            curr_head_pooled = None

        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Prefill VLM Prefix KV cache (history tokens interact with current images & text here,
        # and are kept in KV cache so Action denoising can attend to valid history tokens as well)
        _, past_key_values = self.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
            fill_kv_cache=True,
        )

        dt = -1.0 / self.config.num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
                num_hist_tokens=num_hist_tokens,
            )
            x_t += dt * v_t
            time += dt

        if return_curr_head_pooled:
            return x_t, curr_head_pooled
        return x_t

    def denoise_step(
        self,
        prefix_pad_masks: Tensor,
        past_key_values: dict,
        x_t: Tensor,
        timestep: Tensor,
        num_hist_tokens: int = 0,
    ) -> Tensor:
        """Apply one flow-matching denoising step with full Prefix KV cache (including History)."""
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]

        # Compute RoPE offset from FULL prefix_pad_masks (including valid history tokens) to match training
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Match the full Prefix KV cache length (`L_p`, including history tokens)
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, suffix_len, prefix_len
        )

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache,
            fill_kv_cache=False,
        )
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t
