#!/usr/bin/env python

# Copyright 2025 HuggingFace Inc. team. All rights reserved.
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

"""
SmolVLA-DINO: SmolVLA (Joint Attention) with frozen Wrist DINOv2-reg read-only KV bypass injection.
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
from lerobot.policies.normalize import (
    Normalize,
    Unnormalize,
)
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
from lerobot.policies.smolvla_dino.configuration_smolvla_dino import SmolVLADinoConfig
from lerobot.policies.smolvla_dino.smolvlm_with_expert_dino import SmolVLMWithExpertDinoModel
from lerobot.policies.smolvla_dino.wrist_dino_encoder import WristDinoEncoder
from lerobot.policies.utils import populate_queues


def load_smolvla_dino(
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
    # where DINO bypass keys do not exist yet.
    allowed_missing_prefixes = (
        *norm_keys,
        "model.wrist_dino_encoder.",
        "model.vlm_with_expert.dino_kv_injectors.",
    )
    if missing:
        dino_missing = [k for k in missing if k.startswith(("model.wrist_dino_encoder.", "model.vlm_with_expert.dino_kv_injectors."))]
        if dino_missing:
            logging.warning(
                f"[load_smolvla_dino] {len(dino_missing)} DINO keys not found in checkpoint (kept initialized)."
            )

    if not all(key.startswith(allowed_missing_prefixes) for key in missing) or unexpected:
        raise RuntimeError(
            "SmolVLADino %d missing / %d unexpected keys",
            len(missing),
            len(unexpected),
        )

    return model


def make_asymmetric_dino_att_2d_masks(
    att_2d_masks: Tensor,
    prefix_len: int,
    suffix_pad_masks: Tensor,
    dino_pad_masks: Tensor,
) -> Tensor:
    """Build asymmetric 4D attention mask of shape [B, 1, L_p + L_a, L_p + L_d + L_a].

    - Prefix rows (0 : L_p): only attend to Prefix cols (0 : L_p); DINO and Action cols are masked out.
    - Action rows (L_p : L_p + L_a): attend to valid Prefix, valid DINO, and valid Action cols.
    """
    bsize = att_2d_masks.shape[0]
    dino_len = dino_pad_masks.shape[1]
    device = att_2d_masks.device

    prefix_to_dino = torch.zeros((bsize, prefix_len, dino_len), dtype=torch.bool, device=device)
    action_to_dino = dino_pad_masks[:, None, :] & suffix_pad_masks[:, :, None]
    dino_cols = torch.cat([prefix_to_dino, action_to_dino], dim=1)  # [B, L_p + L_a, L_d]

    full_mask = torch.cat(
        [
            att_2d_masks[:, :, :prefix_len],
            dino_cols,
            att_2d_masks[:, :, prefix_len:],
        ],
        dim=2,
    )  # [B, L_p + L_a, L_p + L_d + L_a]
    return full_mask[:, None, :, :]


def make_dino_anchor_position_ids(
    prefix_pad_masks: Tensor,
    num_dino_tokens: int,
) -> Tensor:
    """Build unified RoPE anchor position IDs `[B, num_dino_tokens]` for DINO tokens.

    For each sample in the batch (supporting variable-length text padding):
        dino_anchor_pos = last_valid_prefix_pos + 1 = sum(prefix_pad_masks, dim=-1)
    broadcast to `[B, num_dino_tokens]`.
    """
    dino_anchor = torch.sum(prefix_pad_masks, dim=-1, keepdim=True)  # [B, 1]
    return dino_anchor.expand(-1, num_dino_tokens)


def make_dino_joint_position_ids(
    prefix_pad_masks: Tensor,
    suffix_pad_masks: Tensor,
    num_dino_tokens: int | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Build `[prefix_pos, action_pos]` and unified anchor `dino_anchor_pos`.

    - `prefix_pos`: unchanged VLM `cumsum(prefix_pad_masks, dim=1) - 1`
    - `dino_anchor_pos`: `last_valid_prefix_pos + 1` broadcast to `[B, num_dino_tokens]`
    - `action_pos`: starts at `dino_anchor_pos + 1` (length `L_a`) when DINO is enabled,
      or immediately after `last_valid_prefix_pos` when `num_dino_tokens is None`.
    """
    prefix_pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1, keepdim=True)  # last_valid_prefix_pos + 1
    if num_dino_tokens is not None:
        dino_anchor_pos = prefix_offsets.expand(-1, num_dino_tokens)
        action_pos = (prefix_offsets + 1) + torch.cumsum(suffix_pad_masks, dim=1) - 1
    else:
        dino_anchor_pos = None
        action_pos = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
    return torch.cat([prefix_pos, action_pos], dim=1), dino_anchor_pos


class SmolVLADinoPolicy(PreTrainedPolicy):
    """Wrapper class around VLAFlowMatchingDino to train and run inference within LeRobot."""

    config_class = SmolVLADinoConfig
    name = "smolvla_dino"

    def __init__(
        self,
        config: SmolVLADinoConfig,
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
        self.model = VLAFlowMatchingDino(config)
        self.reset()

    def reset(self):
        """This should be called whenever the environment is reset."""
        self._queues = {
            ACTION: deque(maxlen=self.config.n_action_steps),
        }

    @classmethod
    def _load_as_safetensor(
        cls,
        model: "SmolVLADinoPolicy",
        model_file: str,
        map_location: str,
        strict: bool,
    ):
        return load_smolvla_dino(
            model,
            model_file,
            device=map_location,
            checkpoint_keys_mapping="model._orig_mod.//model.",
        )

    def get_optim_params(self) -> list[dict]:
        """AdamW param groups with per-module learning rates.

        Frozen DINOv2 backbone params have requires_grad=False and are excluded automatically.
        Trainable DINO projection/KV-injector/pos-embed params land in the projection group.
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
            raise RuntimeError("SmolVLADino optimizer received no trainable parameters.")
        return param_groups

    def _get_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        for k in batch:
            if k in self._queues and k != ACTION:
                batch[k] = torch.stack(list(self._queues[k]), dim=1)

        images, img_masks = self.prepare_images(batch)
        wrist_img, wrist_img_mask = self.prepare_wrist_image(batch)
        state = self.prepare_state(batch)
        lang_tokens, lang_masks = self.prepare_language(batch)

        actions = self.model.sample_actions(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            wrist_img=wrist_img,
            wrist_img_mask=wrist_img_mask,
            noise=noise,
        )

        # Unpad actions
        original_action_dim = self.config.action_feature.shape[0]
        actions = actions[:, :, :original_action_dim]

        actions = self.unnormalize_outputs({ACTION: actions})[ACTION]

        if self.config.adapt_to_pi_aloha:
            actions = self._pi_aloha_encode_actions(actions)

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

        actions = self._get_action_chunk(batch, noise)
        return actions

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        self.eval()
        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        if len(self._queues[ACTION]) == 0:
            actions = self._get_action_chunk(batch, noise)
            self._queues[ACTION].extend(actions.transpose(0, 1)[: self.config.n_action_steps])

        return self._queues[ACTION].popleft()

    def forward(self, batch: dict[str, Tensor], noise=None, time=None) -> tuple[Tensor, dict[str, Tensor]]:
        """Do a full training forward pass to compute the loss"""
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
            batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])
        batch = self.normalize_inputs(batch)
        batch = self.normalize_targets(batch)
        images, img_masks = self.prepare_images(batch)
        wrist_img, wrist_img_mask = self.prepare_wrist_image(batch)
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
            wrist_img=wrist_img,
            wrist_img_mask=wrist_img_mask,
            noise=noise,
            time=time,
        )
        loss_dict["losses_after_forward"] = losses.clone()

        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.clone()

        # Remove padding
        losses = losses[:, :, : self.config.max_action_dim]
        loss_dict["losses_after_rm_padding"] = losses.clone()

        loss = losses.mean()
        loss_dict["loss"] = loss.item()
        return loss, loss_dict

    def prepare_wrist_image(self, batch: dict[str, Tensor]) -> tuple[Tensor | None, Tensor | None]:
        """Extract raw wrist image in [0.0, 1.0] for independent DINOv2 preprocessing."""
        if not self.config.use_wrist_dino:
            return None, None

        key = self.config.wrist_camera_key
        if key not in batch:
            available = [k for k in batch if "image" in k]
            raise KeyError(
                f"Configured wrist_camera_key='{key}' not found in batch. "
                f"Available image keys: {available}"
            )

        img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]
        bsize = img.shape[0]
        device = img.device
        if f"{key}_padding_mask" in batch:
            mask = batch[f"{key}_padding_mask"].bool()
        else:
            mask = torch.ones(bsize, dtype=torch.bool, device=device)
        return img, mask

    def prepare_images(self, batch):
        """Apply SmolVLA preprocessing to the images (resize + pad + [-1, 1] for SigLIP)."""
        images = []
        img_masks = []
        present_img_keys = [key for key in self.config.image_features if key in batch]
        missing_img_keys = [key for key in self.config.image_features if key not in batch]

        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features are missing from the batch. At least one expected. "
                f"(batch: {batch.keys()}) (image_features:{self.config.image_features})"
            )
        for key in present_img_keys:
            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]
            if self.config.resize_imgs_with_padding is not None:
                img = resize_with_pad(img, *self.config.resize_imgs_with_padding, pad_value=0)

            img = img * 2.0 - 1.0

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

    def prepare_language(self, batch) -> tuple[Tensor, Tensor]:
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
        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
        state = pad_vector(state, self.config.max_state_dim)
        return state

    def prepare_action(self, batch):
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        return actions


class VLAFlowMatchingDino(nn.Module):
    """SmolVLA Flow Matching model augmented with frozen Wrist DINOv2-reg KV bypass."""

    def __init__(self, config: SmolVLADinoConfig):
        super().__init__()
        self.config = config

        self.vlm_with_expert = SmolVLMWithExpertDinoModel(
            model_id=self.config.vlm_model_name,
            freeze_vision_encoder=self.config.freeze_vision_encoder,
            train_expert_only=self.config.train_expert_only,
            load_vlm_weights=self.config.load_vlm_weights,
            attention_mode=self.config.attention_mode,
            num_expert_layers=self.config.num_expert_layers,
            num_vlm_layers=self.config.num_vlm_layers,
            self_attn_every_n_layers=self.config.self_attn_every_n_layers,
            expert_width_multiplier=self.config.expert_width_multiplier,
            use_wrist_dino=self.config.use_wrist_dino,
            dino_inject_layers=self.config.dino_inject_layers,
        ) # vlm with expert + dino KV Injectors

        if self.config.use_wrist_dino:
            self.wrist_dino_encoder = WristDinoEncoder( # DINOv2-reg vit
                dino_model_name=self.config.dino_model_name,
                d_proj=self.vlm_with_expert.dino_hidden_size,
                dino_layer_idx=self.config.dino_layer_idx,
                load_dino_weights=self.config.load_dino_weights,
                rms_norm_eps=self.vlm_with_expert.config.text_config.rms_norm_eps,
            )
        else:
            self.wrist_dino_encoder = None

        self.state_proj = nn.Linear(
            self.config.max_state_dim, self.vlm_with_expert.config.text_config.hidden_size
        )
        self.action_in_proj = nn.Linear(self.config.max_action_dim, self.vlm_with_expert.expert_hidden_size)
        self.action_out_proj = nn.Linear(self.vlm_with_expert.expert_hidden_size, self.config.max_action_dim)

        self.action_time_mlp_in = nn.Linear(
            self.vlm_with_expert.expert_hidden_size * 2, self.vlm_with_expert.expert_hidden_size
        )
        self.action_time_mlp_out = nn.Linear(
            self.vlm_with_expert.expert_hidden_size, self.vlm_with_expert.expert_hidden_size
        )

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

    def embed_dino(
        self, wrist_img: Tensor | None, wrist_img_mask: Tensor | None = None
    ) -> tuple[Tensor | None, Tensor | None]:
        """Encode wrist image into [B, 64, d_proj] DINO spatial tokens and [B, 64] boolean pad mask."""
        if not self.config.use_wrist_dino or self.wrist_dino_encoder is None or wrist_img is None:
            return None, None
        dino_embs = self.wrist_dino_encoder(wrist_img)  # [B, 64, d_proj]
        bsize, num_dino_tokens = dino_embs.shape[:2]
        if wrist_img_mask is None:
            dino_pad_masks = torch.ones((bsize, num_dino_tokens), dtype=torch.bool, device=dino_embs.device)
        else:
            dino_pad_masks = wrist_img_mask[:, None].to(dtype=torch.bool, device=dino_embs.device).expand(
                bsize, num_dino_tokens
            )
        return dino_embs, dino_pad_masks

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks, state: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embs = []
        pad_masks = []
        att_masks = []
        for _img_idx, (img, img_mask) in enumerate(zip(images, img_masks, strict=False)):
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
                att_masks += [0] * (image_start_mask.shape[-1])
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)

            img_emb = self.vlm_with_expert.embed_image(img) # vit encoder outputs [B, N+1, d_model] 
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)

            bsize, num_img_embs = img_emb.shape[:2]
            img_mask = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(img_mask)

            att_masks += [0] * num_img_embs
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
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks += [0] * (image_end_mask.shape[1])

        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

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
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :]

        seq_len = pad_masks.shape[1]
        if seq_len < self.prefix_length:
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)

        att_masks = att_masks.expand(bsize, -1)
        return embs, pad_masks, att_masks

    def embed_suffix(self, noisy_actions, timestep):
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
        )
        time_emb = time_emb.type(dtype=dtype)

        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)

        # Bidirectional full attention within action chunk (prefix still cannot attend to suffix)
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
        wrist_img=None,
        wrist_img_mask=None,
        noise=None,
        time=None,
    ) -> Tensor:
        """Full training forward pass returning per-step MSE losses."""
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix( # 
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, time)
        dino_embs, dino_pad_masks = self.embed_dino(wrist_img, wrist_img_mask)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)  # [B, L_p + L_a, L_p + L_a]
        position_ids, dino_position_ids = make_dino_joint_position_ids(
            prefix_pad_masks=prefix_pad_masks,
            suffix_pad_masks=suffix_pad_masks,
            num_dino_tokens=dino_embs.shape[1] if dino_embs is not None else None,
        )

        dino_att_2d_masks = None
        if dino_embs is not None:
            dino_att_2d_masks = make_asymmetric_dino_att_2d_masks(
                att_2d_masks=att_2d_masks,
                prefix_len=prefix_pad_masks.shape[1],
                suffix_pad_masks=suffix_pad_masks,
                dino_pad_masks=dino_pad_masks,
            )  # [B, 1, L_p + L_a, L_p + 64 + L_a]

        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
            dino_embs=dino_embs,
            dino_attention_mask=dino_att_2d_masks,
            dino_position_ids=dino_position_ids,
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
        wrist_img=None,
        wrist_img_mask=None,
        noise=None,
    ) -> Tensor:
        """Full inference forward pass with KV cache reuse for both Prefix and Wrist DINO K/V."""
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        dino_embs, dino_pad_masks = self.embed_dino(wrist_img, wrist_img_mask)

        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        dino_position_ids = (
            make_dino_anchor_position_ids(prefix_pad_masks, dino_embs.shape[1])
            if dino_embs is not None
            else None
        )

        # Compute Prefix + DINO KV cache ONCE before Euler denoising loop
        _, past_key_values = self.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
            fill_kv_cache=True,
            dino_embs=dino_embs,
            dino_position_ids=dino_position_ids,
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
                dino_pad_masks=dino_pad_masks,
            )
            x_t += dt * v_t
            time += dt
        return x_t

    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
        dino_pad_masks=None,
    ):
        """Apply one denoising step reusing cached [prefix_kv, dino_kv]."""
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        full_dino_att_2d_masks = None
        if dino_pad_masks is not None:
            dino_pad_2d_masks = dino_pad_masks[:, None, :] & suffix_pad_masks[:, :, None]
            full_dino_att_2d_masks = torch.cat(
                [prefix_pad_2d_masks, dino_pad_2d_masks, suffix_att_2d_masks], dim=2
            )[:, None, :, :]

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1, keepdim=True)
        if dino_pad_masks is not None:
            # Reserve 1 unified anchor position for DINO tokens; action_pos starts at dino_anchor_pos + 1
            position_ids = (prefix_offsets + 1) + torch.cumsum(suffix_pad_masks, dim=1) - 1
        else:
            position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache,
            fill_kv_cache=False,
            dino_attention_mask=full_dino_att_2d_masks,
        )
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t
