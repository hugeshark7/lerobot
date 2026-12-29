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

import copy

import torch
from torch import nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForImageTextToText,
    AutoProcessor,
    SmolVLMForConditionalGeneration,
)
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope, get_intermediate_size


class DinoKVInjector(nn.Module):
    """Per-layer read-only KV bypass projection for wrist DINOv2 spatial tokens.

    Projects compressed DINO tokens `[B, 64, D_proj]` into `(dino_k, dino_v)` of shape
    `[B, 64, num_kv_heads, head_dim]`. `dino_v_proj.weight` is initialized with small normal
    noise (`std=1e-3`) so early training smoothly starts near baseline SmolVLA while
    preserving non-zero gradients for both `dino_k_proj` and `dino_v_proj` from step 0.
    """

    def __init__(
        self,
        dino_hidden_size: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        kv_dim = num_kv_heads * head_dim

        self.dino_norm = GemmaRMSNorm(dino_hidden_size, eps=rms_norm_eps)
        self.dino_k_proj = nn.Linear(dino_hidden_size, kv_dim, bias=False)
        self.dino_v_proj = nn.Linear(dino_hidden_size, kv_dim, bias=False)

        # Stable initialization: keep initial value contribution tiny (~1e-3)
        nn.init.normal_(self.dino_v_proj.weight, mean=0.0, std=1e-3)

    def forward(self, dino_embs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.dino_norm(dino_embs)
        x = x.to(dtype=self.dino_k_proj.weight.dtype)
        batch_size, seq_len, _ = x.shape
        dino_k = self.dino_k_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        dino_v = self.dino_v_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        return dino_k, dino_v


class SmolVLMWithExpertDinoModel(nn.Module):
    """SmolVLM + Action Expert with read-only Wrist DINOv2 KV bypass injection in Joint Attention."""

    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        load_vlm_weights: bool = True,
        train_expert_only: bool = True,
        freeze_vision_encoder: bool = False,
        attention_mode: str = "self_attn",
        num_expert_layers: int = -1,
        num_vlm_layers: int = -1,
        self_attn_every_n_layers: int = -1,
        expert_width_multiplier: float = 0.5,
        use_wrist_dino: bool = True,
        dino_inject_layers: list[int] | None = None,
        dino_hidden_size: int | None = None,
    ):
        super().__init__()
        if load_vlm_weights:
            print(f"Loading  {model_id} weights ...")
            self.vlm = AutoModelForImageTextToText.from_pretrained(
                model_id,
                device_map="auto",
                torch_dtype="bfloat16",
                low_cpu_mem_usage=True,
            ) # vit + Llama_model -> linear head
            config = self.vlm.config
        else:
            config = AutoConfig.from_pretrained(model_id)
            self.vlm = SmolVLMForConditionalGeneration(config=config)
        self.processor = AutoProcessor.from_pretrained(model_id) # 图像/视频预处理：做 resize、归一化、按需切分图像块（image splitting），生成 pixel_values 等张量。
        if num_vlm_layers > 0:
            print(f"Reducing the number of VLM layers to {num_vlm_layers} ...")
            self.get_vlm_model().text_model.layers = self.get_vlm_model().text_model.layers[:num_vlm_layers]
        self.num_vlm_layers = len(self.get_vlm_model().text_model.layers)
        self.config = config

        # Smaller lm expert
        lm_expert_config = copy.deepcopy(config.text_config)
        hidden_size = lm_expert_config.hidden_size
        lm_expert_config.hidden_size = int(hidden_size * expert_width_multiplier)
        lm_expert_config.intermediate_size = get_intermediate_size(int(hidden_size * expert_width_multiplier))
        lm_expert_config.num_hidden_layers = self.num_vlm_layers
        lm_expert_config.torch_dtype = torch.float32
        if num_expert_layers > 0:
            assert len(self.get_vlm_model().text_model.layers) % num_expert_layers == 0, (
                f"Number of layers in the VLM {len(self.get_vlm_model().text_model.layers)} are not multiple of num_expert_layers {num_expert_layers}"
            )
            lm_expert_config.num_hidden_layers = num_expert_layers
        self.lm_expert = AutoModel.from_config(lm_expert_config) # Embedding + decoder layers + norm + linear head

        # Replace standard RMSNorm in action expert with GemmaRMSNorm (same as baseline SmolVLA)
        expert_rms_eps = lm_expert_config.rms_norm_eps
        for layer in self.lm_expert.layers:
            layer.input_layernorm = GemmaRMSNorm(lm_expert_config.hidden_size, eps=expert_rms_eps)
            layer.post_attention_layernorm = GemmaRMSNorm(lm_expert_config.hidden_size, eps=expert_rms_eps)
        self.lm_expert.norm = GemmaRMSNorm(lm_expert_config.hidden_size, eps=expert_rms_eps)

        self.num_expert_layers = len(self.lm_expert.layers)
        self.self_attn_every_n_layers = self_attn_every_n_layers
        self.lm_expert.embed_tokens = None

        self.num_attention_heads = self.config.text_config.num_attention_heads
        self.num_key_value_heads = self.config.text_config.num_key_value_heads
        self.head_dim = self.config.text_config.head_dim

        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.attention_mode = attention_mode
        self.expert_hidden_size = lm_expert_config.hidden_size

        # Wrist DINO KV bypass injectors
        self.use_wrist_dino = use_wrist_dino
        self.dino_hidden_size = dino_hidden_size if dino_hidden_size is not None else self.expert_hidden_size
        self.dino_kv_injectors = nn.ModuleDict()
        if self.use_wrist_dino:
            if dino_inject_layers is None:
                resolved_layers = list(range(self.num_vlm_layers))
            else:
                resolved_layers = []
                for idx in dino_inject_layers:
                    r_idx = idx if idx >= 0 else self.num_vlm_layers + idx
                    if not (0 <= r_idx < self.num_vlm_layers):
                        raise ValueError(
                            f"dino_inject_layers entry {idx} resolves to {r_idx}, "
                            f"out of range for {self.num_vlm_layers} layers."
                        )
                    if r_idx not in resolved_layers:
                        resolved_layers.append(r_idx)
            self.dino_inject_layer_set = set(resolved_layers)
            for layer_idx in resolved_layers:
                self.dino_kv_injectors[str(layer_idx)] = DinoKVInjector( # kv projector
                    dino_hidden_size=self.dino_hidden_size,
                    num_kv_heads=self.num_key_value_heads,
                    head_dim=self.head_dim,
                    rms_norm_eps=expert_rms_eps,
                )
        else:
            self.dino_inject_layer_set = set()

        self.set_requires_grad()
        # Keep trainable modules in float32
        self.lm_expert.to(dtype=torch.float32)
        self.dino_kv_injectors.to(dtype=torch.float32)
        if not self.train_expert_only:
            self.get_vlm_model().connector.to(dtype=torch.float32)
            self.get_vlm_model().text_model.to(dtype=torch.float32)

    def get_vlm_model(self):
        return self.vlm.model

    def set_requires_grad(self):
        if self.freeze_vision_encoder:
            self.get_vlm_model().vision_model.eval()
            for params in self.get_vlm_model().vision_model.parameters():
                params.requires_grad = False
        if self.train_expert_only:
            self.vlm.eval()
            for params in self.vlm.parameters():
                params.requires_grad = False
        else:
            last_layers = [self.num_vlm_layers - 1]
            if (
                self.num_vlm_layers != self.num_expert_layers
                and self.num_vlm_layers % self.num_expert_layers == 0
            ):
                last_layers.append(self.num_vlm_layers - 2)
            frozen_layers = [
                "lm_head",
                "text_model.model.norm.weight",
            ]
            for layer in last_layers:
                frozen_layers.append(f"text_model.model.layers.{layer}.")

            for name, params in self.vlm.named_parameters():
                if any(k in name for k in frozen_layers):
                    params.requires_grad = False
        for name, params in self.lm_expert.named_parameters():
            if "lm_head" in name:
                params.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)

        if self.freeze_vision_encoder:
            self.get_vlm_model().vision_model.eval()

        if self.train_expert_only:
            self.vlm.eval()

        return self

    def embed_image(self, image: torch.Tensor):
        patch_attention_mask = None
        vision_model = self.get_vlm_model().vision_model
        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            image_hidden_states = (
                vision_model(
                    pixel_values=image.to(dtype=vision_model.dtype),
                    patch_attention_mask=patch_attention_mask,
                )
                .last_hidden_state
            )
        connector = self.get_vlm_model().connector
        connector_dtype = next(connector.parameters()).dtype
        image_hidden_states = connector(image_hidden_states.to(dtype=connector_dtype))
        return image_hidden_states

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.get_vlm_model().text_model.get_input_embeddings()(tokens)

    def _project_dino_kv(
        self,
        layer_idx: int,
        dino_embs: torch.Tensor,
        dino_position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project DINO tokens to (K, V) and apply unified anchor RoPE to K only (never V)."""
        dino_k, dino_v = self.dino_kv_injectors[str(layer_idx)](dino_embs)
        dino_k = apply_rope(dino_k.to(dtype=torch.float32), dino_position_ids)
        return dino_k, dino_v

    def forward_attn_layer(
        self,
        model_layers,
        inputs_embeds,
        layer_idx,
        position_ids,
        attention_mask,
        batch_size,
        head_dim,
        use_cache: bool = True,
        fill_kv_cache: bool = True,
        past_key_values=None,
        dino_embs: torch.Tensor | None = None,
        dino_attention_mask: torch.Tensor | None = None,
        dino_position_ids: torch.LongTensor | None = None,
    ) -> tuple[list[torch.Tensor], dict | None]:
        query_states = []
        key_states = []
        value_states = []
        for i, hidden_states in enumerate(inputs_embeds):
            layer = model_layers[i][layer_idx]
            if hidden_states is None or layer is None:
                continue
            hidden_states = layer.input_layernorm(hidden_states)

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)

            hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
            query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape)
            key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape)

            query_states.append(query_state)
            key_states.append(key_state)
            value_states.append(value_state)

        # B, L, H, D
        query_states = torch.cat(query_states, dim=1)
        key_states = torch.cat(key_states, dim=1)
        value_states = torch.cat(value_states, dim=1)

        seq_len = query_states.shape[1]
        if seq_len < position_ids.shape[1]:
            position_ids_ = position_ids[:, :seq_len]
            attention_mask_ = attention_mask[:, :seq_len, :seq_len]
        else:
            position_ids_ = position_ids
            attention_mask_ = attention_mask

        # Apply 1D RoPE in float32 to prefix and action Q/K.
        # DINO K receives unified anchor RoPE via `dino_position_ids` below (DINO V is never rotated).
        # Keeping Q/K in float32 avoids bf16 round-trip divergence between prefix-only cache fill
        # and joint (bf16 VLM + fp32 Expert) full forward.
        query_states = apply_rope(query_states.to(dtype=torch.float32), position_ids_)
        key_states = apply_rope(key_states.to(dtype=torch.float32), position_ids_)

        inject_dino = self.use_wrist_dino and (layer_idx in self.dino_inject_layer_set)

        if use_cache and past_key_values is None:
            past_key_values = {}

        attention_interface = self.get_attention_interface()

        if use_cache:
            if fill_kv_cache:
                # Prefix-only self-attention (prefix never attends to DINO or action)
                att_output = attention_interface(
                    attention_mask_, batch_size, head_dim, query_states, key_states, value_states
                )
                # Precompute and cache [prefix_k, rotated dino_k] and [prefix_v, unrotated dino_v]
                # once for all denoising steps.
                if inject_dino and dino_embs is not None:
                    dino_pos = (
                        dino_position_ids
                        if dino_position_ids is not None
                        else (position_ids_[:, -1:] + 1).expand(-1, dino_embs.shape[1])
                    )
                    dino_k, dino_v = self._project_dino_kv(layer_idx, dino_embs, dino_pos)
                    cache_k = torch.cat([key_states, dino_k], dim=1)
                    cache_v = torch.cat([value_states, dino_v], dim=1)
                else:
                    cache_k = key_states
                    cache_v = value_states
                past_key_values[layer_idx] = {
                    "key_states": cache_k,
                    "value_states": cache_v,
                }
                return [att_output], past_key_values
            else:
                # Denoising step: cached KV already holds [prefix, dino] (for injected layers) or [prefix]
                key_states = torch.cat([past_key_values[layer_idx]["key_states"], key_states], dim=1)
                value_states = torch.cat([past_key_values[layer_idx]["value_states"], value_states], dim=1)
                layer_attn_mask = (
                    dino_attention_mask
                    if (inject_dino and dino_attention_mask is not None)
                    else attention_mask_
                )
                att_output = attention_interface(
                    layer_attn_mask, batch_size, head_dim, query_states, key_states, value_states
                )
                return [att_output], past_key_values

        # Full forward (training / non-cached):
        # Q = [prefix_q, action_q] (len L_p + L_a)
        # K = [prefix_k, rotated dino_k, action_k] (len L_p + 64 + L_a)
        # V = [prefix_v, unrotated dino_v, action_v] (len L_p + 64 + L_a)
        layer_attn_mask = attention_mask_
        if inject_dino and dino_embs is not None:
            has_prefix = inputs_embeds[0] is not None
            has_suffix = len(inputs_embeds) > 1 and inputs_embeds[1] is not None
            if has_prefix and has_suffix:
                prefix_len = inputs_embeds[0].shape[1]
                dino_pos = (
                    dino_position_ids
                    if dino_position_ids is not None
                    else (position_ids_[:, prefix_len - 1 : prefix_len] + 1).expand(-1, dino_embs.shape[1])
                )
                dino_k, dino_v = self._project_dino_kv(layer_idx, dino_embs, dino_pos)
                key_states = torch.cat(
                    [key_states[:, :prefix_len], dino_k, key_states[:, prefix_len:]], dim=1
                )
                value_states = torch.cat(
                    [value_states[:, :prefix_len], dino_v, value_states[:, prefix_len:]], dim=1
                )
                layer_attn_mask = dino_attention_mask
            elif has_suffix and not has_prefix:
                dino_pos = (
                    dino_position_ids
                    if dino_position_ids is not None
                    else (position_ids_[:, :1] - 1).clamp(min=0).expand(-1, dino_embs.shape[1])
                )
                dino_k, dino_v = self._project_dino_kv(layer_idx, dino_embs, dino_pos)
                key_states = torch.cat([dino_k, key_states], dim=1)
                value_states = torch.cat([dino_v, value_states], dim=1)
                layer_attn_mask = dino_attention_mask

        att_output = attention_interface(
            layer_attn_mask, batch_size, head_dim, query_states, key_states, value_states
        )
        return [att_output], past_key_values

    def get_model_layers(self, models: list) -> list:
        vlm_layers = []
        expert_layers = []
        multiple_of = self.num_vlm_layers // self.num_expert_layers
        for i in range(self.num_vlm_layers):
            if multiple_of > 0 and i > 0 and i % multiple_of != 0:
                expert_layer = None
            else:
                expert_layer_index = i // multiple_of if multiple_of > 0 else i
                expert_layer = models[1].layers[expert_layer_index]
            vlm_layers.append(models[0].layers[i])
            expert_layers.append(expert_layer)
        return [vlm_layers, expert_layers]

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: dict | None = None,
        inputs_embeds: list[torch.FloatTensor] = None,
        use_cache: bool | None = None,
        fill_kv_cache: bool | None = None,
        dino_embs: torch.Tensor | None = None,
        dino_attention_mask: torch.Tensor | None = None,
        dino_position_ids: torch.LongTensor | None = None,
    ):
        models = [self.get_vlm_model().text_model, self.lm_expert]
        model_layers = self.get_model_layers(models)
        for hidden_states in inputs_embeds:
            if hidden_states is None:
                continue
            batch_size = hidden_states.shape[0]

        num_layers = self.num_vlm_layers
        head_dim = self.vlm.config.text_config.head_dim
        for layer_idx in range(num_layers):
            att_outputs, past_key_values = self.forward_attn_layer(
                model_layers,
                inputs_embeds,
                layer_idx,
                position_ids,
                attention_mask,
                batch_size,
                head_dim,
                use_cache=use_cache,
                fill_kv_cache=fill_kv_cache,
                past_key_values=past_key_values,
                dino_embs=dino_embs,
                dino_attention_mask=dino_attention_mask,
                dino_position_ids=dino_position_ids,
            )
            outputs_embeds = []
            start = 0
            for i, hidden_states in enumerate(inputs_embeds):
                layer = model_layers[i][layer_idx]
                att_output = att_outputs[i] if i < len(att_outputs) else att_outputs[0]
                if hidden_states is not None:
                    if layer is None:
                        outputs_embeds.append(hidden_states)
                        continue
                    end = start + hidden_states.shape[1]

                    if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                        att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                    att_out = att_output[:, start:end]
                    out_emb = layer.self_attn.o_proj(att_out)

                    out_emb += hidden_states
                    after_first_residual = out_emb.clone()

                    out_emb = layer.post_attention_layernorm(out_emb)
                    out_emb = layer.mlp(out_emb)

                    out_emb += after_first_residual

                    outputs_embeds.append(out_emb)

                    start = end if len(att_outputs) == 1 else 0
                else:
                    outputs_embeds.append(None)

            inputs_embeds = outputs_embeds

        # final norm
        outputs_embeds = []
        for i, hidden_states in enumerate(inputs_embeds):
            if hidden_states is not None:
                out_emb = models[i].norm(hidden_states)
                outputs_embeds.append(out_emb)
            else:
                outputs_embeds.append(None)
        return outputs_embeds, past_key_values

    def get_attention_interface(self):
        return self.eager_attention_forward

    def eager_attention_forward(
        self, attention_mask, batch_size, head_dim, query_states, key_states, value_states
    ):
        num_att_heads = self.num_attention_heads
        num_key_value_heads = self.num_key_value_heads
        num_key_value_groups = num_att_heads // num_key_value_heads

        sequence_length = key_states.shape[1]

        key_states = key_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        key_states = key_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        value_states = value_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        value_states = value_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        # Upcast Q, K, V to float32 so prefix-only cache fill (bf16) and full joint forward (bf16+fp32 -> fp32)
        # execute identical fp32 attention matmuls.
        query_states = query_states.to(dtype=torch.float32)
        key_states = key_states.to(dtype=torch.float32)
        value_states = value_states.to(dtype=torch.float32)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        att_weights = torch.matmul(query_states, key_states.transpose(2, 3))
        att_weights *= head_dim**-0.5

        att_weights = att_weights.to(dtype=torch.float32)
        big_neg = torch.finfo(att_weights.dtype).min
        attn_mask = attention_mask[:, None, :, :] if attention_mask.ndim == 3 else attention_mask
        masked_att_weights = torch.where(attn_mask, att_weights, big_neg)
        probs = nn.functional.softmax(masked_att_weights, dim=-1)
        # Zero out masked positions so fully-padded query rows never leak uniform 1/N attention into DINO/Action
        probs = torch.where(attn_mask, probs, torch.zeros_like(probs))
        probs = probs.to(dtype=value_states.dtype)

        att_output = torch.matmul(probs, value_states.permute(0, 2, 1, 3))

        att_output = att_output.permute(0, 2, 1, 3)
        att_output = att_output.reshape(batch_size, -1, num_key_value_heads * num_key_value_groups * head_dim)

        return att_output
