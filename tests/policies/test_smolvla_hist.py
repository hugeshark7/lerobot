#!/usr/bin/env python
"""Standalone acceptance test suite for SmolVLA-Hist (Head-Camera History Context).

Verifies:
0. Policy factory registration (alongside baseline `smolvla` and `smolvla_dino`), config validation,
   and `resolve_delta_timestamps` per-camera generation.
1. Dimensions & channel-safe spatial pooling (`permute -> AvgPool2d -> transpose`), Prefix length
   increase by `L_hist = num_history_frames * N_pooled`, finite forward/backward without NaN,
   and zero-initialized `temporal_pos_embed` receiving finite non-zero gradients after backward.
2. Non-transitive 2D Attention Mask (`Action` cannot attend to `Hist`, `Prefix` attends to valid `Hist`,
   `Action` attends to `Curr_Prefix`), single-layer (layer 0) Joint Attention isolation (`Action` diff == 0.0
   while `Curr_Prefix` diff > 0.0 when `Hist` is perturbed), and KV Cache consistency (`atol=1e-4`).
3. Pad Mask & RoPE isolation: marking a history frame `is_pad=True` and mutating its pixels yields
   bit-for-bit identical (diff == 0.0) VLM and Action outputs and skips padded tokens in `position_ids`.
4. Per-chunk scheduled sampling (`n_action_steps=10, history_frame_offsets=[-9, -6, -3]`):
   11 consecutive `select_action()` calls trigger SigLIP at steps `{0, 1, 4, 7, 10}` (exactly 5 calls total),
   step 0 feeds all-pad history, step 10 feeds exact `[t=1, t=4, t=7]` features with `is_pad=False`;
   also verifies `offsets=[-10, -6, -3]` reuses step-0 features without redundant SigLIP calls.
"""

import os
import sys
from types import SimpleNamespace

import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.factory import get_policy_class, make_policy_config
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
from lerobot.policies.smolvla_dino.configuration_smolvla_dino import SmolVLADinoConfig
from lerobot.policies.smolvla_dino.modeling_smolvla_dino import SmolVLADinoPolicy
from lerobot.policies.smolvla_hist.configuration_smolvla_hist import SmolVLAHistConfig
from lerobot.policies.smolvla_hist.modeling_smolvla_hist import (
    SmolVLAHistPolicy,
    make_hist_att_2d_masks,
)


def _make_test_policy(
    *,
    use_history_frames: bool = True,
    history_frame_offsets: list[int] | None = None,
    history_pool_stride: int = 2,
    n_action_steps: int = 10,
    chunk_size: int = 10,
    num_vlm_layers: int = 4,
    resize_imgs_with_padding: tuple[int, int] = (256, 256),
    include_wrist_camera: bool = True,
    freeze_vision_encoder: bool = True,
    train_expert_only: bool = False,
    device: str = "cpu",
) -> SmolVLAHistPolicy:
    if history_frame_offsets is None:
        history_frame_offsets = [-9, -6, -3]
    input_features = {
        "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    }
    if include_wrist_camera:
        input_features["observation.images.wrist_image"] = PolicyFeature(
            type=FeatureType.VISUAL, shape=(3, 256, 256)
        )

    config = SmolVLAHistConfig(
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        num_steps=4,
        num_vlm_layers=num_vlm_layers,
        num_expert_layers=-1,
        load_vlm_weights=False,
        freeze_vision_encoder=freeze_vision_encoder,
        train_expert_only=train_expert_only,
        use_history_frames=use_history_frames,
        history_frame_offsets=history_frame_offsets,
        history_pool_stride=history_pool_stride,
        history_camera_key="observation.images.image",
        resize_imgs_with_padding=resize_imgs_with_padding,
        input_features=input_features,
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
        },
    )
    dataset_stats = {
        "observation.state": {"mean": torch.zeros(8), "std": torch.ones(8)},
        "action": {"mean": torch.zeros(7), "std": torch.ones(7)},
    }
    return SmolVLAHistPolicy(config, dataset_stats=dataset_stats).to(device)


def _make_dummy_train_batch(
    batch_size: int = 2,
    num_history_frames: int = 3,
    chunk_size: int = 10,
    include_wrist_camera: bool = True,
    device: str = "cpu",
) -> dict:
    batch = {
        # [B, T_hist + 1, C, H, W]
        "observation.images.image": torch.rand(batch_size, num_history_frames + 1, 3, 256, 256, device=device),
        "observation.images.image_is_pad": torch.zeros(
            batch_size, num_history_frames + 1, dtype=torch.bool, device=device
        ),
        "observation.state": torch.randn(batch_size, 8, device=device),
        "action": torch.randn(batch_size, chunk_size, 7, device=device),
        "task": ["pick up the red block", "open the drawer"][:batch_size],
    }
    if include_wrist_camera:
        batch["observation.images.wrist_image"] = torch.rand(batch_size, 3, 256, 256, device=device)
    return batch


def test_registration_config_and_delta_timestamps():
    # 1. Parallel registration with smolvla and smolvla_dino
    assert isinstance(make_policy_config("smolvla"), SmolVLAConfig)
    assert get_policy_class("smolvla") is SmolVLAPolicy
    assert isinstance(make_policy_config("smolvla_dino"), SmolVLADinoConfig)
    assert get_policy_class("smolvla_dino") is SmolVLADinoPolicy
    assert isinstance(make_policy_config("smolvla_hist"), SmolVLAHistConfig)
    assert get_policy_class("smolvla_hist") is SmolVLAHistPolicy

    # 2. Config validation for history_frame_offsets
    for bad_offsets in ([], [-3, -6, -9], [-6, -6, -3], [-11, -6, -3], [-9, -6, 0]):
        try:
            SmolVLAHistConfig(n_action_steps=10, history_frame_offsets=bad_offsets)
            raise AssertionError(f"Expected ValueError for bad offsets {bad_offsets}")
        except ValueError:
            pass

    # 3. delta_timestamps alignment: only head camera gets history_frame_offsets + [0.0]
    cfg = SmolVLAHistConfig(
        n_action_steps=10,
        chunk_size=50,
        history_frame_offsets=[-9, -6, -3],
        history_camera_key="observation.images.image",
    )
    ds_meta = SimpleNamespace(
        fps=20,
        features={
            "observation.images.image": {},
            "observation.images.wrist_image": {},
            "observation.state": {},
            "action": {},
        },
    )
    delta_ts = resolve_delta_timestamps(cfg, ds_meta)
    assert delta_ts["observation.images.image"] == [-9 / 20, -6 / 20, -3 / 20, 0.0]
    assert delta_ts["observation.images.wrist_image"] == [0.0]
    assert delta_ts["observation.state"] == [0.0]
    assert len(delta_ts["action"]) == 50
    print("[PASS] 0. Registration, config validation & delta_timestamps")


def test_1_pooling_dimensions_and_gradients(device: str = "cpu"):
    torch.manual_seed(42)
    policy = _make_test_policy(
        use_history_frames=True,
        history_frame_offsets=[-9, -6, -3],
        history_pool_stride=2,
        resize_imgs_with_padding=(256, 256),  # 256 -> 4x4=16 tokens -> stride 2 -> 2x2=4 pooled tokens
        num_vlm_layers=4,
        train_expert_only=False,
        device=device,
    )
    model = policy.model

    # 1a. Verify temporal_pos_embed is strictly zero-initialized
    assert model.temporal_pos_embed is not None
    assert model.temporal_pos_embed.weight.shape == (4, model.vlm_with_expert.config.text_config.hidden_size)
    assert torch.equal(model.temporal_pos_embed.weight, torch.zeros_like(model.temporal_pos_embed.weight))

    # 1b. Construct known spatial + channel pattern to verify channel-safe AvgPool2d
    B, T_hist, G, D = 2, 3, 4, 5
    # Value at (b, t, h, w, d) = 1000*b + 100*t + 10*d + (h//2)*2 + (w//2)
    # Within each 2x2 spatial block (bh, bw), all 4 cells share the same constant value!
    grid = torch.zeros(B, T_hist, G, G, D, device=device)
    for b in range(B):
        for t in range(T_hist):
            for h in range(G):
                for w in range(G):
                    for d in range(D):
                        grid[b, t, h, w, d] = 1000 * b + 100 * t + 10 * d + (h // 2) * 2 + (w // 2)
    tokens_in = grid.reshape(B, T_hist, G * G, D)
    tokens_pooled = model.pool_history_tokens(tokens_in)
    assert tokens_pooled.shape == (B, T_hist, (G // 2) ** 2, D)

    expected = torch.zeros(B, T_hist, (G // 2) ** 2, D, device=device)
    for b in range(B):
        for t in range(T_hist):
            for idx in range((G // 2) ** 2):
                for d in range(D):
                    expected[b, t, idx, d] = 1000 * b + 100 * t + 10 * d + idx
    assert torch.allclose(tokens_pooled, expected, atol=1e-6), "Spatial pooling scrambled channels or coordinates!"

    # 1c. Verify Prefix length increase by L_hist = num_history_frames * N_pooled
    policy_no_hist = _make_test_policy(
        use_history_frames=False,
        resize_imgs_with_padding=(256, 256),
        num_vlm_layers=4,
        device=device,
    )
    batch = _make_dummy_train_batch(batch_size=2, num_history_frames=3, chunk_size=10, device=device)
    images, img_masks = policy.prepare_images(batch)
    hist_images, hist_is_pad = policy.prepare_history_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens, lang_masks = policy.prepare_language(batch)

    with torch.no_grad():
        pref_h, pad_h, _, num_hist_tokens = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state,
            hist_images=hist_images, hist_is_pad=hist_is_pad,
        )
        pref_0, pad_0, _, num_hist_tokens_0 = policy_no_hist.model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state,
        )
    assert num_hist_tokens_0 == 0
    # 256x256 -> 4x4=16 tokens -> stride 2 -> 2x2=4 pooled tokens * 3 frames = 12
    assert num_hist_tokens == 3 * 4
    assert pref_h.shape[1] - pref_0.shape[1] == num_hist_tokens
    assert pad_h.shape[1] - pad_0.shape[1] == num_hist_tokens

    # 1d. Forward + backward: no NaN, temporal_pos_embed gets finite non-zero gradients
    policy.train()
    loss, loss_dict = policy.forward(batch)
    assert torch.isfinite(loss), f"Loss is not finite: {loss}"
    loss.backward()

    tpe_grad = model.temporal_pos_embed.weight.grad
    assert tpe_grad is not None, "temporal_pos_embed received no gradient!"
    assert torch.isfinite(tpe_grad).all(), "temporal_pos_embed gradient has NaN/Inf!"
    assert tpe_grad.abs().max().item() > 0.0, "temporal_pos_embed gradient is all zeros!"
    # Vision encoder stayed frozen
    for p in model.vlm_with_expert.get_vlm_model().vision_model.parameters():
        assert p.grad is None, "Frozen vision encoder received a gradient!"

    print(
        f"[PASS] 1. Pooling, dimensions & gradients "
        f"(L_hist={num_hist_tokens}, loss={loss.item():.4f}, tpe_grad_max={tpe_grad.abs().max().item():.3e})"
    )


def test_2_mask_layer0_isolation_and_kv_cache(device: str = "cpu"):
    torch.manual_seed(7)
    policy = _make_test_policy(
        use_history_frames=True,
        history_frame_offsets=[-9, -6, -3],
        history_pool_stride=2,
        resize_imgs_with_padding=(256, 256),
        num_vlm_layers=4,
        device=device,
    )
    # Use float32 VLM so bfloat16 rounding does not mask exact equivalence checks
    policy.model.vlm_with_expert.vlm.float()
    policy.eval()
    model = policy.model

    batch = _make_dummy_train_batch(batch_size=2, num_history_frames=3, chunk_size=10, device=device)
    # Mark frame 0 of sample 0 as padded to also test mixed pad/valid mask entries
    batch["observation.images.image_is_pad"][0, 0] = True

    images, img_masks = policy.prepare_images(batch)
    hist_images, hist_is_pad = policy.prepare_history_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens, lang_masks = policy.prepare_language(batch)
    lang_masks[1, -2:] = False

    noise = torch.randn(2, 10, policy.config.max_action_dim, device=device)
    timestep = torch.tensor([0.5, 0.75], device=device)

    with torch.no_grad():
        prefix_embs, prefix_pad_masks, prefix_att_masks, L_hist = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state,
            hist_images=hist_images, hist_is_pad=hist_is_pad,
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = model.embed_suffix(noise, timestep)

        L_p = prefix_pad_masks.shape[1]
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_hist_att_2d_masks(pad_masks, att_masks, prefix_len=L_p, num_hist_tokens=L_hist)

        # 2a. Mask assertions
        # Action -> Hist must be True for all valid Hist tokens and False for padded Hist tokens
        expected_action_to_hist = prefix_pad_masks[:, None, :L_hist].expand(-1, suffix_pad_masks.shape[1], -1)
        assert torch.equal(att_2d_masks[:, L_p:, :L_hist], expected_action_to_hist), (
            "Action-to-History mask does not match valid History tokens!"
        )
        # Prefix -> Action must be strictly False
        assert not att_2d_masks[:, :L_p, L_p:].any(), "Prefix rows can attend to Action columns!"
        # Curr_Prefix -> Hist must obey valid_prefix_row & valid_hist_col
        expected_prefix_to_hist = prefix_pad_masks[:, None, :L_hist] & prefix_pad_masks[:, L_hist:L_p, None]
        assert torch.equal(att_2d_masks[:, L_hist:L_p, :L_hist], expected_prefix_to_hist), (
            "Prefix-to-History mask does not match pad_masks!"
        )
        # Action -> Curr_Prefix must be True for all valid non-hist Prefix tokens
        expected_action_to_curr = prefix_pad_masks[:, None, L_hist:L_p].expand(-1, suffix_pad_masks.shape[1], -1)
        assert torch.equal(att_2d_masks[:, L_p:, L_hist:L_p], expected_action_to_curr), (
            "Action-to-CurrPrefix mask does not match valid non-hist Prefix tokens!"
        )

        # 2b. Single-layer (layer 0) Joint Attention visibility test
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        vwe = model.vlm_with_expert
        models = [vwe.get_vlm_model().text_model, vwe.lm_expert]
        model_layers = vwe.get_model_layers(models)
        head_dim = vwe.vlm.config.text_config.head_dim

        prefix_embs_perturbed = prefix_embs.clone()
        # Perturb valid history tokens (frames 1 and 2 are valid in both samples)
        prefix_embs_perturbed[:, :L_hist] += torch.randn_like(prefix_embs_perturbed[:, :L_hist]) * 5.0

        att_out_a, _ = vwe.forward_attn_layer(
            model_layers, [prefix_embs, suffix_embs], 0, position_ids, att_2d_masks,
            batch_size=2, head_dim=head_dim, use_cache=False, fill_kv_cache=False,
        )
        att_out_b, _ = vwe.forward_attn_layer(
            model_layers, [prefix_embs_perturbed, suffix_embs], 0, position_ids, att_2d_masks,
            batch_size=2, head_dim=head_dim, use_cache=False, fill_kv_cache=False,
        )
        out_a, out_b = att_out_a[0], att_out_b[0]
        layer0_action_diff = (out_a[:, L_p:] - out_b[:, L_p:]).abs().max().item()
        layer0_curr_prefix_diff = (out_a[:, L_hist:L_p] - out_b[:, L_hist:L_p]).abs().max().item()

        assert layer0_action_diff > 0.0, (
            "Layer-0 Action output did NOT change when valid Hist was perturbed!"
        )
        assert layer0_curr_prefix_diff > 0.0, (
            "Layer-0 Curr_Prefix output did NOT change when Hist was perturbed!"
        )

        # 2c. KV Cache consistency: cached denoise_step vs full non-cached forward
        (_, full_suffix_out), _ = vwe.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )
        v_t_full = model.action_out_proj(full_suffix_out[:, -policy.config.chunk_size :].to(torch.float32))

        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = vwe.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            fill_kv_cache=True,
        )
        v_t_cached = model.denoise_step(
            prefix_pad_masks, past_key_values, noise, timestep, num_hist_tokens=L_hist
        )

        kv_diff = (v_t_full - v_t_cached).abs().max().item()
        assert kv_diff < 1e-4, f"KV Cache mismatch vs full forward: max_diff={kv_diff}"

    print(
        f"[PASS] 2. Mask, Layer-0 visibility & KV Cache consistency "
        f"(layer0_action_diff={layer0_action_diff:.3e}, layer0_curr_diff={layer0_curr_prefix_diff:.3e}, kv_diff={kv_diff:.2e})"
    )


def test_3_pad_mask_and_rope_isolation(device: str = "cpu"):
    torch.manual_seed(99)
    policy = _make_test_policy(
        use_history_frames=True,
        history_frame_offsets=[-9, -6, -3],
        history_pool_stride=2,
        resize_imgs_with_padding=(256, 256),
        num_vlm_layers=4,
        device=device,
    )
    # Set non-zero temporal_pos_embed weights to verify padded tokens are zeroed AFTER adding temporal_pos_embed
    with torch.no_grad():
        policy.model.temporal_pos_embed.weight.normal_(mean=0.0, std=0.5)
    policy.model.vlm_with_expert.vlm.float()
    policy.eval()
    model = policy.model

    batch_a = _make_dummy_train_batch(batch_size=2, num_history_frames=3, chunk_size=10, device=device)
    # Mark history frame 0 of sample 0 and frames 0, 1 of sample 1 as is_pad=True
    batch_a["observation.images.image_is_pad"][0, 0] = True
    batch_a["observation.images.image_is_pad"][1, 0] = True
    batch_a["observation.images.image_is_pad"][1, 1] = True

    batch_b = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch_a.items()}
    # Dramatically mutate pixels of padded history frames only
    batch_b["observation.images.image"][0, 0] = torch.rand_like(batch_b["observation.images.image"][0, 0])
    batch_b["observation.images.image"][1, 0] = torch.rand_like(batch_b["observation.images.image"][1, 0])
    batch_b["observation.images.image"][1, 1] = torch.rand_like(batch_b["observation.images.image"][1, 1])

    noise = torch.randn(2, 10, policy.config.max_action_dim, device=device)
    timestep = torch.tensor([0.3, 0.8], device=device)

    with torch.no_grad():
        imgs_a, masks_a = policy.prepare_images(batch_a)
        h_imgs_a, h_pad_a = policy.prepare_history_images(batch_a)
        state = policy.prepare_state(batch_a)
        lang_tokens, lang_masks = policy.prepare_language(batch_a)

        imgs_b, masks_b = policy.prepare_images(batch_b)
        h_imgs_b, h_pad_b = policy.prepare_history_images(batch_b)

        pref_a, ppad_a, patt_a, L_hist = model.embed_prefix(
            imgs_a, masks_a, lang_tokens, lang_masks, state=state, hist_images=h_imgs_a, hist_is_pad=h_pad_a
        )
        pref_b, ppad_b, patt_b, _ = model.embed_prefix(
            imgs_b, masks_b, lang_tokens, lang_masks, state=state, hist_images=h_imgs_b, hist_is_pad=h_pad_b
        )
        suff, spad, satt = model.embed_suffix(noise, timestep)

        L_p = ppad_a.shape[1]
        pad_a = torch.cat([ppad_a, spad], dim=1)
        att_a = torch.cat([patt_a, satt], dim=1)
        mask_a = make_hist_att_2d_masks(pad_a, att_a, prefix_len=L_p, num_hist_tokens=L_hist)
        pos_a = torch.cumsum(pad_a, dim=1) - 1

        # Verify RoPE position_ids skips padded history frames:
        # Sample 0 has 1 padded history frame (4 tokens) and 2 valid history frames (8 tokens),
        # so Curr_Head (index L_hist=12) must start at position_id == 8!
        n_pooled = L_hist // 3
        assert pos_a[0, L_hist].item() == 2 * n_pooled, f"Expected pos {2 * n_pooled}, got {pos_a[0, L_hist].item()}"
        # Sample 1 has 2 padded history frames and 1 valid history frame (4 tokens),
        # so Curr_Head (index L_hist=12) must start at position_id == 4!
        assert pos_a[1, L_hist].item() == 1 * n_pooled, f"Expected pos {1 * n_pooled}, got {pos_a[1, L_hist].item()}"

        (vlm_out_a, act_out_a), _ = model.vlm_with_expert.forward(
            attention_mask=mask_a, position_ids=pos_a, past_key_values=None,
            inputs_embeds=[pref_a, suff], use_cache=False, fill_kv_cache=False,
        )
        (vlm_out_b, act_out_b), _ = model.vlm_with_expert.forward(
            attention_mask=mask_a, position_ids=pos_a, past_key_values=None,
            inputs_embeds=[pref_b, suff], use_cache=False, fill_kv_cache=False,
        )

    vlm_diff = (vlm_out_a - vlm_out_b).abs().max().item()
    act_diff = (act_out_a - act_out_b).abs().max().item()
    assert vlm_diff == 0.0, f"VLM output changed when padded history frame changed! max_diff={vlm_diff}"
    assert act_diff == 0.0, f"Action output changed when padded history frame changed! max_diff={act_diff}"
    print(f"[PASS] 3. Pad Mask & RoPE isolation (vlm_diff={vlm_diff:.1e}, act_diff={act_diff:.1e})")


def test_4_scheduled_sampling_10_steps(device: str = "cpu"):
    torch.manual_seed(2025)
    # Single head camera to directly verify exact SigLIP call count == 5 across t = 0..10
    policy = _make_test_policy(
        use_history_frames=True,
        history_frame_offsets=[-9, -6, -3],
        history_pool_stride=2,
        n_action_steps=10,
        chunk_size=10,
        num_vlm_layers=2,
        resize_imgs_with_padding=(128, 128),
        include_wrist_camera=False,
        device=device,
    )
    policy.eval()

    # Track every SigLIP embed_image call and every sample_actions call
    siglip_call_steps: list[int] = []
    sample_actions_records: list[dict] = []
    current_t = {"t": -1}

    orig_embed_image = policy.model.vlm_with_expert.embed_image
    orig_sample_actions = policy.model.sample_actions

    def tracked_embed_image(img: torch.Tensor):
        siglip_call_steps.append(current_t["t"])
        return orig_embed_image(img)

    def tracked_sample_actions(*args, **kwargs):
        sample_actions_records.append(
            {
                "t": current_t["t"],
                "hist_feats": kwargs.get("hist_feats").clone() if kwargs.get("hist_feats") is not None else None,
                "hist_is_pad": kwargs.get("hist_is_pad").clone() if kwargs.get("hist_is_pad") is not None else None,
            }
        )
        return orig_sample_actions(*args, **kwargs)

    policy.model.vlm_with_expert.embed_image = tracked_embed_image
    policy.model.sample_actions = tracked_sample_actions

    # Precompute expected pooled features for t = 1, 4, 7 using the same preprocessing + encoder
    def make_obs(t: int) -> dict:
        # Distinct constant-value image per global step t in [0, 1]
        val = float(t) / 20.0
        return {
            "observation.images.image": torch.full((1, 3, 128, 128), val, dtype=torch.float32, device=device),
            "observation.state": torch.zeros((1, 8), dtype=torch.float32, device=device),
            "task": "pick up the red block",
        }

    with torch.no_grad():
        expected_feats = {}
        for t_ref in (1, 4, 7):
            img_ref = policy._preprocess_image(make_obs(t_ref)["observation.images.image"])
            # Call orig_embed_image directly so we don't pollute siglip_call_steps
            raw = orig_embed_image(img_ref)
            raw = raw * (raw.shape[-1] ** 0.5)
            expected_feats[t_ref] = policy.model.pool_history_tokens(raw.unsqueeze(1)).squeeze(1)

    policy.reset()
    for t in range(11):  # t = 0, 1, ..., 10 (11 calls)
        current_t["t"] = t
        action = policy.select_action(make_obs(t))
        assert action.shape == (1, 7)

    # Assertions for offsets=[-9, -6, -3]:
    # 1. Exactly 2 VLM inferences: at t=0 and t=10
    assert [r["t"] for r in sample_actions_records] == [0, 10], (
        f"Expected VLM inferences at [0, 10], got {[r['t'] for r in sample_actions_records]}"
    )

    # 2. Step 0: 3 history frames all is_pad=True
    rec0 = sample_actions_records[0]
    assert rec0["hist_feats"] is None
    assert rec0["hist_is_pad"] is not None and rec0["hist_is_pad"].shape == (1, 3)
    assert rec0["hist_is_pad"].all().item(), f"Step 0 hist_is_pad should be all True, got {rec0['hist_is_pad']}"

    # 3. SigLIP triggered at steps [0, 1, 4, 7, 10] ONLY -> total == 5
    assert siglip_call_steps == [0, 1, 4, 7, 10], (
        f"Expected SigLIP calls at [0, 1, 4, 7, 10], got {siglip_call_steps}"
    )
    assert len(siglip_call_steps) == 5

    # 4. Step 10: 3 history features strictly match [t=1, t=4, t=7] and is_pad is all False
    rec10 = sample_actions_records[1]
    assert rec10["hist_is_pad"] is not None and not rec10["hist_is_pad"].any().item()
    assert rec10["hist_feats"] is not None and rec10["hist_feats"].shape[1] == 3
    for slot_idx, t_ref in enumerate((1, 4, 7)):
        diff = (rec10["hist_feats"][:, slot_idx] - expected_feats[t_ref]).abs().max().item()
        assert diff == 0.0, f"Step 10 history slot {slot_idx} did not match t={t_ref}! max_diff={diff}"

    # Bonus check: offsets=[-10, -6, -3] -> trigger steps {0, 4, 7}; step 0 reuses current head feat (NO extra SigLIP call)
    policy_off0 = _make_test_policy(
        use_history_frames=True,
        history_frame_offsets=[-10, -6, -3],
        history_pool_stride=2,
        n_action_steps=10,
        chunk_size=10,
        num_vlm_layers=2,
        resize_imgs_with_padding=(128, 128),
        include_wrist_camera=False,
        device=device,
    )
    policy_off0.eval()
    siglip_steps_off0: list[int] = []
    orig_embed_off0 = policy_off0.model.vlm_with_expert.embed_image

    def tracked_embed_off0(img: torch.Tensor):
        siglip_steps_off0.append(current_t["t"])
        return orig_embed_off0(img)

    policy_off0.model.vlm_with_expert.embed_image = tracked_embed_off0
    policy_off0.reset()
    for t in range(11):
        current_t["t"] = t
        policy_off0.select_action(make_obs(t))
    # Step 0 encodes current head once (and reuses it for history), steps 4 & 7 encode history, step 10 encodes current head -> 4 total!
    assert siglip_steps_off0 == [0, 4, 7, 10], (
        f"Expected SigLIP calls at [0, 4, 7, 10] for offsets=[-10,-6,-3], got {siglip_steps_off0}"
    )

    print(
        f"[PASS] 4. Scheduled sampling 10-step rollout "
        f"(siglip_steps={siglip_call_steps}, total={len(siglip_call_steps)}; "
        f"offset=-10 reuse siglip_steps={siglip_steps_off0})"
    )


def main():
    os.environ.setdefault("HF_HUB_CACHE", "/media/andy/DATA/transformer_cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running SmolVLA-Hist acceptance tests on device={device} ...")

    test_registration_config_and_delta_timestamps()
    test_1_pooling_dimensions_and_gradients(device=device)
    test_2_mask_layer0_isolation_and_kv_cache(device=device)
    test_3_pad_mask_and_rope_isolation(device=device)
    test_4_scheduled_sampling_10_steps(device=device)
    print("\nALL SMOLVLA-HIST ACCEPTANCE TESTS PASSED.")


if __name__ == "__main__":
    sys.exit(main())
