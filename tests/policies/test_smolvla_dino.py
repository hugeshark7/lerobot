#!/usr/bin/env python
"""Standalone acceptance test suite for SmolVLA-DINO (Wrist DINOv2-reg KV bypass).

Verifies:
1. No NaN in forward/backward & strict Prefix/Action mask isolation (Prefix diff == 0.0 when DINO changes).
2. Frozen DINOv2 backbone (`grad is None`, stays `.eval()`), while `dino_k_proj`, `dino_v_proj`,
   `dino_norm`, `proj`, and 2D `pos_embed` receive finite non-zero gradients.
3. KV Cache consistency (cached multi-step denoising matches full non-cached forward within `atol=1e-4`),
   plus verification that DINO K/V projections are computed only ONCE before the denoising loop,
   and subset `dino_inject_layers` ablation works cleanly.
4. Policy factory registration for `smolvla_dino` alongside preserved baseline `smolvla`.
"""

import os
import sys

import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import get_policy_class, make_policy_config
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
from lerobot.policies.smolvla_dino.configuration_smolvla_dino import SmolVLADinoConfig
from lerobot.policies.smolvla_dino.modeling_smolvla_dino import (
    SmolVLADinoPolicy,
    make_asymmetric_dino_att_2d_masks,
    make_dino_anchor_position_ids,
    make_dino_joint_position_ids,
)


def _make_test_policy(
    dino_inject_layers: list[int] | None = None,
    num_vlm_layers: int = 4,
    device: str = "cpu",
) -> SmolVLADinoPolicy:
    config = SmolVLADinoConfig(
        chunk_size=10,
        n_action_steps=5,
        num_steps=4,
        num_vlm_layers=num_vlm_layers,
        num_expert_layers=-1,
        load_vlm_weights=False,
        load_dino_weights=False,
        use_wrist_dino=True,
        dino_model_name="vit_base_patch14_reg4_dinov2.lvd142m",
        dino_layer_idx=-2,
        dino_inject_layers=dino_inject_layers,
        wrist_camera_key="observation.images.wrist_image",
        resize_imgs_with_padding=(128, 128),
        input_features={
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.images.wrist_image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
        },
    )
    dataset_stats = {
        "observation.state": {
            "mean": torch.zeros(8),
            "std": torch.ones(8),
        },
        "action": {
            "mean": torch.zeros(7),
            "std": torch.ones(7),
        },
    }
    policy = SmolVLADinoPolicy(config, dataset_stats=dataset_stats).to(device)
    return policy


def _make_dummy_batch(batch_size: int = 2, chunk_size: int = 10, device: str = "cpu") -> dict:
    return {
        "observation.images.image": torch.rand(batch_size, 3, 256, 256, device=device),
        "observation.images.wrist_image": torch.rand(batch_size, 3, 256, 256, device=device),
        "observation.state": torch.randn(batch_size, 8, device=device),
        "action": torch.randn(batch_size, chunk_size, 7, device=device),
        "task": ["pick up the red block", "open the drawer"][:batch_size],
    }


def test_registration_and_baseline_preserved():
    assert isinstance(make_policy_config("smolvla"), SmolVLAConfig)
    assert get_policy_class("smolvla") is SmolVLAPolicy
    assert isinstance(make_policy_config("smolvla_dino"), SmolVLADinoConfig)
    assert get_policy_class("smolvla_dino") is SmolVLADinoPolicy
    print("[PASS] Policy registration & baseline SmolVLA preservation")


def test_no_nan_and_mask_isolation(device: str = "cpu"):
    torch.manual_seed(42)
    policy = _make_test_policy(dino_inject_layers=None, num_vlm_layers=4, device=device)
    policy.eval()

    model = policy.model
    batch = _make_dummy_batch(batch_size=2, chunk_size=10, device=device)

    images, img_masks = policy.prepare_images(batch)
    wrist_img_a, wrist_mask = policy.prepare_wrist_image(batch)
    wrist_img_b = torch.rand_like(wrist_img_a)
    state = policy.prepare_state(batch)
    lang_tokens, lang_masks = policy.prepare_language(batch)

    # Introduce non-trivial language padding to verify padding mask handling
    lang_masks[:, -1] = False

    noise = torch.randn(2, 10, policy.config.max_action_dim, device=device)
    timestep = torch.tensor([0.5, 0.75], device=device)

    with torch.no_grad():
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = model.embed_suffix(noise, timestep)
        dino_embs_a, dino_pad_masks = model.embed_dino(wrist_img_a, wrist_mask)
        dino_embs_b, _ = model.embed_dino(wrist_img_b, wrist_mask)

        assert dino_embs_a.shape == (2, 64, model.vlm_with_expert.dino_hidden_size)
        assert not torch.isnan(dino_embs_a).any()

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids, dino_position_ids = make_dino_joint_position_ids(
            prefix_pad_masks, suffix_pad_masks, num_dino_tokens=dino_embs_a.shape[1]
        )

        prefix_len = prefix_pad_masks.shape[1]
        action_len = suffix_pad_masks.shape[1]
        dino_att_2d_masks = make_asymmetric_dino_att_2d_masks(
            att_2d_masks, prefix_len, suffix_pad_masks, dino_pad_masks
        )
        assert dino_att_2d_masks.shape == (2, 1, prefix_len + action_len, prefix_len + 64 + action_len)
        # Prefix rows must NEVER attend to DINO or Action columns
        assert not dino_att_2d_masks[:, 0, :prefix_len, prefix_len:].any()
        # Action rows MUST attend to all valid DINO columns
        assert dino_att_2d_masks[:, 0, prefix_len:, prefix_len : prefix_len + 64].all()

        (prefix_out_a, suffix_out_a), _ = model.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
            dino_embs=dino_embs_a,
            dino_attention_mask=dino_att_2d_masks,
            dino_position_ids=dino_position_ids,
        )
        (prefix_out_b, suffix_out_b), _ = model.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
            dino_embs=dino_embs_b,
            dino_attention_mask=dino_att_2d_masks,
            dino_position_ids=dino_position_ids,
        )

    assert not torch.isnan(prefix_out_a).any() and not torch.isnan(suffix_out_a).any()
    assert not torch.isnan(prefix_out_b).any() and not torch.isnan(suffix_out_b).any()

    prefix_diff = (prefix_out_a - prefix_out_b).abs().max().item()
    suffix_diff = (suffix_out_a - suffix_out_b).abs().max().item()
    assert prefix_diff == 0.0, f"Prefix output changed when DINO input changed! max_diff={prefix_diff}"
    assert suffix_diff > 0.0, f"Action output did NOT respond to DINO input change! max_diff={suffix_diff}"
    print(f"[PASS] No NaN & mask isolation (prefix_diff={prefix_diff:.1e}, suffix_diff={suffix_diff:.3e})")


def test_freeze_and_gradients(device: str = "cpu"):
    torch.manual_seed(123)
    policy = _make_test_policy(dino_inject_layers=None, num_vlm_layers=4, device=device)
    policy.train()

    # DINOv2 backbone must stay in eval mode even after policy.train()
    assert not policy.model.wrist_dino_encoder.dino.training, "DINO backbone entered train mode!"

    batch = _make_dummy_batch(batch_size=2, chunk_size=10, device=device)
    loss, loss_dict = policy.forward(batch)
    assert torch.isfinite(loss), f"Loss is not finite: {loss}"
    loss.backward()

    # 1. Verify all DINOv2 backbone parameters are frozen and have grad is None
    dino_backbone_params = list(policy.model.wrist_dino_encoder.dino.parameters())
    assert len(dino_backbone_params) > 0
    for p in dino_backbone_params:
        assert not p.requires_grad, "DINO backbone param has requires_grad=True!"
        assert p.grad is None, "DINO backbone param received a gradient!"

    # 2. Verify trainable DINO encoder head & 2D pos_embed have finite non-zero gradients
    enc = policy.model.wrist_dino_encoder
    for name, param in [
        ("wrist_dino_encoder.pos_embed", enc.pos_embed),
        ("wrist_dino_encoder.proj.weight", enc.proj.weight),
        ("wrist_dino_encoder.norm.weight", enc.norm.weight),
    ]:
        assert param.requires_grad, f"{name} is not trainable"
        assert param.grad is not None, f"{name} grad is None"
        assert torch.isfinite(param.grad).all(), f"{name} grad has NaN/Inf"
        assert param.grad.abs().max().item() > 0.0, f"{name} grad is all zeros"

    # 3. Verify every injected layer's dino_k_proj, dino_v_proj, dino_norm have finite non-zero gradients
    injectors = policy.model.vlm_with_expert.dino_kv_injectors
    assert len(injectors) == 4
    for layer_key, injector in injectors.items():
        for pname, param in [
            (f"layer_{layer_key}.dino_k_proj.weight", injector.dino_k_proj.weight),
            (f"layer_{layer_key}.dino_v_proj.weight", injector.dino_v_proj.weight),
            (f"layer_{layer_key}.dino_norm.weight", injector.dino_norm.weight),
        ]:
            assert param.requires_grad, f"{pname} is not trainable"
            assert param.grad is not None, f"{pname} grad is None"
            assert torch.isfinite(param.grad).all(), f"{pname} grad has NaN/Inf"
            assert param.grad.abs().max().item() > 0.0, f"{pname} grad is all zeros"

    # 4. Verify optimizer param groups exclude frozen DINO backbone and include trainable DINO params
    opt_param_ids = {id(p) for g in policy.get_optim_params() for p in g["params"]}
    for p in dino_backbone_params:
        assert id(p) not in opt_param_ids, "Frozen DINO backbone param leaked into optimizer!"
    assert id(enc.pos_embed) in opt_param_ids
    assert id(injectors["0"].dino_k_proj.weight) in opt_param_ids
    assert id(injectors["0"].dino_v_proj.weight) in opt_param_ids

    print(f"[PASS] Freeze & gradient check (loss={loss.item():.4f})")


def test_kv_cache_consistency(device: str = "cpu"):
    for inject_layers in [None, [0, 2]]:
        torch.manual_seed(7)
        policy = _make_test_policy(dino_inject_layers=inject_layers, num_vlm_layers=4, device=device)
        # Cast VLM to float32 so bfloat16 ULP rounding ties do not obscure exact cache equivalence
        policy.model.vlm_with_expert.vlm.float()
        policy.eval()
        model = policy.model

        batch = _make_dummy_batch(batch_size=2, chunk_size=10, device=device)
        images, img_masks = policy.prepare_images(batch)
        wrist_img, wrist_mask = policy.prepare_wrist_image(batch)
        state = policy.prepare_state(batch)
        lang_tokens, lang_masks = policy.prepare_language(batch)
        # Variable-length padding per sample in batch
        lang_masks[0, -1:] = False
        lang_masks[1, -3:] = False

        noise = torch.randn(2, 10, policy.config.max_action_dim, device=device)

        # Track how many times each DinoKVInjector is invoked during cached sample_actions
        call_counts = {k: 0 for k in model.vlm_with_expert.dino_kv_injectors}
        hooks = []
        for k, mod in model.vlm_with_expert.dino_kv_injectors.items():
            hooks.append(mod.register_forward_hook(lambda _m, _i, _o, key=k: call_counts.__setitem__(key, call_counts[key] + 1)))

        with torch.no_grad():
            cached_actions = model.sample_actions(
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                state,
                wrist_img=wrist_img,
                wrist_img_mask=wrist_mask,
                noise=noise.clone(),
            )

        for h in hooks:
            h.remove()

        # Verify DINO K/V was projected ONCE per injected layer (reused across all 4 Euler steps)
        for k, cnt in call_counts.items():
            assert cnt == 1, f"DinoKVInjector[{k}] was called {cnt} times instead of 1!"

        # Now run the exact same multi-step Euler loop WITHOUT KV cache (full forward every step)
        with torch.no_grad():
            prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
                images, img_masks, lang_tokens, lang_masks, state=state
            )
            dino_embs, dino_pad_masks = model.embed_dino(wrist_img, wrist_mask)

            dt = torch.tensor(-1.0 / policy.config.num_steps, dtype=torch.float32, device=device)
            x_t = noise.clone()
            time = torch.tensor(1.0, dtype=torch.float32, device=device)
            while time >= -dt / 2:
                expanded_time = time.expand(state.shape[0])
                suffix_embs, suffix_pad_masks, suffix_att_masks = model.embed_suffix(x_t, expanded_time)
                pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
                att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
                att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
                position_ids, dino_position_ids = make_dino_joint_position_ids(
                    prefix_pad_masks, suffix_pad_masks, num_dino_tokens=dino_embs.shape[1]
                )
                dino_att_2d_masks = make_asymmetric_dino_att_2d_masks(
                    att_2d_masks, prefix_pad_masks.shape[1], suffix_pad_masks, dino_pad_masks
                )
                (_, suffix_out), _ = model.vlm_with_expert.forward(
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
                suffix_out = suffix_out[:, -policy.config.chunk_size :].to(dtype=torch.float32)
                v_t = model.action_out_proj(suffix_out)
                x_t += dt * v_t
                time += dt
            full_actions = x_t

        max_err = (cached_actions - full_actions).abs().max().item()
        assert torch.allclose(cached_actions, full_actions, atol=1e-4), (
            f"KV cache mismatch for dino_inject_layers={inject_layers}: max_err={max_err}"
        )
        print(
            f"[PASS] KV cache consistency (dino_inject_layers={inject_layers}, "
            f"max_err={max_err:.2e}, dino_proj_calls={call_counts})"
        )


def test_unified_anchor_rope(device: str = "cpu"):
    torch.manual_seed(99)
    policy = _make_test_policy(dino_inject_layers=[0, 2], num_vlm_layers=4, device=device)
    policy.eval()
    model = policy.model

    # Batch with different valid prefix lengths (variable-length text padding)
    prefix_pad_masks = torch.tensor(
        [
            [True, True, True, True, True, False, True],  # 6 valid -> last_valid_prefix_pos=5, anchor=6
            [True, True, True, False, False, False, True],  # 4 valid -> last_valid_prefix_pos=3, anchor=4
        ],
        dtype=torch.bool,
        device=device,
    )
    suffix_pad_masks = torch.ones((2, 10), dtype=torch.bool, device=device)

    position_ids, dino_pos = make_dino_joint_position_ids(
        prefix_pad_masks, suffix_pad_masks, num_dino_tokens=64
    )
    expected_prefix_pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
    assert torch.equal(position_ids[:, :7], expected_prefix_pos)
    assert dino_pos.shape == (2, 64)
    assert (dino_pos[0] == 6).all()
    assert (dino_pos[1] == 4).all()
    assert torch.equal(position_ids[0, 7:], torch.arange(7, 17, device=device))
    assert torch.equal(position_ids[1, 7:], torch.arange(5, 15, device=device))

    # Verify KV cache stores rotated dino_k and unrotated dino_v
    batch = _make_dummy_batch(batch_size=2, chunk_size=10, device=device)
    images, img_masks = policy.prepare_images(batch)
    wrist_img, wrist_mask = policy.prepare_wrist_image(batch)
    state = policy.prepare_state(batch)
    lang_tokens, lang_masks = policy.prepare_language(batch)
    lang_masks[0, -1:] = False
    lang_masks[1, -3:] = False

    with torch.no_grad():
        prefix_embs, p_pad_masks, p_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        dino_embs, _ = model.embed_dino(wrist_img, wrist_mask)
        p_att_2d = make_att_2d_masks(p_pad_masks, p_att_masks)
        p_pos = torch.cumsum(p_pad_masks, dim=1) - 1
        d_pos = make_dino_anchor_position_ids(p_pad_masks, dino_embs.shape[1])

        _, past_kv = model.vlm_with_expert.forward(
            attention_mask=p_att_2d,
            position_ids=p_pos,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            fill_kv_cache=True,
            dino_embs=dino_embs,
            dino_position_ids=d_pos,
        )

        prefix_len = p_pad_masks.shape[1]
        for layer_idx in [0, 2]:
            raw_k, raw_v = model.vlm_with_expert.dino_kv_injectors[str(layer_idx)](dino_embs)
            expected_rot_k = apply_rope(raw_k.to(dtype=torch.float32), d_pos)
            cached_dino_k = past_kv[layer_idx]["key_states"][:, prefix_len:]
            cached_dino_v = past_kv[layer_idx]["value_states"][:, prefix_len:]
            assert torch.allclose(cached_dino_k, expected_rot_k, atol=1e-6), (
                f"Layer {layer_idx} cached dino_k is not anchor-RoPE rotated!"
            )
            assert not torch.allclose(cached_dino_k, raw_k, atol=1e-4), (
                f"Layer {layer_idx} cached dino_k appears unrotated!"
            )
            assert torch.allclose(cached_dino_v, raw_v, atol=1e-6), (
                f"Layer {layer_idx} cached dino_v should NOT be rotated!"
            )

    print("[PASS] Unified anchor RoPE (rotate K only, unrotated V, per-sample padding anchor)")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running SmolVLA-DINO acceptance tests on device={device} ...")
    test_registration_and_baseline_preserved()
    test_unified_anchor_rope(device=device)
    test_no_nan_and_mask_isolation(device=device)
    test_freeze_and_gradients(device=device)
    test_kv_cache_consistency(device=device)
    print("ALL ACCEPTANCE TESTS PASSED!")


if __name__ == "__main__":
    sys.exit(main())
