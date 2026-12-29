#!/usr/bin/env python
"""Standalone acceptance test suite for SmolVLA-Cross (upstream git d602e816 attention).

Verifies:
1. Policy factory registration for `smolvla_cross` alongside preserved baseline `smolvla`
   (full-layer joint attention with `k_proj.in_features == 720`).
2. Alternating self/cross architecture: even layers keep `k_proj.in_features == expert_hidden_size`
   (720), odd cross-attn layers project VLM hidden states directly with `k_proj.in_features ==
   vlm_hidden_size` (960) and apply RoPE to projected K;
   forward dispatch hits `forward_attn_layer` on even layers [0, 2] and `forward_cross_attn_layer`
   on odd layers [1, 3] (all layers during `fill_kv_cache=True`); shared non-attention config
   (`GemmaRMSNorm` in fp32, 4 AdamW param groups with LRs [1e-5, 1e-6, 1e-4, 1e-4]).
3. Causal action-chunk mask isolation (`causal_action_attn=True`): perturbing action token t=5
   leaves `suffix_out[:, :5]` unchanged (`diff == 0.0`) and changes `suffix_out[:, 5:]`; prefix
   outputs are unaffected by perturbing any suffix token.
4. AMP (`bfloat16`) forward/backward & freeze check: finite loss, no NaNs, `vision_model` frozen
   (`requires_grad=False`, `grad is None`), while `connector`, `text_model`, even expert
   `k_proj`/`v_proj`, all expert `q_proj`/`o_proj`, and projections receive finite non-zero gradients.
5. KV cache consistency (`max_diff < 1e-5`) between uncached training forward and cached
   `fill_kv_cache=True` + `denoise_step`, plus `save_pretrained` / `from_pretrained` roundtrip.
"""

import os
import sys
import tempfile

os.environ.setdefault("HF_HUB_CACHE", "/media/andy/DATA/transformer_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import get_policy_class, make_policy_config
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
from lerobot.policies.smolvla_cross.configuration_smolvla_cross import SmolVLACrossConfig
from lerobot.policies.smolvla_cross.modeling_smolvla_cross import SmolVLACrossPolicy


def _dummy_stats() -> dict[str, dict[str, torch.Tensor]]:
    return {
        "observation.state": {
            "mean": torch.zeros(8, dtype=torch.float32),
            "std": torch.ones(8, dtype=torch.float32),
        },
        "action": {
            "mean": torch.zeros(7, dtype=torch.float32),
            "std": torch.ones(7, dtype=torch.float32),
        },
    }


def _make_test_policy(
    *,
    num_vlm_layers: int = 4,
    chunk_size: int = 10,
    n_action_steps: int = 5,
    train_expert_only: bool = False,
    causal_action_attn: bool = True,
    use_amp: bool = False,
    device: str = "cpu",
) -> SmolVLACrossPolicy:
    config = SmolVLACrossConfig(
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        num_steps=4,
        num_vlm_layers=num_vlm_layers,
        num_expert_layers=-1,
        load_vlm_weights=False,
        freeze_vision_encoder=True,
        train_expert_only=train_expert_only,
        use_amp=use_amp,
        attention_mode="cross_attn",
        self_attn_every_n_layers=2,
        causal_action_attn=causal_action_attn,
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
    policy = SmolVLACrossPolicy(config, dataset_stats=_dummy_stats())
    policy.to(device)
    return policy


def test_registration_and_baseline_preserved():
    cfg = make_policy_config("smolvla_cross")
    assert isinstance(cfg, SmolVLACrossConfig)
    assert cfg.attention_mode == "cross_attn"
    assert cfg.self_attn_every_n_layers == 2
    assert cfg.causal_action_attn is True
    assert cfg.n_action_steps == 10
    assert cfg.chunk_size == 50
    assert cfg.scheduler_decay_steps == 200_000
    assert cfg.optimizer_lr_connector == 1e-5
    assert cfg.optimizer_lr_text_model == 1e-6
    assert cfg.optimizer_lr == 1e-4
    assert cfg.optimizer_lr_projection == 1e-4

    cls = get_policy_class("smolvla_cross")
    assert cls is SmolVLACrossPolicy

    base_cfg = SmolVLAConfig(
        chunk_size=10,
        n_action_steps=5,
        num_vlm_layers=4,
        load_vlm_weights=False,
        input_features={
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
        },
    )
    base_policy = SmolVLAPolicy(base_cfg, dataset_stats=_dummy_stats())
    for layer_idx, layer in enumerate(base_policy.model.vlm_with_expert.lm_expert.layers):
        assert layer.self_attn.k_proj.in_features == 720, (
            f"Baseline smolvla layer {layer_idx} k_proj.in_features changed: {layer.self_attn.k_proj.in_features}"
        )
    assert base_cfg.attention_mode == "self_attn"
    assert base_cfg.self_attn_every_n_layers == -1
    print("[PASS] 1. Registration & baseline smolvla preservation")


def test_alternating_arch_dispatch_and_shared_config(device: str):
    policy = _make_test_policy(num_vlm_layers=4, train_expert_only=False, device=device)
    vwe = policy.model.vlm_with_expert
    vlm_text_cfg = vwe.vlm.config.text_config
    expert_cfg = vwe.lm_expert.config
    expected_vlm_kv_dim = vlm_text_cfg.num_key_value_heads * vlm_text_cfg.head_dim
    assert vwe.expert_hidden_size == 720
    assert expected_vlm_kv_dim == 320

    for idx, layer in enumerate(vwe.lm_expert.layers):
        assert isinstance(layer.input_layernorm, GemmaRMSNorm)
        assert isinstance(layer.post_attention_layernorm, GemmaRMSNorm)
        assert layer.self_attn.q_proj.weight.dtype == torch.float32
        assert layer.self_attn.o_proj.weight.dtype == torch.float32
        assert layer.self_attn.k_proj.weight.dtype == torch.float32
        assert layer.self_attn.v_proj.weight.dtype == torch.float32
        assert layer.self_attn.k_proj.out_features == expected_vlm_kv_dim
        assert layer.self_attn.v_proj.out_features == expected_vlm_kv_dim
        if idx % 2 == 0:
            assert layer.self_attn.k_proj.in_features == 720, (
                f"Layer {idx} k_proj.in_features={layer.self_attn.k_proj.in_features}, expected 720"
            )
            assert layer.self_attn.v_proj.in_features == 720, (
                f"Layer {idx} v_proj.in_features={layer.self_attn.v_proj.in_features}, expected 720"
            )
        else:
            assert layer.self_attn.k_proj.in_features == vlm_text_cfg.hidden_size, (
                f"Layer {idx} cross-attn k_proj.in_features={layer.self_attn.k_proj.in_features}, "
                f"expected {vlm_text_cfg.hidden_size}"
            )
            assert layer.self_attn.v_proj.in_features == vlm_text_cfg.hidden_size, (
                f"Layer {idx} cross-attn v_proj.in_features={layer.self_attn.v_proj.in_features}, "
                f"expected {vlm_text_cfg.hidden_size}"
            )
    assert isinstance(vwe.lm_expert.norm, GemmaRMSNorm)

    param_groups = policy.get_optim_params()
    lrs = [g["lr"] for g in param_groups]
    assert lrs == [1e-5, 1e-6, 1e-4, 1e-4], f"Unexpected optim group LRs: {lrs}"

    attn_calls: list[int] = []
    cross_calls: list[int] = []
    orig_attn = vwe.forward_attn_layer
    orig_cross = vwe.forward_cross_attn_layer

    def wrapped_attn(*args, **kwargs):
        attn_calls.append(args[2])
        return orig_attn(*args, **kwargs)

    def wrapped_cross(*args, **kwargs):
        cross_calls.append(args[2])
        return orig_cross(*args, **kwargs)

    vwe.forward_attn_layer = wrapped_attn
    vwe.forward_cross_attn_layer = wrapped_cross

    bsz, prefix_len, suffix_len = 2, 16, 10
    prefix_embs = torch.randn(bsz, prefix_len, vlm_text_cfg.hidden_size, device=device)
    suffix_embs = torch.randn(bsz, suffix_len, expert_cfg.hidden_size, device=device)
    pad_masks = torch.ones(bsz, prefix_len + suffix_len, dtype=torch.bool, device=device)
    att_masks = torch.tensor([[0] * prefix_len + [1] * suffix_len], device=device).expand(bsz, -1)
    att_2d = make_att_2d_masks(pad_masks, att_masks)
    pos_ids = torch.cumsum(pad_masks, dim=1) - 1

    with torch.no_grad():
        vwe.forward(
            attention_mask=att_2d,
            position_ids=pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )
    assert attn_calls == [0, 2], f"Expected self-attn layers [0, 2], got {attn_calls}"
    assert cross_calls == [1, 3], f"Expected cross-attn layers [1, 3], got {cross_calls}"

    attn_calls.clear()
    cross_calls.clear()
    prefix_pad = pad_masks[:, :prefix_len]
    prefix_att = make_att_2d_masks(prefix_pad, torch.zeros_like(prefix_pad, dtype=torch.long))
    prefix_pos = torch.cumsum(prefix_pad, dim=1) - 1
    with torch.no_grad():
        vwe.forward(
            attention_mask=prefix_att,
            position_ids=prefix_pos,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            fill_kv_cache=True,
        )
    assert attn_calls == [0, 1, 2, 3], f"Expected fill_kv_cache to hit [0, 1, 2, 3], got {attn_calls}"
    assert cross_calls == [], f"Expected fill_kv_cache not to hit cross_attn, got {cross_calls}"
    print("[PASS] 2. Alternating self/cross architecture, dispatch & shared config")


def test_causal_action_mask_isolation(device: str):
    torch.manual_seed(0)
    policy = _make_test_policy(num_vlm_layers=4, chunk_size=10, causal_action_attn=True, device=device)
    policy.eval()
    vwe = policy.model.vlm_with_expert
    bsz, prefix_len, chunk_size = 2, 16, 10

    prefix_embs = torch.randn(bsz, prefix_len, vwe.vlm.config.text_config.hidden_size, device=device)
    noisy_actions = torch.randn(bsz, chunk_size, policy.config.max_action_dim, device=device)
    timestep = torch.full((bsz,), 0.5, device=device)

    prefix_pad = torch.ones(bsz, prefix_len, dtype=torch.bool, device=device)
    prefix_att = torch.zeros(bsz, prefix_len, dtype=torch.bool, device=device)
    prefix_att[:, -1] = True

    with torch.no_grad():
        suffix_embs_a, suffix_pad, suffix_att = policy.model.embed_suffix(noisy_actions, timestep)
        assert suffix_att.tolist()[0] == [1.0] * chunk_size, f"Expected causal att_masks, got {suffix_att[0]}"
        pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
        att_masks = torch.cat([prefix_att, suffix_att], dim=1)
        att_2d = make_att_2d_masks(pad_masks, att_masks)
        pos_ids = torch.cumsum(pad_masks, dim=1) - 1
        (p_out_a, s_out_a), _ = vwe.forward(
            attention_mask=att_2d,
            position_ids=pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs_a],
            use_cache=False,
            fill_kv_cache=False,
        )

        noisy_actions_b = noisy_actions.clone()
        noisy_actions_b[:, 5] += 2.0
        suffix_embs_b, _, _ = policy.model.embed_suffix(noisy_actions_b, timestep)
        (p_out_b, s_out_b), _ = vwe.forward(
            attention_mask=att_2d,
            position_ids=pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs_b],
            use_cache=False,
            fill_kv_cache=False,
        )

    prefix_diff = (p_out_a - p_out_b).abs().max().item()
    before_diff = (s_out_a[:, :5] - s_out_b[:, :5]).abs().max().item()
    after_diff = (s_out_a[:, 5:] - s_out_b[:, 5:]).abs().max().item()
    assert prefix_diff == 0.0, f"Prefix leaked from suffix! diff={prefix_diff}"
    assert before_diff == 0.0, f"Future action leaked into earlier tokens! diff={before_diff}"
    assert after_diff > 1e-4, f"Expected perturbed token t=5 to affect [5:], diff={after_diff}"
    print(f"[PASS] 3. Causal action mask isolation (prefix_diff={prefix_diff}, before={before_diff}, after={after_diff:.4e})")


def test_amp_forward_backward_and_freeze(device: str):
    torch.manual_seed(1)
    policy = _make_test_policy(num_vlm_layers=4, train_expert_only=False, use_amp=True, device=device)
    policy.train()
    bsz = 2
    batch = {
        "observation.images.image": torch.rand(bsz, 3, 256, 256, device=device),
        "observation.images.wrist_image": torch.rand(bsz, 3, 256, 256, device=device),
        "observation.state": torch.randn(bsz, 8, device=device),
        "action": torch.randn(bsz, 10, 7, device=device),
        "task": ["pick up the black bowl", "put the mug on the plate"],
    }

    amp_enabled = device == "cuda"
    with torch.autocast(device_type="cuda" if amp_enabled else "cpu", dtype=torch.bfloat16, enabled=amp_enabled):
        loss, loss_dict = policy.forward(batch)
    assert torch.isfinite(loss).item(), f"Non-finite loss: {loss}"
    loss.backward()

    vwe = policy.model.vlm_with_expert
    for name, p in vwe.get_vlm_model().vision_model.named_parameters():
        assert not p.requires_grad, f"vision_model param {name} should be frozen"
        assert p.grad is None, f"vision_model param {name} should have no grad"

    def assert_has_grad(module, label):
        grads = [p.grad for p in module.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), f"{label} missing/non-finite grad"
        assert any(g.abs().max().item() > 0 for g in grads), f"{label} zero grad"

    assert_has_grad(vwe.get_vlm_model().connector, "connector")
    assert_has_grad(vwe.get_vlm_model().text_model.layers[0], "text_model.layers[0]")
    for idx in range(len(vwe.lm_expert.layers)):
        assert_has_grad(vwe.lm_expert.layers[idx].self_attn.q_proj, f"lm_expert.layers[{idx}].q_proj")
        assert_has_grad(vwe.lm_expert.layers[idx].self_attn.k_proj, f"lm_expert.layers[{idx}].k_proj")
        assert_has_grad(vwe.lm_expert.layers[idx].self_attn.v_proj, f"lm_expert.layers[{idx}].v_proj")
        assert_has_grad(vwe.lm_expert.layers[idx].self_attn.o_proj, f"lm_expert.layers[{idx}].o_proj")
    assert_has_grad(policy.model.state_proj, "state_proj")
    assert_has_grad(policy.model.action_in_proj, "action_in_proj")
    assert_has_grad(policy.model.action_out_proj, "action_out_proj")
    print(f"[PASS] 4. AMP forward/backward & freeze check (loss={loss.item():.4f})")


def test_kv_cache_and_checkpoint_roundtrip(device: str):
    torch.manual_seed(2)
    policy = _make_test_policy(num_vlm_layers=4, chunk_size=10, causal_action_attn=True, device=device)
    policy.eval()
    vwe = policy.model.vlm_with_expert
    bsz, prefix_len, chunk_size = 2, 16, 10

    prefix_embs = torch.randn(bsz, prefix_len, vwe.vlm.config.text_config.hidden_size, device=device)
    prefix_pad = torch.ones(bsz, prefix_len, dtype=torch.bool, device=device)
    prefix_pad[0, 12:15] = False  # verify padding handling in cross-attn RoPE/masks
    prefix_att = torch.zeros(bsz, prefix_len, dtype=torch.bool, device=device)
    prefix_att[:, -1] = True

    x_t = torch.randn(bsz, chunk_size, policy.config.max_action_dim, device=device)
    timestep = torch.tensor([0.8, 0.3], device=device)

    with torch.no_grad():
        suffix_embs, suffix_pad, suffix_att = policy.model.embed_suffix(x_t, timestep)
        pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
        att_masks = torch.cat([prefix_att, suffix_att], dim=1)
        att_2d = make_att_2d_masks(pad_masks, att_masks)
        pos_ids = torch.cumsum(pad_masks, dim=1) - 1
        (_, s_out_uncached), _ = vwe.forward(
            attention_mask=att_2d,
            position_ids=pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )
        v_t_uncached = policy.model.action_out_proj(s_out_uncached[:, -chunk_size:].to(torch.float32))

        p_att_2d = make_att_2d_masks(prefix_pad, prefix_att)
        p_pos = torch.cumsum(prefix_pad, dim=1) - 1
        _, past_kv = vwe.forward(
            attention_mask=p_att_2d,
            position_ids=p_pos,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            fill_kv_cache=True,
        )
        v_t_cached = policy.model.denoise_step(prefix_pad, past_kv, x_t, timestep)

    max_diff = (v_t_uncached - v_t_cached).abs().max().item()
    assert max_diff < 1e-5, f"KV cache mismatch: max_diff={max_diff}"

    with tempfile.TemporaryDirectory() as tmpdir:
        policy.save_pretrained(tmpdir)
        loaded_cfg = PreTrainedConfig.from_pretrained(tmpdir)
        assert isinstance(loaded_cfg, SmolVLACrossConfig)
        assert loaded_cfg.attention_mode == "cross_attn"
        assert loaded_cfg.self_attn_every_n_layers == 2
        assert loaded_cfg.causal_action_attn is True
        loaded_cfg.device = device
        loaded_cls = get_policy_class(loaded_cfg.type)
        loaded_policy = loaded_cls.from_pretrained(tmpdir, config=loaded_cfg)
        loaded_policy.to(device)
        loaded_policy.eval()

        src_sd = policy.state_dict()
        dst_sd = loaded_policy.state_dict()
        assert set(src_sd.keys()) == set(dst_sd.keys())
        for k in src_sd:
            assert torch.equal(src_sd[k], dst_sd[k]), f"Checkpoint weight mismatch at {k}"

    print(f"[PASS] 5. KV cache consistency (max_diff={max_diff:.2e}) & checkpoint roundtrip")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running SmolVLA-Cross acceptance tests on device={device} ...")
    test_registration_and_baseline_preserved()
    test_alternating_arch_dispatch_and_shared_config(device=device)
    test_causal_action_mask_isolation(device=device)
    test_amp_forward_backward_and_freeze(device=device)
    test_kv_cache_and_checkpoint_roundtrip(device=device)
    print("\nALL SMOLVLA-CROSS ACCEPTANCE TESTS PASSED.")


if __name__ == "__main__":
    sys.exit(main())
