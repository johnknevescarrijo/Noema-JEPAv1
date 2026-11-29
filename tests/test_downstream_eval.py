"""Tests for slot attention extraction, FG-ARI/mIoU, linear probing, and visualization."""

import torch
import pytest

from noema_jepa.config import NoemaConfig
from noema_jepa.eval.downstream import (
    LinearProbeEvaluator,
    compute_fg_ari,
    compute_miou,
    generate_synthetic_segmented_clips,
    save_slot_attention_visualization,
    slot_attn_to_masks,
)
from noema_jepa.models.encoder import SlotAttention
from noema_jepa.models.noema_jepa import NoemaJEPA


def test_slot_attention_return_attn_image_and_video():
    sa = SlotAttention(num_slots=4, slot_dim=32, in_features=32, iters=2, hidden_dim=64)
    feats_img = torch.randn(2, 16, 32)
    slots_default = sa(feats_img)
    assert isinstance(slots_default, torch.Tensor)

    slots_img, attn_img = sa(feats_img, return_attn=True)
    assert slots_img.shape == (2, 4, 32)
    assert attn_img.shape == (2, 4, 16)
    assert torch.allclose(attn_img.sum(dim=1), torch.ones(2, 16), atol=1e-5)

    feats_vid = torch.randn(2, 3, 16, 32)
    traj_def, cons_def = sa.forward_video(feats_vid)
    assert traj_def.shape == (2, 3, 4, 32)
    assert cons_def.shape == (2, 4, 32)

    traj_vid, cons_vid, attn_vid = sa.forward_video(feats_vid, return_attn=True)
    assert traj_vid.shape == (2, 3, 4, 32)
    assert cons_vid.shape == (2, 4, 32)
    assert attn_vid.shape == (2, 3, 4, 16)
    assert torch.allclose(attn_vid.sum(dim=2), torch.ones(2, 3, 16), atol=1e-5)


def test_noema_jepa_forward_return_attn():
    cfg = NoemaConfig(
        img_size=64,
        patch_size=16,
        embed_dim=32,
        encoder_depth=1,
        encoder_heads=4,
        num_slots=4,
        slot_dim=32,
        slot_hidden_dim=64,
        predictor_depth=1,
        predictor_heads=4,
        num_masked_slots=2,
        vicreg_proj_dim=64,
        vlm_dim=32,
    )
    model = NoemaJEPA(cfg)
    out_img = model(torch.randn(2, 3, 64, 64), return_attn=True)
    assert "slot_attention_maps" in out_img
    assert out_img["slot_attention_maps"].shape == (2, 4, 16)

    out_vid = model(torch.randn(2, 3, 3, 64, 64), return_attn=True)
    assert "slot_attention_maps" in out_vid
    assert out_vid["slot_attention_maps"].shape == (2, 3, 4, 16)


def test_fg_ari_and_miou_invariance_and_collapse():
    true_m = torch.zeros(1, 16, 16, dtype=torch.long)
    true_m[0, 2:6, 2:6] = 1
    true_m[0, 10:14, 10:14] = 2

    # Exact match
    assert compute_fg_ari(true_m, true_m) == pytest.approx(1.0)
    assert compute_miou(true_m, true_m) == pytest.approx(1.0)

    # Arbitrary permutation of slot IDs
    perm = torch.zeros_like(true_m)
    perm[true_m == 1] = 3
    perm[true_m == 2] = 0
    assert compute_fg_ari(perm, true_m) == pytest.approx(1.0)
    assert compute_miou(perm, true_m) == pytest.approx(1.0)

    # Collapsed to a single slot
    collapsed = torch.ones_like(true_m)
    assert compute_fg_ari(collapsed, true_m) < 1.0
    assert compute_miou(collapsed, true_m) < 1.0


def test_slot_attn_to_masks_3d_and_4d():
    attn_3d = torch.softmax(torch.randn(2, 4, 16), dim=1)
    up_3d = slot_attn_to_masks(attn_3d, (64, 64))
    assert up_3d.shape == (2, 4, 64, 64)

    attn_4d = torch.softmax(torch.randn(2, 3, 4, 16), dim=2)
    up_4d = slot_attn_to_masks(attn_4d, (64, 64))
    assert up_4d.shape == (2, 3, 4, 64, 64)


def test_linear_probe_evaluator_separable_features():
    torch.manual_seed(0)
    n_per_cls = 20
    c0 = torch.randn(n_per_cls, 4, 16) * 0.1 + torch.tensor([3.0] + [0.0] * 15)
    c1 = torch.randn(n_per_cls, 4, 16) * 0.1 + torch.tensor([0.0, 3.0] + [0.0] * 14)
    c2 = torch.randn(n_per_cls, 4, 16) * 0.1 + torch.tensor([0.0, 0.0, 3.0] + [0.0] * 13)
    x = torch.cat([c0, c1, c2], dim=0)
    y = torch.cat([torch.zeros(n_per_cls), torch.ones(n_per_cls), torch.full((n_per_cls,), 2)]).long()

    perm = torch.randperm(x.size(0))
    x, y = x[perm], y[perm]
    probe = LinearProbeEvaluator(num_classes=3, pooling="mean", lr=0.1, epochs=120)
    res = probe.fit_and_evaluate(x[:45], y[:45], x[45:], y[45:])
    assert res["accuracy"] > 0.90
    assert res["macro_f1"] > 0.90


def test_save_slot_attention_visualization(tmp_path):
    clip = generate_synthetic_segmented_clips(num_samples=1, num_frames=3, image_size=32, seed=1)
    frames = clip["images"][0]
    masks = torch.softmax(torch.randn(3, 4, 32, 32), dim=1)
    out_png = tmp_path / "slots.png"
    saved = save_slot_attention_visualization(frames, masks, out_png)
    assert saved.exists()
    assert saved.stat().st_size > 0
    assert saved.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
