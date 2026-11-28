"""Core mathematical and architectural tests for Noema-JEPA v2."""

import torch
import pytest

from noema_jepa.config import NoemaConfig
from noema_jepa.models.film import ZeroInitResidualFiLM
from noema_jepa.models.predictor import CJEPAObjectPredictor
from noema_jepa.models.quantizer import FSQSlotQuantizer
from noema_jepa.models.noema_jepa import NoemaJEPA
from noema_jepa.losses.vicreg import NoemaWorldModelLoss


def test_parameter_budget_within_window():
    cfg = NoemaConfig()
    model = NoemaJEPA(cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 14_500_000 <= trainable <= 15_500_000, f"Unexpected param count: {trainable}"


def test_film_dtype_and_apply_cond_dropout_flag():
    film = ZeroInitResidualFiLM(embed_dim=32, cond_dim=32, cond_dropout=0.5).to(torch.bfloat16)
    film.train()
    h = torch.randn(4, 6, 32, dtype=torch.bfloat16)
    c = torch.randn(4, 32, dtype=torch.bfloat16)

    out_no_drop = film(h, c_scene=c, modulation_scale=1.0, apply_cond_dropout=False)
    assert out_no_drop.dtype == torch.bfloat16
    assert out_no_drop.shape == h.shape

    out_with_drop = film(h, c_scene=c, modulation_scale=1.0, apply_cond_dropout=True)
    assert out_with_drop.dtype == torch.bfloat16
    assert out_with_drop.shape == h.shape


def test_cjepa_block_no_duplicate_norm2_and_batch_cfg_dropout():
    pred = CJEPAObjectPredictor(embed_dim=48, depth=3, num_heads=4, max_slots=8, cond_dropout=0.5)
    for blk in pred.blocks:
        assert not hasattr(blk, "norm2"), "Duplicate LayerNorm norm2 should be removed"

    pred.eval()
    slots = torch.randn(2, 5, 48)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    mask[:, :2] = True
    c = torch.randn(2, 48)
    pred_masked, full_slots = pred(slots, mask, c_scene=c, num_masked=2)
    assert pred_masked.shape == (2, 2, 48)
    assert full_slots.shape == (2, 5, 48)


def test_vectorized_forward_temporal_matches_step_by_step():
    torch.manual_seed(0)
    pred = CJEPAObjectPredictor(embed_dim=48, depth=2, num_heads=4, max_slots=8, action_dim=8, cond_dropout=0.0)
    pred.eval()

    slots_seq = torch.randn(2, 4, 5, 48)
    actions = torch.randn(2, 4, 8)
    c_scene = torch.randn(2, 4, 48)

    with torch.no_grad():
        vec_out = pred.forward_temporal(slots_seq, actions=actions, c_scene=c_scene[:, :-1])
        step_outs = torch.stack(
            [
                pred.predict_next_step(slots_seq[:, t], action=actions[:, t], c_scene=c_scene[:, t])
                for t in range(3)
            ],
            dim=1,
        )

    assert vec_out.shape == (2, 3, 5, 48)
    assert torch.allclose(vec_out, step_outs, atol=1e-5, rtol=1e-4)


def test_rollout_autoregressive_and_multistep_loss():
    cfg = NoemaConfig(
        img_size=64,
        patch_size=16,
        embed_dim=48,
        encoder_depth=2,
        encoder_heads=4,
        slot_dim=48,
        slot_hidden_dim=96,
        num_slots=4,
        num_masked_slots=2,
        predictor_depth=2,
        predictor_heads=4,
        vlm_dim=64,
        vicreg_proj_dim=64,
        temporal_rollout_steps=3,
        rollout_discount=0.8,
    )
    model = NoemaJEPA(cfg)
    loss_fn = NoemaWorldModelLoss(cfg)

    videos = torch.randn(2, 4, 3, 64, 64)
    outputs = model(videos)
    assert "pred_rollout_slots" in outputs
    assert outputs["pred_rollout_slots"].shape == (2, 3, 4, 48)

    loss, metrics = loss_fn(outputs)
    assert torch.isfinite(loss)
    assert metrics["loss_temporal"] > 0.0


def test_fsq_quantizer_gpu_bincount_metrics():
    fsq = FSQSlotQuantizer(dim=48, levels=(8, 5, 5, 5), residual_weight=0.15)
    slots = torch.randn(4, 8, 48)
    out, metrics = fsq(slots)
    assert out.shape == slots.shape
    assert 0.0 < metrics["fsq_codebook_usage"].item() <= 1.0
    assert metrics["fsq_perplexity"].item() >= 1.0
