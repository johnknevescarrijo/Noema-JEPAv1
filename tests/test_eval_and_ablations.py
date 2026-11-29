"""Tests for spectral/rollout evaluation metrics and the ablation suite."""

import torch
import pytest

from noema_jepa.config import NoemaConfig
from noema_jepa.eval.metrics import (
    compute_covariance_spectrum,
    compute_effective_rank,
    evaluate_rollout_horizons,
    summarize_watchdog_history,
)
from noema_jepa.models.noema_jepa import NoemaJEPA
from noema_jepa.monitoring.variance_watchdog import VarianceWatchdog
from scripts.run_ablations import format_ablation_markdown, run_ablation_suite


def test_effective_rank_collapsed_vs_isotropic():
    # Rank-1 matrix: all rows proportional to a single direction
    base = torch.randn(1, 16)
    coeffs = torch.arange(1, 33, dtype=torch.float32).unsqueeze(1)
    rank1 = coeffs @ base
    erank_collapsed = compute_effective_rank(rank1)
    assert erank_collapsed == pytest.approx(1.0, abs=1e-3)

    # Isotropic orthogonal matrix: effective rank approaches min(N, D) = 16
    eye_iso = torch.eye(16, dtype=torch.float32)
    # Centering 16 orthogonal basis vectors yields 15 equal singular values
    erank_iso = compute_effective_rank(eye_iso)
    assert erank_iso > 14.0
    assert erank_iso <= 16.0


def test_covariance_spectrum_fields_and_bounds():
    z = torch.randn(24, 12)
    spec = compute_covariance_spectrum(z)
    assert set(spec.keys()) == {
        "effective_rank",
        "rank_ratio",
        "max_eig",
        "min_eig",
        "condition_number",
        "logdet_reg",
    }
    assert 1.0 <= spec["effective_rank"] <= 12.0
    assert 0.0 < spec["rank_ratio"] <= 1.0
    assert spec["max_eig"] >= spec["min_eig"] >= 0.0
    assert spec["condition_number"] >= 1.0
    assert torch.isfinite(torch.tensor(spec["logdet_reg"]))


def test_evaluate_rollout_horizons_and_watchdog_summary():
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
    traj_in = torch.randn(2, 4, 32)
    traj_tgt = torch.randn(2, 3, 4, 32)
    res = evaluate_rollout_horizons(model, traj_in, traj_tgt, horizon=3)
    assert list(res.keys()) == [1, 2, 3]
    for h in (1, 2, 3):
        assert res[h]["l1"] >= 0.0
        assert res[h]["mse"] >= 0.0
        assert -1.0 - 1e-5 <= res[h]["cosine_sim"] <= 1.0 + 1e-5

    wd = VarianceWatchdog(cfg)
    wd.step({"metric_raw_slot_intra_std": 0.01, "metric_raw_slot_batch_std": 0.2})
    wd.step({"metric_raw_slot_intra_std": 0.20, "metric_raw_slot_batch_std": 0.2})
    summary = summarize_watchdog_history(wd)
    assert summary["total_steps"] == 2
    assert summary["status_counts"]["CRITICAL"] == 1
    assert summary["status_counts"]["HEALTHY"] == 1
    assert summary["min_modulation_scale"] < 1.0


def test_run_ablation_suite_smoke():
    report = run_ablation_suite(
        dataset="synthetic",
        variants=["baseline", "full_v2"],
        steps=2,
        eval_batches=1,
        quick=True,
        device="cpu",
        seed=7,
    )
    assert list(report["variants"].keys()) == ["baseline", "full_v2"]
    assert report["variants"]["baseline"]["fsq_usage"] == 0.0
    assert report["variants"]["full_v2"]["fsq_perplexity"] >= 1.0
    md = format_ablation_markdown(report)
    assert "| `baseline` |" in md
    assert "| `full_v2` |" in md
