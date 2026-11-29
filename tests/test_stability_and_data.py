"""Stability, loss tensor-metrics, VLM safety, and collate tests for Noema-JEPA v2."""

from types import SimpleNamespace
import torch
import pytest

from noema_jepa.config import NoemaConfig
from noema_jepa.data.datasets import noema_collate_fn
from noema_jepa.losses.vicreg import NoemaWorldModelLoss
from noema_jepa.models.noema_jepa import ThinkJEPABridge
from noema_jepa.monitoring.variance_watchdog import VarianceWatchdog
from noema_jepa.think_branch.vllm_extractor import VLLMThinkExtractor


def _make_dummy_outputs(batch_size: int = 2, num_slots: int = 4, dim: int = 48):
    return {
        "pred_masked_slots": torch.randn(batch_size, 2, dim, requires_grad=True),
        "target_masked_slots": torch.randn(batch_size, 2, dim),
        "all_pred_slots": torch.randn(batch_size, num_slots, dim, requires_grad=True),
        "student_slots": torch.randn(batch_size, num_slots, dim),
        "pred_vicreg_proj": torch.randn(batch_size * 2, 64, requires_grad=True),
        "target_vicreg_proj": torch.randn(batch_size * 2, 64),
        "pred_think_proj": torch.randn(batch_size, dim, requires_grad=True),
        "c_scene": torch.randn(batch_size, dim),
    }


def test_loss_return_tensor_metrics_mode():
    cfg = NoemaConfig(embed_dim=48, slot_dim=48, vicreg_proj_dim=64)
    loss_fn = NoemaWorldModelLoss(cfg)
    outputs = _make_dummy_outputs()

    loss_t, metrics_t = loss_fn(outputs, return_tensor_metrics=True)
    assert isinstance(metrics_t["loss_total"], torch.Tensor)
    assert not metrics_t["loss_total"].requires_grad
    assert isinstance(metrics_t["vicreg_sim_loss"], torch.Tensor)
    assert isinstance(metrics_t["metric_raw_slot_intra_std"], torch.Tensor)
    loss_t.backward()

    loss_f, metrics_f = loss_fn(_make_dummy_outputs(), return_tensor_metrics=False)
    assert isinstance(metrics_f["loss_total"], float)
    assert isinstance(metrics_f["vicreg_sim_loss"], float)
    assert torch.isfinite(loss_f)


def test_variance_watchdog_damps_on_collapse_and_bounds_history():
    cfg = NoemaConfig(watchdog_std_threshold=0.05, watchdog_decay_rate=0.8)
    watchdog = VarianceWatchdog(cfg, max_history=3)

    for _ in range(5):
        report = watchdog.step({"metric_raw_slot_intra_std": 0.01, "metric_raw_slot_batch_std": 0.01})

    assert report.status == "CRITICAL"
    assert len(watchdog.history) == 3
    assert watchdog.get_modulation_scale() < 1.0


def test_variance_watchdog_critical_damps_stronger_than_warning():
    cfg = NoemaConfig(
        watchdog_std_threshold=0.10,
        watchdog_decay_rate=0.8,
        initial_film_modulation_scale=1.0,
        min_film_modulation_scale=0.05,
        think_loss_weight=0.1,
    )
    wd_critical = VarianceWatchdog(cfg)
    wd_warning = VarianceWatchdog(cfg)

    # CRITICAL: std < 0.5 * threshold (= 0.05) -> rate = decay_rate ** 1.5
    rep_crit = wd_critical.step({"metric_raw_slot_intra_std": 0.02, "metric_raw_slot_batch_std": 0.20})
    # WARNING: 0.5 * threshold <= std < threshold -> rate = decay_rate
    rep_warn = wd_warning.step({"metric_raw_slot_intra_std": 0.07, "metric_raw_slot_batch_std": 0.20})

    expected_crit_rate = 0.8 ** 1.5
    expected_warn_rate = 0.8

    assert rep_crit.status == "CRITICAL"
    assert rep_warn.status == "WARNING"
    assert rep_crit.current_modulation_scale == pytest.approx(1.0 * expected_crit_rate)
    assert rep_crit.current_think_weight == pytest.approx(0.1 * expected_crit_rate)
    assert rep_warn.current_modulation_scale == pytest.approx(1.0 * expected_warn_rate)
    assert rep_warn.current_think_weight == pytest.approx(0.1 * expected_warn_rate)
    assert rep_crit.current_modulation_scale < rep_warn.current_modulation_scale
    assert rep_crit.current_think_weight < rep_warn.current_think_weight


def test_collate_fn_partial_think_mask_and_bridge_fallback():
    batch = [
        {"images": torch.randn(3, 32, 32), "think_embeddings": torch.ones(64), "sample_id": "a"},
        {"images": torch.randn(3, 32, 32), "think_embeddings": None, "sample_id": "b"},
    ]
    collated = noema_collate_fn(batch)
    assert collated["think_embeddings"] is not None
    assert collated["think_embeddings"].shape == (2, 64)
    assert collated["has_think_mask"].tolist() == [True, False]

    bridge = ThinkJEPABridge(vlm_dim=64, embed_dim=32)
    with torch.no_grad():
        bridge.fallback_context.fill_(2.0)
        c_mixed = bridge(
            collated["think_embeddings"],
            batch_size=2,
            has_think_mask=collated["has_think_mask"],
        )
        c_fb_only = bridge(None, batch_size=1)
    assert torch.allclose(c_mixed[1], c_fb_only[0], atol=1e-5)


def test_vllm_extractor_multimodal_and_no_random_cache_poisoning(tmp_path):
    cfg = NoemaConfig(vlm_dim=32, cache_dir=str(tmp_path))
    extractor = VLLMThinkExtractor(cfg, cache_dir=str(tmp_path), force_mock=True)

    imgs = [torch.zeros(3, 16, 16), torch.ones(3, 16, 16)]
    embs = extractor.extract_and_cache(["id1", "id2"], ["prompt", "prompt"], images=imgs)
    assert embs.shape == (2, 32)
    assert not torch.allclose(embs[0], embs[1])
    assert extractor.cache.count() == 2

    # Simulate real vLLM engine returning invalid output without embedding
    class _BrokenLLM:
        def encode(self, inputs):
            return [SimpleNamespace(outputs=SimpleNamespace(embedding=None)) for _ in inputs]

    extractor.is_mock = False
    extractor.llm = _BrokenLLM()
    with pytest.raises(RuntimeError, match="Refusing to poison DiskEmbeddingCache"):
        extractor.extract_and_cache(["id_bad"], ["broken prompt"], images=[torch.zeros(3, 16, 16)])
    assert not extractor.cache.has("id_bad")
