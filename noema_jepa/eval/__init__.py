"""Evaluation, spectral, and downstream diagnostics for Noema-JEPA v2."""

from noema_jepa.eval.downstream import (
    LinearProbeEvaluator,
    compute_fg_ari,
    compute_miou,
    generate_synthetic_segmented_clips,
    save_slot_attention_visualization,
    slot_attn_to_masks,
)
from noema_jepa.eval.metrics import (
    compute_covariance_spectrum,
    compute_effective_rank,
    evaluate_rollout_horizons,
    summarize_watchdog_history,
)

__all__ = [
    "compute_effective_rank",
    "compute_covariance_spectrum",
    "evaluate_rollout_horizons",
    "summarize_watchdog_history",
    "compute_fg_ari",
    "compute_miou",
    "slot_attn_to_masks",
    "generate_synthetic_segmented_clips",
    "LinearProbeEvaluator",
    "save_slot_attention_visualization",
]
