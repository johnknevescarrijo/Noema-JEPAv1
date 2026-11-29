"""Evaluation and spectral diagnostics for Noema-JEPA v2."""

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
]
