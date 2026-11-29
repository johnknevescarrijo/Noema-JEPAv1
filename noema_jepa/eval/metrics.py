"""Spectral rank, covariance spectrum, rollout horizon, and Watchdog diagnostics."""

from typing import Any, Dict, Optional
import torch
import torch.nn.functional as F


def _to_2d_float32(embeddings: torch.Tensor) -> torch.Tensor:
    if embeddings.ndim > 2:
        embeddings = embeddings.reshape(-1, embeddings.size(-1))
    elif embeddings.ndim == 1:
        embeddings = embeddings.unsqueeze(0)
    return embeddings.detach().float()


def compute_effective_rank(embeddings: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Computes the Effective Rank (Roy & Vetterli, 2007) of centered embeddings:
        erank(Z) = exp(-sum_i p_i * log(p_i)),
    where p_i = sigma_i / sum_j sigma_j over singular values sigma_i of Z_centered.
    """
    z = _to_2d_float32(embeddings)
    if z.size(0) <= 1:
        return 1.0
    z_c = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(z_c)
    total = s.sum()
    if float(total.item()) <= eps:
        return 1.0
    p = s / total
    p_active = p[p > eps]
    entropy = -(p_active * torch.log(p_active)).sum()
    return float(torch.exp(entropy).item())


def compute_covariance_spectrum(
    embeddings: torch.Tensor,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """
    Computes spectral diagnostics of the empirical covariance matrix in float32:
    effective_rank, rank_ratio, max_eig, min_eig, condition_number, and logdet_reg.
    """
    z = _to_2d_float32(embeddings)
    n, d = z.shape
    z_c = z - z.mean(dim=0, keepdim=True)
    denom = float(max(n - 1, 1))
    cov = (z_c.T @ z_c) / denom

    eigs = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    min_eig = float(eigs[0].item())
    max_eig = float(eigs[-1].item())
    condition_number = max_eig / max(min_eig, eps)

    eye_d = torch.eye(d, device=cov.device, dtype=torch.float32)
    _, logdet = torch.linalg.slogdet(cov + eps * eye_d)

    eff_rank = compute_effective_rank(z)
    max_rank = float(max(1, min(n, d)))
    return {
        "effective_rank": eff_rank,
        "rank_ratio": eff_rank / max_rank,
        "max_eig": max_eig,
        "min_eig": min_eig,
        "condition_number": condition_number,
        "logdet_reg": float(logdet.item()),
    }


@torch.no_grad()
def evaluate_rollout_horizons(
    model: Any,
    traj_in: torch.Tensor,
    traj_tgt: torch.Tensor,
    horizon: int,
    c_scene: Optional[torch.Tensor] = None,
    actions: Optional[torch.Tensor] = None,
    modulation_scale: float = 1.0,
) -> Dict[int, Dict[str, float]]:
    """
    Evaluates autoregressive multi-step slot rollout for horizons h = 1..H.

    Args:
        model: NoemaJEPA instance exposing `model.predictor.rollout_autoregressive`.
        traj_in: Initial slot state [B, K, D] at t=0.
        traj_tgt: Target slot trajectory [B, H_avail, K, D] for t=1..H_avail.
        horizon: Requested rollout horizon H.
        c_scene: Optional semantic context [B, D] or [B, H, D].
        actions: Optional action conditioning [B, action_dim] or [B, H, action_dim].
        modulation_scale: Active FiLM modulation scale.

    Returns:
        Mapping h -> {"l1": ..., "mse": ..., "cosine_sim": ...} for h = 1..min(horizon, H_avail).
    """
    h_avail = traj_tgt.size(1)
    steps = min(int(horizon), int(h_avail))
    if steps <= 0:
        return {}

    act_slice = actions[:, :steps] if (actions is not None and actions.ndim == 3) else actions
    c_slice = c_scene[:, :steps] if (c_scene is not None and c_scene.ndim == 3) else c_scene

    pred_rollout = model.predictor.rollout_autoregressive(
        init_slots=traj_in,
        num_steps=steps,
        actions=act_slice,
        c_scene=c_slice,
        modulation_scale=modulation_scale,
    )

    metrics: Dict[int, Dict[str, float]] = {}
    for step_idx in range(steps):
        pred_h = pred_rollout[:, step_idx]
        tgt_h = traj_tgt[:, step_idx]
        l1 = float(F.l1_loss(pred_h, tgt_h).item())
        mse = float(F.mse_loss(pred_h, tgt_h).item())
        cos = float(F.cosine_similarity(pred_h, tgt_h, dim=-1).mean().item())
        metrics[step_idx + 1] = {
            "l1": l1,
            "mse": mse,
            "cosine_sim": cos,
        }
    return metrics


def summarize_watchdog_history(watchdog: Any) -> Dict[str, Any]:
    """
    Aggregates VarianceWatchdog history counts by regime and tracks
    minimum and final modulation_scale / think_weight values.
    """
    counts = {
        "CRITICAL": 0,
        "WARNING": 0,
        "HEALTHY": 0,
        "STABLE": 0,
    }
    history = list(getattr(watchdog, "history", []))
    for rep in history:
        status = getattr(rep, "status", "STABLE")
        if status in counts:
            counts[status] += 1

    if history:
        scales = [float(rep.current_modulation_scale) for rep in history]
        thinks = [float(rep.current_think_weight) for rep in history]
        min_scale = min(scales)
        final_scale = scales[-1]
        min_think = min(thinks)
        final_think = thinks[-1]
    else:
        min_scale = float(getattr(watchdog, "current_modulation_scale", 1.0))
        final_scale = min_scale
        min_think = float(getattr(watchdog, "current_think_weight", 0.0))
        final_think = min_think

    return {
        "total_steps": int(getattr(watchdog, "step_count", len(history))),
        "status_counts": counts,
        "min_modulation_scale": min_scale,
        "final_modulation_scale": final_scale,
        "min_think_weight": min_think,
        "final_think_weight": final_think,
    }
