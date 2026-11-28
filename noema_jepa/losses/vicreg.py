"""
VICReg and Noema World Model Loss functions.

Engineered with fp32 stabilization for Google Colab AMP (fp16 on T4 / bf16 on L4/A100).
Decouples:
1. Object prediction loss (Smooth L1 / MSE)
2. VICReg regularization (Invariance, Variance hinge, Covariance decorrelation)
3. Intra-scene object variance penalty (anti-FiLM collapse)
4. ThinkJEPA semantic alignment (Cosine / InfoNCE)
"""

import math
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from noema_jepa.config import NoemaConfig


def off_diagonal(x: torch.Tensor) -> torch.Tensor:
    """Extracts off-diagonal elements of a 2D square matrix."""
    n, m = x.shape
    assert n == m, "Matrix must be square"
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def _to_metric(val: torch.Tensor, return_tensor_metrics: bool):
    """Return detached tensor on-device or Python float depending on sync preference."""
    return val.detach() if return_tensor_metrics else val.item()


class VICRegLoss(nn.Module):
    """
    Standard Variance-Invariance-Covariance Regularization loss (Bardes et al., 2022).
    Critical Colab Optimization:
    Always computes Variance and Covariance in float32 to prevent fp16 underflows/NaNs.
    """

    def __init__(
        self,
        sim_coeff: float = 1.0,
        var_coeff: float = 1.0,
        cov_coeff: float = 0.04,
        gamma: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.sim_coeff = sim_coeff
        self.var_coeff = var_coeff
        self.cov_coeff = cov_coeff
        self.gamma = gamma
        self.eps = eps

    def forward(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
        return_tensor_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Args:
            z_pred: Projected latents from predicted slots [N_samples, D].
            z_target: Projected latents from target slots [N_samples, D].

        Returns:
            Tuple of (total_vicreg_loss, metrics_dict).
        """
        # 1. Invariance (MSE loss)
        sim_loss = F.mse_loss(z_pred, z_target)

        # 2. Force float32 precision for Variance & Covariance to protect against AMP fp16 underflow
        z_pred_f32 = z_pred.float()
        z_target_f32 = z_target.float()
        N, D = z_pred_f32.shape

        # Batch variance (hinge loss: force std >= gamma)
        # unbiased=False prevents NaN and degrees of freedom warnings when N=1
        std_pred = torch.sqrt(z_pred_f32.var(dim=0, unbiased=False) + self.eps)
        std_target = torch.sqrt(z_target_f32.var(dim=0, unbiased=False) + self.eps)

        var_loss = (
            torch.mean(F.relu(self.gamma - std_pred))
            + torch.mean(F.relu(self.gamma - std_target))
        ) / 2.0

        # Batch covariance (force off-diagonal decorrelation)
        z_pred_centered = z_pred_f32 - z_pred_f32.mean(dim=0)
        z_target_centered = z_target_f32 - z_target_f32.mean(dim=0)

        cov_pred = (z_pred_centered.T @ z_pred_centered) / max(N - 1, 1)
        cov_target = (z_target_centered.T @ z_target_centered) / max(N - 1, 1)

        cov_loss = (
            off_diagonal(cov_pred).pow(2).sum() / D
            + off_diagonal(cov_target).pow(2).sum() / D
        )

        total_vicreg = (
            self.sim_coeff * sim_loss
            + self.var_coeff * var_loss
            + self.cov_coeff * cov_loss
        )

        metrics = {
            "vicreg_sim_loss": _to_metric(sim_loss, return_tensor_metrics),
            "vicreg_var_loss": _to_metric(var_loss, return_tensor_metrics),
            "vicreg_cov_loss": _to_metric(cov_loss, return_tensor_metrics),
            "vicreg_std_pred": _to_metric(std_pred.mean(), return_tensor_metrics),
            "vicreg_std_target": _to_metric(std_target.mean(), return_tensor_metrics),
        }

        return total_vicreg, metrics


class SIGRegLoss(nn.Module):
    """
    Spectral Invariance & Log-Determinant Covariance Regularizer (SIGReg).

    Uses a bounded, scale-invariant dual Gram formulation in float32:
    - Normalizes centered samples to unit L2 norm so the trace of the Gram matrix is <= 1.
    - Evaluates slogdet(I_m + alpha * M) in O(min(N, D)^3) where m = min(N, D).
    - By Jensen's inequality, logdet(I_m + alpha * M) <= m * log(1 + alpha / m),
      yielding a strictly non-negative spectral penalty >= 0.0 that is 0.0 iff isotropic.
    """

    def __init__(self, eps: float = 1e-4) -> None:
        super().__init__()
        self.eps = eps

    def _compute_single(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_f32 = z.float()
        N, D = z_f32.shape
        if N <= 1:
            zero_t = torch.tensor(0.0, device=z.device, dtype=torch.float32)
            return zero_t, zero_t

        z_c = z_f32 - z_f32.mean(dim=0, keepdim=True)
        z_u = F.normalize(z_c, p=2, dim=-1, eps=1e-6)

        if N <= D:
            M = (z_u @ z_u.T) / float(N)
        else:
            M = (z_u.T @ z_u) / float(N)
        m = M.size(0)

        alpha = float(m) / max(self.eps, 0.05)
        eye_m = torch.eye(m, device=z.device, dtype=torch.float32)
        _, logdet = torch.linalg.slogdet(eye_m + alpha * M)
        max_logdet = float(m) * math.log(1.0 + alpha / float(m))
        spectral_penalty = ((max_logdet - logdet) / float(m)).clamp(min=0.0)

        # Scale-invariant off-diagonal decorrelation over normalized correlation matrix
        cov_d = (z_u.T @ z_u) / float(N) + 1e-4 * torch.eye(D, device=z.device, dtype=torch.float32)
        diag = torch.diagonal(cov_d)
        norm_factor = torch.sqrt(diag.unsqueeze(1) * diag.unsqueeze(0) + 1e-8)
        corr = cov_d / norm_factor
        decorr_penalty = off_diagonal(corr).pow(2).mean().clamp(min=0.0)

        total = spectral_penalty + decorr_penalty
        return total, spectral_penalty

    def forward(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
        return_tensor_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        loss_p, spec_p = self._compute_single(z_pred)
        loss_t, spec_t = self._compute_single(z_target)
        sigreg_total = (loss_p + loss_t) / 2.0
        metrics = {
            "sigreg_loss": _to_metric(sigreg_total, return_tensor_metrics),
            "sigreg_spectral_penalty": _to_metric((spec_p + spec_t) / 2.0, return_tensor_metrics),
        }
        return sigreg_total, metrics


class NoemaWorldModelLoss(nn.Module):
    """
    Unified Loss for Noema-JEPA v2:
    L_total = lambda_pred * L_pred (Smooth L1 + Cosine Sim)
            + lambda_vicreg * L_vicreg
            + lambda_sigreg * L_sigreg
            + lambda_temporal * L_temporal_pred (for video multi-step rollout)
            + lambda_intra * L_intra_var
            + lambda_think * L_think_aux
    """

    def __init__(self, config: Optional[NoemaConfig] = None) -> None:
        super().__init__()
        self.config = config or NoemaConfig()
        cfg = self.config

        self.vicreg = VICRegLoss(
            sim_coeff=cfg.sim_loss_weight,
            var_coeff=cfg.var_loss_weight,
            cov_coeff=cfg.cov_loss_weight,
            gamma=cfg.gamma_target,
        )

        self.sigreg = SIGRegLoss(eps=1e-4)

        self.pred_loss_weight = cfg.pred_loss_weight
        self.intra_var_loss_weight = cfg.intra_var_loss_weight
        self.min_intra_std = cfg.min_intra_std
        self.think_loss_weight = cfg.think_loss_weight

        self.use_sigreg_loss = getattr(cfg, "use_sigreg_loss", True)
        self.lambda_sigreg = getattr(cfg, "lambda_sigreg", 0.1)
        self.temporal_loss_weight = getattr(cfg, "temporal_loss_weight", 1.0)
        self.rollout_discount = getattr(cfg, "rollout_discount", 0.8)

    def update_think_loss_weight(self, new_weight: float) -> None:
        """Allows VarianceWatchdog to dynamically adapt ThinkJEPA influence."""
        self.think_loss_weight = float(new_weight)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        return_tensor_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Calculates all loss components from NoemaJEPA forward pass outputs.

        Args:
            outputs: Dictionary returned by NoemaJEPA.forward().

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        pred_masked = outputs["pred_masked_slots"]      # [B, M, D]
        target_masked = outputs["target_masked_slots"]  # [B, M, D]
        all_pred_slots = outputs["all_pred_slots"]      # [B, S, D]
        pred_vicreg = outputs["pred_vicreg_proj"]       # [B*M, proj_dim]
        target_vicreg = outputs["target_vicreg_proj"]   # [B*M, proj_dim]
        pred_think_proj = outputs["pred_think_proj"]   # [B, D]
        c_scene = outputs["c_scene"]                   # [B, D]

        # 1. Masked slot prediction loss: Smooth L1 + Cosine Alignment
        # Combining geometric distance with directional alignment dramatically boosts Cosine Sim
        l1_loss = F.smooth_l1_loss(pred_masked, target_masked.detach())
        cos_sim_slots = F.cosine_similarity(pred_masked, target_masked.detach(), dim=-1).mean()
        pred_loss = l1_loss + (1.0 - cos_sim_slots)

        # 2. VICReg loss
        vicreg_total, vicreg_metrics = self.vicreg(
            pred_vicreg, target_vicreg, return_tensor_metrics=return_tensor_metrics
        )

        # 3. SIGReg Spectral Invariance & Log-Det Regularization
        if self.use_sigreg_loss:
            sigreg_total, sigreg_metrics = self.sigreg(
                pred_vicreg, target_vicreg, return_tensor_metrics=return_tensor_metrics
            )
        else:
            sigreg_total = torch.tensor(0.0, device=pred_masked.device)
            sigreg_metrics = {"sigreg_loss": 0.0}

        # 4. Multi-Step Temporal Rollout Prediction Loss (SAVi-style video tracking)
        loss_temporal = torch.tensor(0.0, device=pred_masked.device)
        temporal_cos_sim_t: Any = 1.0
        if "pred_next_slots" in outputs and "target_next_slots" in outputs:
            pred_next = outputs["pred_next_slots"]
            target_next = outputs["target_next_slots"]
            temp_l1 = F.smooth_l1_loss(pred_next, target_next.detach())
            temp_cos = F.cosine_similarity(pred_next, target_next.detach(), dim=-1).mean()
            loss_temporal = temp_l1 + (1.0 - temp_cos)
            temporal_cos_sim_t = _to_metric(temp_cos, return_tensor_metrics)

        if "pred_rollout_slots" in outputs and "target_rollout_slots" in outputs:
            pred_rollout = outputs["pred_rollout_slots"]      # [B, H, S, D]
            target_rollout = outputs["target_rollout_slots"].detach()
            H = pred_rollout.size(1)
            if H > 0:
                discounts = torch.tensor(
                    [self.rollout_discount ** h for h in range(H)],
                    device=pred_rollout.device,
                    dtype=pred_rollout.dtype,
                )
                discounts = discounts / discounts.sum()
                step_l1 = F.smooth_l1_loss(pred_rollout, target_rollout, reduction="none").mean(dim=(0, 2, 3))
                step_cos = F.cosine_similarity(pred_rollout, target_rollout, dim=-1).mean(dim=(0, 2))
                rollout_loss = torch.sum(discounts * (step_l1 + (1.0 - step_cos)))
                loss_temporal = loss_temporal + rollout_loss

        # 5. Intra-scene variance penalty
        # Protects against FiLM flattening all object slots within a scene to the same representation
        slots_f32 = all_pred_slots.float()  # [B, S, D]
        intra_var = slots_f32.var(dim=1, unbiased=False) + 1e-4
        intra_std = torch.sqrt(intra_var).mean(dim=-1)  # [B]
        mean_intra_std = intra_std.mean()
        intra_scene_loss = torch.mean(F.relu(self.min_intra_std - intra_std))

        # 5.5 Raw student slot dispersion metrics (prior to projector/pos-embed)
        raw_slot_metrics: Dict[str, Any] = {}
        if "student_slots" in outputs:
            raw_slots_f32 = outputs["student_slots"].detach().float()
            raw_intra_var = raw_slots_f32.var(dim=1, unbiased=False) + 1e-4
            raw_intra_std = torch.sqrt(raw_intra_var).mean()
            raw_batch_flat = raw_slots_f32.reshape(-1, raw_slots_f32.size(-1))
            raw_batch_std = torch.sqrt(raw_batch_flat.var(dim=0, unbiased=False) + 1e-4).mean()
            raw_slot_metrics["metric_raw_slot_intra_std"] = _to_metric(raw_intra_std, return_tensor_metrics)
            raw_slot_metrics["metric_raw_slot_batch_std"] = _to_metric(raw_batch_std, return_tensor_metrics)

        # 6. ThinkJEPA semantic alignment auxiliary loss (Cosine similarity)
        cos_sim = F.cosine_similarity(pred_think_proj, c_scene.detach(), dim=-1)
        think_aux_loss = torch.mean(1.0 - cos_sim)

        # 7. Total composite loss
        total_loss = (
            self.pred_loss_weight * pred_loss
            + vicreg_total
            + (self.lambda_sigreg * sigreg_total if self.use_sigreg_loss else 0.0)
            + self.temporal_loss_weight * loss_temporal
            + self.intra_var_loss_weight * intra_scene_loss
            + self.think_loss_weight * think_aux_loss
        )

        metrics: Dict[str, Any] = {
            "loss_total": _to_metric(total_loss, return_tensor_metrics),
            "loss": _to_metric(total_loss, return_tensor_metrics),
            "loss_pred": _to_metric(pred_loss, return_tensor_metrics),
            "pred_loss": _to_metric(pred_loss, return_tensor_metrics),
            "loss_smooth_l1": _to_metric(l1_loss, return_tensor_metrics),
            "cosine_sim_pred_target": _to_metric(cos_sim_slots, return_tensor_metrics),
            "pred_cosine_sim": _to_metric(cos_sim_slots, return_tensor_metrics),
            "loss_vicreg": _to_metric(vicreg_total, return_tensor_metrics),
            "vicreg_loss": _to_metric(vicreg_total, return_tensor_metrics),
            "loss_sigreg": _to_metric(sigreg_total, return_tensor_metrics) if isinstance(sigreg_total, torch.Tensor) else float(sigreg_total),
            "loss_temporal": _to_metric(loss_temporal, return_tensor_metrics),
            "temporal_cos_sim": temporal_cos_sim_t,
            "loss_intra_scene": _to_metric(intra_scene_loss, return_tensor_metrics),
            "loss_think_aux": _to_metric(think_aux_loss, return_tensor_metrics),
            "metric_intra_scene_std": _to_metric(mean_intra_std, return_tensor_metrics),
            "intra_std": _to_metric(mean_intra_std, return_tensor_metrics),
            "active_think_loss_weight": self.think_loss_weight,
            **vicreg_metrics,
            **sigreg_metrics,
            **raw_slot_metrics,
        }

        if "fsq_perplexity" in outputs:
            val = outputs["fsq_perplexity"]
            if return_tensor_metrics:
                metrics["fsq_perplexity"] = val.detach() if isinstance(val, torch.Tensor) else float(val)
            else:
                metrics["fsq_perplexity"] = val.item() if isinstance(val, torch.Tensor) else float(val)
        if "fsq_codebook_usage" in outputs:
            val = outputs["fsq_codebook_usage"]
            if return_tensor_metrics:
                metrics["fsq_codebook_usage"] = val.detach() if isinstance(val, torch.Tensor) else float(val)
            else:
                metrics["fsq_codebook_usage"] = val.item() if isinstance(val, torch.Tensor) else float(val)

        return total_loss, metrics

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        return_tensor_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Alias for forward pass to satisfy explicit compute_loss calls."""
        return self.forward(outputs, return_tensor_metrics=return_tensor_metrics)


def compute_loss(
    outputs: Dict[str, torch.Tensor],
    config: Optional[NoemaConfig] = None,
    loss_fn: Optional[NoemaWorldModelLoss] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Standalone functional interface for computing Noema-JEPA world model loss.
    Compatible with both 4D [B, C, H, W] images and 5D [B, T, C, H, W] video clips.
    """
    if loss_fn is None:
        cfg = config or NoemaConfig()
        device = outputs["pred_masked_slots"].device
        loss_fn = NoemaWorldModelLoss(cfg).to(device)
    return loss_fn(outputs)

