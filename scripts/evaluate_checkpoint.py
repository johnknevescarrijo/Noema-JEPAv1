#!/usr/bin/env python3
"""
Evaluation and Inference Script for Trained Noema-JEPA v1 Checkpoints.

Usage:
    python3 scripts/evaluate_checkpoint.py
    python3 scripts/evaluate_checkpoint.py --checkpoint checkpoints/noema_jepa_video_best.pt --dataset clevrer_kubric --batches 10
"""

import sys
import dataclasses
import argparse
from pathlib import Path
from typing import Dict, List
import torch
import torch.nn.functional as F

# Ensure package root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from noema_jepa.config import NoemaConfig
from noema_jepa.models.noema_jepa import NoemaJEPA
from noema_jepa.losses.vicreg import NoemaWorldModelLoss
from noema_jepa.data.datasets import build_noema_dataloader


def compute_fg_ari(pred_masks: torch.Tensor, true_masks: torch.Tensor) -> float:
    """
    Computes Foreground Adjusted Rand Index (FG-ARI) for object discovery evaluation.

    Args:
        pred_masks: Predicted slot assignment IDs [B, H, W] / [H, W] or soft masks [B, S, H, W].
        true_masks: Ground-truth instance IDs [B, H, W] / [H, W] where 0 is background.

    Returns:
        Mean FG-ARI across batch items in [-1.0, 1.0].
    """
    if pred_masks.ndim == 4:
        pred_masks = pred_masks.argmax(dim=1)
    if pred_masks.ndim == 2:
        pred_masks = pred_masks.unsqueeze(0)
    if true_masks.ndim == 2:
        true_masks = true_masks.unsqueeze(0)

    scores: List[float] = []
    for p_img, t_img in zip(pred_masks, true_masks):
        fg = t_img.reshape(-1) > 0
        n = int(fg.sum().item())
        if n < 2:
            scores.append(1.0)
            continue

        p_fg = p_img.reshape(-1)[fg]
        t_fg = t_img.reshape(-1)[fg]
        _, p_ids = torch.unique(p_fg, return_inverse=True)
        _, t_ids = torch.unique(t_fg, return_inverse=True)

        k_p = int(p_ids.max().item()) + 1
        k_t = int(t_ids.max().item()) + 1
        contingency = torch.zeros((k_p, k_t), dtype=torch.float64, device=p_img.device)
        flat_idx = p_ids * k_t + t_ids
        contingency.view(-1).scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float64))

        sum_comb_c = (contingency * (contingency - 1.0) * 0.5).sum()
        a = contingency.sum(dim=1)
        b = contingency.sum(dim=0)
        sum_comb_a = (a * (a - 1.0) * 0.5).sum()
        sum_comb_b = (b * (b - 1.0) * 0.5).sum()
        n_comb = float(n * (n - 1)) * 0.5

        expected = (sum_comb_a * sum_comb_b) / max(n_comb, 1.0)
        max_index = 0.5 * (sum_comb_a + sum_comb_b)
        denom = max_index - expected
        if abs(float(denom.item())) < 1e-12:
            scores.append(1.0 if abs(float((sum_comb_c - expected).item())) < 1e-12 else 0.0)
        else:
            scores.append(float(((sum_comb_c - expected) / denom).item()))

    return float(sum(scores) / max(len(scores), 1))


def _reconstruct_config(ckpt: dict) -> NoemaConfig:
    """Reconstructs NoemaConfig from checkpoint config_dict, filtering valid fields."""
    cfg_dict = ckpt.get("config_dict")
    if not isinstance(cfg_dict, dict):
        return NoemaConfig()
    valid_fields = {f.name for f in dataclasses.fields(NoemaConfig)}
    filtered = {k: v for k, v in cfg_dict.items() if k in valid_fields}
    if "fsq_levels" in filtered and isinstance(filtered["fsq_levels"], list):
        filtered["fsq_levels"] = tuple(filtered["fsq_levels"])
    return NoemaConfig(**filtered)


def evaluate_checkpoint(
    checkpoint_path: str = "checkpoints/noema_jepa_video_best.pt",
    dataset_name: str = "clevrer_kubric",
    num_batches: int = 5,
    batch_size: int = 4,
    device: str = None,
):
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        print(f"❌ Error: Checkpoint '{checkpoint_path}' not found!")
        sys.exit(1)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n" + "=" * 70)
    print(f"  NOEMA-JEPA v1: CHECKPOINT EVALUATION & INFERENCE TEST")
    print("=" * 70)
    print(f"[*] Checkpoint: {ckpt_file.resolve()}")
    print(f"[*] Device:     {device.upper()}")
    print(f"[*] Benchmark:  {dataset_name}")
    print(f"[*] Batches:    {num_batches} (Batch size: {batch_size})")

    # Load checkpoint
    ckpt = torch.load(str(ckpt_file), map_location=device, weights_only=False)
    step = ckpt.get("step", "N/A")
    watchdog_saved = ckpt.get("watchdog_summary", {})
    print(f"[*] Resumed Step: {step}")
    if watchdog_saved:
        print(f"[*] Checkpoint Watchdog Info: Warnings={watchdog_saved.get('collapse_warnings_total', 0)}, FiLM Scale={watchdog_saved.get('current_modulation_scale', 1.0)}")

    config = _reconstruct_config(ckpt)
    model = NoemaJEPA(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    loss_fn = NoemaWorldModelLoss(config).to(device)

    # Build evaluation dataloader
    val_loader = build_noema_dataloader(
        dataset_name=dataset_name,
        batch_size=batch_size,
        num_frames=config.num_frames,
        split="test",
        num_workers=0,
        max_samples=num_batches * batch_size,
        drop_last=False,
    )

    total_loss = 0.0
    total_cos_sim = 0.0
    total_slot_std = 0.0
    total_intra_scene_std = 0.0
    metrics_accum: Dict[str, float] = {}
    rollout_l1_accum: Dict[int, float] = {}
    rollout_cos_accum: Dict[int, float] = {}
    rollout_batches = 0
    batches_processed = 0

    print("\n[*] Running evaluation over batches...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            if batch_idx >= num_batches:
                break

            images = batch["images"].to(device)
            think_embs = batch.get("think_embeddings")
            if think_embs is not None:
                think_embs = think_embs.to(device)
            has_think_mask = batch.get("has_think_mask")
            if has_think_mask is not None:
                has_think_mask = has_think_mask.to(device)

            outputs = model(
                images,
                think_embeddings=think_embs,
                has_think_mask=has_think_mask,
                modulation_scale=1.0,
            )
            loss, metrics = loss_fn(outputs)

            # Multi-step autoregressive rollout evaluation on video clips
            if "slot_trajectories" in outputs and "target_slot_trajectories" in outputs:
                traj_in = outputs["slot_trajectories"]
                traj_tgt = outputs["target_slot_trajectories"]
                horizon = min(max(2, getattr(config, "temporal_rollout_steps", 1)), traj_in.size(1) - 1)
                if horizon >= 1:
                    rollout_pred = model.predictor.rollout_autoregressive(
                        init_slots=traj_in[:, 0],
                        num_steps=horizon,
                        c_scene=outputs.get("c_scene"),
                        modulation_scale=1.0,
                    )
                    rollout_tgt = traj_tgt[:, 1 : 1 + horizon]
                    for h in range(horizon):
                        h_l1 = F.l1_loss(rollout_pred[:, h], rollout_tgt[:, h]).item()
                        h_cos = F.cosine_similarity(rollout_pred[:, h], rollout_tgt[:, h], dim=-1).mean().item()
                        rollout_l1_accum[h + 1] = rollout_l1_accum.get(h + 1, 0.0) + h_l1
                        rollout_cos_accum[h + 1] = rollout_cos_accum.get(h + 1, 0.0) + h_cos
                    rollout_batches += 1

            pred_slots = outputs["pred_masked_slots"]      # [B, num_masked, D]
            target_slots = outputs["target_masked_slots"]  # [B, num_masked, D]

            # Cosine similarity between predicted and target latent slots
            cos_sim = F.cosine_similarity(pred_slots, target_slots, dim=-1).mean().item()
            slot_std = pred_slots.std(dim=-1).mean().item()
            intra_std = metrics.get("metric_intra_scene_std", 0.0)

            total_loss += loss.item()
            total_cos_sim += cos_sim
            total_slot_std += slot_std
            total_intra_scene_std += intra_std

            for k, v in metrics.items():
                metrics_accum[k] = metrics_accum.get(k, 0.0) + (v if isinstance(v, float) else v.item())

            batches_processed += 1
            print(f"  [Batch {batches_processed:02d}/{num_batches:02d}] Loss: {loss.item():.4f} | CosSim: {cos_sim:.4f} | SlotStd: {slot_std:.4f} | IntraStd: {intra_std:.4f}")

    if batches_processed == 0:
        print("❌ Error: No batches could be loaded for evaluation.")
        return

    avg_loss = total_loss / batches_processed
    avg_cos_sim = total_cos_sim / batches_processed
    avg_slot_std = total_slot_std / batches_processed
    avg_intra_std = total_intra_scene_std / batches_processed

    print("\n" + "=" * 70)
    print(f"                 NOEMA-JEPA {getattr(config, 'model_version', 'v2').upper()} EVALUATION REPORT")
    print("=" * 70)
    print(f"  Avg Multi-Component Loss:                    {avg_loss:.4f}")
    print(f"  Avg Slot Cosine Similarity (Pred vs Target): {avg_cos_sim:.4f}  ({'PASSED (High Fidelity)' if avg_cos_sim > 0.80 else 'ACCEPTABLE'})")
    print(f"  Avg Slot Latent Diversity (Std Dev):         {avg_slot_std:.4f}  ({'HIGH DIVERSITY' if avg_slot_std > 2.0 else 'NORMAL'})")
    print(f"  Avg Intra-Scene Slot Separation Std:         {avg_intra_std:.4f}  ({'NO COLLAPSE' if avg_intra_std > config.watchdog_std_threshold else 'COLLAPSE RISK'})")
    if "vicreg_std_pred" in metrics_accum:
        avg_vic_std = metrics_accum["vicreg_std_pred"] / batches_processed
        print(f"  Avg VICReg Latent Std (Pred):                {avg_vic_std:.4f}  ({'HEALTHY' if avg_vic_std > 0.20 else 'SHRINKAGE'})")
    if "metric_raw_slot_intra_std" in metrics_accum:
        avg_raw_intra = metrics_accum["metric_raw_slot_intra_std"] / batches_processed
        avg_raw_batch = metrics_accum.get("metric_raw_slot_batch_std", 0.0) / batches_processed
        print(f"  Raw Student Slot Intra/Batch Std:            {avg_raw_intra:.4f} / {avg_raw_batch:.4f}")
    if "fsq_codebook_usage" in metrics_accum:
        avg_fsq_use = metrics_accum["fsq_codebook_usage"] / batches_processed
        avg_fsq_ppl = metrics_accum.get("fsq_perplexity", 0.0) / batches_processed
        print(f"  FSQ Symbolic Codebook Usage:                 {avg_fsq_use * 100:.2f}% (Perplexity: {avg_fsq_ppl:.2f})")
    if rollout_batches > 0:
        print("  Autoregressive Rollout Error by Horizon:")
        for h in sorted(rollout_l1_accum.keys()):
            h_l1 = rollout_l1_accum[h] / rollout_batches
            h_cos = rollout_cos_accum[h] / rollout_batches
            print(f"    - Step h={h}: L1={h_l1:.4f} | Cosine={h_cos:.4f}")
    print("-" * 70)
    print("  Detailed Loss Component Averages:")
    for k, v in metrics_accum.items():
        print(f"    - {k:<28}: {v / batches_processed:.6f}")
    print("=" * 70)
    print("✅ Model inference and evaluation completed successfully!\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained Noema-JEPA v1 checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/noema_jepa_video_best.pt", help="Path to checkpoint (.pt)")
    parser.add_argument("--dataset", type=str, default="clevrer_kubric", help="Dataset/benchmark to test on")
    parser.add_argument("--batches", type=int, default=5, help="Number of batches to evaluate")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda or cpu)")
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        dataset_name=args.dataset,
        num_batches=args.batches,
        batch_size=args.batch_size,
        device=args.device,
    )
