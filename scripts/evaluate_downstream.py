#!/usr/bin/env python3
"""
Downstream Evaluation CLI for Noema-JEPA v2:
1. Object Discovery (FG-ARI & optimal-matched mIoU) on segmented video clips.
2. Linear Probing over frozen discovered object slots.
3. Temporal Slot Attention Mask Visualization (PNG grid).
"""

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from noema_jepa.config import NoemaConfig
from noema_jepa.eval.downstream import (
    LinearProbeEvaluator,
    compute_fg_ari,
    compute_miou,
    generate_synthetic_segmented_clips,
    save_slot_attention_visualization,
    slot_attn_to_masks,
)
from noema_jepa.models.noema_jepa import NoemaJEPA
from scripts.evaluate_checkpoint import _reconstruct_config


@torch.no_grad()
def run_downstream_evaluation(
    checkpoint: Optional[str] = None,
    quick: bool = False,
    num_samples: int = 16,
    batch_size: int = 4,
    probe_epochs: int = 80,
    viz_out: Optional[str] = None,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, float]:
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    if checkpoint is not None and Path(checkpoint).exists():
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = _reconstruct_config(ckpt)
        model = NoemaJEPA(cfg)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    else:
        if quick:
            cfg = NoemaConfig(
                img_size=64,
                patch_size=16,
                num_frames=4,
                embed_dim=64,
                encoder_depth=2,
                encoder_heads=4,
                num_slots=4,
                slot_dim=64,
                slot_hidden_dim=128,
                predictor_depth=2,
                predictor_heads=4,
                num_masked_slots=2,
                vicreg_proj_dim=128,
                vlm_dim=64,
                use_amp=False,
                use_compile=False,
            )
        else:
            cfg = NoemaConfig(num_frames=4, use_compile=False)
        model = NoemaJEPA(cfg)

    model = model.to(dev).eval()

    data = generate_synthetic_segmented_clips(
        num_samples=num_samples,
        num_frames=max(2, cfg.num_frames if cfg.num_frames > 1 else 4),
        image_size=cfg.img_size,
        min_objects=1,
        max_objects=3,
        seed=seed,
    )
    images = data["images"]
    true_masks = data["masks"]
    labels = data["labels"]

    fg_aris: List[float] = []
    mious: List[float] = []
    slot_chunks: List[torch.Tensor] = []
    first_frames = None
    first_masks = None

    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        xb = images[start:end].to(dev)
        mb = true_masks[start:end]
        out = model(images=xb, return_attn=True)
        attn = out["slot_attention_maps"].cpu()
        up_masks = slot_attn_to_masks(attn, (cfg.img_size, cfg.img_size))

        # Flatten [B, T, K, H, W] and [B, T, H, W] for frame-level discovery metrics
        b_sz, t_sz = up_masks.shape[:2]
        fg_aris.append(
            compute_fg_ari(
                up_masks.reshape(b_sz * t_sz, up_masks.size(2), cfg.img_size, cfg.img_size),
                mb.reshape(b_sz * t_sz, cfg.img_size, cfg.img_size),
            )
        )
        mious.append(
            compute_miou(
                up_masks.reshape(b_sz * t_sz, up_masks.size(2), cfg.img_size, cfg.img_size),
                mb.reshape(b_sz * t_sz, cfg.img_size, cfg.img_size),
            )
        )
        slot_chunks.append(out["student_slots"].cpu())
        if first_frames is None:
            first_frames = xb[0].cpu()
            first_masks = up_masks[0].cpu()

    all_slots = torch.cat(slot_chunks, dim=0)
    split = max(1, int(0.75 * num_samples))
    if split >= num_samples:
        split = max(1, num_samples - 1)

    with torch.enable_grad():
        probe = LinearProbeEvaluator(num_classes=3, pooling="mean", epochs=probe_epochs)
        probe_res = probe.fit_and_evaluate(
            train_slots=all_slots[:split],
            train_labels=labels[:split],
            val_slots=all_slots[split:],
            val_labels=labels[split:],
        )

    if viz_out is not None and first_frames is not None and first_masks is not None:
        save_slot_attention_visualization(first_frames, first_masks, viz_out)

    return {
        "fg_ari": float(sum(fg_aris) / max(len(fg_aris), 1)),
        "miou": float(sum(mious) / max(len(mious), 1)),
        "probe_accuracy": probe_res["accuracy"],
        "probe_macro_f1": probe_res["macro_f1"],
        "probe_loss": probe_res["loss"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Downstream evaluation for Noema-JEPA v2.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--probe-epochs", type=int, default=80)
    parser.add_argument("--viz-out", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = run_downstream_evaluation(
        checkpoint=args.checkpoint,
        quick=args.quick,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        probe_epochs=args.probe_epochs,
        viz_out=args.viz_out,
        device=args.device,
        seed=args.seed,
    )
    print(
        f"Downstream Results | FG-ARI={res['fg_ari']:.4f} | mIoU={res['miou']:.4f} | "
        f"Probe Acc={res['probe_accuracy']:.4f} | Macro-F1={res['probe_macro_f1']:.4f} | "
        f"Probe Loss={res['probe_loss']:.4f}"
    )


if __name__ == "__main__":
    main()
