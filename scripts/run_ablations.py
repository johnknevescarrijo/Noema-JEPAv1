"""
Reproducible Ablation & Spectral Benchmark Suite for Noema-JEPA v2.

Compares controlled variants:
- baseline:   No SIGReg, no FSQ, no ThinkJEPA conditioning
- sigreg:     SIGReg enabled, no FSQ, no ThinkJEPA conditioning
- sigreg_fsq: SIGReg + FSQ enabled, no ThinkJEPA conditioning
- full_v2:    SIGReg + FSQ + ThinkJEPA conditioning (full Noema-JEPA v2)
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from noema_jepa.config import NoemaConfig
from noema_jepa.data.datasets import build_noema_dataloader
from noema_jepa.eval.metrics import (
    compute_covariance_spectrum,
    evaluate_rollout_horizons,
    summarize_watchdog_history,
)
from noema_jepa.losses.vicreg import NoemaWorldModelLoss
from noema_jepa.models.noema_jepa import NoemaJEPA
from noema_jepa.train.colab_trainer import ColabTrainer


VARIANT_PRESETS: Dict[str, Dict[str, Any]] = {
    "baseline": {
        "use_sigreg_loss": False,
        "use_fsq_quantizer": False,
        "think_loss_weight": 0.0,
        "use_think": False,
    },
    "sigreg": {
        "use_sigreg_loss": True,
        "use_fsq_quantizer": False,
        "think_loss_weight": 0.0,
        "use_think": False,
    },
    "sigreg_fsq": {
        "use_sigreg_loss": True,
        "use_fsq_quantizer": True,
        "think_loss_weight": 0.0,
        "use_think": False,
    },
    "full_v2": {
        "use_sigreg_loss": True,
        "use_fsq_quantizer": True,
        "think_loss_weight": 0.1,
        "use_think": True,
    },
}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_base_config(
    quick: bool,
    batch_size: Optional[int],
    num_frames: Optional[int],
) -> NoemaConfig:
    if quick:
        return NoemaConfig(
            img_size=64,
            patch_size=16,
            num_frames=num_frames or 4,
            embed_dim=64,
            encoder_depth=2,
            encoder_heads=4,
            num_slots=4,
            slot_dim=64,
            slot_hidden_dim=128,
            predictor_depth=2,
            predictor_heads=4,
            num_masked_slots=2,
            vlm_dim=64,
            vicreg_proj_dim=128,
            temporal_rollout_steps=3,
            batch_size=batch_size or 4,
            use_amp=False,
            use_compile=False,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
        )
    return NoemaConfig(
        img_size=128,
        patch_size=16,
        num_frames=num_frames or 4,
        temporal_rollout_steps=3,
        batch_size=batch_size or 8,
        use_amp=torch.cuda.is_available(),
        use_compile=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )


def _prepare_batch(
    batch: Dict[str, Any],
    use_think: bool,
    vlm_dim: int,
    seed: int,
    step_idx: int,
    device: torch.device,
) -> Dict[str, Any]:
    out = dict(batch)
    images = out["images"].to(device)
    out["images"] = images
    if not use_think:
        out["think_embeddings"] = None
        out["has_think_mask"] = None
    else:
        te = out.get("think_embeddings")
        if te is None or not isinstance(te, torch.Tensor) or te.numel() == 0 or te.size(-1) != vlm_dim:
            gen = torch.Generator(device="cpu").manual_seed(seed + 10_000 + step_idx)
            bsz = images.size(0)
            out["think_embeddings"] = torch.randn(bsz, vlm_dim, generator=gen).to(device)
            out["has_think_mask"] = torch.ones(bsz, dtype=torch.bool, device=device)
        else:
            out["think_embeddings"] = te.to(device)
            if out.get("has_think_mask") is not None:
                out["has_think_mask"] = out["has_think_mask"].to(device)
    return out


def _collect_batches(
    dataset_name: str,
    cfg: NoemaConfig,
    num_batches: int,
    seed: int,
) -> List[Dict[str, Any]]:
    _set_seed(seed)
    loader = build_noema_dataloader(
        dataset_name=dataset_name,
        batch_size=cfg.batch_size,
        num_frames=cfg.num_frames,
        image_size=cfg.img_size,
        num_workers=0,
        pin_memory=False,
        synthetic_fallback=True,
        max_samples=max(cfg.batch_size * max(num_batches, 2), 16),
    )
    batches: List[Dict[str, Any]] = []
    it = iter(loader)
    for _ in range(num_batches):
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader)
            b = next(it)
        batches.append(b)
    return batches


@torch.no_grad()
def _evaluate_variant(
    model: NoemaJEPA,
    loss_fn: NoemaWorldModelLoss,
    eval_batches: List[Dict[str, Any]],
    use_think: bool,
    vlm_dim: int,
    seed: int,
    device: torch.device,
    horizon: int,
    modulation_scale: float,
) -> Dict[str, Any]:
    model.eval()
    losses: List[float] = []
    cos_sims: List[float] = []
    intra_stds: List[float] = []
    batch_stds: List[float] = []
    fsq_usages: List[float] = []
    fsq_perps: List[float] = []
    proj_chunks: List[torch.Tensor] = []
    rollout_acc: Dict[int, List[Dict[str, float]]] = {}

    for idx, raw_batch in enumerate(eval_batches):
        batch = _prepare_batch(raw_batch, use_think, vlm_dim, seed + 50_000, idx, device)
        outputs = model(
            images=batch["images"],
            think_embeddings=batch.get("think_embeddings"),
            has_think_mask=batch.get("has_think_mask"),
            modulation_scale=modulation_scale,
        )
        loss, metrics = loss_fn(outputs, return_tensor_metrics=False)
        losses.append(float(loss.item()))
        cos_sims.append(float(metrics.get("cosine_sim_pred_target", 0.0)))
        intra_stds.append(float(metrics.get("metric_intra_scene_std", 0.0)))
        batch_stds.append(float(metrics.get("vicreg_std_pred", 0.0)))
        if "fsq_codebook_usage" in metrics:
            fsq_usages.append(float(metrics["fsq_codebook_usage"]))
        if "fsq_perplexity" in metrics:
            fsq_perps.append(float(metrics["fsq_perplexity"]))
        proj_chunks.append(outputs["pred_vicreg_proj"].detach().cpu())

        if "slot_trajectories" in outputs and "target_slot_trajectories" in outputs:
            traj = outputs["slot_trajectories"]
            tgt_traj = outputs["target_slot_trajectories"]
            if traj.size(1) > 1:
                r_metrics = evaluate_rollout_horizons(
                    model=model,
                    traj_in=traj[:, 0],
                    traj_tgt=tgt_traj[:, 1:],
                    horizon=horizon,
                    c_scene=outputs.get("c_scene"),
                    modulation_scale=modulation_scale,
                )
                for h_step, vals in r_metrics.items():
                    rollout_acc.setdefault(h_step, []).append(vals)

    all_proj = torch.cat(proj_chunks, dim=0)
    spectrum = compute_covariance_spectrum(all_proj)

    rollout_summary: Dict[int, Dict[str, float]] = {}
    for h_step, items in sorted(rollout_acc.items()):
        rollout_summary[h_step] = {
            "l1": sum(x["l1"] for x in items) / len(items),
            "mse": sum(x["mse"] for x in items) / len(items),
            "cosine_sim": sum(x["cosine_sim"] for x in items) / len(items),
        }

    return {
        "loss_total": sum(losses) / len(losses),
        "cosine_sim": sum(cos_sims) / len(cos_sims),
        "intra_std": sum(intra_stds) / len(intra_stds),
        "batch_std": sum(batch_stds) / len(batch_stds),
        "fsq_usage": (sum(fsq_usages) / len(fsq_usages)) if fsq_usages else 0.0,
        "fsq_perplexity": (sum(fsq_perps) / len(fsq_perps)) if fsq_perps else 0.0,
        "spectrum": spectrum,
        "rollout": rollout_summary,
    }


def run_ablation_suite(
    dataset: str = "synthetic",
    variants: Optional[Sequence[str]] = None,
    steps: int = 5,
    eval_batches: int = 2,
    batch_size: Optional[int] = None,
    num_frames: Optional[int] = None,
    quick: bool = False,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Runs controlled ablation variants on shared deterministic train/eval batches."""
    selected = list(variants) if variants is not None else list(VARIANT_PRESETS.keys())
    for v in selected:
        if v not in VARIANT_PRESETS:
            raise ValueError(f"Unknown ablation variant '{v}'. Expected one of {list(VARIANT_PRESETS.keys())}.")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    base_cfg = _build_base_config(quick=quick, batch_size=batch_size, num_frames=num_frames)

    train_data = _collect_batches(dataset, base_cfg, num_batches=max(1, steps), seed=seed)
    eval_data = _collect_batches(dataset, base_cfg, num_batches=max(1, eval_batches), seed=seed + 999)

    results: Dict[str, Any] = {}
    for variant_name in selected:
        preset = VARIANT_PRESETS[variant_name]
        _set_seed(seed)
        cfg = replace(
            base_cfg,
            use_sigreg_loss=preset["use_sigreg_loss"],
            use_fsq_quantizer=preset["use_fsq_quantizer"],
            think_loss_weight=preset["think_loss_weight"],
            total_steps=max(1, steps),
        )
        model = NoemaJEPA(cfg)
        loss_fn = NoemaWorldModelLoss(cfg)
        trainer = ColabTrainer(
            model=model,
            loss_fn=loss_fn,
            config=cfg,
            device=dev,
            total_steps=max(1, steps),
        )

        for step_idx in range(steps):
            raw_batch = train_data[step_idx % len(train_data)]
            batch = _prepare_batch(
                raw_batch,
                use_think=preset["use_think"],
                vlm_dim=cfg.vlm_dim,
                seed=seed,
                step_idx=step_idx,
                device=dev,
            )
            trainer.train_step(batch)

        eval_metrics = _evaluate_variant(
            model=trainer.model,
            loss_fn=trainer.loss_fn,
            eval_batches=eval_data,
            use_think=preset["use_think"],
            vlm_dim=cfg.vlm_dim,
            seed=seed,
            device=dev,
            horizon=cfg.temporal_rollout_steps,
            modulation_scale=trainer.watchdog.get_modulation_scale(),
        )
        eval_metrics["watchdog"] = summarize_watchdog_history(trainer.watchdog)
        results[variant_name] = eval_metrics

    return {
        "dataset": dataset,
        "steps": steps,
        "eval_batches": eval_batches,
        "quick": quick,
        "device": str(dev),
        "seed": seed,
        "variants": results,
    }


def format_ablation_markdown(report: Dict[str, Any]) -> str:
    """Formats an ablation report dictionary into a Markdown comparison table."""
    lines = [
        f"### Noema-JEPA v2 Ablation Report (`dataset={report['dataset']}`, `steps={report['steps']}`, `quick={report['quick']}`)",
        "",
        "| Variant | Loss | CosSim | Rollout h=1 Cos | Eff. Rank | Rank Ratio | FSQ Usage | FSQ Perp | Intra Std | Batch Std | Watchdog (C/W/H/S) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for name, m in report["variants"].items():
        spec = m["spectrum"]
        r1 = m["rollout"].get(1, {}).get("cosine_sim", 0.0)
        wd = m["watchdog"]
        c = wd["status_counts"]
        wd_str = f"{c['CRITICAL']}/{c['WARNING']}/{c['HEALTHY']}/{c['STABLE']}"
        lines.append(
            f"| `{name}` | {m['loss_total']:.4f} | {m['cosine_sim']:.4f} | {r1:.4f} | "
            f"{spec['effective_rank']:.2f} | {spec['rank_ratio']:.3f} | "
            f"{m['fsq_usage']:.4f} | {m['fsq_perplexity']:.2f} | "
            f"{m['intra_std']:.4f} | {m['batch_std']:.4f} | {wd_str} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Noema-JEPA v2 ablation & spectral benchmark suite.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="synthetic",
        choices=["synthetic", "clevrer_kubric", "clevrer", "kubric", "ssv2"],
    )
    parser.add_argument("--variants", nargs="+", default=None, choices=list(VARIANT_PRESETS.keys()))
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-frames", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    args = parser.parse_args()

    report = run_ablation_suite(
        dataset=args.dataset,
        variants=args.variants,
        steps=args.steps,
        eval_batches=args.eval_batches,
        batch_size=args.batch_size,
        num_frames=args.num_frames,
        quick=args.quick,
        device=args.device,
        seed=args.seed,
    )
    md = format_ablation_markdown(report)
    print(md)

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.output_md:
        Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_md).write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
