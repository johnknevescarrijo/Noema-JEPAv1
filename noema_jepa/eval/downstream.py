"""Downstream evaluation utilities: FG-ARI, mIoU, Linear Probe, and Slot Visualization."""

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except ImportError:  # pragma: no cover - optional dependency
    _scipy_lsa = None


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


def _greedy_max_weight_match(iou_mat: np.ndarray) -> List[Tuple[int, int]]:
    """Pure-Python/NumPy greedy bipartite matching fallback when scipy is absent."""
    n_p, n_t = iou_mat.shape
    pairs: List[Tuple[float, int, int]] = []
    for i in range(n_p):
        for j in range(n_t):
            pairs.append((float(iou_mat[i, j]), i, j))
    pairs.sort(key=lambda x: x[0], reverse=True)
    used_p = set()
    used_t = set()
    matched: List[Tuple[int, int]] = []
    for _, i, j in pairs:
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            matched.append((i, j))
    return matched


def compute_miou(pred_masks: torch.Tensor, true_masks: torch.Tensor) -> float:
    """
    Computes permutation-invariant foreground mean Intersection-over-Union (mIoU)
    via optimal 1-to-1 matching between predicted slot IDs and ground-truth instances.

    Args:
        pred_masks: Predicted slot IDs [B, H, W] / [H, W] or soft masks [B, S, H, W].
        true_masks: Ground-truth instance IDs [B, H, W] / [H, W] where 0 is background.
    """
    if pred_masks.ndim == 4:
        pred_masks = pred_masks.argmax(dim=1)
    if pred_masks.ndim == 2:
        pred_masks = pred_masks.unsqueeze(0)
    if true_masks.ndim == 2:
        true_masks = true_masks.unsqueeze(0)

    scores: List[float] = []
    for p_img, t_img in zip(pred_masks, true_masks):
        fg = t_img > 0
        t_ids = [int(v.item()) for v in torch.unique(t_img[fg])]
        if not t_ids:
            scores.append(1.0)
            continue

        # Restrict predicted regions to foreground pixels (standard object-discovery mIoU)
        p_ids = [int(v.item()) for v in torch.unique(p_img[fg])]
        if not p_ids:
            scores.append(0.0)
            continue

        iou_mat = np.zeros((len(p_ids), len(t_ids)), dtype=np.float64)
        for i, pid in enumerate(p_ids):
            p_bin = (p_img == pid) & fg
            for j, tid in enumerate(t_ids):
                t_bin = t_img == tid
                inter = float((p_bin & t_bin).sum().item())
                union = float((p_bin | t_bin).sum().item())
                iou_mat[i, j] = inter / union if union > 0.0 else 0.0

        if _scipy_lsa is not None:
            row_ind, col_ind = _scipy_lsa(-iou_mat)
            matched_sum = float(iou_mat[row_ind, col_ind].sum())
        else:
            matched = _greedy_max_weight_match(iou_mat)
            matched_sum = sum(iou_mat[i, j] for i, j in matched)

        scores.append(matched_sum / float(len(t_ids)))

    return float(sum(scores) / max(len(scores), 1))


def slot_attn_to_masks(
    attn: torch.Tensor,
    image_size: Tuple[int, int],
) -> torch.Tensor:
    """
    Upsamples slot attention maps [B, K, N] or [B, T, K, N] (N = H_g * W_g)
    to spatial pixel masks [..., K, H, W] via bilinear interpolation.
    """
    h_out, w_out = int(image_size[0]), int(image_size[1])
    if attn.ndim == 3:
        b, k, n = attn.shape
        g = int(round(math.sqrt(n)))
        if g * g != n:
            raise ValueError(f"Expected square patch grid N=g*g, got N={n}.")
        grid = attn.reshape(b, k, g, g).float()
        return F.interpolate(grid, size=(h_out, w_out), mode="bilinear", align_corners=False)
    if attn.ndim == 4:
        b, t, k, n = attn.shape
        g = int(round(math.sqrt(n)))
        if g * g != n:
            raise ValueError(f"Expected square patch grid N=g*g, got N={n}.")
        grid = attn.reshape(b * t, k, g, g).float()
        up = F.interpolate(grid, size=(h_out, w_out), mode="bilinear", align_corners=False)
        return up.reshape(b, t, k, h_out, w_out)
    raise ValueError(f"Expected 3D [B, K, N] or 4D [B, T, K, N] attention tensor, got shape {attn.shape}.")


def generate_synthetic_segmented_clips(
    num_samples: int = 16,
    num_frames: int = 4,
    image_size: int = 64,
    min_objects: int = 1,
    max_objects: int = 3,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Generates synthetic moving-sphere video clips along with pixel-exact
    instance segmentation masks [B, T, H, W] (0 = background, 1..M = objects)
    and zero-indexed object-count classification labels [B].
    """
    rng = np.random.default_rng(seed)
    palette = np.array(
        [
            [0.92, 0.28, 0.25],
            [0.22, 0.72, 0.90],
            [0.35, 0.85, 0.42],
            [0.95, 0.78, 0.20],
        ],
        dtype=np.float32,
    )

    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)
    images = np.zeros((num_samples, num_frames, 3, image_size, image_size), dtype=np.float32)
    masks = np.zeros((num_samples, num_frames, image_size, image_size), dtype=np.int64)
    labels = np.zeros((num_samples,), dtype=np.int64)

    radius = max(4.0, image_size * 0.11)
    margin = radius + 2.0

    for b in range(num_samples):
        n_obj = int(rng.integers(min_objects, max_objects + 1))
        labels[b] = n_obj - min_objects
        centers = rng.uniform(margin, image_size - margin, size=(n_obj, 2)).astype(np.float32)
        vels = rng.uniform(-2.2, 2.2, size=(n_obj, 2)).astype(np.float32)

        for t in range(num_frames):
            # Subtle dark background gradient
            bg = np.full((3, image_size, image_size), 0.08, dtype=np.float32)
            mask_t = np.zeros((image_size, image_size), dtype=np.int64)
            for obj_idx in range(n_obj):
                cx, cy = centers[obj_idx] + vels[obj_idx] * float(t)
                cx = float(np.clip(cx, margin, image_size - margin))
                cy = float(np.clip(cy, margin, image_size - margin))
                dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
                inside = dist2 <= (radius ** 2)
                color = palette[obj_idx % len(palette)]
                for c in range(3):
                    bg[c][inside] = color[c]
                mask_t[inside] = obj_idx + 1
            images[b, t] = bg
            masks[b, t] = mask_t

    return {
        "images": torch.from_numpy(images),
        "masks": torch.from_numpy(masks),
        "labels": torch.from_numpy(labels),
    }


class LinearProbeEvaluator:
    """Trains a linear classifier over frozen slot representations."""

    def __init__(
        self,
        num_classes: int,
        pooling: str = "mean",
        lr: float = 0.05,
        epochs: int = 100,
    ) -> None:
        if pooling not in ("mean", "concat"):
            raise ValueError(f"Unsupported pooling '{pooling}'; expected 'mean' or 'concat'.")
        self.num_classes = num_classes
        self.pooling = pooling
        self.lr = lr
        self.epochs = epochs

    def _pool(self, slots: torch.Tensor) -> torch.Tensor:
        if slots.ndim == 2:
            return slots.float()
        if slots.ndim == 3:
            if self.pooling == "mean":
                return slots.float().mean(dim=1)
            return slots.float().reshape(slots.size(0), -1)
        raise ValueError(f"Expected 2D [B, D] or 3D [B, K, D] slots, got {slots.shape}.")

    def fit_and_evaluate(
        self,
        train_slots: torch.Tensor,
        train_labels: torch.Tensor,
        val_slots: Optional[torch.Tensor] = None,
        val_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        x_tr = self._pool(train_slots).detach()
        y_tr = train_labels.long()
        x_ev = self._pool(val_slots).detach() if val_slots is not None else x_tr
        y_ev = val_labels.long() if val_labels is not None else y_tr

        probe = nn.Linear(x_tr.size(-1), self.num_classes).to(x_tr.device)
        opt = torch.optim.Adam(probe.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        probe.train()
        for _ in range(self.epochs):
            opt.zero_grad(set_to_none=True)
            loss = criterion(probe(x_tr), y_tr)
            loss.backward()
            opt.step()

        probe.eval()
        with torch.no_grad():
            logits = probe(x_ev)
            eval_loss = float(criterion(logits, y_ev).item())
            preds = logits.argmax(dim=-1)
            acc = float((preds == y_ev).float().mean().item())

            f1s: List[float] = []
            for cls_id in range(self.num_classes):
                tp = float(((preds == cls_id) & (y_ev == cls_id)).sum().item())
                fp = float(((preds == cls_id) & (y_ev != cls_id)).sum().item())
                fn = float(((preds != cls_id) & (y_ev == cls_id)).sum().item())
                denom = 2.0 * tp + fp + fn
                f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
            macro_f1 = float(sum(f1s) / max(len(f1s), 1))

        return {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "loss": eval_loss,
        }


def save_slot_attention_visualization(
    frames: torch.Tensor,
    slot_masks: torch.Tensor,
    output_path: Union[str, Path],
    max_slots: Optional[int] = None,
) -> Path:
    """
    Saves a PNG grid showing temporal slot permanence across t = 0..T-1:
    Row 0: original frames
    Row 1: colored argmax slot-segmentation overlay
    Rows 2+: per-slot attention heatmaps.
    """
    if frames.ndim == 5:
        frames = frames[0]
    if slot_masks.ndim == 5:
        slot_masks = slot_masks[0]

    t_steps, _, h, w = frames.shape
    num_slots = slot_masks.shape[1] if max_slots is None else min(int(max_slots), slot_masks.shape[1])

    frames_np = frames.detach().cpu().float().clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy()
    masks_np = slot_masks[:, :num_slots].detach().cpu().float().numpy()

    slot_colors = np.array(
        [
            [235, 72, 65],
            [56, 184, 230],
            [90, 217, 107],
            [242, 199, 51],
            [180, 102, 235],
            [245, 130, 48],
            [70, 240, 240],
            [240, 50, 230],
        ],
        dtype=np.float32,
    )

    pad = 2
    n_rows = 2 + num_slots
    cell_h, cell_w = h, w
    canvas = np.full(
        (n_rows * cell_h + (n_rows + 1) * pad, t_steps * cell_w + (t_steps + 1) * pad, 3),
        24,
        dtype=np.uint8,
    )

    for t in range(t_steps):
        x0 = pad + t * (cell_w + pad)
        orig_u8 = (frames_np[t] * 255.0).astype(np.uint8)
        y0 = pad
        canvas[y0 : y0 + cell_h, x0 : x0 + cell_w] = orig_u8

        argmax_ids = masks_np[t].argmax(axis=0)
        seg_rgb = slot_colors[argmax_ids % len(slot_colors)]
        overlay = (0.45 * (frames_np[t] * 255.0) + 0.55 * seg_rgb).clip(0, 255).astype(np.uint8)
        y1 = pad + (cell_h + pad)
        canvas[y1 : y1 + cell_h, x0 : x0 + cell_w] = overlay

        for s in range(num_slots):
            hm = masks_np[t, s]
            hm_max = float(hm.max())
            hm_norm = (hm / hm_max) if hm_max > 1e-8 else hm
            heat_rgb = np.stack(
                [
                    (hm_norm * 255.0),
                    (np.clip(hm_norm * 1.5 - 0.25, 0.0, 1.0) * 200.0),
                    ((1.0 - hm_norm) * 60.0),
                ],
                axis=-1,
            ).clip(0, 255).astype(np.uint8)
            ys = pad + (2 + s) * (cell_h + pad)
            canvas[ys : ys + cell_h, x0 : x0 + cell_w] = heat_rgb

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="RGB").save(out_path)
    return out_path
