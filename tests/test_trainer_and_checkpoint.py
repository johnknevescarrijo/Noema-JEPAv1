"""Trainer, optimizer param groups, full checkpointing, and FG-ARI tests."""

import torch

from noema_jepa.config import NoemaConfig
from noema_jepa.models.noema_jepa import NoemaJEPA
from noema_jepa.train.colab_trainer import ColabTrainer
from scripts.evaluate_checkpoint import compute_fg_ari, _reconstruct_config


def _small_config(**overrides) -> NoemaConfig:
    defaults = dict(
        img_size=64,
        patch_size=16,
        embed_dim=48,
        encoder_depth=2,
        encoder_heads=4,
        slot_dim=48,
        slot_hidden_dim=96,
        num_slots=4,
        num_masked_slots=2,
        predictor_depth=2,
        predictor_heads=4,
        vlm_dim=64,
        vicreg_proj_dim=64,
        batch_size=2,
        total_steps=20,
        warmup_steps=4,
        use_amp=False,
        use_compile=False,
    )
    defaults.update(overrides)
    return NoemaConfig(**defaults)


def test_trainer_param_groups_and_step():
    cfg = _small_config()
    model = NoemaJEPA(cfg)
    trainer = ColabTrainer(model=model, config=cfg, device="cpu")

    # Expect 2 param groups: decay and no_decay
    assert len(trainer.optimizer.param_groups) == 2
    assert trainer.optimizer.param_groups[0]["weight_decay"] == cfg.weight_decay
    assert trainer.optimizer.param_groups[1]["weight_decay"] == 0.0

    batch = {
        "images": torch.randn(2, 3, 64, 64),
        "think_embeddings": torch.randn(2, 64),
        "has_think_mask": torch.tensor([True, False]),
    }
    loss_val, metrics, report = trainer.train_step(batch)
    assert isinstance(loss_val, float)
    assert "loss_total" in metrics
    assert report.step == 1
    assert trainer.global_step == 1


def test_full_checkpoint_save_and_resume(tmp_path):
    cfg = _small_config()
    model = NoemaJEPA(cfg)
    trainer = ColabTrainer(model=model, config=cfg, device="cpu")

    batch = {"images": torch.randn(2, 3, 64, 64)}
    trainer.train_step(batch)
    trainer.watchdog.step({"metric_raw_slot_intra_std": 0.01, "metric_raw_slot_batch_std": 0.01}, loss_fn=trainer.loss_fn)
    saved_scale = trainer.watchdog.get_modulation_scale()
    saved_think_w = trainer.watchdog.current_think_weight
    saved_step = trainer.global_step

    ckpt_path = tmp_path / "full_ckpt.pt"
    trainer.save_checkpoint(ckpt_path)

    # Create fresh trainer and restore
    trainer2 = ColabTrainer(model=NoemaJEPA(cfg), config=cfg, device="cpu")
    trainer2.load_checkpoint(ckpt_path)

    assert trainer2.global_step == saved_step
    assert trainer2.total_steps == trainer.total_steps
    assert abs(trainer2.watchdog.get_modulation_scale() - saved_scale) < 1e-6
    assert abs(trainer2.watchdog.current_think_weight - saved_think_w) < 1e-6
    assert abs(trainer2.loss_fn.think_loss_weight - saved_think_w) < 1e-6


def test_compute_fg_ari_and_reconstruct_config():
    # Perfect foreground match (ignoring background 0)
    true_masks = torch.tensor([[[0, 0, 1, 1], [0, 2, 2, 0]]])
    pred_masks = torch.tensor([[[5, 3, 7, 7], [1, 4, 4, 2]]])
    assert abs(compute_fg_ari(pred_masks, true_masks) - 1.0) < 1e-6

    # Reconstruct config filtering unknown keys
    ckpt = {"config_dict": {"embed_dim": 144, "fsq_levels": [4, 4], "unknown_key": 999}}
    cfg = _reconstruct_config(ckpt)
    assert cfg.embed_dim == 144
    assert cfg.fsq_levels == (4, 4)
