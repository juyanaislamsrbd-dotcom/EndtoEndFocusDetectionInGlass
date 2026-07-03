"""Two-stage transfer-learning training.

Stage 1: frozen backbone, train the head.
Stage 2: unfreeze backbone (BN kept frozen), fine-tune at a low LR.

Usage: python -m src.train
Outputs: artifacts/best.keras  (best val-accuracy checkpoint)
"""
from __future__ import annotations

import argparse

import tensorflow as tf

from .config import Config
from .data.dataset import compute_class_weights, make_dataset
from .model.build_model import build_model, set_finetune


def _compile(model: tf.keras.Model, lr: float, label_smoothing: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )


def train(cfg: Config, init_model: str | None = None) -> None:
    cfg.ensure_dirs()
    tf.random.set_seed(int(cfg["train"]["seed"]))

    train_ds = make_dataset(cfg, "train", training=True)
    val_ds = make_dataset(cfg, "val", training=False)
    class_weight = compute_class_weights(cfg)

    if init_model:
        # Warm-start from an existing checkpoint (e.g. the Charades/UESTC base)
        # instead of ImageNet — this is the glasses fine-tuning entry point.
        print(f"Warm-starting from {init_model}")
        model = tf.keras.models.load_model(init_model)
        # `.backbone` is a custom attr lost on save/reload — recover the nested
        # backbone Model (the only sub-Model layer) so set_finetune can (un)freeze.
        model.backbone = next(
            (l for l in model.layers if isinstance(l, tf.keras.Model)), None)
    else:
        model = build_model(
            num_classes=cfg.num_classes,
            input_size=cfg.input_size,
            alpha=float(cfg["model"]["alpha"]),
            dropout=float(cfg["model"]["dropout"]),
            weights=cfg["model"]["weights"],
        )

    ckpt = str(cfg.path("artifacts_dir") / "best.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            ckpt, monitor="val_accuracy", save_best_only=True, mode="max"),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, mode="max",
            restore_best_weights=True),
    ]
    ls = float(cfg["train"]["label_smoothing"])

    # ---- Stage 1: head only ----
    print("\n=== Stage 1: training head (backbone frozen) ===")
    _compile(model, float(cfg["train"]["head_lr"]), ls)
    model.fit(train_ds, validation_data=val_ds,
              epochs=int(cfg["train"]["head_epochs"]),
              class_weight=class_weight, callbacks=callbacks)

    # ---- Stage 2: fine-tune ----
    # `unfreeze_last_n` (config train.finetune_unfreeze_layers) keeps the early
    # backbone frozen to fight overfitting on noisy data; null = unfreeze all.
    unfreeze_n = cfg["train"].get("finetune_unfreeze_layers")
    unfreeze_n = int(unfreeze_n) if unfreeze_n else None
    tag = f"last {unfreeze_n} layers" if unfreeze_n else "whole backbone"
    print(f"\n=== Stage 2: fine-tuning ({tag}, BN frozen) ===")
    set_finetune(model, trainable=True, freeze_bn=True, unfreeze_last_n=unfreeze_n)
    _compile(model, float(cfg["train"]["finetune_lr"]), ls)
    model.fit(train_ds, validation_data=val_ds,
              epochs=int(cfg["train"]["finetune_epochs"]),
              class_weight=class_weight, callbacks=callbacks)

    model.save(ckpt)
    print(f"\nSaved best model -> {ckpt}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--init-model", default=None,
                    help="warm-start from an existing .keras (e.g. the base "
                         "model) instead of ImageNet — glasses fine-tune entry")
    args = ap.parse_args()
    train(Config.load(args.config), init_model=args.init_model)


if __name__ == "__main__":
    main()
