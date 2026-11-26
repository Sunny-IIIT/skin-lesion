"""Fine-tune EfficientNet-B0 on padded lesion crops with class weighting/focal loss + Grad-CAM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ipcv.classifier import (
    FocalLoss,
    build_efficientnet_classifier,
    evaluate_classification_predictions,
)
from src.ipcv.config import CLASS_NAMES, IPCVConfig
from src.ipcv.dataset import (
    SkinLesionClassificationDataset,
    compute_class_weights,
    create_grouped_splits,
    create_weighted_sampler,
    load_ham10000_metadata,
    load_isic2018_metadata,
)
from src.ipcv.gradcam import generate_gradcam_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune EfficientNet-B0 skin lesion classifier.")
    parser.add_argument("--dataset", choices=["isic2018", "ham10000", "samples"], default="samples")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--loss", choices=["ce", "focal"], default="focal")
    parser.add_argument("--use-sampler", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "deep_cls")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = IPCVConfig()
    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)

    data_dir = args.data_dir or (cfg.data_dir / ("samples" if args.dataset == "samples" else args.dataset))
    if args.dataset == "isic2018":
        df = load_isic2018_metadata(data_dir, task="classification")
    else:
        df = load_ham10000_metadata(data_dir, require_masks=False)

    splits = create_grouped_splits(df, group_col="lesion_id", label_col="dx", seed=cfg.random_seed)
    train_ds = SkinLesionClassificationDataset(
        splits.train, image_size=cfg.cls_image_size, padding_ratio=cfg.crop_padding_ratio, augment=True
    )
    val_ds = SkinLesionClassificationDataset(
        splits.val, image_size=cfg.cls_image_size, padding_ratio=cfg.crop_padding_ratio, augment=False
    )
    test_ds = SkinLesionClassificationDataset(
        splits.test, image_size=cfg.cls_image_size, padding_ratio=cfg.crop_padding_ratio, augment=False
    )

    sampler = create_weighted_sampler(splits.train["label_idx"].to_numpy()) if args.use_sampler else None
    train_loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        sampler=sampler,
        shuffle=(sampler is None),
    )
    val_loader = DataLoader(val_ds, batch_size=min(args.batch_size, len(val_ds)), shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=min(args.batch_size, len(test_ds)), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_efficientnet_classifier(
        num_classes=len(CLASS_NAMES),
        pretrained=not args.no_pretrained,
    ).to(device)

    class_weights = compute_class_weights(splits.train["label_idx"].to_numpy(), smoothing=0.3).to(device)
    if args.loss == "focal":
        criterion: nn.Module = FocalLoss(alpha=class_weights, gamma=2.0)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_f1 = -1.0
    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for imgs, labels, _ in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        model.eval()
        y_true_v, y_pred_v = [], []
        with torch.no_grad():
            for imgs, labels, _ in val_loader:
                logits = model(imgs.to(device))
                preds = torch.argmax(logits, dim=-1).cpu().numpy()
                y_true_v.extend(labels.numpy().tolist())
                y_pred_v.extend(preds.tolist())

        val_m = evaluate_classification_predictions(np.asarray(y_true_v), np.asarray(y_pred_v))
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | loss={np.mean(losses):.4f} | "
            f"val_macro_f1={val_m.macro_f1:.4f} | val_bal_acc={val_m.balanced_accuracy:.4f}"
        )
        if val_m.macro_f1 >= best_f1:
            best_f1 = val_m.macro_f1
            torch.save({"model_state_dict": model.state_dict()}, cfg.classifier_checkpoint_path)

    # Final test evaluation + Grad-CAM overlays
    ckpt = torch.load(cfg.classifier_checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    y_true_t, y_pred_t, y_probs_t = [], [], []
    with torch.no_grad():
        for imgs, labels, _ in test_loader:
            logits = model(imgs.to(device))
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            y_probs_t.append(probs)
            y_pred_t.extend(np.argmax(probs, axis=-1).tolist())
            y_true_t.extend(labels.numpy().tolist())

    test_metrics = evaluate_classification_predictions(
        np.asarray(y_true_t),
        np.asarray(y_pred_t),
        y_probs=np.vstack(y_probs_t),
    )

    gradcam_dir = args.output_dir / "gradcam_samples"
    gradcam_dir.mkdir(parents=True, exist_ok=True)
    for _, row in splits.test.head(5).iterrows():
        img_bgr = cv2.imread(str(row["image_path"]), cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        overlay, _, _ = generate_gradcam_overlay(model, img_rgb, device=device)
        cv2.imwrite(
            str(gradcam_dir / f"{row['image_id']}_gradcam.png"),
            cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
        )

    report = {
        "backbone": "efficientnet_b0",
        "loss": args.loss,
        "macro_f1": test_metrics.macro_f1,
        "balanced_accuracy": test_metrics.balanced_accuracy,
        "per_class_recall": test_metrics.per_class_recall,
        "roc_auc_macro_ovr": test_metrics.roc_auc_macro_ovr,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "deep_metrics.json").write_text(json.dumps(report, indent=2))
    print("=== Deep EfficientNet-B0 Evaluation ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
