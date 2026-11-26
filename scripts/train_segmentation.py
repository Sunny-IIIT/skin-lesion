"""Train smp.Unet segmentation model and benchmark against Classical Otsu baseline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ipcv.config import IPCVConfig
from src.ipcv.dataset import (
    SkinLesionSegmentationDataset,
    create_grouped_splits,
    load_ham10000_metadata,
    load_isic2018_metadata,
)
from src.ipcv.preprocessing import run_classical_preprocessing
from src.ipcv.segmentation import (
    DiceBCELoss,
    SegmentationMetrics,
    build_unet_model,
    compute_segmentation_metrics,
    evaluate_segmentation_comparison,
    predict_unet_mask,
    save_comparison_grid,
    segment_lesion_otsu,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & benchmark Skin Lesion U-Net vs Otsu.")
    parser.add_argument("--dataset", choices=["isic2018", "ham10000", "samples"], default="samples")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "segmentation")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = IPCVConfig(unet_encoder=args.encoder)
    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)

    data_dir = args.data_dir
    if data_dir is None:
        data_dir = cfg.data_dir / ("samples" if args.dataset == "samples" else args.dataset)

    if args.dataset == "isic2018":
        df = load_isic2018_metadata(data_dir, task="segmentation")
    else:
        df = load_ham10000_metadata(data_dir, require_masks=True)

    splits = create_grouped_splits(df, group_col="lesion_id", label_col="dx", seed=cfg.random_seed)
    print(
        f"Grouped splits -> train: {len(splits.train)}, val: {len(splits.val)}, test: {len(splits.test)} "
        "(zero lesion overlap verified)"
    )

    train_ds = SkinLesionSegmentationDataset(splits.train, image_size=cfg.seg_image_size, augment=True)
    val_ds = SkinLesionSegmentationDataset(splits.val, image_size=cfg.seg_image_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(args.batch_size, len(val_ds)), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unet_model(
        encoder_name=args.encoder,
        encoder_weights=None if args.no_pretrained else "imagenet",
    ).to(device)

    criterion = DiceBCELoss(dice_weight=0.5, bce_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_dice = -1.0
    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses: list[float] = []
        for imgs, masks, _ in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_dices: list[float] = []
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs = imgs.to(device)
                probs = torch.sigmoid(model(imgs)).cpu().numpy()
                gts = masks.numpy()
                for p, g in zip(probs, gts):
                    m = compute_segmentation_metrics((p[0] >= 0.5).astype(np.uint8) * 255, g[0] * 255)
                    val_dices.append(m.dice)

        mean_val_dice = float(np.mean(val_dices)) if val_dices else 0.0
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={np.mean(train_losses):.4f} | val_dice={mean_val_dice:.4f}"
        )
        if mean_val_dice >= best_val_dice:
            best_val_dice = mean_val_dice
            torch.save(
                {"encoder_name": args.encoder, "model_state_dict": model.state_dict()},
                cfg.unet_checkpoint_path,
            )

    # Benchmark Otsu vs trained U-Net on test split
    checkpoint = torch.load(cfg.unet_checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    otsu_results: list[SegmentationMetrics] = []
    unet_results: list[SegmentationMetrics] = []
    grids_dir = args.output_dir / "comparison_grids"
    grids_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in splits.test.iterrows():
        img_bgr = cv2.imread(str(row["image_path"]), cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        gt_gray = cv2.imread(str(row["mask_path"]), cv2.IMREAD_GRAYSCALE)
        gt_resized = (cv2.resize(gt_gray, cfg.seg_image_size, interpolation=cv2.INTER_NEAREST) > 127).astype(
            np.uint8
        ) * 255

        prep = run_classical_preprocessing(img_rgb, target_size=cfg.seg_image_size)
        otsu_mask = segment_lesion_otsu(prep.clahe_rgb)
        unet_mask, _ = predict_unet_mask(model, prep.clahe_rgb, device=device)

        otsu_m = compute_segmentation_metrics(otsu_mask, gt_resized)
        unet_m = compute_segmentation_metrics(unet_mask, gt_resized)
        otsu_results.append(otsu_m)
        unet_results.append(unet_m)

        if idx < 8:
            save_comparison_grid(
                original_rgb=prep.resized_rgb,
                hair_inpainted_rgb=prep.hair_inpainted_rgb,
                clahe_rgb=prep.clahe_rgb,
                otsu_mask=otsu_mask,
                unet_mask=unet_mask,
                ground_truth_mask=gt_resized,
                output_path=grids_dir / f"{row['image_id']}_grid.png",
                title=f"{row['image_id']} | Otsu Dice={otsu_m.dice:.3f} vs U-Net Dice={unet_m.dice:.3f}",
            )

    summary_df = evaluate_segmentation_comparison(otsu_results, unet_results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.output_dir / "benchmark_otsu_vs_unet.csv", index=False)
    print("\n=== Classical Otsu vs Deep U-Net Benchmark ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
