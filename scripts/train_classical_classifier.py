"""Train & evaluate Classical ML (Random Forest / SVM) on ABCD + GLCM features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ipcv.classifier import (
    build_classical_classifier,
    evaluate_classification_predictions,
    save_classical_classifier,
)
from src.ipcv.config import CLASS_NAMES, IPCVConfig
from src.ipcv.dataset import (
    create_grouped_splits,
    load_ham10000_metadata,
    load_isic2018_metadata,
)
from src.ipcv.features import extract_abcd_glcm_features
from src.ipcv.preprocessing import run_classical_preprocessing
from src.ipcv.segmentation import segment_lesion_otsu


def _extract_split_features(df, target_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for _, row in df.iterrows():
        img_bgr = cv2.imread(str(row["image_path"]), cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        prep = run_classical_preprocessing(img_rgb, target_size=target_size)

        mask_path = str(row.get("mask_path", ""))
        if mask_path and Path(mask_path).exists():
            mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = (cv2.resize(mask_gray, target_size, interpolation=cv2.INTER_NEAREST) > 127).astype(
                np.uint8
            ) * 255
        else:
            mask = segment_lesion_otsu(prep.clahe_rgb)

        feats = extract_abcd_glcm_features(prep.hair_inpainted_rgb, mask)
        xs.append(feats.to_feature_vector())
        ys.append(int(row["label_idx"]))
    return np.vstack(xs), np.asarray(ys, dtype=np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train classical RF/SVM classifier on ABCD+GLCM.")
    parser.add_argument("--dataset", choices=["isic2018", "ham10000", "samples"], default="samples")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--model", choices=["rf", "svm"], default="rf")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "classical_cls")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = IPCVConfig()
    data_dir = args.data_dir or (cfg.data_dir / ("samples" if args.dataset == "samples" else args.dataset))

    if args.dataset == "isic2018":
        df = load_isic2018_metadata(data_dir, task="classification")
    else:
        df = load_ham10000_metadata(data_dir, require_masks=False)

    splits = create_grouped_splits(df, group_col="lesion_id", label_col="dx", seed=cfg.random_seed)
    X_train, y_train = _extract_split_features(splits.train, cfg.seg_image_size)
    X_test, y_test = _extract_split_features(splits.test, cfg.seg_image_size)

    clf = build_classical_classifier(model_type=args.model, random_state=cfg.random_seed)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    raw_probs = clf.predict_proba(X_test)
    full_probs = np.zeros((len(y_test), len(CLASS_NAMES)), dtype=np.float64)
    clf_classes = clf.named_steps["clf"].classes_
    for col_idx, cls_idx in enumerate(clf_classes):
        full_probs[:, int(cls_idx)] = raw_probs[:, col_idx]

    metrics = evaluate_classification_predictions(y_test, y_pred, y_probs=full_probs)
    save_classical_classifier(clf, cfg.classical_classifier_path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model": args.model,
        "macro_f1": metrics.macro_f1,
        "balanced_accuracy": metrics.balanced_accuracy,
        "per_class_recall": metrics.per_class_recall,
        "roc_auc_macro_ovr": metrics.roc_auc_macro_ovr,
    }
    (args.output_dir / "classical_metrics.json").write_text(json.dumps(report, indent=2))
    print("=== Classical ABCD+GLCM Classifier Evaluation ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
