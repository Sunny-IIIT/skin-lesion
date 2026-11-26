"""Classical (RF/SVM on ABCD+GLCM) and Deep (EfficientNet-B0) skin lesion classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Literal, Optional

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from torchvision.transforms import functional as TF

from src.ipcv.config import CLASS_NAMES, FULL_CLASS_LABELS, IMAGENET_MEAN, IMAGENET_STD


@dataclass(frozen=True)
class ClassificationMetrics:
    """Comprehensive multi-class evaluation metrics for imbalanced lesion classification."""

    macro_f1: float
    balanced_accuracy: float
    per_class_recall: dict[str, float]
    roc_auc_macro_ovr: Optional[float]


def evaluate_classification_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray] = None,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> ClassificationMetrics:
    """Compute macro F1, balanced accuracy, per-class recall, and macro OvR ROC-AUC."""
    labels = list(range(len(class_names)))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_recall = {
        name: round(float(rec), 4) for name, rec in zip(class_names, recalls)
    }

    roc_auc: Optional[float] = None
    if y_probs is not None:
        unique_classes = np.unique(y_true)
        if len(unique_classes) >= 2:
            try:
                if len(unique_classes) == len(class_names):
                    roc_auc = float(
                        roc_auc_score(
                            y_true,
                            y_probs,
                            multi_class="ovr",
                            average="macro",
                            labels=labels,
                        )
                    )
                else:
                    # Subset of classes present (e.g. small validation batch)
                    sub_probs = y_probs[:, unique_classes]
                    row_sums = np.clip(sub_probs.sum(axis=1, keepdims=True), 1e-8, None)
                    sub_probs = sub_probs / row_sums
                    remap = {cls_idx: i for i, cls_idx in enumerate(unique_classes)}
                    y_mapped = np.array([remap[int(c)] for c in y_true])
                    if len(unique_classes) == 2:
                        roc_auc = float(roc_auc_score(y_mapped, sub_probs[:, 1]))
                    else:
                        roc_auc = float(
                            roc_auc_score(y_mapped, sub_probs, multi_class="ovr", average="macro")
                        )
            except ValueError:
                roc_auc = None

    return ClassificationMetrics(
        macro_f1=round(macro_f1, 4),
        balanced_accuracy=round(bal_acc, 4),
        per_class_recall=per_class_recall,
        roc_auc_macro_ovr=round(roc_auc, 4) if roc_auc is not None else None,
    )


def build_classical_classifier(
    model_type: Literal["rf", "svm"] = "rf",
    random_state: int = 42,
) -> Pipeline:
    """Build a scikit-learn classical classifier pipeline for ABCD + GLCM features."""
    if model_type == "svm":
        estimator = SVC(
            C=2.0,
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=random_state,
        )
    else:
        estimator = RandomForestClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ]
    )


def save_classical_classifier(pipeline: Pipeline, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as fh:
        pickle.dump(pipeline, fh)
    return output_path


def load_classical_classifier(checkpoint_path: Path) -> Pipeline:
    with checkpoint_path.open("rb") as fh:
        return pickle.load(fh)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional inverse-frequency class weights."""

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else None)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        targets_long = targets.long()

        pt = probs.gather(1, targets_long.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, targets_long.unsqueeze(1)).squeeze(1)
        focal_factor = torch.pow((1.0 - pt).clamp(min=0.0, max=1.0), self.gamma)

        loss = -focal_factor * log_pt
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device).gather(0, targets_long)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_efficientnet_classifier(
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Create an EfficientNet-B0 classifier with offline-safe pretrained weight fallback."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    try:
        model = efficientnet_b0(weights=weights)
    except Exception:
        model = efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def load_classifier_for_inference(
    checkpoint_path: Optional[Path],
    num_classes: int = len(CLASS_NAMES),
    device: Optional[torch.device] = None,
) -> tuple[nn.Module, bool]:
    """Load trained EfficientNet-B0 checkpoint if present; else initialize fresh model."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights_loaded = False
    if checkpoint_path is not None and checkpoint_path.exists():
        model = build_efficientnet_classifier(num_classes=num_classes, pretrained=False)
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
        model.load_state_dict(sd)
        weights_loaded = True
    else:
        model = build_efficientnet_classifier(num_classes=num_classes, pretrained=True)

    model.to(device)
    model.eval()
    return model, weights_loaded


def preprocess_crop_for_classifier(
    crop_rgb: np.ndarray,
    image_size: tuple[int, int] = (224, 224),
) -> tuple[torch.Tensor, np.ndarray]:
    """Resize padded lesion crop to 224x224 and normalize for EfficientNet-B0."""
    resized = cv2.resize(crop_rgb, image_size, interpolation=cv2.INTER_AREA)
    tensor = TF.to_tensor(resized)
    normalized = TF.normalize(tensor, mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))
    return normalized.unsqueeze(0), resized


@torch.no_grad()
def predict_class_probabilities(
    model: nn.Module,
    crop_rgb: np.ndarray,
    device: torch.device,
    image_size: tuple[int, int] = (224, 224),
) -> tuple[list[dict[str, object]], int, np.ndarray]:
    """Run forward pass and return sorted class probabilities + top class index + 224x224 crop."""
    input_tensor, resized_crop = preprocess_crop_for_classifier(crop_rgb, image_size=image_size)
    logits = model(input_tensor.to(device))
    probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()

    ranked = sorted(
        [
            {
                "code": code,
                "label": FULL_CLASS_LABELS[code],
                "probability": float(probs[idx]),
            }
            for idx, code in enumerate(CLASS_NAMES)
        ],
        key=lambda item: float(item["probability"]),
        reverse=True,
    )
    top_idx = int(np.argmax(probs))
    return ranked, top_idx, resized_crop
