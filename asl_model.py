import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights


# ---------------------------------------------------------------------------
# Hyperparameters & constants
# ---------------------------------------------------------------------------
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_PHASE1 = 15
EPOCHS_PHASE2 = 15
FINE_TUNE_LAST_N_LAYERS = 30
PHASE1_LR = 1e-3
PHASE2_LR = 1e-4
RANDOM_SEED = 42
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
SUPPORTED_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"}

MODEL_PATH = "best_hand_sign_model.pt"
CLASS_NAMES_PATH = "class_names.json"
HISTORY_PATH = "training_history.json"
REPORT_PATH = "classification_report.txt"
CONFUSION_MATRIX_PATH = "confusion_matrix.png"
TRAINING_CURVES_PATH = "training_curves.png"
MODEL_SUMMARY_PATH = "model_summary.txt"
DEFAULT_DATASET_DIR = "asl_dataset"

PathLike = Union[str, os.PathLike]
ImageInput = Union[np.ndarray, Image.Image]


# ---------------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS.")
    else:
        device = torch.device("cpu")
        print("No GPU detected. Training will use CPU.")
    return device


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------
def discover_dataset(dataset_dir: PathLike) -> Tuple[List[str], List[str], np.ndarray]:
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

    class_dirs = sorted(
        [p for p in dataset_path.iterdir() if p.is_dir()],
        key=lambda p: p.name.lower(),
    )
    if not class_dirs:
        raise ValueError(f"No class folders found under {dataset_path}")

    class_names = [p.name for p in class_dirs]
    class_to_index = {name: idx for idx, name in enumerate(class_names)}
    image_paths: List[str] = []
    labels: List[int] = []

    for class_dir in class_dirs:
        for image_path in class_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                image_paths.append(str(image_path))
                labels.append(class_to_index[class_dir.name])

    if not image_paths:
        raise ValueError(f"No image files found under {dataset_path}")

    return class_names, image_paths, np.asarray(labels, dtype=np.int64)


def print_class_distribution(class_names: Sequence[str], labels: np.ndarray) -> Dict[str, int]:
    counts = np.bincount(labels, minlength=len(class_names))
    distribution = {class_names[i]: int(c) for i, c in enumerate(counts)}
    print("\nClass distribution:")
    for name, count in distribution.items():
        print(f"  {name}: {count}")
    return distribution


def should_use_class_weights(labels: np.ndarray, num_classes: int) -> bool:
    counts = np.bincount(labels, minlength=num_classes)
    median_count = float(np.median(counts))
    return median_count > 0 and bool(np.any(counts > 2 * median_count))


def compute_balanced_class_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    classes = np.arange(num_classes)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return weights.astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset & DataLoader
# ---------------------------------------------------------------------------
TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(degrees=8),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.9, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    # MobileNetV2 ImageNet normalisation
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

EVAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class ASLDataset(Dataset):
    def __init__(self, image_paths: List[str], labels: np.ndarray, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(self.labels[idx])


def stratified_split(
    image_paths: Sequence[str],
    labels: np.ndarray,
) -> Tuple[List[str], List[str], List[str], np.ndarray, np.ndarray, np.ndarray]:
    if abs(TRAIN_SPLIT + VAL_SPLIT + TEST_SPLIT - 1.0) > 1e-8:
        raise ValueError("Splits must sum to 1.0")

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        list(image_paths), labels,
        test_size=VAL_SPLIT + TEST_SPLIT,
        stratify=labels, random_state=RANDOM_SEED,
    )
    relative_test_size = TEST_SPLIT / (VAL_SPLIT + TEST_SPLIT)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels,
        test_size=relative_test_size,
        stratify=temp_labels, random_state=RANDOM_SEED,
    )
    return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels


def make_dataloader(
    image_paths: List[str],
    labels: np.ndarray,
    training: bool,
    class_weights: Optional[np.ndarray] = None,
) -> DataLoader:
    transform = TRAIN_TRANSFORMS if training else EVAL_TRANSFORMS
    dataset = ASLDataset(image_paths, labels, transform=transform)

    sampler = None
    shuffle = training
    if training and class_weights is not None:
        # WeightedRandomSampler replaces manual class-weight dicts
        sample_weights = class_weights[labels]
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights),
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle = False  # sampler and shuffle are mutually exclusive

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=min(4, os.cpu_count() or 1),
        pin_memory=torch.cuda.is_available(),
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(num_classes: int) -> nn.Module:
    backbone = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)

    # Freeze all backbone layers for Phase 1
    for param in backbone.parameters():
        param.requires_grad = False

    # Replace the classifier head
    in_features = backbone.classifier[1].in_features
    backbone.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.3),
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(256),
        nn.Linear(256, num_classes),
    )
    return backbone


def unfreeze_last_n_layers(model: nn.Module, n: int) -> None:
    """Unfreeze the last n layers of the MobileNetV2 features block for Phase 2."""
    all_feature_layers = list(model.features.children())
    layers_to_unfreeze = all_feature_layers[-n:]
    for layer in layers_to_unfreeze:
        for param in layer.parameters():
            param.requires_grad = True

    # Keep BatchNorm frozen to stabilise fine-tuning (mirrors TF version)
    for module in model.features.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for param in module.parameters():
                param.requires_grad = False


# ---------------------------------------------------------------------------
# Label-smoothing loss (replaces tf.keras.losses.CategoricalCrossentropy)
# ---------------------------------------------------------------------------
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing: float = 0.1, num_classes: int = 2):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        confidence = 1.0 - self.smoothing
        smooth_val = self.smoothing / (self.num_classes - 1)
        one_hot = torch.full_like(logits, smooth_val)
        one_hot.scatter_(1, targets.unsqueeze(1), confidence)
        log_probs = torch.log_softmax(logits, dim=1)
        return -(one_hot * log_probs).sum(dim=1).mean()


# ---------------------------------------------------------------------------
# Training loop helpers
# ---------------------------------------------------------------------------
def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[optim.Optimizer],
    device: torch.device,
    training: bool,
) -> Tuple[float, float]:
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if training and optimizer:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if training and optimizer:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def train_phase(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    smoothing: float,
    num_classes: int,
    device: torch.device,
    best_model_path: Path,
    phase_name: str,
) -> Dict[str, List[float]]:
    criterion = LabelSmoothingCrossEntropy(smoothing=smoothing, num_classes=num_classes).to(device)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.3, patience=3, min_lr=1e-7
    )

    history: Dict[str, List[float]] = {
        "accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []
    }
    best_val_acc = 0.0
    patience_counter = 0
    early_stop_patience = 7
    min_delta = 0.001

    print(f"\n{phase_name}")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, training=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, None, device, training=False
        )
        scheduler.step(val_loss)

        history["loss"].append(train_loss)
        history["accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(
            f"  Epoch {epoch:>3}/{epochs}  "
            f"loss={train_loss:.4f}  acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc + min_delta:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"    ✓ Saved best model (val_acc={val_acc:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"  Early stopping at epoch {epoch}.")
                break

    # Restore best weights
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    return history


def merge_histories(h1: Dict, h2: Dict) -> Dict[str, List[float]]:
    merged = {}
    for key in h1:
        merged[key] = h1[key] + h2.get(key, [])
    return merged


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def collect_predictions(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())
    return np.asarray(y_true), np.asarray(y_pred)


def top_confused_pairs(
    cm: np.ndarray, class_names: Sequence[str], top_n: int = 3
) -> List[Tuple[str, str, int]]:
    pairs = []
    for ti in range(cm.shape[0]):
        for pi in range(cm.shape[1]):
            if ti != pi and cm[ti, pi] > 0:
                pairs.append((class_names[ti], class_names[pi], int(cm[ti, pi])))
    return sorted(pairs, key=lambda x: x[2], reverse=True)[:top_n]


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    class_names: Sequence[str],
    output_dir: Path,
    device: torch.device,
) -> None:
    y_true, y_pred = collect_predictions(model, test_loader, device)
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    print("\nEvaluation:")
    print(f"  Accuracy:        {accuracy:.4f}")
    print(f"  Macro precision: {precision:.4f}")
    print(f"  Macro recall:    {recall:.4f}")
    print(f"  Macro F1:        {f1:.4f}")

    report = classification_report(y_true, y_pred, target_names=list(class_names), zero_division=0)
    (output_dir / REPORT_PATH).write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    norm_cm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        norm_cm, cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        square=True, cbar_kws={"label": "Normalized frequency"}, ax=ax,
    )
    ax.set_title("Normalized Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(output_dir / CONFUSION_MATRIX_PATH, dpi=180)
    plt.close(fig)

    print("\nTop confused class pairs:")
    confused = top_confused_pairs(cm, class_names)
    if not confused:
        print("  None")
    for true_name, pred_name, count in confused:
        print(f"  {true_name} vs {pred_name}: {count} misclassifications")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_training_curves(history: Dict[str, List[float]], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = np.arange(1, len(history.get("accuracy", [])) + 1)

    axes[0].plot(epochs, history["accuracy"], label="Train accuracy")
    axes[0].plot(epochs, history["val_accuracy"], label="Val accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["loss"], label="Train loss")
    axes[1].plot(epochs, history["val_loss"], label="Val loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / TRAINING_CURVES_PATH, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------
def load_class_names(class_names_path: PathLike = CLASS_NAMES_PATH) -> List[str]:
    with Path(class_names_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_input_image(image: ImageInput, input_color: str = "auto") -> torch.Tensor:
    if isinstance(image, Image.Image):
        pil_image = image.convert("RGB")
    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[-1] not in (3, 4):
            raise ValueError("Expected HxWx3 or HxWx4 array")
        arr = image[..., :3]
        # OpenCV BGR → RGB
        if input_color.lower() in ("bgr", "auto"):
            arr = arr[..., ::-1]
        pil_image = Image.fromarray(arr.astype(np.uint8))
    else:
        raise TypeError("image must be PIL.Image or numpy.ndarray")

    return EVAL_TRANSFORMS(pil_image)


def predict_sign(
    image: ImageInput,
    model: Optional[nn.Module] = None,
    class_names: Optional[Sequence[str]] = None,
    model_path: PathLike = MODEL_PATH,
    class_names_path: PathLike = CLASS_NAMES_PATH,
    input_color: str = "auto",
    num_classes: Optional[int] = None,
) -> dict:
    device = get_device()

    if class_names is None:
        class_names = load_class_names(class_names_path)

    if model is None:
        n = num_classes or len(class_names)
        model = build_model(num_classes=n)
        model.load_state_dict(torch.load(model_path, map_location=device))

    model.to(device).eval()
    tensor = normalize_input_image(image, input_color=input_color).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top_indices = np.argsort(probs)[-3:][::-1]
    return {
        "prediction": class_names[int(top_indices[0])],
        "confidence": float(probs[top_indices[0]]),
        "top3": [
            {"class": class_names[int(i)], "confidence": float(probs[i])}
            for i in top_indices
        ],
    }


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------
def train(dataset_dir: PathLike, output_dir: PathLike) -> None:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    device = get_device()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    class_names, image_paths, labels = discover_dataset(dataset_dir)
    distribution = print_class_distribution(class_names, labels)
    print(f"\nDetected {len(class_names)} classes and {len(image_paths)} images.")

    class_weights = None
    if should_use_class_weights(labels, len(class_names)):
        class_weights = compute_balanced_class_weights(labels, len(class_names))
        print("\nClass imbalance detected (>2x median). Using WeightedRandomSampler.")
    else:
        print("\nNo severe class imbalance detected. Training without class weights.")

    train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = stratified_split(
        image_paths, labels
    )
    train_loader = make_dataloader(train_paths, train_labels, training=True, class_weights=class_weights)
    val_loader   = make_dataloader(val_paths,   val_labels,   training=False)
    test_loader  = make_dataloader(test_paths,  test_labels,  training=False)

    model = build_model(num_classes=len(class_names)).to(device)
    best_path = output_path / MODEL_PATH

    # Save model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary = f"Total parameters:     {total_params:,}\nTrainable parameters: {trainable:,}\n"
    (output_path / MODEL_SUMMARY_PATH).write_text(summary, encoding="utf-8")

    # Phase 1 — train head only
    history1 = train_phase(
        model, train_loader, val_loader,
        epochs=EPOCHS_PHASE1,
        lr=PHASE1_LR,
        smoothing=0.1,
        num_classes=len(class_names),
        device=device,
        best_model_path=best_path,
        phase_name="Phase 1: training classifier head (backbone frozen)",
    )

    # Phase 2 — unfreeze last N backbone layers
    unfreeze_last_n_layers(model, FINE_TUNE_LAST_N_LAYERS)
    history2 = train_phase(
        model, train_loader, val_loader,
        epochs=EPOCHS_PHASE2,
        lr=PHASE2_LR,
        smoothing=0.05,
        num_classes=len(class_names),
        device=device,
        best_model_path=best_path,
        phase_name=f"Phase 2: fine-tuning last {FINE_TUNE_LAST_N_LAYERS} backbone layers",
    )

    merged = merge_histories(history1, history2)

    # Save artifacts
    (output_path / CLASS_NAMES_PATH).write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )
    (output_path / HISTORY_PATH).write_text(
        json.dumps({"class_distribution": distribution, "history": merged}, indent=2),
        encoding="utf-8",
    )
    plot_training_curves(merged, output_path)
    evaluate_model(model, test_loader, class_names, output_path, device)

    print(f"\nDone. Artifacts saved to: {output_path.resolve()}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a production-ready ASL classifier with PyTorch.")
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_DIR,
        help=(
            "Path to ASL dataset folder, with one subfolder per class "
            f"(default: {DEFAULT_DATASET_DIR})."
        ),
    )
    parser.add_argument("--output", default=".", help="Directory where model artifacts will be written.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(dataset_dir=args.dataset, output_dir=args.output)
