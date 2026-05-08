"""
Pneumonia chest X-ray classification — fixed infrastructure.
DO NOT MODIFY THIS FILE. The agent only modifies train.py.

Provides:
  - Data loading and 90/10 stratified train/val split
  - Evaluation function (accuracy on fixed val set)
  - Submission generation for Kaggle
  - Constants (TIME_BUDGET, IMAGE_SIZE, etc.)

Usage:
  python prepare.py              # verify data and print split stats
  python prepare.py --download   # download data via kagglehub
"""

import os
import math
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
import pandas as pd

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300           # training time budget in seconds (5 min default, calibrate on your GPU)
IMAGE_SIZE = 224            # standard ImageNet input size
NUM_CLASSES = 2
CLASSES = ["NORMAL", "PNEUMONIA"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}
VAL_RATIO = 0.1            # 90/10 split
RANDOM_STATE = 42
NUM_WORKERS = 4

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------------------
# Data directory discovery
# ---------------------------------------------------------------------------

def find_data_dir():
    """Find the chest_xray data directory. Checks several common locations."""
    candidates = [
        os.environ.get("CHEST_XRAY_DATA_DIR", ""),
        os.path.join(os.path.dirname(__file__), "data"),
        os.path.join(os.path.dirname(__file__), "chest_xray"),
        os.path.expanduser("~/.cache/kagglehub/competitions/bst-261-2026-pneumonia-chest-x-ray-classification"),
    ]
    for path in candidates:
        if path and os.path.isdir(path):
            if os.path.isdir(os.path.join(path, "train")):
                return path
            for sub in os.listdir(path):
                sub_path = os.path.join(path, sub)
                if os.path.isdir(sub_path) and os.path.isdir(os.path.join(sub_path, "train")):
                    return sub_path
    raise FileNotFoundError(
        "Could not find chest_xray data directory. "
        "Set CHEST_XRAY_DATA_DIR env var or place data in ./data/ with train/, val/, test/ subfolders."
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ChestXrayDataset(Dataset):
    """Simple dataset that loads images from a list of (path, label) pairs."""

    def __init__(self, samples, transform=None):
        self.samples = samples  # list of (filepath, label_int)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def _collect_labeled_images(data_dir):
    """Walk train/ and val/ folders, return list of (filepath, label_int)."""
    samples = []
    for split in ["train", "val"]:
        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            continue
        for class_name in CLASSES:
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in sorted(os.listdir(class_dir)):
                fpath = os.path.join(class_dir, fname)
                if os.path.isfile(fpath) and fname.lower().endswith((".jpeg", ".jpg", ".png")):
                    samples.append((fpath, CLASS_TO_IDX[class_name]))
    return samples


def _collect_test_images(data_dir):
    """Collect test images (unlabeled). Returns list of (filepath, filename)."""
    test_dir = os.path.join(data_dir, "test")
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Test directory not found: {test_dir}")
    images = []
    for entry in sorted(os.listdir(test_dir)):
        entry_path = os.path.join(test_dir, entry)
        if os.path.isfile(entry_path) and entry.lower().endswith((".jpeg", ".jpg", ".png")):
            images.append((entry_path, entry))
            continue
        if not os.path.isdir(entry_path):
            continue
        for fname in sorted(os.listdir(entry_path)):
            fpath = os.path.join(entry_path, fname)
            if os.path.isfile(fpath) and fname.lower().endswith((".jpeg", ".jpg", ".png")):
                images.append((fpath, fname))
    return images


# ---------------------------------------------------------------------------
# Train/Val split
# ---------------------------------------------------------------------------

def get_train_val_split(data_dir=None):
    """
    Returns (train_samples, val_samples) as lists of (filepath, label_int).
    Uses a fixed 90/10 stratified split with RANDOM_STATE=42.
    Merges the original train/ and val/ folders into one pool first.
    """
    if data_dir is None:
        data_dir = find_data_dir()
    all_samples = _collect_labeled_images(data_dir)
    if len(all_samples) == 0:
        raise RuntimeError(f"No images found in {data_dir}/train/ or {data_dir}/val/")

    paths, labels = zip(*all_samples)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths, labels,
        test_size=VAL_RATIO,
        stratify=labels,
        random_state=RANDOM_STATE,
    )
    train_samples = list(zip(train_paths, train_labels))
    val_samples = list(zip(val_paths, val_labels))
    return train_samples, val_samples


# ---------------------------------------------------------------------------
# Standard eval transform (no augmentation — used for val and test)
# ---------------------------------------------------------------------------

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE — this is the fixed metric)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_accuracy(model, data_dir=None, batch_size=32, device=None):
    """
    Evaluate model on the fixed validation split.
    Returns a dict with 'accuracy', 'balanced_accuracy', 'correct', 'total'.
    """
    if device is None:
        device = next(model.parameters()).device
    if data_dir is None:
        data_dir = find_data_dir()

    _, val_samples = get_train_val_split(data_dir)
    val_dataset = ChestXrayDataset(val_samples, transform=eval_transform)
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    model.eval()
    all_preds = []
    all_labels = []
    for images, labels in val_loader:
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_labels.append(labels)

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    correct = (all_preds == all_labels).sum().item()
    total = len(all_labels)
    accuracy = correct / total
    bal_acc = balanced_accuracy_score(all_labels.numpy(), all_preds.numpy())

    return {
        "accuracy": accuracy,
        "balanced_accuracy": bal_acc,
        "correct": correct,
        "total": total,
    }


# ---------------------------------------------------------------------------
# Submission generation
# ---------------------------------------------------------------------------

def generate_submission(model, output_path="submission.csv", data_dir=None,
                        batch_size=32, device=None):
    """
    Run inference on test images and write a Kaggle submission CSV.
    CSV format: filename (without extension), predicted class label.
    """
    if device is None:
        device = next(model.parameters()).device
    if data_dir is None:
        data_dir = find_data_dir()

    test_images = _collect_test_images(data_dir)
    if len(test_images) == 0:
        raise RuntimeError(f"No test images found in {data_dir}/test/")

    test_dataset = ChestXrayDataset(
        [(p, 0) for p, _ in test_images],  # dummy label
        transform=eval_transform,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    model.eval()
    all_preds = []
    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu()
            all_preds.append(preds)

    all_preds = torch.cat(all_preds)
    filenames = [fname for _, fname in test_images]
    labels = [IDX_TO_CLASS[p.item()] for p in all_preds]

    df = pd.DataFrame({"Id": filenames, "class": labels})
    df.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path} ({len(df)} predictions)")
    return df


# ---------------------------------------------------------------------------
# Main — verify data and print split statistics
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare and verify chest X-ray data")
    parser.add_argument("--download", action="store_true",
                        help="Download data via kagglehub")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Override data directory path")
    args = parser.parse_args()

    if args.download:
        try:
            import kagglehub
            path = kagglehub.competition_download(
                "bst-261-2026-pneumonia-chest-x-ray-classification"
            )
            print(f"Downloaded to: {path}")
        except ImportError:
            print("kagglehub not installed. Run: pip install kagglehub")
            exit(1)

    if args.data_dir:
        os.environ["CHEST_XRAY_DATA_DIR"] = args.data_dir

    data_dir = find_data_dir()
    print(f"Data directory: {data_dir}")

    train_samples, val_samples = get_train_val_split(data_dir)
    train_labels = [l for _, l in train_samples]
    val_labels = [l for _, l in val_samples]

    print(f"\n--- Split Statistics ---")
    print(f"Total labeled images: {len(train_samples) + len(val_samples)}")
    print(f"Train: {len(train_samples)}")
    for c in CLASSES:
        count = sum(1 for l in train_labels if l == CLASS_TO_IDX[c])
        print(f"  {c}: {count}")
    print(f"Val:   {len(val_samples)}")
    for c in CLASSES:
        count = sum(1 for l in val_labels if l == CLASS_TO_IDX[c])
        print(f"  {c}: {count}")

    test_images = _collect_test_images(data_dir)
    print(f"Test:  {len(test_images)} (unlabeled)")

    print(f"\nTime budget: {TIME_BUDGET}s")
    print(f"Image size:  {IMAGE_SIZE}")
    print(f"\nReady to train!")
