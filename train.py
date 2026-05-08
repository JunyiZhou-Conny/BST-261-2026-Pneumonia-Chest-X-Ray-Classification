"""
Pneumonia chest X-ray classification — training script.

DenseNet-121 with frozen early layers, heavy data augmentation,
Mixup regularization, and cosine annealing LR schedule.

Usage: python train.py
       python train.py > run.log 2>&1
"""

import os
import time
import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models

from prepare import (
    TIME_BUDGET, IMAGE_SIZE, NUM_CLASSES, IMAGENET_MEAN, IMAGENET_STD,
    NUM_WORKERS, find_data_dir, get_train_val_split, ChestXrayDataset,
    evaluate_accuracy, generate_submission,
)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

BATCH_SIZE = 32
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-2
WARMUP_RATIO = 0.05
LABEL_SMOOTHING = 0.1
DROPOUT = 0.3
MIXUP_ALPHA = 0.2
MODEL_NAME = "densenet121"

# ---------------------------------------------------------------------------
# Data augmentation
# ---------------------------------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.RandomGrayscale(p=0.05),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
])

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model():
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)

    for name, param in model.named_parameters():
        if name.startswith("features.denseblock1") or name.startswith("features.transition1") or \
           name.startswith("features.conv0") or name.startswith("features.norm0"):
            param.requires_grad = False

    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(DROPOUT),
        nn.Linear(in_features, NUM_CLASSES),
    )
    return model

# ---------------------------------------------------------------------------
# Optimizer & scheduler
# ---------------------------------------------------------------------------

def build_optimizer(model):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)


def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    return 0.5 * (1 + math.cos(math.pi * (progress - WARMUP_RATIO) / (1 - WARMUP_RATIO)))

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()
torch.manual_seed(42)
torch.cuda.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

data_dir = find_data_dir()
train_samples, val_samples = get_train_val_split(data_dir)
print(f"Train: {len(train_samples)} | Val: {len(val_samples)}")

train_dataset = ChestXrayDataset(train_samples, transform=train_transform)
train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
)

model = build_model()
model = model.to(device)
num_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model: {MODEL_NAME}")
print(f"Parameters: {num_params:,} total, {trainable_params:,} trainable")

optimizer = build_optimizer(model)
criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

print(f"Time budget: {TIME_BUDGET}s")
print(f"Batch size: {BATCH_SIZE}")
print(f"Learning rate: {LEARNING_RATE}")

# ---------------------------------------------------------------------------
# Training loop (time-budgeted)
# ---------------------------------------------------------------------------

total_training_time = 0.0
step = 0
epoch = 0
smooth_train_loss = 0.0

model.train()

while total_training_time < TIME_BUDGET:
    epoch += 1
    for images, labels in train_loader:
        t0 = time.time()

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        progress = min(total_training_time / TIME_BUDGET, 1.0)
        lrm = get_lr_multiplier(progress)
        for param_group in optimizer.param_groups:
            param_group["lr"] = LEARNING_RATE * lrm

        # Mixup
        lam = torch.distributions.Beta(MIXUP_ALPHA, MIXUP_ALPHA).sample().item()
        idx = torch.randperm(images.size(0), device=device)
        mixed_images = lam * images + (1 - lam) * images[idx]
        outputs = model(mixed_images)
        loss = lam * criterion(outputs, labels) + (1 - lam) * criterion(outputs, labels[idx])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        step += 1
        torch.cuda.synchronize() if device.type == "cuda" else None
        total_training_time += time.time() - t0

        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * loss.item()
        debiased_loss = smooth_train_loss / (1 - ema_beta ** step)

        if step % 50 == 0:
            pct = 100 * progress
            remaining = max(0, TIME_BUDGET - total_training_time)
            print(f"  step {step:05d} ({pct:.1f}%) | loss: {debiased_loss:.4f} | "
                  f"epoch: {epoch} | remaining: {remaining:.0f}s")

        if total_training_time >= TIME_BUDGET:
            break

print(f"\nTraining complete: {step} steps, {epoch} epochs, {total_training_time:.1f}s")

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

results = evaluate_accuracy(model, data_dir, batch_size=BATCH_SIZE, device=device)

t_end = time.time()
peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if device.type == "cuda" else 0

print("---")
print(f"val_accuracy:     {results['accuracy']:.6f}")
print(f"balanced_acc:     {results['balanced_accuracy']:.6f}")
print(f"val_correct:      {results['correct']}/{results['total']}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
print(f"model_name:       {MODEL_NAME}")

# ---------------------------------------------------------------------------
# Generate submission
# ---------------------------------------------------------------------------

os.makedirs("submissions", exist_ok=True)
generate_submission(model, output_path="submissions/submission.csv",
                    data_dir=data_dir, batch_size=BATCH_SIZE, device=device)
