from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from signlang.model import build_model, save_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/sign-language-digits")
    parser.add_argument("--output", default="artifacts/sign_digits.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(p=0.2),
        transforms.RandomRotation(8), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(args.data_dir, transform=transform)
    if len(dataset) < 20 or len(dataset.classes) < 2:
        raise ValueError("Need a real ImageFolder dataset with at least 20 images and 2 classes.")
    val_size = max(1, int(0.2 * len(dataset)))
    train_set, val_set = random_split(dataset, [len(dataset) - val_size, val_size], generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = build_model(len(dataset.classes)).to(device)
    criterion = nn.CrossEntropyLoss(); optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_acc = -1.0
    for epoch in range(args.epochs):
        model.train(); seen = correct = 0; running = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(); logits = model(images); loss = criterion(logits, labels); loss.backward(); optimizer.step()
            running += loss.item() * labels.size(0); correct += (logits.argmax(1) == labels).sum().item(); seen += labels.size(0)
        model.eval(); val_correct = val_seen = 0
        with torch.inference_mode():
            for images, labels in val_loader:
                logits = model(images.to(device)); val_correct += (logits.argmax(1).cpu() == labels).sum().item(); val_seen += labels.size(0)
        val_acc = val_correct / val_seen
        print(f"epoch={epoch+1}/{args.epochs} train_loss={running/seen:.4f} train_acc={correct/seen:.3f} val_acc={val_acc:.3f}")
        if val_acc > best_acc:
            best_acc = val_acc; save_checkpoint(model, dataset.classes, args.output)
    print(f"Best validation accuracy: {best_acc:.3f}; checkpoint: {args.output}")


if __name__ == "__main__":
    main()
