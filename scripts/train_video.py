from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from signlang.temporal import build_temporal_model, save_temporal_checkpoint
from signlang.video import sample_video


class WLASLVideoDataset(Dataset):
    def __init__(self, manifest: str, videos: str, classes: list[str], frames: int):
        self.videos = Path(videos); self.frames = frames; self.classes = classes; self.index = {c: i for i, c in enumerate(classes)}
        self.rows = []
        for line in Path(manifest).read_text().splitlines():
            row = json.loads(line)
            if row["gloss"] in self.index and (self.videos / f'{row["video_id"]}.mp4').exists(): self.rows.append(row)
        if not self.rows: raise ValueError("No matching local videos. Download WLASL clips separately and put them in --videos.")
    def __len__(self): return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        clip = sample_video(self.videos / f'{row["video_id"]}.mp4', self.frames, max(0, row.get("frame_start", 1)-1), row.get("frame_end", -1))
        return clip, self.index[row["gloss"]]


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument('--manifest', required=True); p.add_argument('--videos', required=True); p.add_argument('--output', default='artifacts/wlasl_transformer.pt'); p.add_argument('--frames', type=int, default=16); p.add_argument('--epochs', type=int, default=10); p.add_argument('--batch-size', type=int, default=4); p.add_argument('--architecture', choices=['transformer','lstm'], default='transformer'); p.add_argument('--limit-classes', type=int, default=0); p.add_argument('--seed', type=int, default=42)
    args = p.parse_args(); random.seed(args.seed); torch.manual_seed(args.seed)
    all_classes = sorted({json.loads(line)['gloss'] for line in Path(args.manifest).read_text().splitlines()}); classes = all_classes[:args.limit_classes] if args.limit_classes else all_classes
    dataset = WLASLVideoDataset(args.manifest, args.videos, classes, args.frames); loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'; model = build_temporal_model(len(classes), args.frames, args.architecture, pretrained_backbone=True).to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4); criterion = nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train(); correct = seen = 0; loss_sum = 0.0
        for clips, labels in loader:
            clips, labels = clips.to(device), labels.to(device); optimizer.zero_grad(); logits = model(clips); loss = criterion(logits, labels); loss.backward(); optimizer.step(); loss_sum += loss.item() * labels.size(0); correct += (logits.argmax(1) == labels).sum().item(); seen += labels.size(0)
        print(f'epoch={epoch+1}/{args.epochs} loss={loss_sum/seen:.4f} accuracy={correct/seen:.3f}')
    Path(args.output).parent.mkdir(parents=True, exist_ok=True); save_temporal_checkpoint(model, classes, args.output); print(f'checkpoint={args.output} classes={len(classes)}')


if __name__ == '__main__': main()
