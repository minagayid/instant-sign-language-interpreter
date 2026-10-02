"""Frame encoder plus temporal models for isolated WLASL gloss recognition."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class FrameEncoder(nn.Module):
    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.pool = backbone.avgpool
        self.output_dim = backbone.classifier[0].in_features

    def forward(self, frames: Tensor) -> Tensor:
        x = self.features(frames)
        return self.pool(x).flatten(1)


class TemporalTransformer(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int, max_frames: int = 32, heads: int = 8, layers: int = 3):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, feature_dim))
        self.position = nn.Parameter(torch.zeros(1, max_frames + 1, feature_dim))
        layer = nn.TransformerEncoderLayer(feature_dim, heads, feature_dim * 4, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(feature_dim)
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, sequence: Tensor) -> Tensor:
        batch = sequence.size(0)
        cls = self.cls.expand(batch, -1, -1)
        x = torch.cat([cls, sequence], dim=1)
        x = self.encoder(x + self.position[:, :x.size(1)])
        return self.head(self.norm(x[:, 0]))


class TemporalLSTM(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int, hidden: int = 512, layers: int = 2):
        super().__init__()
        self.rnn = nn.LSTM(feature_dim, hidden, layers, batch_first=True, dropout=0.2 if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, sequence: Tensor) -> Tensor:
        _, (hidden, _) = self.rnn(sequence)
        return self.head(hidden[-1])


class TemporalSignModel(nn.Module):
    def __init__(self, num_classes: int, frames: int = 16, architecture: str = "transformer", pretrained_backbone: bool = False):
        super().__init__()
        self.frames = frames
        self.architecture = architecture
        self.frame_encoder = FrameEncoder(pretrained=pretrained_backbone)
        if architecture == "lstm":
            self.temporal = TemporalLSTM(self.frame_encoder.output_dim, num_classes)
        elif architecture == "transformer":
            self.temporal = TemporalTransformer(self.frame_encoder.output_dim, num_classes, max_frames=frames)
        else:
            raise ValueError("architecture must be 'transformer' or 'lstm'")

    def forward(self, video: Tensor) -> Tensor:
        batch, frames, channels, height, width = video.shape
        if frames > self.frames:
            raise ValueError(f"received {frames} frames, model supports at most {self.frames}")
        features = self.frame_encoder(video.reshape(batch * frames, channels, height, width))
        return self.temporal(features.reshape(batch, frames, -1))


def build_temporal_model(num_classes: int, frames: int = 16, architecture: str = "transformer", pretrained_backbone: bool = False) -> TemporalSignModel:
    return TemporalSignModel(num_classes, frames, architecture, pretrained_backbone)


def save_temporal_checkpoint(model: TemporalSignModel, classes: list[str], path: str) -> None:
    torch.save({"state_dict": model.state_dict(), "classes": classes, "frames": model.frames, "architecture": model.architecture}, path)


def load_temporal_checkpoint(path: str, device: str = "cpu") -> tuple[TemporalSignModel, list[str]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = build_temporal_model(len(payload["classes"]), payload["frames"], payload["architecture"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), payload["classes"]
