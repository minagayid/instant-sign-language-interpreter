"""Sequence classifier over MediaPipe landmark features.

A small unidirectional GRU: it runs in a few milliseconds per window on a CPU,
which is what a live webcam loop needs, and it can consume a streaming window
without waiting for future frames.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

FEATURE_DIM = 156


class SignGRU(nn.Module):
    """GRU over landmark frames.

    With use_velocity the model also sees frame-to-frame differences: a sign is a
    movement, and without them the model has to infer motion from absolute
    positions, which costs confidence exactly where a sign is subtle.
    """

    def __init__(self, num_classes: int, hidden: int = 128, layers: int = 2, dropout: float = 0.2,
                 use_velocity: bool = False):
        super().__init__()
        self.use_velocity = use_velocity
        in_dim = FEATURE_DIM * 2 if use_velocity else FEATURE_DIM
        self.input_norm = nn.LayerNorm(in_dim)
        self.gru = nn.GRU(
            in_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_velocity:
            delta = torch.zeros_like(x)
            delta[:, 1:] = x[:, 1:] - x[:, :-1]
            x = torch.cat([x, delta], dim=-1)
        x = self.input_norm(x)
        out, _ = self.gru(x)
        # Mean of the last third of the window: the settled part of the sign,
        # and still causal so it works on a live stream.
        k = max(1, out.shape[1] // 3)
        return self.head(out[:, -k:, :].mean(dim=1))


class EnsembleGRU(nn.Module):
    """Average of independently trained GRUs, as one model.

    The members disagree most on the signs that are hard for this corpus - the
    ones with few signers - so averaging their probabilities raises confidence
    on the signs they get right instead of moving the decision boundary. It is
    cheap here because the GRU is a few milliseconds and MediaPipe dominates the
    frame budget.

    forward() returns log of the mean probability, so a caller that does
    `model(x).softmax(-1)` gets the mean of the members' probabilities rather
    than the mean of their logits.
    """

    def __init__(self, members: list[SignGRU]):
        super().__init__()
        if not members:
            raise ValueError("ensemble needs at least one member")
        self.members = nn.ModuleList(members)
        self.use_velocity = members[0].use_velocity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = torch.stack([m(x).softmax(-1) for m in self.members]).mean(dim=0)
        return probs.clamp_min(1e-8).log()


def save_checkpoint(model: nn.Module, classes: list[str], path: str | Path, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, EnsembleGRU):
        payload = {
            "classes": list(classes),
            "architecture": "sign_gru_ensemble_v1",
            "feature_dim": FEATURE_DIM,
            "use_velocity": bool(model.use_velocity),
            "members": [
                dict(
                    state_dict=m.state_dict(),
                    hidden=m.gru.hidden_size,
                    layers=m.gru.num_layers,
                    use_velocity=m.use_velocity,
                )
                for m in model.members
            ],
            "meta": meta or {},
        }
        torch.save(payload, path)
        return
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": list(classes),
            "architecture": "sign_gru_v1",
            "feature_dim": FEATURE_DIM,
            "hidden": model.gru.hidden_size,
            "use_velocity": getattr(model, "use_velocity", False),
            "layers": model.gru.num_layers,
            "meta": meta or {},
        },
        path,
    )


def load_checkpoint(path: str | Path, device: str = "cpu"):
    payload = torch.load(path, map_location=device, weights_only=False)
    classes = payload["classes"]
    if payload.get("architecture") == "sign_gru_ensemble_v1":
        members = []
        for m in payload["members"]:
            member = SignGRU(len(classes), hidden=m["hidden"], layers=m["layers"],
                             use_velocity=bool(m.get("use_velocity", False)))
            member.load_state_dict(m["state_dict"])
            member.to(device).eval()
            members.append(member)
        model = EnsembleGRU(members).to(device).eval()
        return model, classes, payload.get("meta", {})
    sd = payload["state_dict"]
    hidden = payload.get("hidden") or int(sd["gru.weight_hh_l0"].shape[1])
    layers = payload.get("layers") or sum(
        1 for k in sd if k.startswith("gru.weight_ih_l") and k.endswith("_l0") or k.startswith("gru.weight_ih_l")
    ) // 2
    layers = payload.get("layers") or max(
        int(k.split("_l")[-1]) for k in sd if k.startswith("gru.weight_ih_l")
    ) + 1
    model = SignGRU(len(classes), hidden=hidden, layers=layers,
                    use_velocity=bool(payload.get("use_velocity", False)))
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, classes, payload.get("meta", {})
