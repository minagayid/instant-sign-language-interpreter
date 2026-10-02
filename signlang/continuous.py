from __future__ import annotations

from collections.abc import Iterable


def collapse_glosses(predictions: Iterable[dict], min_confidence: float = 0.45, repeat_gap: int = 2) -> list[dict]:
    """Collapse overlapping window predictions into a readable gloss stream.

    WLASL is an isolated-word dataset, so this is a transparent baseline decoder,
    not a sentence-level ASL-to-English language model. Each result should contain
    label, confidence, and optional window_start.
    """
    output: list[dict] = []
    last_label = None
    last_index = -10**9
    for index, item in enumerate(predictions):
        label = str(item["label"])
        confidence = float(item.get("confidence", 0.0))
        if confidence < min_confidence:
            continue
        if label == last_label and index - last_index <= repeat_gap:
            if output and confidence > output[-1]["confidence"]:
                output[-1] = {"label": label, "confidence": confidence}
            last_index = index
            continue
        output.append({"label": label, "confidence": confidence})
        last_label, last_index = label, index
    return output


def glosses_to_text(glosses: list[dict]) -> str:
    return " ".join(item["label"].replace("_", " ") for item in glosses)
