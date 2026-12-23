"""Drawing helpers for the demo and the video proof.

Kept out of the scripts so the panel a reader sees in a rendered clip is drawn
by the same code in both.
"""

from __future__ import annotations

import os

from PIL import Image, ImageDraw, ImageFont

W, H = 1080, 540
PANEL_X = 600
FPS = 15

FONT_DIR = "/usr/share/fonts/truetype/dejavu"
F_BOLD = os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf")
F_REG = os.path.join(FONT_DIR, "DejaVuSans.ttf")
F_ITAL = os.path.join(FONT_DIR, "DejaVuSans-Oblique.ttf")


def font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def wrap(draw, text, fnt, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=fnt) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def panel(text, status, gloss, words_view):
    img = Image.new("RGB", (W - PANEL_X, H), (13, 17, 23))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W - PANEL_X - 1, H - 1], outline=(48, 54, 61))
    d.text((28, 26), "READER", font=font(F_BOLD, 15), fill=(139, 148, 158))

    # caption, wrapping, with guesses dimmed and italic
    body = font(F_BOLD, 34)
    ital = font(F_ITAL, 34)
    y = 70
    segments = []
    if text:
        for i, part in enumerate(text.split("(maybe:")):
            if not part.strip():
                continue
            if i == 0:
                segments.append((part.strip(), body, (230, 237, 243)))
            else:
                segments.append(("(maybe: " + part.strip(), ital, (210, 153, 34)))
    if not segments:
        d.text((28, y), "…", font=body, fill=(88, 96, 105))

    # simple greedy layout: wrap the plain and the guess runs separately
    cursor_x, cursor_y = 28, y
    for chunk, fnt, colour in segments:
        for line in wrap(d, chunk.strip(), fnt, W - PANEL_X - 56):
            d.text((cursor_x, cursor_y), line, font=fnt, fill=colour)
            cursor_y += 44

    colours = {"committed": (63, 185, 80), "guessed": (210, 153, 34),
               "listening": (88, 166, 255), "uncertain": (210, 153, 34),
               "out_of_vocabulary": (248, 81, 73), "idle": (139, 148, 158),
               "warming_up": (139, 148, 158)}
    badge = status.replace("_", " ")
    d.rectangle([28, H - 150, 28 + 12 * len(badge) + 24, H - 116], outline=(48, 54, 61))
    d.text((40, H - 144), badge, font=font(F_REG, 16), fill=colours.get(status, (230, 237, 243)))

    chips_x = 28
    for v in words_view[-3:]:
        label = v["word"] + (f" {round(100 * v['confidence'])}%" if v["confidence"] is not None else "")
        fnt = font(F_ITAL if v["doubt"] else F_REG, 15)
        w = d.textlength(label, font=fnt) + 20
        d.rounded_rectangle([chips_x, H - 96, chips_x + w, H - 66], radius=14, outline=(48, 54, 61))
        d.text((chips_x + 10, H - 92), label, font=fnt,
               fill=(210, 153, 34) if v["doubt"] else (230, 237, 243))
        chips_x += w + 8

    label = f"signer signed: {gloss}"
    if len(label) > 46:
        label = label[:43] + "..."
    d.text((28, H - 40), label, font=font(F_REG, 15), fill=(88, 96, 105))
    last = words_view[-1] if words_view else None
    if last and last["confidence"] is not None:
        d.text((W - PANEL_X - 28, H - 40), f"last word {round(100 * last['confidence'])}%",
               font=font(F_REG, 15), fill=(88, 96, 105), anchor="ra")
    return img


def title_card(text, sub, lines=()):
    img = Image.new("RGB", (W, H), (13, 17, 23))
    d = ImageDraw.Draw(img)
    d.text((60, H // 2 - 90), text, font=font(F_BOLD, 34), fill=(230, 237, 243))
    d.text((60, H // 2 - 34), sub, font=font(F_REG, 18), fill=(139, 148, 158))
    y = H // 2 + 18
    for line in lines:
        d.text((60, y), line, font=font(F_REG, 17), fill=(139, 148, 158))
        y += 30
    return img


def summary_lines():
    """End card: the measured numbers, read from the evaluation file."""
    path = ROOT / "docs" / "live_eval.json"
    if not path.exists():
        return []
    e = json.loads(path.read_text())
    return [
        f"{e['vocab_clips']} held-out clips from {len(e['held_out_signers'])} signers the model never saw",
        f"something on screen for {100 * e['coverage']:.0f}% of signs; "
        f"committed words {100 * e['accuracy_when_committed']:.0f}% correct, "
        f"marked guesses {100 * e.get('accuracy_when_guessed', 0):.0f}% correct",
        f"{100 * e['accuracy_overall']:.0f}% of signs come out right overall",
        f"out-of-vocabulary signs: {100 * e.get('oov_false_commit_only_rate', 0):.0f}% produce a wrong committed word, "
        f"{100 * (e['oov_false_commit_rate'] - e.get('oov_false_commit_only_rate', 0)):.0f}% a marked guess",
        "full numbers and per-sign tables: docs/RESULTS.md",
    ]


def letterbox(frame, w, h):
    ih, iw = frame.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(iw * s), int(ih * s)
    resized = Image.fromarray(frame).resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    canvas.paste(resized, ((w - nw) // 2, (h - nh) // 2))
    return canvas


