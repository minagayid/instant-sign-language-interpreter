"""Assemble recognised signs into readable text.

ASL words are shown as English words. Arabic letters are joined into a word,
right to left, the way the letters are written.
"""

from __future__ import annotations

# WLASL glosses are lowercase; a few need a more natural surface form.
ASL_SURFACE = {
    "thank-you": "thank you",
    "dont-know": "don't know",
    "no": "no",
    "yes": "yes",
}

# Arabic alphabet signs -> Arabic letters.
ARABIC_SURFACE = {
    "aleff": "ا",
    "al": "ال",
    "bb": "ب",
    "taa": "ت",
    "thaa": "ث",
    "jeem": "ج",
    "haa": "ح",
    "khaa": "خ",
    "dal": "د",
    "thal": "ذ",
    "ra": "ر",
    "zay": "ز",
    "seen": "س",
    "sheen": "ش",
    "saad": "ص",
    "dhad": "ض",
    "ta": "ط",
    "dha": "ظ",
    "ain": "ع",
    "ghain": "غ",
    "fa": "ف",
    "gaaf": "ق",
    "kaaf": "ك",
    "laam": "ل",
    "meem": "م",
    "nun": "ن",
    "ha": "ه",
    "waw": "و",
    "ya": "ي",
    "yaa": "ى",
    "toot": "ة",
    "la": "لا",
}

# The parquet uses two spellings per class; normalise both onto one key.
ARABIC_ALIASES = {
    "ain": "ain",
    "al": "al",
    "aleff": "aleff",
    "alef": "aleff",
    "bb": "bb",
    "beh": "bb",
    "dal": "dal",
    "zah": "dha",
    "dha": "dha",
    "dhad": "dhad",
    "dad": "dhad",
    "feh": "fa",
    "fa": "fa",
    "gaaf": "gaaf",
    "qaf": "gaaf",
    "ghain": "ghain",
    "heh": "ha",
    "ha": "ha",
    "haa": "haa",
    "hah": "haa",
    "jeem": "jeem",
    "kaf": "kaaf",
    "kaaf": "kaaf",
    "khah": "khaa",
    "khaa": "khaa",
    "la": "la",
    "laa": "la",
    "laam": "laam",
    "lam": "laam",
    "meem": "meem",
    "nun": "nun",
    "noon": "nun",
    "reh": "ra",
    "ra": "ra",
    "sad": "saad",
    "saad": "saad",
    "seen": "seen",
    "sheen": "sheen",
    "ta": "ta",
    "tah": "ta",
    "taa": "taa",
    "teh": "taa",
    "theh": "thaa",
    "thaa": "thaa",
    "thal": "thal",
    "toot": "toot",
    "teh_marbuta": "toot",
    "waw": "waw",
    "yeh": "ya",
    "ya": "ya",
    "yaa": "yaa",
    "zay": "zay",
    "zain": "zay",
}


# A word may only look like a statement when the model was this sure of it at
# the moment it was written. Below this, even a word that cleared the commit bar
# is shown as doubt: nothing on the panel may look more certain than it was.
PLAIN_MIN_CONFIDENCE = 0.70


def is_doubt(tier: str, confidence: float | None) -> bool:
    """True when a word must be rendered as doubt rather than as a statement."""
    if tier == "guess":
        return True
    if confidence is None:
        return False
    return float(confidence) < PLAIN_MIN_CONFIDENCE


def word_view(words: list[str], tiers: list[str], confidences: list[float] | None = None):
    """The one record per word: what it is, how sure it was, how it may be shown.

    The confidence here is the confidence recorded when the word was written -
    the same number that decides whether it renders as a statement or as doubt.
    Nothing downstream may substitute a different confidence for display.
    """
    confidences = list(confidences or [])
    view = []
    for i, (w, t) in enumerate(zip(words, tiers)):
        c = confidences[i] if i < len(confidences) else None
        view.append({
            "word": w,
            "tier": t,
            "doubt": is_doubt(t, c),
            "confidence": None if c is None else round(float(c), 3),
        })
    return view


def render_words(words: list[str], tiers: list[str], confidences: list[float] | None = None):
    """[(word, is_doubt)] - convenience view over word_view()."""
    return [(v["word"], v["doubt"]) for v in word_view(words, tiers, confidences)]


def render_stream(words: list[str], tiers: list[str], confidences: list[float] | None = None,
                  lang: str = "asl") -> str:
    """Render solid words normally and everything doubtful as a marked aside."""
    if not words:
        return ""
    pairs = render_words(words, tiers, confidences)
    if lang == "arsl":
        solid = "".join(arabic_text([w]) for w, doubt in pairs if not doubt)
        doubts = "، ".join(arabic_text([w]) for w, doubt in pairs if doubt)
        return solid + (f" (؟ {doubts})" if doubts else "")
    solid = [w for w, doubt in pairs if not doubt]
    doubts = [w for w, doubt in pairs if doubt]
    parts = []
    if solid:
        parts.append(asl_text(solid))
    if doubts:
        parts.append("(maybe: " + ", ".join(ASL_SURFACE.get(g, g.replace("-", " ")) for g in doubts) + ")")
    return " ".join(parts)


def asl_text(words: list[str]) -> str:
    if not words:
        return ""
    out = [ASL_SURFACE.get(w, w.replace("-", " ")) for w in words]
    sentence = " ".join(out)
    return sentence[:1].upper() + sentence[1:]


def arabic_text(letters: list[str]) -> str:
    """Join Arabic letters into a word; keep them right-to-left and unspaced."""
    if not letters:
        return ""
    mapped = [ARABIC_SURFACE.get(ARABIC_ALIASES.get(l, l), l) for l in letters]
    return "".join(mapped)


def arabic_letter_of(label: str) -> str:
    return ARABIC_SURFACE.get(ARABIC_ALIASES.get(label, label), label)
