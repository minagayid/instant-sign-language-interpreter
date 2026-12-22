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


def render_stream(words: list[str], tiers: list[str], lang: str = "asl") -> str:
    """Render committed words normally and guesses as a marked aside."""
    if not words:
        return ""
    if lang == "arsl":
        solid = "".join(arabic_text([w]) for w, t in zip(words, tiers) if t != "guess")
        guesses = "، ".join(arabic_text([w]) for w, t in zip(words, tiers) if t == "guess")
        return solid + (f" (؟ {guesses})" if guesses else "")
    solid = [w for w, t in zip(words, tiers) if t != "guess"]
    guesses = [w for w, t in zip(words, tiers) if t == "guess"]
    parts = []
    if solid:
        parts.append(asl_text(solid))
    if guesses:
        parts.append("(maybe: " + ", ".join(ASL_SURFACE.get(g, g.replace("-", " ")) for g in guesses) + ")")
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
