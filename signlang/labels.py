ASL_ALPHABET = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# WLASL is a word-level vocabulary, not an alphabet/fingerspelling dataset.
# Keep this registry explicit so alphabet checkpoints can use the same API.
DEFAULT_CLASS_SETS = {
    "asl_alphabet": list(ASL_ALPHABET),
    "wlasl2000": "wlasl2000",
}
