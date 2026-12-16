"""How eval text is compared: one function, so the golden-set checks and the metrics agree."""


def normalise(text: str) -> str:
    """Case-insensitive, whitespace-normalised form used for every eval comparison."""
    return " ".join(text.split()).casefold()
