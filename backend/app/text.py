import re

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its of on or our "
    "should that the their there this to was we what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords, with a light plural strip ("policies" -> "policie")."""
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out
