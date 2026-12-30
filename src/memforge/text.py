"""Text normalization and tokenization (English + Persian/Arabic aware).

Pure standard library. Normalization folds the Arabic-script variants that
make the same Persian word look different to a tokenizer — Arabic ي/ك vs
Persian ی/ک, teh marbuta, alef variants, diacritics, tatweel, ZWNJ — so a
memory written with one keyboard layout is recalled by a query typed with
another. This is orthographic normalization, not stemming or translation.
"""

from __future__ import annotations

import re
import unicodedata

STOPWORDS_EN = frozenset(
    """
    a an the and or but if then else of at by for with about into through
    after over between out against during without before under around among
    is are was were be been being have has had do does did will would shall
    should can could may might must i you he she it we they me him her us
    them my your his its our their this that these those am as to in on
    """.split()
)

# Persian function words (post-normalization forms). Deliberately small and
# conservative: content words that merely look common are kept.
STOPWORDS_FA = frozenset(
    """
    و در به از که این را با است برای آن یک می شود شده های ها بر تا نیز اما یا
    اگر چون پس قبل بعد بین روی زیر هم خود ما شما من او آنها اینها چه چرا چگونه
    وقتی هر هیچ دیگر بسیار خیلی باید نباید هست نیست بود خواهد شد شدن کند کنند
    دار دارد داریم دارید دارند بودم بودی بودیم بودید بودند نیستم نیستی نیستیم
    ایم اید اند ام ای اش مان تان شان همین همان چنین چنان
    """.split()
)

# Arabic function words, in normalized form (ة→ه, ي→ی, ك→ک, إ/أ/آ→ا).
STOPWORDS_AR = frozenset(
    """
    فی من الی علی ان ما لا هو هی کان کانت یکون لم لن لیس هذا هذه ذلک تلک
    التی الذی مع عند لدی بین غیر کل ایضا فقط قد لقد سوف
    """.split()
)

STOPWORDS = STOPWORDS_EN | STOPWORDS_FA | STOPWORDS_AR

_CHAR_MAP = {
    "ي": "ی",  # Arabic yeh -> Persian yeh
    "ك": "ک",  # Arabic kaf -> Persian kaf
    "ة": "ه",  # teh marbuta -> heh
    "ى": "ی",  # alef maksura -> yeh
    "ؤ": "و",  # waw with hamza -> waw
    "إ": "ا",
    "أ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ۀ": "ه",
    "‌": " ",  # ZWNJ -> space (می‌خواهم -> می خواهم)
    "‍": "",  # ZWJ -> drop
    "ـ": "",  # tatweel/kashida -> drop
}
_TRANSLATE = {ord(k): v for k, v in _CHAR_MAP.items()}
# Arabic-Indic and Extended Arabic-Indic digits -> ASCII digits.
for _i in range(10):
    _TRANSLATE[0x0660 + _i] = str(_i)
    _TRANSLATE[0x06F0 + _i] = str(_i)

_DIACRITICS_RE = re.compile(r"[ً-ٰٟ]")
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_text(text: str) -> str:
    """Fold orthographic variants so equivalent spellings compare equal.

    Applies Unicode NFKC, lowercases, maps Arabic-script letter variants to
    their Persian forms, turns ZWNJ into a space, drops diacritics/tatweel,
    and converts Arabic-Indic digits to ASCII.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_TRANSLATE)
    text = _DIACRITICS_RE.sub("", text)
    return text.lower()


def tokenize(text: str) -> list[str]:
    """Normalize *text* into content tokens, dropping stopwords/1-char tokens."""
    return [
        tok
        for tok in _TOKEN_RE.findall(normalize_text(text))
        if len(tok) > 1 and tok not in STOPWORDS
    ]


def features(tokens: list[str]) -> list[str]:
    """Unigrams plus adjacent bigrams (``"database migration"`` phrase signal).

    Bigrams are joined with ``\\x00`` so they can never collide with a real
    token. A query that matches a phrase, not just its words, scores higher.
    """
    bigrams = [f"{a}\x00{b}" for a, b in zip(tokens, tokens[1:])]
    return tokens + bigrams
