"""Patterns for hidden characters, typography, homoglyphs, and Russian AI markers."""

# Zero-width, directional, soft hyphen, BOM, and invisible formatting characters to remove
INVISIBLE_CHARS: dict[str, str] = {
    "\u200b": "ZWSP (zero-width space)",
    "\u200c": "ZWNJ (zero-width non-joiner)",
    "\u200d": "ZWJ (zero-width joiner)",
    "\u200e": "LRM (left-to-right mark)",
    "\u200f": "RLM (right-to-left mark)",
    "\u202a": "LRE (left-to-right embedding)",
    "\u202b": "RLE (right-to-left embedding)",
    "\u202c": "PDF (pop directional formatting)",
    "\u202d": "LRO (left-to-right override)",
    "\u202e": "RLO (right-to-left override)",
    "\u2060": "WJ (word joiner)",
    "\u2061": "Function application",
    "\u2062": "Invisible times",
    "\u2063": "Invisible separator",
    "\u2064": "Invisible plus",
    "\u2066": "LRI (left-to-right isolate)",
    "\u2067": "RLI (right-to-left isolate)",
    "\u2068": "FSI (first strong isolate)",
    "\u2069": "PDI (pop directional isolate)",
    "\u00ad": "SHY (soft hyphen)",
    "\ufeff": "BOM (byte order mark)",
    "\u180e": "Mongolian vowel separator",
    "\u034f": "CGJ (combining grapheme joiner)",
}

# Unusual whitespace characters -> normal ASCII space
SPECIAL_SPACES: dict[str, str] = {
    "\u00a0": "NBSP (неразрывный пробел)",
    "\u2000": "EN quad",
    "\u2001": "EM quad",
    "\u2002": "EN space",
    "\u2003": "EM space",
    "\u2004": "Three-per-EM space",
    "\u2005": "Four-per-EM space",
    "\u2006": "Six-per-EM space",
    "\u2007": "Figure space",
    "\u2008": "Punctuation space",
    "\u2009": "Thin space",
    "\u200a": "Hair space",
    "\u202f": "Narrow NBSP",
    "\u205f": "Medium mathematical space",
    "\u3000": "Ideographic space",
}

# Variation selectors and Unicode tag characters used in text watermarking/steganography
def is_tag_or_variation_selector(ch: str) -> bool:
    code = ord(ch)
    return (
        0xFE00 <= code <= 0xFE0F
        or 0xE0100 <= code <= 0xE01EF
        or 0xE0000 <= code <= 0xE007F
    )

# Typography replacements
TYPOGRAPHY_REPLACEMENTS: dict[str, str] = {
    "\u2014": "-",   # em-dash —
    "\u2013": "-",   # en-dash –
    "\u2012": "-",   # figure dash ‒
    "\u2015": "-",   # horizontal bar ―
    "\u2212": "-",   # minus sign −
    "\u201c": '"',   # left double quote “
    "\u201d": '"',   # right double quote ”
    "\u201e": '"',   # low double quote „
    "\u201f": '"',   # high-reversed-9 double quote ‟
    "\u00ab": '"',   # «
    "\u00bb": '"',   # »
    "\u2018": "'",   # left single quote ‘
    "\u2019": "'",   # right single quote ’
    "\u201a": "'",   # low single quote ‚
    "\u201b": "'",   # high-reversed-9 single quote ‛
    "\u2026": "...", # ellipsis …
    "\u2022": "-",   # bullet •
    "\u25aa": "-",   # ▪
    "\u25e6": "-",   # ◦
}

# Latin homoglyphs commonly mixed into Cyrillic words
LATIN_TO_CYRILLIC_HOMOGLYPHS: dict[str, str] = {
    "a": "а",
    "e": "е",
    "o": "о",
    "p": "р",
    "c": "с",
    "x": "х",
    "y": "у",
    "A": "А",
    "B": "В",
    "C": "С",
    "E": "Е",
    "H": "Н",
    "K": "К",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
}

# Typical AI meta-phrases (safe to flag or strip at start/end of text)
AI_META_PREFIXES: list[str] = [
    r"^\s*(?:конечно|безусловно|отлично|разумеется|хорошо)[!.,]\s*(?:вот|ниже)[^\n]*:\s*",
    r"^\s*как\s+языковая\s+модель[^.!?\n]*[.!?]\s*",
    r"^\s*я\s+(?:искусственный\s+интеллект|ии-ассистент)[^.!?\n]*[.!?]\s*",
]

AI_META_SUFFIXES: list[str] = [
    r"\s*(?:надеюсь,\s*это\s*помо(?:жет|гло)|если\s*у\s*вас\s*(?:есть|остались)\s*вопросы|дайте\s*знать,\s*если\s*нужно)[^\n]*[.!]?\s*$",
]

# Russian AI clichés and filler phrases (for detection/reporting)
RU_AI_CLICHES: list[str] = [
    "стоит отметить, что",
    "важно отметить, что",
    "важно подчеркнуть, что",
    "в современном мире",
    "не секрет, что",
    "таким образом,",
    "подводя итог",
    "в заключение",
    "кроме того,",
    "более того,",
    "тем не менее,",
    "ключевой аспект",
    "играет важную роль",
    "играет ключевую роль",
    "неотъемлемая часть",
    "неотъемлемой частью",
    "широкий спектр",
    "комплексный подход",
    "открывает новые возможности",
    "раскрыть потенциал",
    "погрузиться в",
    "уникальный опыт",
    "не только",
    "но и",
    "в свою очередь",
    "с одной стороны",
    "с другой стороны",
    "давайте разберёмся",
    "давайте разберемся",
    "в конечном счёте",
    "в конечном счете",
    "нельзя не отметить",
    "заслуживает внимания",
    "является важным",
]
