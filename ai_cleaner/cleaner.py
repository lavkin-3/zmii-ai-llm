"""Deterministic text cleaner for hidden Unicode, typography, homoglyphs, and Markdown."""

import re
from dataclasses import dataclass, field

from .patterns import (
    AI_META_PREFIXES,
    AI_META_SUFFIXES,
    INVISIBLE_CHARS,
    LATIN_TO_CYRILLIC_HOMOGLYPHS,
    SPECIAL_SPACES,
    TYPOGRAPHY_REPLACEMENTS,
    is_tag_or_variation_selector,
)

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_WORD_RE = re.compile(r"\b[\wА-Яа-яЁё]+\b")

_DASH_CHARS = {"\u2014", "\u2013", "\u2012", "\u2015", "\u2212"}
_SMART_QUOTE_CHARS = {
    "\u201c", "\u201d", "\u201e", "\u201f",
    "\u2018", "\u2019", "\u201a", "\u201b",
}
_GUILLEMET_CHARS = {"\u00ab", "\u00bb"}
_MISC_TYPO_CHARS = {"\u2026", "\u2022", "\u25aa", "\u25e6"}


@dataclass
class CleanStats:
    invisible_removed: int = 0
    special_spaces_replaced: int = 0
    typography_replaced: int = 0
    homoglyphs_fixed: int = 0
    meta_phrases_removed: int = 0
    markdown_stripped: int = 0
    details: dict[str, int] = field(default_factory=dict)

    def bump(self, key: str, count: int = 1) -> None:
        self.details[key] = self.details.get(key, 0) + count


def _fix_homoglyphs(text: str, stats: CleanStats) -> str:
    """Replace Latin homoglyphs inside predominantly Cyrillic words."""

    def replace_word(match: re.Match[str]) -> str:
        word = match.group(0)
        if not _CYRILLIC_RE.search(word):
            return word
        out: list[str] = []
        for ch in word:
            if ch in LATIN_TO_CYRILLIC_HOMOGLYPHS:
                out.append(LATIN_TO_CYRILLIC_HOMOGLYPHS[ch])
                stats.homoglyphs_fixed += 1
                stats.bump("homoglyphs_fixed")
            else:
                out.append(ch)
        return "".join(out)

    return _WORD_RE.sub(replace_word, text)


def _strip_markdown(text: str, stats: CleanStats) -> str:
    """Strip common Markdown formatting (bold, italic, headers, inline code)."""
    patterns = [
        (r"^\s{0,3}#{1,6}\s+", "", re.MULTILINE),
        (r"\*\*(.+?)\*\*", r"\1", 0),
        (r"__(.+?)__", r"\1", 0),
        (r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"\1", 0),
        (r"`([^`]+)`", r"\1", 0),
    ]
    for pattern, repl, flags in patterns:
        text, n = re.subn(pattern, repl, text, flags=flags)
        if n:
            stats.markdown_stripped += n
            stats.bump("markdown_stripped", n)
    return text


def clean_text(
    text: str,
    *,
    remove_invisible: bool = True,
    replace_special_spaces: bool = True,
    replace_dashes: bool = True,
    replace_smart_quotes: bool = True,
    replace_misc_typo: bool = True,
    normalize_guillemets: bool = False,
    fix_homoglyphs: bool = True,
    remove_meta: bool = True,
    strip_md: bool = False,
    normalize_whitespace: bool = True,
) -> tuple[str, CleanStats]:
    """Clean hidden characters, dashes, smart quotes, homoglyphs, and extra whitespace."""
    stats = CleanStats()

    # 1. Remove invisible chars, variation selectors, and tag chars; normalize spaces and typography
    out_chars: list[str] = []
    for ch in text:
        if ch in INVISIBLE_CHARS or is_tag_or_variation_selector(ch):
            if remove_invisible:
                stats.invisible_removed += 1
                stats.bump("invisible_removed")
                continue
            out_chars.append(ch)
            continue
        if ch in SPECIAL_SPACES:
            if replace_special_spaces:
                out_chars.append(" ")
                stats.special_spaces_replaced += 1
                stats.bump("special_spaces_replaced")
                continue
            out_chars.append(ch)
            continue
        if ch in TYPOGRAPHY_REPLACEMENTS:
            should_replace = (
                (ch in _DASH_CHARS and replace_dashes)
                or (ch in _SMART_QUOTE_CHARS and replace_smart_quotes)
                or (ch in _GUILLEMET_CHARS and normalize_guillemets)
                or (ch in _MISC_TYPO_CHARS and replace_misc_typo)
            )
            if should_replace:
                out_chars.append(TYPOGRAPHY_REPLACEMENTS[ch])
                stats.typography_replaced += 1
                stats.bump("typography_replaced")
                continue
            out_chars.append(ch)
            continue
        out_chars.append(ch)

    cleaned = "".join(out_chars)

    # 2. Fix Latin homoglyphs inside Cyrillic words
    if fix_homoglyphs:
        cleaned = _fix_homoglyphs(cleaned, stats)

    # 3. Strip AI meta-phrases at start/end
    if remove_meta:
        for pat in AI_META_PREFIXES:
            cleaned, n = re.subn(pat, "", cleaned, flags=re.IGNORECASE)
            if n:
                stats.meta_phrases_removed += n
                stats.bump("meta_phrases_removed", n)
        for pat in AI_META_SUFFIXES:
            cleaned, n = re.subn(pat, "", cleaned, flags=re.IGNORECASE)
            if n:
                stats.meta_phrases_removed += n
                stats.bump("meta_phrases_removed", n)

    # 4. Optional Markdown cleanup
    if strip_md:
        cleaned = _strip_markdown(cleaned, stats)

    # 5. Normalize whitespace and punctuation spacing
    if normalize_whitespace:
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r" +([,.;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        cleaned = cleaned.strip()

    return cleaned, stats
