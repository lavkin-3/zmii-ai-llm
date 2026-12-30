"""Analyzer for hidden symbols, typography, homoglyphs, clichés, and sentence rhythm."""

import re
import statistics
from collections import Counter
from dataclasses import dataclass, field

from .patterns import (
    INVISIBLE_CHARS,
    LATIN_TO_CYRILLIC_HOMOGLYPHS,
    RU_AI_CLICHES,
    SPECIAL_SPACES,
    TYPOGRAPHY_REPLACEMENTS,
    is_tag_or_variation_selector,
)

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_WORD_RE = re.compile(r"\b[\wА-Яа-яЁё]+\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class AnalysisReport:
    char_count: int
    word_count: int
    sentence_count: int
    invisible_chars: dict[str, int] = field(default_factory=dict)
    special_spaces: dict[str, int] = field(default_factory=dict)
    typography_chars: dict[str, int] = field(default_factory=dict)
    homoglyph_words: list[str] = field(default_factory=list)
    cliches_found: dict[str, int] = field(default_factory=dict)
    avg_sentence_len: float = 0.0
    sentence_len_std: float = 0.0
    burstiness_ratio: float = 0.0
    ai_score: int = 0

    def to_text(self) -> str:
        lines = [
            "=== Отчет анализа текста ===",
            f"Символов: {self.char_count} | Слов: {self.word_count} | Предложений: {self.sentence_count}",
            f"Индекс AI-признаков: {self.ai_score}/100",
            "",
        ]
        if self.invisible_chars:
            lines.append("Скрытые символы:")
            for k, v in self.invisible_chars.items():
                lines.append(f"  - {k}: {v}")
        else:
            lines.append("Скрытые символы: не найдены")

        if self.special_spaces:
            lines.append("Нестандартные пробелы:")
            for k, v in self.special_spaces.items():
                lines.append(f"  - {k}: {v}")

        if self.typography_chars:
            lines.append("Типографика (тире, кавычки, многоточия):")
            for k, v in self.typography_chars.items():
                lines.append(f"  - {k}: {v}")

        if self.homoglyph_words:
            sample = ", ".join(self.homoglyph_words[:10])
            more = f" (+{len(self.homoglyph_words) - 10})" if len(self.homoglyph_words) > 10 else ""
            lines.append(f"Слова с гомоглифами ({len(self.homoglyph_words)}): {sample}{more}")

        if self.cliches_found:
            lines.append("Найденные AI-штампы:")
            for phrase, count in sorted(self.cliches_found.items(), key=lambda x: -x[1]):
                lines.append(f"  - \"{phrase}\": {count}")
        else:
            lines.append("AI-штампы: не найдены")

        lines.append(
            f"Ритм предложений: средняя длина {self.avg_sentence_len:.1f} слов, "
            f"разброс (std) {self.sentence_len_std:.1f}, burstiness {self.burstiness_ratio:.2f}"
        )
        if self.sentence_count >= 4 and self.burstiness_ratio < 0.35:
            lines.append("  (!) Слишком ровная длина предложений — типичный признак ИИ.")
        return "\n".join(lines)


def analyze_text(text: str) -> AnalysisReport:
    """Analyze text for AI artifacts, hidden Unicode, homoglyphs, clichés, and rhythm."""
    invisible: Counter[str] = Counter()
    spaces: Counter[str] = Counter()
    typo: Counter[str] = Counter()

    for ch in text:
        if ch in INVISIBLE_CHARS:
            invisible[f"{INVISIBLE_CHARS[ch]} (U+{ord(ch):04X})"] += 1
        elif is_tag_or_variation_selector(ch):
            invisible[f"Variation/Tag (U+{ord(ch):04X})"] += 1
        elif ch in SPECIAL_SPACES:
            spaces[f"{SPECIAL_SPACES[ch]} (U+{ord(ch):04X})"] += 1
        elif ch in TYPOGRAPHY_REPLACEMENTS:
            typo[f"'{ch}' (U+{ord(ch):04X})"] += 1

    # Homoglyphs
    homoglyph_words: list[str] = []
    for word in _WORD_RE.findall(text):
        if _CYRILLIC_RE.search(word) and any(ch in LATIN_TO_CYRILLIC_HOMOGLYPHS for ch in word):
            homoglyph_words.append(word)

    # Clichés
    lowered = text.lower()
    cliches: dict[str, int] = {}
    for phrase in RU_AI_CLICHES:
        cnt = lowered.count(phrase)
        if cnt:
            cliches[phrase] = cnt

    # Sentence rhythm
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    lengths = [len(_WORD_RE.findall(s)) for s in sentences]
    lengths = [l for l in lengths if l > 0]
    avg_len = statistics.mean(lengths) if lengths else 0.0
    std_len = statistics.stdev(lengths) if len(lengths) >= 2 else 0.0
    burstiness = (std_len / avg_len) if avg_len > 0 else 0.0

    # Simple heuristic AI score (0..100)
    score = 0
    score += min(30, sum(invisible.values()) * 5)
    score += min(15, len(homoglyph_words) * 5)
    score += min(20, sum(typo.values()) * 2)
    score += min(25, sum(cliches.values()) * 5)
    if len(lengths) >= 4 and burstiness < 0.35:
        score += 10
    score = min(100, score)

    return AnalysisReport(
        char_count=len(text),
        word_count=len(_WORD_RE.findall(text)),
        sentence_count=len(lengths),
        invisible_chars=dict(invisible),
        special_spaces=dict(spaces),
        typography_chars=dict(typo),
        homoglyph_words=homoglyph_words,
        cliches_found=cliches,
        avg_sentence_len=avg_len,
        sentence_len_std=std_len,
        burstiness_ratio=burstiness,
        ai_score=score,
    )
