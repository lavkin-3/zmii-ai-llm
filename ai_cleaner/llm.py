"""OpenAI-compatible local LLM client (LM Studio, Jan, Ollama, custom) using stdlib only."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

SERVER_PRESETS: dict[str, tuple[str, str]] = {
    "lmstudio": ("LM Studio (порт 1234)", "http://localhost:1234/v1"),
    "jan": ("Jan (порт 1337)", "http://localhost:1337/v1"),
    "ollama": ("Ollama (порт 11434)", "http://localhost:11434/v1"),
    "custom": ("Свой URL", "http://localhost:1234/v1"),
}

STYLE_PRESETS: dict[str, tuple[str, str]] = {
    "natural": (
        "Естественный (живой)",
        "Пиши просто, естественно и по-человечески, как опытный автор. Без канцелярита и пафоса.",
    ),
    "business": (
        "Деловой (спокойный)",
        "Пиши в спокойном рабочем тоне: ясно, вежливо, конкретно, без пустых вводных фраз и штампов.",
    ),
    "casual": (
        "Разговорный",
        "Пиши легко и разговорно, короткими живыми фразами, но без сленга и фамильярности.",
    ),
    "concise": (
        "Краткий (без воды)",
        "Максимально убери «воду» и повторы, оставь только суть в ясных и плотных формулировках.",
    ),
    "academic": (
        "Академический (строгий)",
        "Сохрани строгий и точный научный стиль, но убери шаблонные ИИ-связки и однообразный ритм.",
    ),
}

STRENGTH_PRESETS: dict[str, tuple[str, float, str]] = {
    "light": (
        "Бережная правка",
        0.4,
        "Меняй только явные ИИ-штампы, однообразные конструкции и лишние длинные тире. Структуру и формулировки сохраняй максимально близко к оригиналу.",
    ),
    "medium": (
        "Стандарт (рекомендуется)",
        0.7,
        "Уверенно перефразируй предложения, меняй порядок слов и связки, чередуй короткие и более длинные фразы, чтобы убрать машинный ритм и статистический почерк ИИ.",
    ),
    "deep": (
        "Глубокий рерайт",
        0.9,
        "Полностью перескажи каждый абзац свежими словами и живым человеческим синтаксисом, не копируя шаблоны и порядок фраз оригинала, но строго сохраняя все факты.",
    ),
}

from .patterns import AI_META_PREFIXES, AI_META_SUFFIXES

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)\n```\s*$", flags=re.DOTALL)


class LLMError(RuntimeError):
    """User-friendly error raised when talking to a local LLM server."""


@dataclass
class RewriteResult:
    text: str
    chunks_processed: int
    model: str


def normalize_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        raise LLMError("Укажите адрес локального сервера (например, http://localhost:1234/v1).")
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "http://" + cleaned
    if not cleaned.endswith("/v1") and "/v1/" not in cleaned:
        cleaned = cleaned + "/v1"
    return cleaned


def _build_headers(api_key: str = "") -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    key = api_key.strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    api_key: str = "",
    timeout: float = 120.0,
) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=_build_headers(api_key), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        if exc.code in (401, 403):
            raise LLMError(
                f"Сервер отклонил запрос (HTTP {exc.code}). Проверьте API-ключ "
                "(в Jan он задаётся в настройках Local API Server)."
            ) from exc
        if exc.code == 404:
            raise LLMError(
                f"Адрес не найден (HTTP 404): {url}. "
                "Убедитесь, что путь заканчивается на /v1 и модель загружена."
            ) from exc
        raise LLMError(f"Ошибка сервера (HTTP {exc.code}): {body or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(
            "Не удалось подключиться к локальному серверу. "
            "Проверьте, что LM Studio или Jan запущен и Local Server включён.\n"
            f"Детали: {exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise LLMError(
            "Превышено время ожидания ответа от модели. "
            "Попробуйте более лёгкую модель или уменьшите размер фрагмента."
        ) from exc

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Сервер вернул некорректный JSON: {raw[:200]}") from exc


def list_models(base_url: str, api_key: str = "", timeout: float = 10.0) -> list[str]:
    """Fetch available model IDs from an OpenAI-compatible /v1/models endpoint."""
    norm = normalize_base_url(base_url)
    data = _http_json(f"{norm}/models", method="GET", api_key=api_key, timeout=timeout)
    items = data.get("data", [])
    models = [str(item["id"]) for item in items if isinstance(item, dict) and item.get("id")]
    if not models:
        raise LLMError(
            "Сервер отвечает, но список моделей пуст. Загрузите модель в LM Studio / Jan и повторите."
        )
    return models


def _build_system_prompt(style: str, strength: str) -> str:
    style_desc = STYLE_PRESETS.get(style, STYLE_PRESETS["natural"])[1]
    strength_desc = STRENGTH_PRESETS.get(strength, STRENGTH_PRESETS["medium"])[2]
    return (
        "Ты опытный русскоязычный редактор. Твоя задача — переписать текст так, чтобы убрать "
        "признаки генерации ИИ, статистический почерк (вотермарки) и канцелярит.\n\n"
        f"Стиль: {style_desc}\n"
        f"Глубина перефразирования: {strength_desc}\n\n"
        "Жёсткие правила:\n"
        "1. Строго сохраняй все факты, цифры, даты, имена, термины и смысл оригинала. Ничего не выдумывай и не выбрасывай.\n"
        "2. Чередуй короткие и средние/длинные предложения — избегай однообразного ритма.\n"
        "3. Не используй шаблоны вроде «стоит отметить», «важно подчеркнуть», «в современном мире», "
        "«ключевой аспект», «играет важную роль», «не только ..., но и ...», «таким образом», «подводя итог».\n"
        "4. Избегай злоупотребления длинными тире (—), двоеточиями и однотипными списками.\n"
        "5. Не добавляй вступлений и комментариев («Конечно! Вот переписанный текст:», «Надеюсь, это поможет»).\n"
        "6. Верни ТОЛЬКО готовый переписанный текст, сохраняя деление на абзацы."
    )


def _strip_llm_artifacts(text: str) -> str:
    out = _THINK_BLOCK_RE.sub("", text).strip()
    m = _CODE_FENCE_RE.match(out)
    if m:
        out = m.group(1).strip()
    for pat in AI_META_PREFIXES:
        out = re.sub(pat, "", out, flags=re.IGNORECASE)
    for pat in AI_META_SUFFIXES:
        out = re.sub(pat, "", out, flags=re.IGNORECASE)
    return out.strip()


def split_into_chunks(text: str, max_chars: int = 2500) -> list[str]:
    """Split long text into paragraph-aligned chunks for small local context windows."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    paragraphs = re.split(r"\n{2,}", stripped)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        p_len = len(para)
        if p_len > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            # Split oversized paragraph by lines, then sentences
            lines = para.splitlines()
            sub_buf: list[str] = []
            sub_len = 0
            for line in lines:
                if len(line) > max_chars:
                    if sub_buf:
                        chunks.append("\n".join(sub_buf))
                        sub_buf = []
                        sub_len = 0
                    sentences = re.split(r"(?<=[.!?])\s+", line)
                    s_buf: list[str] = []
                    s_len = 0
                    for sent in sentences:
                        if s_buf and s_len + len(sent) + 1 > max_chars:
                            chunks.append(" ".join(s_buf))
                            s_buf = [sent]
                            s_len = len(sent)
                        else:
                            s_buf.append(sent)
                            s_len += len(sent) + 1
                    if s_buf:
                        chunks.append(" ".join(s_buf))
                elif sub_buf and sub_len + len(line) + 1 > max_chars:
                    chunks.append("\n".join(sub_buf))
                    sub_buf = [line]
                    sub_len = len(line)
                else:
                    sub_buf.append(line)
                    sub_len += len(line) + 1
            if sub_buf:
                chunks.append("\n".join(sub_buf))
            continue

        if current and current_len + p_len + 2 > max_chars:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = p_len
        else:
            current.append(para)
            current_len += p_len + (2 if current_len else 0)

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def rewrite_text(
    text: str,
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    style: str = "natural",
    strength: str = "medium",
    temperature: float | None = None,
    max_chunk_chars: int = 2500,
    timeout: float = 180.0,
    on_progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> RewriteResult:
    """Rewrite text via a local OpenAI-compatible chat completions endpoint."""
    norm = normalize_base_url(base_url)
    model_id = model.strip()
    if not model_id:
        raise LLMError("Выберите модель (нажмите «Проверить и загрузить модели»).")

    temp = temperature if temperature is not None else STRENGTH_PRESETS.get(strength, STRENGTH_PRESETS["medium"])[1]
    system_prompt = _build_system_prompt(style, strength)
    chunks = split_into_chunks(text, max_chars=max_chunk_chars)
    if not chunks:
        return RewriteResult(text="", chunks_processed=0, model=model_id)

    rewritten_chunks: list[str] = []
    total = len(chunks)
    for idx, chunk in enumerate(chunks, start=1):
        if should_cancel and should_cancel():
            raise LLMError("Обработка остановлена пользователем.")
        if on_progress:
            on_progress(idx, total)

        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": chunk},
            ],
            "temperature": temp,
            "stream": False,
        }
        data = _http_json(
            f"{norm}/chat/completions",
            method="POST",
            payload=payload,
            api_key=api_key,
            timeout=timeout,
        )
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Неожиданный формат ответа от модели: {str(data)[:250]}") from exc

        cleaned = _strip_llm_artifacts(content or "")
        if not cleaned:
            raise LLMError("Модель вернула пустой ответ.")
        rewritten_chunks.append(cleaned)

    return RewriteResult(
        text="\n\n".join(rewritten_chunks),
        chunks_processed=total,
        model=model_id,
    )
