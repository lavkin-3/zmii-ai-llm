"""CLI entry point for zmii-ai-llm."""

import argparse
import sys
from pathlib import Path

from .cleaner import clean_text
from .detector import analyze_text
from .io_utils import read_clipboard, read_file_text, write_clipboard, write_file_text
from .llm import (
    LLMError,
    SERVER_PRESETS,
    STRENGTH_PRESETS,
    STYLE_PRESETS,
    list_models,
    rewrite_text,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zmii-ai-llm",
        description="Очистка и перефразирование русских текстов через локальный LLM-сервер (LM Studio / Jan / Ollama).",
    )
    parser.add_argument("input", nargs="?", help="Путь к файлу (.txt, .md, .docx, .pdf)")
    parser.add_argument("-o", "--output", help="Путь для сохранения результата")
    parser.add_argument("--clipboard", action="store_true", help="Читать (и при --clean писать) из буфера обмена")
    parser.add_argument("--analyze", action="store_true", help="Показать отчет анализа текста")
    parser.add_argument("--clean", action="store_true", help="Очистить текст")
    parser.add_argument("--strip-md", action="store_true", help="Удалить Markdown-разметку")
    parser.add_argument("--keep-meta", action="store_true", help="Не удалять вводные/завершающие мета-фразы ИИ")
    parser.add_argument("--no-homoglyphs", action="store_true", help="Не заменять латинские гомоглифы в кириллице")
    parser.add_argument("--ascii-quotes", action="store_true", help="Заменять «ёлочки» на обычные кавычки \"")
    parser.add_argument("--gui", action="store_true", help="Запустить графический интерфейс (Tkinter)")

    # Local LLM options
    parser.add_argument("--llm", action="store_true", help="Перефразировать текст через локальную модель")
    parser.add_argument(
        "--preset",
        choices=list(SERVER_PRESETS.keys()),
        default="lmstudio",
        help="Пресет локального сервера (по умолчанию: lmstudio)",
    )
    parser.add_argument("--base-url", help="Свой URL OpenAI-совместимого сервера (например http://localhost:1234/v1)")
    parser.add_argument("--model", help="ID модели на локальном сервере")
    parser.add_argument("--api-key", default="", help="API-ключ (если требуется сервером)")
    parser.add_argument(
        "--style",
        choices=list(STYLE_PRESETS.keys()),
        default="natural",
        help="Стиль перефразирования (по умолчанию: natural)",
    )
    parser.add_argument(
        "--strength",
        choices=list(STRENGTH_PRESETS.keys()),
        default="medium",
        help="Глубина перефразирования (по умолчанию: medium)",
    )
    parser.add_argument("--list-models", action="store_true", help="Показать список доступных моделей на сервере")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.gui:
        from .gui import launch_gui

        launch_gui()
        return 0

    base_url = args.base_url or SERVER_PRESETS[args.preset][1]

    if args.list_models:
        try:
            models = list_models(base_url, api_key=args.api_key)
        except LLMError as exc:
            print(f"Ошибка: {exc}", file=sys.stderr)
            return 1
        print("Доступные модели:")
        for m in models:
            print(f"  - {m}")
        return 0

    if not args.analyze and not args.clean:
        args.analyze = True

    if args.clipboard:
        text = read_clipboard()
        input_path = None
    elif args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Файл не найден: {input_path}", file=sys.stderr)
            return 1
        text = read_file_text(input_path)
    else:
        parser.print_help()
        return 1

    if args.analyze:
        print(analyze_text(text).to_text())

    if args.clean:
        clean_kwargs = {
            "strip_md": args.strip_md,
            "remove_meta": not args.keep_meta,
            "fix_homoglyphs": not args.no_homoglyphs,
            "normalize_guillemets": args.ascii_quotes,
        }
        cleaned, stats = clean_text(text, **clean_kwargs)

        if args.llm:
            model = args.model
            if not model:
                try:
                    model = list_models(base_url, api_key=args.api_key)[0]
                    print(f"Модель не указана — использую первую найденную: {model}")
                except LLMError as exc:
                    print(f"Ошибка подключения к LLM: {exc}", file=sys.stderr)
                    return 1
            try:
                res = rewrite_text(
                    cleaned,
                    base_url=base_url,
                    model=model,
                    api_key=args.api_key,
                    style=args.style,
                    strength=args.strength,
                    on_progress=lambda i, n: print(f"Перефразирование: часть {i}/{n}..."),
                )
            except LLMError as exc:
                print(f"Ошибка LLM: {exc}", file=sys.stderr)
                return 1
            cleaned, post_stats = clean_text(res.text, **clean_kwargs)
            stats.invisible_removed += post_stats.invisible_removed
            stats.special_spaces_replaced += post_stats.special_spaces_replaced
            stats.typography_replaced += post_stats.typography_replaced
            stats.homoglyphs_fixed += post_stats.homoglyphs_fixed
            stats.meta_phrases_removed += post_stats.meta_phrases_removed
            stats.markdown_stripped += post_stats.markdown_stripped

        print(
            "\n=== Готово ===\n"
            f"Удалено скрытых символов: {stats.invisible_removed}\n"
            f"Нормализовано пробелов: {stats.special_spaces_replaced}\n"
            f"Заменено типографики: {stats.typography_replaced}\n"
            f"Исправлено гомоглифов: {stats.homoglyphs_fixed}\n"
            f"Удалено мета-фраз ИИ: {stats.meta_phrases_removed}\n"
            f"Убрано Markdown-элементов: {stats.markdown_stripped}"
        )

        if args.clipboard:
            write_clipboard(cleaned)
            print("Результат записан в буфер обмена.")
        else:
            assert input_path is not None
            if args.output:
                out_path = Path(args.output)
            else:
                out_path = input_path.with_name(f"{input_path.stem}_clean{input_path.suffix}")
            saved = write_file_text(out_path, cleaned)
            print(f"Сохранено в: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
