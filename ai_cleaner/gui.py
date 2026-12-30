"""Tkinter GUI for zmii-ai-llm with local OpenAI-compatible LLM server support (LM Studio / Jan)."""

from __future__ import annotations

import json
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .cleaner import CleanStats, clean_text
from .detector import AnalysisReport, analyze_text
from .io_utils import read_clipboard, read_file_text, write_clipboard, write_file_text
from .llm import (
    LLMError,
    SERVER_PRESETS,
    STRENGTH_PRESETS,
    STYLE_PRESETS,
    list_models,
    rewrite_text,
)

CONFIG_PATH = Path.home() / ".zmii_ai_llm.json"

MANUAL_OPTIONS: list[tuple[str, str, bool]] = [
    ("remove_invisible", "Скрытые символы и невидимые метки", True),
    ("replace_special_spaces", "Необычные пробелы (неразрывные, узкие)", True),
    ("replace_dashes", "Длинные и средние тире (— –) → дефис (-)", True),
    ("replace_smart_quotes", "«Умные» английские кавычки (“ ” ‘ ’) → обычные", True),
    ("replace_misc_typo", "Символы многоточия (…) и маркеры (• ▪ ◦)", True),
    ("fix_homoglyphs", "Похожие латинские буквы внутри русских слов", True),
    ("remove_meta", "Фразы ИИ в начале/конце («Конечно! Вот…»)", True),
    ("normalize_whitespace", "Лишние пробелы и пустые строки", True),
    ("strip_md", "Markdown-разметка (**жирный**, ### заголовки)", True),
    ("normalize_guillemets", "Кавычки-ёлочки (« ») → обычные (\")", False),
]

AUTO_SETTINGS: dict[str, bool] = {
    "remove_invisible": True,
    "replace_special_spaces": True,
    "replace_dashes": True,
    "replace_smart_quotes": True,
    "replace_misc_typo": True,
    "fix_homoglyphs": True,
    "remove_meta": True,
    "normalize_whitespace": True,
    "strip_md": True,
    "normalize_guillemets": False,
}


def _merge_stats(a: CleanStats, b: CleanStats) -> CleanStats:
    merged = CleanStats(
        invisible_removed=a.invisible_removed + b.invisible_removed,
        special_spaces_replaced=a.special_spaces_replaced + b.special_spaces_replaced,
        typography_replaced=a.typography_replaced + b.typography_replaced,
        homoglyphs_fixed=a.homoglyphs_fixed + b.homoglyphs_fixed,
        meta_phrases_removed=a.meta_phrases_removed + b.meta_phrases_removed,
        markdown_stripped=a.markdown_stripped + b.markdown_stripped,
    )
    return merged


def _format_stats_ru(
    stats: CleanStats,
    before: AnalysisReport,
    after: AnalysisReport,
    *,
    llm_model: str | None = None,
    llm_chunks: int = 0,
) -> str:
    total = (
        stats.invisible_removed
        + stats.special_spaces_replaced
        + stats.typography_replaced
        + stats.homoglyphs_fixed
        + stats.meta_phrases_removed
        + stats.markdown_stripped
    )
    lines = [
        f"Готово! Признаки ИИ: было {before.ai_score}/100 → стало {after.ai_score}/100.",
    ]
    if llm_model:
        lines.append(f"Перефразировано локальной моделью: {llm_model} (частей: {llm_chunks}).")
    if total == 0:
        lines.append("Скрытых символов и артефактов для удаления не найдено.")
    else:
        parts = []
        if stats.invisible_removed:
            parts.append(f"скрытых символов: {stats.invisible_removed}")
        if stats.special_spaces_replaced:
            parts.append(f"необычных пробелов: {stats.special_spaces_replaced}")
        if stats.typography_replaced:
            parts.append(f"тире/кавычек/многоточий: {stats.typography_replaced}")
        if stats.homoglyphs_fixed:
            parts.append(f"букв-подмен: {stats.homoglyphs_fixed}")
        if stats.meta_phrases_removed:
            parts.append(f"фраз ИИ: {stats.meta_phrases_removed}")
        if stats.markdown_stripped:
            parts.append(f"Markdown-элементов: {stats.markdown_stripped}")
        lines.append("Исправлено — " + ", ".join(parts) + ".")

    if after.cliches_found:
        found = ", ".join(f"«{k}»" for k in list(after.cliches_found)[:5])
        extra = f" и ещё {len(after.cliches_found) - 5}" if len(after.cliches_found) > 5 else ""
        lines.append(
            f"Обратите внимание: остались штампы ИИ ({found}{extra}) — попробуйте усилить глубину рерайта."
        )
    return "\n".join(lines)


class AICleanerLLMApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("zmii-ai-llm — Очистка и перефразирование текста (локальный ИИ)")
        self.root.geometry("1100x800")
        self.root.minsize(880, 620)

        self.current_file: Path | None = None
        self._cancel_event = threading.Event()
        self._busy = False

        cfg = self._load_config()
        preset_key = cfg.get("preset", "lmstudio")
        if preset_key not in SERVER_PRESETS:
            preset_key = "lmstudio"

        self.mode_var = tk.StringVar(value=cfg.get("mode", "auto_llm"))
        self.manual_llm_var = tk.BooleanVar(value=bool(cfg.get("manual_llm", True)))
        self.option_vars: dict[str, tk.BooleanVar] = {
            key: tk.BooleanVar(value=default) for key, _, default in MANUAL_OPTIONS
        }

        self._preset_labels = {label: key for key, (label, _) in SERVER_PRESETS.items()}
        self._preset_keys_to_labels = {key: label for key, (label, _) in SERVER_PRESETS.items()}
        self.preset_label_var = tk.StringVar(value=self._preset_keys_to_labels[preset_key])
        self.base_url_var = tk.StringVar(value=cfg.get("base_url", SERVER_PRESETS[preset_key][1]))
        self.api_key_var = tk.StringVar(value="")
        self.model_var = tk.StringVar(value=cfg.get("model", ""))

        self._style_labels = {label: key for key, (label, _) in STYLE_PRESETS.items()}
        self._style_keys_to_labels = {key: label for key, (label, _) in STYLE_PRESETS.items()}
        style_key = cfg.get("style", "natural")
        if style_key not in STYLE_PRESETS:
            style_key = "natural"
        self.style_label_var = tk.StringVar(value=self._style_keys_to_labels[style_key])

        self._strength_labels = {label: key for key, (label, _, _) in STRENGTH_PRESETS.items()}
        self._strength_keys_to_labels = {key: label for key, (label, _, _) in STRENGTH_PRESETS.items()}
        strength_key = cfg.get("strength", "medium")
        if strength_key not in STRENGTH_PRESETS:
            strength_key = "medium"
        self.strength_label_var = tk.StringVar(value=self._strength_keys_to_labels[strength_key])

        self._setup_style()
        self._build_ui()
        self._on_mode_change()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _load_config(self) -> dict:
        try:
            if CONFIG_PATH.exists():
                return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {}

    def _save_config(self) -> None:
        cfg = {
            "mode": self.mode_var.get(),
            "manual_llm": self.manual_llm_var.get(),
            "preset": self._preset_labels.get(self.preset_label_var.get(), "lmstudio"),
            "base_url": self.base_url_var.get().strip(),
            "model": self.model_var.get().strip(),
            "style": self._style_labels.get(self.style_label_var.get(), "natural"),
            "strength": self._strength_labels.get(self.strength_label_var.get(), "medium"),
        }
        try:
            CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _on_close(self) -> None:
        self._cancel_event.set()
        self._save_config()
        self.root.destroy()

    def _setup_style(self) -> None:
        style = ttk.Style(self.root)
        for theme in ("vista", "clam"):
            if theme in style.theme_names():
                style.theme_use(theme)
                break
        style.configure("Title.TLabel", font=("Segoe UI", 14, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 9), foreground="#555555")
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), padding=(16, 7))
        style.configure("Mode.TRadiobutton", font=("Segoe UI", 10, "bold"))

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)

        # Header
        header = ttk.Frame(outer)
        header.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(header, text="zmii-ai-llm", style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(
            header,
            text="Очищает текст от скрытых символов и перефразирует его через локальную модель (LM Studio / Jan / Ollama).",
            style="Subtitle.TLabel",
        ).pack(anchor=tk.W)

        # Mode selector
        mode_frame = ttk.LabelFrame(outer, text="Режим работы", padding=10)
        mode_frame.pack(fill=tk.X, pady=(0, 8))

        mode_row = ttk.Frame(mode_frame)
        mode_row.pack(fill=tk.X)
        ttk.Radiobutton(
            mode_row,
            text="Авто + локальный ИИ",
            value="auto_llm",
            variable=self.mode_var,
            style="Mode.TRadiobutton",
            command=self._on_mode_change,
        ).pack(side=tk.LEFT, padx=(0, 20))
        ttk.Radiobutton(
            mode_row,
            text="Быстрая очистка (без ИИ)",
            value="fast",
            variable=self.mode_var,
            style="Mode.TRadiobutton",
            command=self._on_mode_change,
        ).pack(side=tk.LEFT, padx=(0, 20))
        ttk.Radiobutton(
            mode_row,
            text="Ручная настройка",
            value="manual",
            variable=self.mode_var,
            style="Mode.TRadiobutton",
            command=self._on_mode_change,
        ).pack(side=tk.LEFT)

        self.auto_llm_hint = ttk.Label(
            mode_frame,
            text=(
                "Сначала убирает скрытые символы и разметку, затем перефразирует текст локальной моделью "
                "(убирает вотермарки, штампы и машинный ритм) и повторно дочищает результат."
            ),
            foreground="#333333",
            wraplength=1020,
            padding=(4, 6, 4, 0),
        )
        self.fast_hint = ttk.Label(
            mode_frame,
            text=(
                "Мгновенная очистка без запуска нейросети: скрытые символы, необычные пробелы, "
                "длинные тире, «умные» кавычки, гомоглифы, фразы ИИ и Markdown."
            ),
            foreground="#333333",
            wraplength=1020,
            padding=(4, 6, 4, 0),
        )

        # Manual checkboxes panel
        self.manual_panel = ttk.Frame(mode_frame, padding=(4, 8, 4, 2))
        grid = ttk.Frame(self.manual_panel)
        grid.pack(fill=tk.X)
        half = (len(MANUAL_OPTIONS) + 1) // 2
        for idx, (key, label, _) in enumerate(MANUAL_OPTIONS):
            row = idx % half
            col = idx // half
            ttk.Checkbutton(grid, text=label, variable=self.option_vars[key]).grid(
                row=row, column=col, sticky=tk.W, padx=(0, 24), pady=2
            )
        quick_row = ttk.Frame(self.manual_panel)
        quick_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(quick_row, text="Выбрать всё", command=lambda: self._set_all_options(True)).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(quick_row, text="Снять всё", command=lambda: self._set_all_options(False)).pack(
            side=tk.LEFT, padx=(0, 18)
        )
        ttk.Checkbutton(
            quick_row,
            text="Также перефразировать через локальный ИИ (LM Studio / Jan)",
            variable=self.manual_llm_var,
            command=self._on_mode_change,
        ).pack(side=tk.LEFT)

        # Local LLM Server settings panel
        self.llm_frame = ttk.LabelFrame(outer, text="Подключение к локальной модели (LM Studio / Jan)", padding=10)

        row1 = ttk.Frame(self.llm_frame)
        row1.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row1, text="Сервер:").pack(side=tk.LEFT, padx=(0, 6))
        self.preset_combo = ttk.Combobox(
            row1,
            textvariable=self.preset_label_var,
            values=list(self._preset_labels.keys()),
            state="readonly",
            width=22,
        )
        self.preset_combo.pack(side=tk.LEFT, padx=(0, 12))
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_change)

        ttk.Label(row1, text="URL:").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Entry(row1, textvariable=self.base_url_var, width=30).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(row1, text="API-ключ (если нужен):").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Entry(row1, textvariable=self.api_key_var, width=18, show="•").pack(side=tk.LEFT)

        row2 = ttk.Frame(self.llm_frame)
        row2.pack(fill=tk.X, pady=(0, 4))
        self.check_btn = ttk.Button(
            row2, text="Проверить и загрузить модели", command=self.check_server
        )
        self.check_btn.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(row2, text="Модель:").pack(side=tk.LEFT, padx=(0, 6))
        self.model_combo = ttk.Combobox(row2, textvariable=self.model_var, width=30)
        self.model_combo.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(row2, text="Стиль:").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Combobox(
            row2,
            textvariable=self.style_label_var,
            values=list(self._style_labels.keys()),
            state="readonly",
            width=20,
        ).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(row2, text="Глубина:").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Combobox(
            row2,
            textvariable=self.strength_label_var,
            values=list(self._strength_labels.keys()),
            state="readonly",
            width=22,
        ).pack(side=tk.LEFT)

        self.server_status = ttk.Label(
            self.llm_frame,
            text="Запустите Local Server в LM Studio (порт 1234) или Jan (порт 1337), затем нажмите «Проверить и загрузить модели».",
            style="Subtitle.TLabel",
        )
        self.server_status.pack(anchor=tk.W, pady=(2, 0))

        # Action toolbar
        toolbar = ttk.Frame(outer)
        toolbar.pack(fill=tk.X, pady=(6, 8))

        ttk.Button(toolbar, text="Открыть файл…", command=self.open_file).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(toolbar, text="Вставить из буфера", command=self.paste_input).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(toolbar, text="Очистить поле", command=self.clear_all).pack(side=tk.LEFT)

        self.run_btn = ttk.Button(
            toolbar, text="Очистить и перефразировать", style="Accent.TButton", command=self.run_process
        )
        self.run_btn.pack(side=tk.RIGHT)
        self.stop_btn = ttk.Button(toolbar, text="Остановить", command=self.stop_processing, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.RIGHT, padx=(0, 8))
        ttk.Button(toolbar, text="Проверить без очистки", command=self.run_analyze).pack(side=tk.RIGHT, padx=(0, 8))

        # Side-by-side editors
        panes = ttk.Panedwindow(outer, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        left_frame = ttk.LabelFrame(panes, text="Исходный текст", padding=6)
        right_frame = ttk.LabelFrame(panes, text="Результат", padding=6)
        panes.add(left_frame, weight=1)
        panes.add(right_frame, weight=1)

        self.input_text = self._make_text_widget(left_frame)
        self.input_meta = ttk.Label(left_frame, text="Символов: 0", style="Subtitle.TLabel")
        self.input_meta.pack(anchor=tk.W, pady=(4, 0))
        self.input_text.bind("<<Modified>>", self._on_input_modified)

        self.output_text = self._make_text_widget(right_frame)
        out_btns = ttk.Frame(right_frame)
        out_btns.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(out_btns, text="Скопировать результат", command=self.copy_output).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(out_btns, text="Сохранить в файл…", command=self.save_output).pack(side=tk.LEFT)
        self.output_meta = ttk.Label(out_btns, text="", style="Subtitle.TLabel")
        self.output_meta.pack(side=tk.RIGHT)

        # Report panel
        report_frame = ttk.LabelFrame(outer, text="Статус и отчёт", padding=6)
        report_frame.pack(fill=tk.X)
        self.report_text = tk.Text(
            report_frame,
            height=6,
            wrap=tk.WORD,
            font=("Segoe UI", 9),
            bg="#f8f9fa",
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        self._attach_context_menu(self.report_text)
        self._attach_shortcuts(self.report_text)
        rep_scroll = ttk.Scrollbar(report_frame, orient=tk.VERTICAL, command=self.report_text.yview)
        self.report_text.configure(yscrollcommand=rep_scroll.set)
        rep_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.report_text.pack(fill=tk.X, expand=True)

        self._set_report("Вставьте текст слева или откройте файл (.txt, .md, .docx, .pdf).")

    def _make_text_widget(self, parent: ttk.Frame) -> tk.Text:
        container = ttk.Frame(parent)
        container.pack(fill=tk.BOTH, expand=True)
        widget = tk.Text(container, wrap=tk.WORD, font=("Segoe UI", 10), undo=True)
        scroll = ttk.Scrollbar(container, orient=tk.VERTICAL, command=widget.yview)
        widget.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        widget.pack(fill=tk.BOTH, expand=True)
        self._attach_context_menu(widget)
        self._attach_shortcuts(widget)
        return widget

    def _attach_shortcuts(self, widget: tk.Text) -> None:
        """Make Ctrl+A/C/V/X/Z/Y work on any keyboard layout (incl. Russian on Windows)."""

        def _on_ctrl_key(event: tk.Event) -> str | None:
            if not (event.state & 0x4) or (event.state & 0x20000):
                return None

            code = event.keycode
            shift = bool(event.state & 0x1)
            readonly = str(widget.cget("state")) == tk.DISABLED

            if code == 65:  # A
                widget.tag_add(tk.SEL, "1.0", "end-1c")
                widget.mark_set(tk.INSERT, "end-1c")
                widget.see(tk.INSERT)
                return "break"
            if code == 67:  # C
                widget.event_generate("<<Copy>>")
                return "break"
            if readonly:
                return None
            if code == 88:  # X
                widget.event_generate("<<Cut>>")
                return "break"
            if code == 86:  # V
                if widget.tag_ranges(tk.SEL):
                    widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
                widget.event_generate("<<Paste>>")
                return "break"
            if code == 90:  # Z / Shift+Z
                widget.event_generate("<<Redo>>" if shift else "<<Undo>>")
                return "break"
            if code == 89:  # Y
                widget.event_generate("<<Redo>>")
                return "break"
            return None

        widget.bind("<KeyPress>", _on_ctrl_key, add="+")

    def _attach_context_menu(self, widget: tk.Text) -> None:
        menu = tk.Menu(widget, tearoff=0)
        menu.add_command(label="Вырезать", command=lambda: widget.event_generate("<<Cut>>"))
        menu.add_command(label="Копировать", command=lambda: widget.event_generate("<<Copy>>"))
        menu.add_command(label="Вставить", command=lambda: widget.event_generate("<<Paste>>"))
        menu.add_separator()
        menu.add_command(label="Выделить всё", command=lambda: widget.tag_add(tk.SEL, "1.0", "end-1c"))
        widget.bind("<Button-3>", lambda e: menu.tk_popup(e.x_root, e.y_root))

    def _use_llm(self) -> bool:
        mode = self.mode_var.get()
        return mode == "auto_llm" or (mode == "manual" and self.manual_llm_var.get())

    def _on_mode_change(self) -> None:
        self.auto_llm_hint.pack_forget()
        self.fast_hint.pack_forget()
        self.manual_panel.pack_forget()
        self.llm_frame.pack_forget()

        mode = self.mode_var.get()
        if mode == "auto_llm":
            self.auto_llm_hint.pack(anchor=tk.W)
            self.run_btn.config(text="Очистить и перефразировать")
        elif mode == "fast":
            self.fast_hint.pack(anchor=tk.W)
            self.run_btn.config(text="Очистить текст")
        else:
            self.manual_panel.pack(fill=tk.X)
            self.run_btn.config(
                text="Очистить и перефразировать" if self.manual_llm_var.get() else "Очистить текст"
            )

        if self._use_llm():
            # Insert server frame right before the action toolbar
            children = self.run_btn.master
            self.llm_frame.pack(fill=tk.X, pady=(0, 2), before=children)

    def _on_preset_change(self, _event: tk.Event) -> None:
        key = self._preset_labels.get(self.preset_label_var.get(), "lmstudio")
        if key != "custom":
            self.base_url_var.set(SERVER_PRESETS[key][1])

    def _set_all_options(self, value: bool) -> None:
        for var in self.option_vars.values():
            var.set(value)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.run_btn.config(state=state)
        self.check_btn.config(state=state)
        self.stop_btn.config(state=tk.NORMAL if busy else tk.DISABLED)

    def _get_input(self) -> str:
        return self.input_text.get("1.0", "end-1c")

    def _set_output(self, text: str) -> None:
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert("1.0", text)
        self.output_meta.config(text=f"Символов: {len(text)}")

    def _set_report(self, text: str) -> None:
        self.report_text.config(state=tk.NORMAL)
        self.report_text.delete("1.0", tk.END)
        self.report_text.insert("1.0", text)
        self.report_text.config(state=tk.DISABLED)

    def _on_input_modified(self, _event: tk.Event) -> None:
        if self.input_text.edit_modified():
            count = len(self._get_input())
            self.input_meta.config(text=f"Символов: {count}")
            self.input_text.edit_modified(False)

    def _current_clean_kwargs(self) -> dict[str, bool]:
        if self.mode_var.get() in ("auto_llm", "fast"):
            return dict(AUTO_SETTINGS)
        return {key: var.get() for key, var in self.option_vars.items()}

    def check_server(self) -> None:
        if self._busy:
            return
        url = self.base_url_var.get().strip()
        api_key = self.api_key_var.get()
        self.server_status.config(text="Проверяю подключение к серверу…", foreground="#555555")
        self.check_btn.config(state=tk.DISABLED)

        def worker() -> None:
            try:
                models = list_models(url, api_key=api_key)
                self.root.after(0, lambda: self._on_models_loaded(models))
            except LLMError as exc:
                self.root.after(0, lambda: self._on_models_error(str(exc)))
            except Exception as exc:
                self.root.after(0, lambda: self._on_models_error(f"Ошибка: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_models_loaded(self, models: list[str]) -> None:
        self.check_btn.config(state=tk.NORMAL)
        self.model_combo["values"] = models
        if not self.model_var.get().strip() or self.model_var.get().strip() not in models:
            self.model_var.set(models[0])
        self.server_status.config(
            text=f"Подключено! Найдено моделей: {len(models)}.",
            foreground="#15803d",
        )
        self._save_config()

    def _on_models_error(self, message: str) -> None:
        self.check_btn.config(state=tk.NORMAL)
        self.server_status.config(text=message.replace("\n", " "), foreground="#b91c1c")

    def open_file(self) -> None:
        path_str = filedialog.askopenfilename(
            title="Выберите файл",
            filetypes=[
                ("Поддерживаемые файлы", "*.txt *.md *.markdown *.docx *.pdf"),
                ("Текст и Markdown", "*.txt *.md *.markdown"),
                ("Документы Word", "*.docx"),
                ("PDF", "*.pdf"),
                ("Все файлы", "*.*"),
            ],
        )
        if not path_str:
            return
        try:
            path = Path(path_str)
            content = read_file_text(path)
        except Exception as exc:
            messagebox.showerror("Не удалось открыть файл", str(exc))
            return
        self.current_file = path
        self.input_text.delete("1.0", tk.END)
        self.input_text.insert("1.0", content)
        self._set_report(f"Открыт файл: {path.name}.")

    def paste_input(self) -> None:
        try:
            content = read_clipboard()
        except Exception as exc:
            messagebox.showerror("Ошибка буфера обмена", str(exc))
            return
        if not content:
            messagebox.showinfo("Буфер пуст", "В буфере обмена сейчас нет текста.")
            return
        self.current_file = None
        self.input_text.delete("1.0", tk.END)
        self.input_text.insert("1.0", content)
        self._set_report("Текст вставлен из буфера обмена.")

    def clear_all(self) -> None:
        self.current_file = None
        self.input_text.delete("1.0", tk.END)
        self.output_text.delete("1.0", tk.END)
        self.output_meta.config(text="")
        self._set_report("Поля очищены.")

    def run_analyze(self) -> None:
        text = self._get_input()
        if not text.strip():
            messagebox.showinfo("Нет текста", "Сначала вставьте текст или откройте файл.")
            return
        self._set_report(analyze_text(text).to_text())

    def stop_processing(self) -> None:
        self._cancel_event.set()
        self._set_report("Останавливаю после текущего фрагмента…")

    def run_process(self) -> None:
        if self._busy:
            return
        text = self._get_input()
        if not text.strip():
            messagebox.showinfo("Нет текста", "Сначала вставьте текст или откройте файл.")
            return

        clean_kwargs = self._current_clean_kwargs()
        before = analyze_text(text)
        pre_cleaned, pre_stats = clean_text(text, **clean_kwargs)

        if not self._use_llm():
            after = analyze_text(pre_cleaned)
            self._set_output(pre_cleaned)
            self._set_report(_format_stats_ru(pre_stats, before, after))
            return

        base_url = self.base_url_var.get().strip()
        model = self.model_var.get().strip()
        api_key = self.api_key_var.get()
        style = self._style_labels.get(self.style_label_var.get(), "natural")
        strength = self._strength_labels.get(self.strength_label_var.get(), "medium")

        if not model:
            messagebox.showinfo(
                "Не выбрана модель",
                "Нажмите «Проверить и загрузить модели» или введите название модели вручную.",
            )
            return

        self._save_config()
        self._cancel_event.clear()
        self._set_busy(True)
        self._set_report(f"Отправляю текст в локальную модель ({model})…")

        def on_progress(idx: int, total: int) -> None:
            msg = (
                f"Перефразирование моделью {model}: часть {idx} из {total}…"
                if total > 1
                else f"Перефразирование моделью {model}…"
            )
            self.root.after(0, lambda: self._set_report(msg))

        def worker() -> None:
            try:
                result = rewrite_text(
                    pre_cleaned,
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                    style=style,
                    strength=strength,
                    on_progress=on_progress,
                    should_cancel=self._cancel_event.is_set,
                )
                # Final deterministic cleanup to remove any dashes/artifacts introduced by the LLM
                post_cleaned, post_stats = clean_text(result.text, **clean_kwargs)
                combined_stats = _merge_stats(pre_stats, post_stats)
                after = analyze_text(post_cleaned)
                report_msg = _format_stats_ru(
                    combined_stats,
                    before,
                    after,
                    llm_model=result.model,
                    llm_chunks=result.chunks_processed,
                )
                self.root.after(0, lambda: self._on_llm_success(post_cleaned, report_msg))
            except LLMError as exc:
                self.root.after(0, lambda: self._on_llm_error(str(exc)))
            except Exception as exc:
                self.root.after(0, lambda: self._on_llm_error(f"Непредвиденная ошибка: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_llm_success(self, result_text: str, report_msg: str) -> None:
        self._set_busy(False)
        self._set_output(result_text)
        self._set_report(report_msg)

    def _on_llm_error(self, message: str) -> None:
        self._set_busy(False)
        self._set_report(f"Ошибка локальной модели:\n{message}")
        messagebox.showerror("Ошибка локального сервера", message)

    def copy_output(self) -> None:
        result = self.output_text.get("1.0", "end-1c")
        if not result:
            messagebox.showinfo("Пусто", "Сначала обработайте текст.")
            return
        try:
            write_clipboard(result)
        except Exception as exc:
            messagebox.showerror("Ошибка буфера обмена", str(exc))
            return
        self.output_meta.config(text=f"Символов: {len(result)} (скопировано!)")

    def save_output(self) -> None:
        result = self.output_text.get("1.0", "end-1c")
        if not result:
            messagebox.showinfo("Пусто", "Сначала обработайте текст.")
            return

        default_name = "cleaned.txt"
        default_ext = ".txt"
        if self.current_file is not None:
            ext = ".txt" if self.current_file.suffix.lower() == ".pdf" else self.current_file.suffix
            default_name = f"{self.current_file.stem}_clean{ext}"
            default_ext = ext

        save_str = filedialog.asksaveasfilename(
            title="Сохранить результат",
            initialfile=default_name,
            defaultextension=default_ext,
            filetypes=[
                ("Текстовый файл", "*.txt"),
                ("Markdown", "*.md"),
                ("Документ Word", "*.docx"),
                ("Все файлы", "*.*"),
            ],
        )
        if not save_str:
            return
        try:
            saved = write_file_text(Path(save_str), result)
        except Exception as exc:
            messagebox.showerror("Не удалось сохранить", str(exc))
            return
        messagebox.showinfo("Сохранено", f"Файл успешно сохранён:\n{saved}")


def launch_gui() -> None:
    root = tk.Tk()
    AICleanerLLMApp(root)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
