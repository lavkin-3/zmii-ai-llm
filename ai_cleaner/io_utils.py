"""I/O helpers for .txt, .md, .docx, .pdf, and clipboard."""

from pathlib import Path


def read_file_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md", ".markdown", ".csv", ".log"):
        return path.read_text(encoding="utf-8", errors="replace")

    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("Установите python-docx: pip install python-docx") from exc
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Установите pypdf: pip install pypdf") from exc
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    raise ValueError(f"Неподдерживаемый формат файла: {suffix}")


def write_file_text(path: Path, text: str) -> Path:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("Установите python-docx: pip install python-docx") from exc
        doc = Document()
        for line in text.splitlines():
            doc.add_paragraph(line)
        doc.save(str(path))
        return path

    if suffix == ".pdf":
        out_path = path.with_suffix(".txt")
        out_path.write_text(text, encoding="utf-8")
        return out_path

    path.write_text(text, encoding="utf-8")
    return path


def read_clipboard() -> str:
    try:
        import pyperclip
    except ImportError as exc:
        raise RuntimeError("Установите pyperclip: pip install pyperclip") from exc
    return pyperclip.paste()


def write_clipboard(text: str) -> None:
    try:
        import pyperclip
    except ImportError as exc:
        raise RuntimeError("Установите pyperclip: pip install pyperclip") from exc
    pyperclip.copy(text)
