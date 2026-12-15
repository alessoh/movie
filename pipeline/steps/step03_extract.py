"""Step 3 - Text extraction.

Read the uploaded file (plain text, Word, or PDF) into one clean block of
plain text.  The WHOLE draft is kept: the story-bible step reads it chapter by
chapter, so the middle of a long manuscript is no longer dropped.  Only a
pathological upload beyond ``MAX_CHARS`` is trimmed.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List

# Safety ceiling only (about 250,000 words).  A normal novel is far below it.
MAX_CHARS = 1_500_000

# A line that starts a new chapter/part: "Chapter 3", "PART TWO", "IV.", "12".
_HEADING = re.compile(
    r"^(?:(?:chapter|part|book|prologue|epilogue|interlude)\b.{0,60}|[IVXLC]{1,7}\.?|\d{1,3}\.?)$",
    re.IGNORECASE,
)


def extract_text(upload_path: str) -> str:
    path = Path(upload_path)
    suffix = path.suffix.lower()

    if suffix in (".txt", ".md", ""):
        text = _read_txt(path)
    elif suffix == ".pdf":
        text = _read_pdf(path)
    elif suffix in (".docx", ".doc"):
        text = _read_docx(path)
    else:
        # Best effort: try as text.
        text = _read_txt(path)

    text = _clean(text)
    if not text:
        raise RuntimeError("Could not extract any text from the uploaded file.")
    if len(text) > MAX_CHARS:
        # Beyond the safety ceiling: keep the opening and the latest pages.
        head = text[: int(MAX_CHARS * 0.7)]
        tail = text[-int(MAX_CHARS * 0.3):]
        text = head + "\n\n[...]\n\n" + tail
    return text


def _read_txt(path: Path) -> str:
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    chunks = []
    for page in reader.pages:
        try:
            chunks.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(chunks)


def _read_docx(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    return "\n".join(p.text for p in document.paragraphs)


def _clean(text: str) -> str:
    lines = [ln.strip() for ln in text.replace("\r", "\n").split("\n")]
    # Collapse runs of blank lines.
    out = []
    blank = False
    for ln in lines:
        if not ln:
            if not blank:
                out.append("")
            blank = True
        else:
            out.append(ln)
            blank = False
    return "\n".join(out).strip()


def split_chunks(text: str, max_chars: int) -> List[str]:
    """Split a manuscript into pieces of at most ``max_chars``, in order.

    Breaks fall on chapter headings where possible, otherwise on paragraph
    boundaries, so no piece starts mid-scene unless a single paragraph is
    itself longer than the limit.  Nothing is dropped: joining the pieces
    reproduces every paragraph of the input.
    """
    max_chars = max(1000, int(max_chars))
    if len(text) <= max_chars:
        return [text]

    # 1. Sections: runs of paragraphs, a new one starting at each heading.
    sections: List[List[str]] = [[]]
    for para in text.split("\n\n"):
        first_line = para.strip().split("\n", 1)[0].strip()
        if _HEADING.match(first_line) and sections[-1]:
            sections.append([])
        sections[-1].append(para)

    # 2. Pack whole sections into chunks; split an oversized section by
    #    paragraph, and an oversized paragraph by hard slicing.
    chunks: List[str] = []
    current: List[str] = []
    size = 0

    def flush() -> None:
        nonlocal current, size
        if current:
            chunks.append("\n\n".join(current))
        current, size = [], 0

    def add(piece: str) -> None:
        nonlocal size
        if size and size + len(piece) + 2 > max_chars:
            flush()
        current.append(piece)
        size += len(piece) + 2

    for sec in sections:
        sec_text = "\n\n".join(sec)
        if len(sec_text) <= max_chars:
            add(sec_text)
            continue
        for para in sec:
            if len(para) <= max_chars:
                add(para)
            else:
                for i in range(0, len(para), max_chars):
                    add(para[i : i + max_chars])
    flush()
    return [c for c in chunks if c.strip()]
