"""File-type detection for supported financial transaction inputs."""

from __future__ import annotations

from enum import Enum
from pathlib import Path


class FileType(str, Enum):
    CSV = "csv"
    EXCEL = "excel"
    PDF = "pdf"
    TEXT = "text"
    UNKNOWN = "unknown"


EXTENSION_MAP: dict[str, FileType] = {
    ".csv": FileType.CSV,
    ".tsv": FileType.CSV,
    ".xlsx": FileType.EXCEL,
    ".xls": FileType.EXCEL,
    ".xlsm": FileType.EXCEL,
    ".pdf": FileType.PDF,
    ".txt": FileType.TEXT,
}


def detect_file_type(file_path: str | Path) -> FileType:
    """Detect input file format using extension and lightweight magic-byte checks."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("rb") as fh:
        header = fh.read(8)

    if header.startswith(b"%PDF-"):
        return FileType.PDF

    ext = path.suffix.lower()
    if ext in EXTENSION_MAP:
        return EXTENSION_MAP[ext]

    # Fallback magic-byte checks when extension is missing or unusual
    if header.startswith(b"PK\x03\x04"):
        return FileType.EXCEL
    if header.startswith(b"\xd0\xcf\x11\xe0"):
        return FileType.EXCEL

    return FileType.UNKNOWN
