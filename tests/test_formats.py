"""Word / Excel / ZIP / legacy loaders (offline, files are generated in tmp_path)."""

import io
import zipfile
from datetime import datetime

import pytest

import rag_chatbot.ingest as ingest
from rag_chatbot.ingest import (DocumentError, chunk_pages, extract_zip, load_file,
                                supported_files)

from .conftest import write_docx, write_xlsx

LONG = "The gateway refreshes datasets on a schedule and keeps credentials secure. " * 4


def test_docx_sections_follow_top_level_headings(tmp_path):
    f = write_docx(tmp_path / "guide.docx", [
        ("Setup", [LONG, "More setup detail."]),
        ("Security", [LONG]),
    ])
    pages = load_file(f)
    assert [p.section for p in pages] == ["Setup", "Security"]
    assert all(p.source == "guide.docx" and p.label == "" and p.unit == "" for p in pages)
    assert pages[0].text.startswith("Setup\n")  # heading kept as context

    chunks = chunk_pages(pages)
    assert chunks and all(c.pages == [] and c.unit == "" for c in chunks)
    assert chunks[0].metadata()["page_range"] == ""


def test_docx_tiny_sections_are_merged_not_lost(tmp_path):
    f = write_docx(tmp_path / "memo.docx", [("Intro", ["Short."]), ("Body", [LONG])])
    pages = load_file(f)
    assert len(pages) == 1 and "Short." in pages[0].text and pages[0].section == "Intro"


def test_short_docx_still_produces_a_chunk(tmp_path):
    f = write_docx(tmp_path / "note.docx", [("", ["Office closes at 5pm on Fridays."])])
    chunks = chunk_pages(load_file(f))
    assert len(chunks) == 1 and "5pm" in chunks[0].text


def test_docx_tables_become_header_value_rows(tmp_path):
    f = write_docx(tmp_path / "t.docx", [("Prices", [LONG])],
                   table=[["Plan", "Price"], ["Pro", "$10"], ["Premium", "$20"]])
    text = load_file(f)[0].text
    assert "Plan: Pro; Price: $10" in text and "Plan: Premium; Price: $20" in text


def test_xlsx_rows_carry_headers_and_row_numbers(tmp_path):
    f = write_xlsx(tmp_path / "sales.xlsx", {
        "Q1": [["Quarterly report"], ["Region", "Sales", "Date"],
               ["West", 120.0, datetime(2024, 1, 5)], ["East", 95.5, None]],
        "Empty": [],
    })
    pages = load_file(f)
    assert [p.text for p in pages] == [
        "Quarterly report",
        "Region: West; Sales: 120; Date: 2024-01-05",
        "Region: East; Sales: 95.5",
    ]
    assert [p.label for p in pages] == ["1", "3", "4"]
    assert {p.section for p in pages} == {"Sheet: Q1"} and pages[0].unit == "row"

    [chunk] = chunk_pages(pages)  # a small sheet is kept even below min_tokens
    assert chunk.pages == ["1", "3", "4"] and chunk.metadata()["unit"] == "row"


def test_corrupt_files_raise_document_error(tmp_path):
    for name in ("bad.pdf", "bad.docx", "bad.xlsx"):
        (tmp_path / name).write_bytes(b"garbage")
        with pytest.raises(DocumentError):
            load_file(tmp_path / name)
    with pytest.raises(DocumentError, match="unsupported"):
        load_file(tmp_path / "x.txt")


def test_legacy_without_libreoffice_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "find_soffice", lambda: None)
    (tmp_path / "old.doc").write_bytes(b"\xd0\xcf\x11\xe0")
    with pytest.raises(DocumentError, match="LibreOffice"):
        load_file(tmp_path / "old.doc")


def test_legacy_is_converted_then_parsed(tmp_path, monkeypatch):
    """Simulate LibreOffice: conversion writes a .docx next to the requested outdir."""
    def fake_convert(path, out_dir, timeout=180):
        return write_docx(out_dir / f"{path.stem}.docx", [("Old", [LONG])])
    monkeypatch.setattr(ingest, "convert_legacy", fake_convert)
    (tmp_path / "old.doc").write_bytes(b"\xd0\xcf\x11\xe0")
    pages = load_file(tmp_path / "old.doc")
    assert pages and pages[0].source == "old.doc"  # original name kept


def _zip(entries: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_extract_zip_flattens_and_filters():
    data = _zip({"a/report.pdf": b"%PDF", "b/report2.docx": b"x", "notes.txt": b"x",
                 "__MACOSX/a/._report.pdf": b"x", ".hidden.pdf": b"x", "inner.zip": b"x",
                 "dir/": b""})
    assert [n for n, _ in extract_zip(data)] == ["report.pdf", "report2.docx"]


def test_extract_zip_limits():
    with pytest.raises(DocumentError, match="more than 2"):
        list(extract_zip(_zip({f"{i}.pdf": b"x" for i in range(3)}), max_files=2))
    with pytest.raises(DocumentError, match="too large"):
        list(extract_zip(_zip({"big.pdf": b"x" * 5000}), max_total_bytes=1000))
    with pytest.raises(DocumentError, match="valid ZIP"):
        list(extract_zip(b"not a zip"))


def test_supported_files_ignores_temp_and_other_types(tmp_path):
    for n in ("a.pdf", "b.DOCX", "c.xls", ".upload-123.pdf", "d.zip", "e.txt"):
        (tmp_path / n).write_bytes(b"x")
    assert [p.name for p in supported_files(tmp_path)] == ["a.pdf", "b.DOCX", "c.xls"]
