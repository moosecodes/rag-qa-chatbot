"""Document library: add / replace / remove keep files and the index in sync."""

import io
import zipfile

import pytest

from rag_chatbot.library import DocumentLibrary, safe_name
from rag_chatbot.vectorstore import VectorStore

from .conftest import FakeLLM, write_docx, write_xlsx

LONG = "Quick Insights searches a dataset for interesting patterns automatically. " * 4


@pytest.fixture
def lib(settings, tmp_path):
    s = settings.with_overrides(docs_dir=tmp_path / "library")
    llm = FakeLLM()
    store = VectorStore(s, llm)
    store.build(progress=None)
    return DocumentLibrary(store), llm


def docx_bytes(tmp_path, text, name="d.docx"):
    return write_docx(tmp_path / name, [("Topic", [text])]).read_bytes()


def test_add_search_replace_remove(lib, tmp_path):
    library, llm = lib
    [r] = library.add("insights.docx", docx_bytes(tmp_path, LONG))
    assert (r.status, r.pages) == ("added", 1) and r.chunks >= 1
    assert (library.docs_dir / "insights.docx").exists()
    hits = library.store.search_raw("quick insights patterns", 3)
    assert hits[0].document == "insights.docx"
    assert library.store.is_current()  # restart would not re-embed

    [r] = library.add("insights.docx", docx_bytes(tmp_path, "Drill down mode explained. " * 20))
    assert r.status == "replaced"
    texts = [h.text for h in library.store.search_raw("anything", 10)]
    assert texts and not any("Quick Insights" in t for t in texts)  # old chunks gone

    assert [d["name"] for d in library.list()] == ["insights.docx"]
    assert library.remove("insights.docx")
    assert library.store.count() == 0 and not (library.docs_dir / "insights.docx").exists()
    assert library.list() == [] and library.store.is_current()
    assert not library.remove("insights.docx")


def test_bad_upload_leaves_library_untouched(lib, tmp_path):
    library, _ = lib
    library.add("keep.docx", docx_bytes(tmp_path, LONG))
    before = library.store.count()

    [r] = library.add("keep.docx", b"corrupt")  # failed re-upload keeps the old version
    assert r.status == "error" and "Word" in r.message
    assert library.store.count() == before and (library.docs_dir / "keep.docx").exists()

    for name, data, msg in (("x.txt", b"hi", "unsupported"), ("e.pdf", b"", "empty")):
        [r] = library.add(name, data)
        assert r.status == "error" and msg in r.message
    assert [p.name for p in library.docs_dir.iterdir()] == ["keep.docx"]  # no temp files


def test_embedding_failure_reports_error_and_keeps_old(lib, tmp_path):
    library, llm = lib
    library.add("a.docx", docx_bytes(tmp_path, LONG))
    llm.fail_embed = RuntimeError("api down sk-secret")
    [r] = library.add("a.docx", docx_bytes(tmp_path, "new text " * 50))
    assert r.status == "error" and "sk-secret" not in r.message
    llm.fail_embed = None
    assert "Quick Insights" in library.store.search_raw("insights", 1)[0].text


def test_zip_upload_adds_each_document(lib, tmp_path):
    library, _ = lib
    xlsx = write_xlsx(tmp_path / "t.xlsx", {"S": [["Plan", "Price"], ["Pro", 10]]}).read_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("folder/one.docx", docx_bytes(tmp_path, LONG, "1.docx"))
        z.writestr("folder/prices.xlsx", xlsx)
        z.writestr("folder/broken.pdf", b"nope")
        z.writestr("readme.txt", b"ignored")
    results = library.add("bundle.zip", buf.getvalue())
    assert {(r.name, r.status) for r in results} == {
        ("one.docx", "added"), ("prices.xlsx", "added"), ("broken.pdf", "error")}
    assert all(r.from_zip == "bundle.zip" for r in results)
    assert sorted(d["name"] for d in library.list()) == ["one.docx", "prices.xlsx"]

    [r] = library.add("empty.zip", b"PK\x05\x06" + b"\0" * 18)
    assert r.status == "error" and "no PDF" in r.message


@pytest.mark.parametrize("raw, safe", [
    ("../../etc/passwd.pdf", "passwd.pdf"),
    ("C:\\Users\\me\\Report Q1.PDF", "Report Q1.pdf"),
    ("we<ird>|na:me?.docx", "we_ird__na_me_.docx"),
    (".pdf", "document.pdf"),
    ("a" * 300 + ".xlsx", "a" * 115 + ".xlsx"),
])
def test_safe_name(raw, safe):
    assert safe_name(raw) == safe
