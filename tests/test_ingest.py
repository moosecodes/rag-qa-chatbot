import pytest

from rag_chatbot.ingest import Page, chunk_pages, clean_text, count_tokens, parse_header


class TestParseHeader:
    def test_chapter_header_becomes_metadata(self):
        raw = "55 C H A P T E R  1  |  Introducing Power BI \n \nthis reason, if you prepare"
        h, body = parse_header(raw)
        assert (h.label, h.chapter, h.title) == ("55", 1, "Introducing Power BI")
        assert "C H A P T E R" not in body
        assert body.strip().startswith("this reason")

    def test_irregular_spacing_and_wrapped_title(self):
        raw = "182 CHA P T E R  5  |  Getting data from services and  \n content packs \n \nbody"
        h, body = parse_header(raw)
        assert h.chapter == 5
        assert h.title == "Getting data from services and content packs"
        assert "content packs" not in body

    def test_leading_blank_lines_and_title_block_removed(self):
        raw = " \n1 C H A P T E R  1  |  Introducing Power BI \n \n \nC H A P T E R  1 \nIntroducing \nPower BI \nDavid is"
        h, body = parse_header(raw)
        assert h.label == "1"
        assert "C H A P T E R" not in body

    def test_roman_section_header(self):
        h, _ = parse_header("ix Introduction \n \nexperience that was")
        assert (h.label, h.chapter, h.title) == ("ix", None, "Introduction")

    def test_no_header(self):
        h, body = parse_header("Get the latest news from Microsoft Press")
        assert h is None and body.startswith("Get the latest")


class TestCleanText:
    def test_rejoins_words_split_by_extractor(self):
        assert "visualizations organized" in clean_text("multiple \nvisu\nalizations organized")
        assert "meaningful result" in clean_text("a \nmea\nningful result")

    def test_soft_wraps_become_spaces(self):
        assert clean_text("Power BI is a cloud \nservice that provides") == (
            "Power BI is a cloud service that provides")

    def test_paragraphs_and_bullets_preserved(self):
        out = clean_text("Conclusions \n \nfirst para. \n Bullet one \n Bullet two")
        assert "\n\n" in out
        assert "\n• Bullet one" in out and "\n• Bullet two" in out
        assert "" not in out


def _page(text, label, section="Chapter 1: X"):
    return Page(text, "book.pdf", int(label), label, 1, section)


class TestChunking:
    def test_merges_short_pages_within_a_section(self):
        pages = [_page("word " * 50, "1"), _page("word " * 50, "2")]
        chunks = chunk_pages(pages, chunk_tokens=400, chunk_overlap=20, min_tokens=5)
        assert len(chunks) == 1
        assert chunks[0].pages == ["1", "2"] and chunks[0].page_range == "1–2"

    def test_does_not_merge_across_sections(self):
        pages = [_page("alpha " * 50, "1", "Chapter 1: A"), _page("beta " * 50, "2", "Chapter 2: B")]
        chunks = chunk_pages(pages, chunk_tokens=400, chunk_overlap=20, min_tokens=5)
        assert [c.section for c in chunks] == ["Chapter 1: A", "Chapter 2: B"]

    def test_respects_budget_and_overlaps(self):
        paras = "\n".join(f"Sentence number {i} talks about Power BI dashboards." for i in range(80))
        chunks = chunk_pages([_page(paras, "1")], chunk_tokens=100, chunk_overlap=25, min_tokens=5)
        assert len(chunks) > 3
        assert all(count_tokens(c.text) <= 100 for c in chunks)
        for a, b in zip(chunks, chunks[1:], strict=False):
            assert a.text.split("\n")[-1] in b.text  # tail of previous carried over

    def test_drops_tiny_chunks(self):
        chunks = chunk_pages([_page("Cover page", "1")], chunk_tokens=100, chunk_overlap=10,
                             min_tokens=30)
        assert chunks == []

    def test_ids_are_stable_and_unique(self):
        pages = [_page("\n".join(f"para {i} " * 20 for i in range(30)), "1")]
        a = chunk_pages(pages, 120, 20, 5)
        b = chunk_pages(pages, 120, 20, 5)
        assert [c.id for c in a] == [c.id for c in b]
        assert len({c.id for c in a}) == len(a)

    def test_overlap_must_be_smaller_than_chunk(self):
        with pytest.raises(ValueError):
            chunk_pages([], chunk_tokens=50, chunk_overlap=50)
