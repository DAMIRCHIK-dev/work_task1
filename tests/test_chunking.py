"""Unit tests for page-scoped ~150-250 word chunking with ~30-word overlap."""
from services.chunking import chunk_extracted_pages, chunk_page_text
from services.pdf_extraction import ExtractedPage


def test_chunk_page_text_respects_size_and_overlap() -> None:
    """Long single-page text splits into ~200-word chunks sharing an exact 30-word overlap."""
    words = [f"soz_{i}" for i in range(520)]
    text = " ".join(words)

    chunks = chunk_page_text(
        text,
        page_number=4,
        target_words=200,
        max_words=250,
        overlap_words=30,
    )

    # 0..200 (200), 170..370 (200), 340..520 (180)
    assert len(chunks) == 3
    assert [c.word_count for c in chunks] == [200, 200, 180]
    assert all(150 <= c.word_count <= 250 for c in chunks)
    assert all(c.page_number == 4 for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1, 2]

    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    third_words = chunks[2].text.split()

    assert first_words[-30:] == second_words[:30]
    assert second_words[-30:] == third_words[:30]


def test_chunk_extracted_pages_never_crosses_page_boundaries() -> None:
    """Chunks from page 1 and page 2 never mix words, preserving exact page numbers."""
    page_1_text = " ".join(f"birinchi_bet_{i}" for i in range(90))
    page_2_text = " ".join(f"ikkinchi_bet_{i}" for i in range(360))
    page_5_text = " ".join(f"beshinchi_bet_{i}" for i in range(60))

    pages = [
        ExtractedPage(page_number=1, text=page_1_text),
        ExtractedPage(page_number=2, text=page_2_text),
        ExtractedPage(page_number=5, text=page_5_text),
    ]

    chunks = chunk_extracted_pages(
        pages,
        target_words=200,
        max_words=250,
        overlap_words=30,
    )

    page_1_chunks = [c for c in chunks if c.page_number == 1]
    page_2_chunks = [c for c in chunks if c.page_number == 2]
    page_5_chunks = [c for c in chunks if c.page_number == 5]

    assert len(page_1_chunks) == 1
    assert len(page_2_chunks) == 2
    assert len(page_5_chunks) == 1

    for chunk in page_1_chunks:
        assert "ikkinchi_bet_" not in chunk.text
        assert "beshinchi_bet_" not in chunk.text

    for chunk in page_2_chunks:
        assert "birinchi_bet_" not in chunk.text
        assert "beshinchi_bet_" not in chunk.text

    for chunk in page_5_chunks:
        assert "birinchi_bet_" not in chunk.text
        assert "ikkinchi_bet_" not in chunk.text


def test_chunk_page_text_snaps_to_sentence_boundary_in_target_window() -> None:
    """When a period exists near target_words within [150, 250], chunk ends cleanly at sentence end."""
    words = [f"kalima{i}" for i in range(400)]
    words[189] = "yakun."  # 190th word ends a sentence (inside 150..250 window)
    text = " ".join(words)

    chunks = chunk_page_text(text, page_number=1, target_words=200, max_words=250, overlap_words=30)

    assert len(chunks) == 2
    assert chunks[0].word_count == 190
    assert chunks[0].text.endswith("yakun.")
    assert chunks[1].word_count == 400 - (190 - 30)  # 240 words, right inside 150..250
