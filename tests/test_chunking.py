"""Unit tests for sentence-based page-scoped ~60-100 word chunking with 1-sentence overlap."""
from services.chunking import chunk_extracted_pages, chunk_page_text, split_into_sentences
from services.pdf_extraction import ExtractedPage


def _make_sentence(prefix: str, idx: int, word_count: int = 22) -> str:
    body = " ".join(f"{prefix}_{idx}_{w}" for w in range(word_count - 1))
    return f"Gap{idx} {body}."


def test_split_into_sentences_handles_initials_and_punctuation() -> None:
    """Initials like A. or item numbers 1. do not cause false splits while real sentences split."""
    text = "1. Birinchi modda A. Karimov tomonidan ko'rib chiqildi. Ikkinchi jumla bu yerda boshlanadi! Uchinchi savol nima?"
    sents = split_into_sentences(text)
    assert len(sents) == 3
    assert sents[0].startswith("1. Birinchi modda A. Karimov")
    assert sents[1] == "Ikkinchi jumla bu yerda boshlanadi!"
    assert sents[2] == "Uchinchi savol nima?"


def test_chunk_page_text_groups_sentences_into_60_100_words_with_1_sentence_overlap() -> None:
    """Sentences group into ~60-100 word chunks sharing 1 overlapping sentence between neighbors."""
    sentences = [_make_sentence("modda", i, word_count=22) for i in range(10)]
    text = " ".join(sentences)

    chunks = chunk_page_text(
        text,
        page_number=4,
        min_words=60,
        max_words=100,
        sentence_overlap=1,
    )

    assert len(chunks) >= 3
    assert all(c.page_number == 4 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # Non-final chunks land inside 60..100 words
    assert all(60 <= c.word_count <= 100 for c in chunks[:-1])

    # Verify 1-sentence overlap between chunk 0 and chunk 1
    c0_sents = split_into_sentences(chunks[0].text)
    c1_sents = split_into_sentences(chunks[1].text)
    assert c0_sents[-1] == c1_sents[0]


def test_chunk_extracted_pages_never_crosses_page_boundaries() -> None:
    """Chunks from page 1, page 2, and page 5 never mix words and preserve exact page numbers."""
    p1 = " ".join(_make_sentence("birinchi", i, 25) for i in range(3))
    p2 = " ".join(_make_sentence("ikkinchi", i, 25) for i in range(8))
    p5 = " ".join(_make_sentence("beshinchi", i, 25) for i in range(2))

    pages = [
        ExtractedPage(page_number=1, text=p1),
        ExtractedPage(page_number=2, text=p2),
        ExtractedPage(page_number=5, text=p5),
    ]

    chunks = chunk_extracted_pages(pages, min_words=60, max_words=100, sentence_overlap=1)

    p1_chunks = [c for c in chunks if c.page_number == 1]
    p2_chunks = [c for c in chunks if c.page_number == 2]
    p5_chunks = [c for c in chunks if c.page_number == 5]

    assert len(p1_chunks) == 1
    assert len(p2_chunks) >= 2
    assert len(p5_chunks) == 1

    for c in p1_chunks:
        assert "ikkinchi_" not in c.text and "beshinchi_" not in c.text
    for c in p2_chunks:
        assert "birinchi_" not in c.text and "beshinchi_" not in c.text
    for c in p5_chunks:
        assert "birinchi_" not in c.text and "ikkinchi_" not in c.text


def test_chunk_page_text_subdivides_oversized_run_on_sentence() -> None:
    """An unpunctuated 180-word table/run-on line is safely subdivided below max_words."""
    run_on = " ".join(f"jadval_{i}" for i in range(180))
    chunks = chunk_page_text(run_on, page_number=2, min_words=60, max_words=100, sentence_overlap=1)
    assert len(chunks) >= 2
    assert all(c.word_count <= 125 for c in chunks)
