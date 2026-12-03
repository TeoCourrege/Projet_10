from rag.preprocessing import chunk_documents, clean_document, clean_reddit_text
from rag.schemas import RawDocument

OCR_SAMPLE = """12/06/2025 13.06
Who are teams in the playoffs that have impressed you ?
rInba
Accéder au contenu principal
Rechercher dans r/nba
Se connecter
MannerSuperb
il y a 1 m
The Magic have really taken the defending champs to the brink, Paolo and Franz are dogs.
31
236
Partager
xometry_europe
Sponsorisé(e)
Accélérez le développement de vos prototypes
En savoir plus
Rejoindre la conversation
Trier par
Meilleurs
Rechercher des commentaires
NotWD
-1 j
Ant's been a machine as expected, but Randle is beating the allegations.
186
Répondre
https://www.reddit.com/r/nba/comments/xyz
1/15
Jerry
12/06/2025 13.07
Who are teams in the playoffs that have impressed you ?
flyingcrayons
~2 j
Randle has been past beyblade mode for years now.
Répondre
"""


def test_cleaning_removes_interface_ads_and_counters():
    cleaned, removed = clean_reddit_text(OCR_SAMPLE)
    for noise in ("Accéder", "Se connecter", "Sponsorisé", "xometry", "Partager", "Trier par", "236",
                  "reddit.com", "1/15", "Jerry", "12/06/2025"):
        assert noise not in cleaned, noise
    assert removed > 15
    assert "Randle is beating the allegations" in cleaned


def test_cleaning_structures_one_comment_per_paragraph_with_author():
    cleaned, _ = clean_reddit_text(OCR_SAMPLE)
    paragraphs = cleaned.split("\n\n")
    assert paragraphs[0] == "Who are teams in the playoffs that have impressed you ?"
    assert any(p.startswith("NotWD : Ant's been a machine") for p in paragraphs)
    assert any(p.startswith("flyingcrayons : Randle") for p in paragraphs)
    assert cleaned.count("Who are teams in the playoffs") == 1


def test_clean_document_rejects_empty_result():
    raw = RawDocument(doc_id="x", source="x.pdf", text="Partager\n236\nRépondre", extraction_method="ocr", n_pages=1)
    assert clean_document(raw) is None


def test_chunking_produces_valid_overlapping_chunks():
    text = "\n\n".join(f"user{i} : " + "Randle plays great defense in the playoffs. " * 8 for i in range(20))
    raw = RawDocument(doc_id="doc", source="doc.pdf", text=text, extraction_method="ocr", n_pages=1)
    doc = clean_document(raw)
    chunks = chunk_documents([doc], chunk_size=500, chunk_overlap=50)
    assert len(chunks) > 5
    assert all(len(c.text) <= 500 for c in chunks)
    assert [c.position for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)
