import csv

from src.data import load_reviews
from src import rag


def test_load_reviews_preserves_text_and_distinguishes_duplicate_ids(tmp_path):
    path = tmp_path / "reviews.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["review_id", "review_comment_message", "review_score"])
        writer.writerows([
            ["abc", " Entrega rápida! ", "5"],
            ["abc", "Produto quebrado", "1"],
            ["empty", "  ", "3"],
            ["abc-2", "Gostei", ""],
        ])
    reviews = load_reviews(path)
    assert len(reviews) == 3
    assert len({review["id"] for review in reviews}) == 3
    assert reviews[0]["text"] == " Entrega rápida! "
    assert reviews[0]["score"] == 5
    assert reviews[-1]["score"] is None


def test_rag_does_not_generate_without_relevant_evidence(monkeypatch):
    class Collection:
        metadata = {"hnsw:space": "cosine"}

        def query(self, **kwargs):
            return {"ids": [["1"]], "documents": [["entrega rápida"]], "distances": [[999.0]], "metadatas": [[{"score": 5}]]}

    monkeypatch.setattr(rag, "open_collection", lambda _: Collection())
    monkeypatch.setattr(rag, "embed_texts", lambda _: [[0.0]])
    monkeypatch.setattr(rag.requests, "post", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("não deve chamar o modelo")))
    result = rag.answer("Qual é a inflação?", "index", "model", "http://localhost")
    assert not result["evidence"]
    assert "evidências suficientes" in result["answer"]


def test_rag_passes_evidence_to_generator(monkeypatch):
    class Collection:
        metadata = {"hnsw:space": "cosine"}

        def query(self, **kwargs):
            return {"ids": [["review-1"]], "documents": [["A entrega atrasou"]], "distances": [[0.1]], "metadatas": [[{"score": 1}]]}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "Houve atraso [review-1]."}

    def post(url, json, timeout):
        assert "review-1" in json["prompt"]
        assert "A entrega atrasou" in json["prompt"]
        return Response()

    monkeypatch.setattr(rag, "open_collection", lambda _: Collection())
    monkeypatch.setattr(rag, "embed_texts", lambda _: [[0.0]])
    monkeypatch.setattr(rag.requests, "post", post)
    result = rag.answer("Houve atraso?", "index", "model", "http://localhost")
    assert result["evidence"][0]["id"] == "review-1"
    assert result["evidence"][0]["score"] == 1
    assert "review-1" in result["answer"]


def test_rag_rejects_invented_citation(monkeypatch):
    class Collection:
        metadata = {"hnsw:space": "cosine"}

        def query(self, **kwargs):
            return {"ids": [["real"]], "documents": [["Chegou no prazo"]],
                    "distances": [[0.1]], "metadatas": [[{}]]}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "Houve atraso [inventado]."}

    monkeypatch.setattr(rag, "open_collection", lambda _: Collection())
    monkeypatch.setattr(rag, "embed_texts", lambda _: [[1.0]])
    monkeypatch.setattr(rag.requests, "post", lambda *args, **kwargs: Response())
    result = rag.answer("Houve atraso?", "index", "model", "http://localhost")
    assert result["evidence"] == []
    assert "evidências suficientes" in result["answer"]


def test_real_chroma_index_and_retrieval(tmp_path, monkeypatch):
    import pytest
    pytest.importorskip("chromadb")
    from src import index

    csv_path = tmp_path / "reviews.csv"
    csv_path.write_text(
        "review_id,review_comment_message,review_score\n"
        "r1,Entrega atrasada,1\n"
        "r2,Produto bonito,5\n", encoding="utf-8"
    )
    monkeypatch.setattr(index, "embed_texts", lambda texts: [[1.0, 0.0] if "Entrega" in text else [0.0, 1.0] for text in texts])
    collection = index.build_index(csv_path, tmp_path / "index")
    assert collection.count() == 2
    reopened = index.open_collection(tmp_path / "index")
    found = reopened.query(query_embeddings=[[1.0, 0.0]], n_results=1)
    assert found["ids"][0] == ["r1"]

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "A entrega atrasou [r1]."}

    monkeypatch.setattr(rag, "embed_texts", lambda texts: [[1.0, 0.0]])
    monkeypatch.setattr(rag.requests, "post", lambda *args, **kwargs: Response())
    result = rag.answer("A entrega atrasou?", tmp_path / "index", "model", "http://localhost", top_k=1)
    assert result["evidence"][0]["id"] == "r1"
    assert result["evidence"][0]["score"] == 1
