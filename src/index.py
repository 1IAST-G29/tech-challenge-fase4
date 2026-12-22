"""Indexação persistente de avaliações Olist no Chroma."""

import argparse
from functools import lru_cache
from pathlib import Path

from .data import load_reviews

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "olist_reviews"


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts):
    texts = list(texts)
    if not texts:
        return []
    vectors = _model().encode(texts)
    return [list(map(float, vector)) for vector in vectors]


def open_collection(index_dir):
    import chromadb

    if not Path(index_dir).is_dir():
        raise FileNotFoundError(f"Índice inexistente: {index_dir}")
    client = chromadb.PersistentClient(path=str(index_dir))
    try:
        collection = client.get_collection(name=COLLECTION_NAME, embedding_function=None)
    except chromadb.errors.NotFoundError as exc:
        raise FileNotFoundError(f"Coleção do índice inexistente: {index_dir}") from exc
    if not collection.count():
        raise ValueError(f"Índice vazio: {index_dir}")
    return collection


def build_index(csv_path, index_dir):
    """Cria um índice novo; reindexações exigem outro diretório ou remoção manual.

    A criação não é atômica: uma falha pode deixar uma coleção parcial ou vazia.
    Não se deve consultar o diretório enquanto a indexação estiver em andamento.
    """
    import chromadb

    reviews = load_reviews(csv_path)
    if not reviews:
        raise ValueError("Não há avaliações para indexar")
    client = chromadb.PersistentClient(path=str(index_dir))
    collection = client.create_collection(
        name=COLLECTION_NAME, embedding_function=None, metadata={"hnsw:space": "cosine"}
    )
    for start in range(0, len(reviews), 128):
        batch = reviews[start:start + 128]
        texts = [review['text'] for review in batch]
        collection.add(
            ids=[review['id'] for review in batch],
            documents=texts,
            embeddings=embed_texts(texts),
            metadatas=[{'score': review['score']} if review['score'] is not None else {'score_missing': True} for review in batch],
        )
    return collection


def main():
    parser = argparse.ArgumentParser(description="Indexa avaliações Olist no Chroma")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--index-dir", required=True)
    args = parser.parse_args()
    build_index(args.csv, args.index_dir)


if __name__ == "__main__":
    main()
