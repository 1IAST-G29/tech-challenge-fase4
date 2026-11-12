"""Índice vetorial leve e recuperador com filtros de metadados."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import re
import unicodedata

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PORTUGUESE_STOP_WORDS = frozenset({
    "a", "ao", "aos", "as", "com", "da", "das", "de", "do", "dos", "e", "em", "na", "nas", "no", "nos",
    "o", "os", "para", "por", "que", "se", "um", "uma", "uns", "umas", "sobre", "qual", "quais", "sao", "são",
    "meu", "minha", "seu", "sua", "foi", "é", "ser", "tem", "mais", "muito", "muitos", "muitas",
})


@dataclass
class SearchResult:
    review_id: str
    text: str
    score: float
    metadata: dict[str, Any]


class ReviewIndex:
    """Armazena vetores TF-IDF e metadados das avaliações.

    TF-IDF é uma representação vetorial local: evita dependência de uma API e
    permite reproduzir o MVP em Docker. A interface isola o índice para uma
    futura troca por embeddings densos sem modificar a aplicação.
    """

    def __init__(self, vectorizer: TfidfVectorizer, matrix: Any, documents: pd.DataFrame):
        self.vectorizer = vectorizer
        self.matrix = matrix
        self.documents = documents.reset_index(drop=True)

    @classmethod
    def build(cls, documents: pd.DataFrame) -> "ReviewIndex":
        if documents.empty:
            raise ValueError("Não há avaliações textuais para indexar.")
        vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words=list(PORTUGUESE_STOP_WORDS),
            ngram_range=(1, 2),
            min_df=1,
        )
        return cls(vectorizer, vectorizer.fit_transform(documents["text"]), documents)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "ReviewIndex":
        return joblib.load(path)

    def search(self, question: str, top_k: int = 5, filters: dict[str, Any] | None = None) -> list[SearchResult]:
        filters = {key: value for key, value in (filters or {}).items() if value not in (None, "", "Todos")}
        candidates = self.documents
        for key, value in filters.items():
            if key not in candidates.columns:
                continue
            candidates = candidates[candidates[key].astype(str) == str(value)]
        if candidates.empty:
            return []

        positions = candidates.index.to_numpy()
        query = self.vectorizer.transform([question])
        similarities = cosine_similarity(query, self.matrix[positions]).ravel()
        # Busca candidatos extras para que comentários idênticos não ocupem todas
        # as evidências mostradas ao usuário.
        ranking = np.argsort(-similarities)
        results = []
        seen_token_sets: list[set[str]] = []
        for local_position in ranking:
            row = candidates.iloc[local_position]
            normalized_text = re.sub(r"\s+", " ", unicodedata.normalize("NFKD", str(row.text)).encode("ascii", "ignore").decode().lower()).strip()
            tokens = set(re.findall(r"[a-z0-9]+", normalized_text)) - PORTUGUESE_STOP_WORDS
            # Variações como “atraso na entrega” e “tive atraso na entrega”
            # representam a mesma evidência; mantém apenas uma delas.
            is_near_duplicate = any(
                len(tokens & previous) / max(len(tokens | previous), 1) >= 0.60
                for previous in seen_token_sets
            )
            if is_near_duplicate:
                continue
            seen_token_sets.append(tokens)
            metadata = {key: (None if pd.isna(value) else value) for key, value in row.items() if key not in {"review_id", "text"}}
            results.append(SearchResult(str(row.review_id), str(row.text), float(similarities[local_position]), metadata))
            if len(results) == top_k:
                break
        return results
