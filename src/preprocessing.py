"""Preparação das avaliações para indexação."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"review_id", "review_score"}


def normalize_text(value: object) -> str:
    """Remove ruído de formatação sem alterar o texto ou o idioma do cliente."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).replace("\x00", " ")
    return re.sub(r"\s+", " ", text).strip()


def build_documents(reviews: pd.DataFrame) -> pd.DataFrame:
    """Retém uma avaliação textual por review_id e preserva seus metadados."""
    missing = REQUIRED_COLUMNS - set(reviews.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing)}")

    data = reviews.copy()
    title = data.get("review_comment_title", pd.Series("", index=data.index)).map(normalize_text)
    message = data.get("review_comment_message", pd.Series("", index=data.index)).map(normalize_text)
    data["text"] = (title + ". " + message).str.strip(". ")
    data["review_id"] = data["review_id"].astype(str)
    data["review_score"] = pd.to_numeric(data["review_score"], errors="coerce")
    data = data.dropna(subset=["review_score"])
    data = data[data["text"].str.len() >= 3]
    data = data.drop_duplicates(subset="review_id", keep="first")

    result = data[["review_id", "text", "review_score"]].copy()
    result["review_score"] = result["review_score"].astype(int)
    for source, target in (("review_creation_date", "review_date"), ("product_category_name", "category"), ("delivery_delay_days", "delivery_delay_days")):
        result[target] = data[source] if source in data.columns else None
    return result.reset_index(drop=True)


def load_reviews(path: str | Path) -> pd.DataFrame:
    """Lê o CSV original da Olist ou um CSV já enriquecido."""
    return build_documents(pd.read_csv(path))
