"""Leitura das avaliações da base Olist."""

import csv


def load_reviews(csv_path):
    """Retorna avaliações com comentário, preservando o texto original.

    IDs repetidos recebem sufixos determinísticos para manter cada linha distinta.
    """
    with open(csv_path, encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"review_id", "review_comment_message", "review_score"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Colunas obrigatórias ausentes: {', '.join(sorted(required - set(reader.fieldnames or ())))}")
        rows = list(reader)

    # Reserve todos os IDs originais para que sufixos não colidam com eles.
    reserved = {row["review_id"] for row in rows if row.get("review_id")}
    used = set()
    reviews = []
    for row_number, row in enumerate(rows, start=2):
        text = row.get("review_comment_message")
        if text is None or not text.strip():
            continue
        base = row.get("review_id") or f"row-{row_number}"
        review_id = base
        suffix = 2
        while review_id in used or (review_id in reserved and (review_id != base or not row.get("review_id"))):
            review_id = f"{base}-{suffix}"
            suffix += 1
        used.add(review_id)
        score = row.get("review_score")
        reviews.append({"id": review_id, "text": text, "score": int(score) if score and score.strip() else None})
    return reviews
