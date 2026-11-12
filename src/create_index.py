"""CLI para gerar o índice local a partir de um CSV de avaliações."""

from __future__ import annotations

import argparse

from src.preprocessing import load_reviews
from src.retrieval import ReviewIndex


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/demo_reviews.csv")
    parser.add_argument("--output", default="artifacts/review_index.joblib")
    args = parser.parse_args()
    documents = load_reviews(args.input)
    ReviewIndex.build(documents).save(args.output)
    print(f"Índice criado: {len(documents)} avaliações em {args.output}")


if __name__ == "__main__":
    main()
