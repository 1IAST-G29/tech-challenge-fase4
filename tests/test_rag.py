import pandas as pd

from src.rag import NO_EVIDENCE, answer
from src.retrieval import ReviewIndex


def index():
    return ReviewIndex.build(pd.DataFrame({
        "review_id": ["delivery", "product"],
        "text": ["A entrega atrasou muitos dias", "Produto excelente e bem embalado"],
        "review_score": [1, 5],
        "review_date": [None, None], "category": [None, None], "delivery_delay_days": [5, 0],
    }))


def test_retrieval_returns_delivery_evidence():
    result = index().search("problemas na entrega", top_k=1)
    assert result[0].review_id == "delivery"


def test_rag_refuses_question_without_evidence():
    response, context = answer("qual é a previsão do tempo em São Paulo?", index().search("qual é a previsão do tempo em São Paulo?"))
    assert response == NO_EVIDENCE
    assert context == ""


def test_retrieval_keeps_distinct_evidence_only():
    duplicated = ReviewIndex.build(pd.DataFrame({
        "review_id": ["one", "two", "three"],
        "text": ["Atraso na entrega", "Atraso na entrega", "Entrega chegou depois do prazo"],
        "review_score": [1, 1, 1],
        "review_date": [None, None, None], "category": [None, None, None], "delivery_delay_days": [4, 5, 6],
    }))
    results = duplicated.search("atraso na entrega", top_k=3)
    assert len(results) == 2
    assert len({result.text for result in results}) == 2
