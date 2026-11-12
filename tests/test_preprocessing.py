import pandas as pd

from src.preprocessing import build_documents


def test_build_documents_removes_empty_and_duplicate_reviews():
    source = pd.DataFrame({
        "review_id": ["a", "a", "b"],
        "review_score": [1, 1, 5],
        "review_comment_title": ["Atraso", "repetido", None],
        "review_comment_message": ["  entrega   atrasou ", "outro", None],
    })
    result = build_documents(source)
    assert result.to_dict("records")[0]["text"] == "Atraso. entrega atrasou"
    assert result["review_id"].tolist() == ["a"]
