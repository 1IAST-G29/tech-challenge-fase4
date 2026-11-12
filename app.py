"""Interface Streamlit do Voice of Customer Intelligence."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.preprocessing import load_reviews
from src.rag import NO_EVIDENCE, answer
from src.retrieval import ReviewIndex

DEFAULT_OLIST_PATH = "data/raw/olist_order_reviews_dataset.csv"
load_dotenv()

DATASET_PATH = os.getenv("DATASET_PATH") or (DEFAULT_OLIST_PATH if Path(DEFAULT_OLIST_PATH).exists() else "data/demo_reviews.csv")
INDEX_PATH = os.getenv("INDEX_PATH") or ("artifacts/olist_index.joblib" if DATASET_PATH == DEFAULT_OLIST_PATH else "artifacts/review_index.joblib")


@st.cache_resource
def get_index(dataset_path: str, index_path: str) -> ReviewIndex:
    # Reconstrói o índice se o CSV for mais novo, evitando evidência desatualizada.
    dataset = Path(dataset_path)
    index = Path(index_path)
    if not index.exists() or dataset.stat().st_mtime > index.stat().st_mtime:
        ReviewIndex.build(load_reviews(dataset)).save(index)
    return ReviewIndex.load(index)


st.set_page_config(page_title="Voz do Cliente | Olist", page_icon="💬", layout="wide")
st.title("💬 Voz do Cliente - Olist")
st.caption("Pergunte sobre as avaliações. Toda resposta traz as avaliações usadas como evidência.")

try:
    review_index = get_index(DATASET_PATH, INDEX_PATH)
except (FileNotFoundError, ValueError) as error:
    st.error(f"Não foi possível abrir a base em `{DATASET_PATH}`: {error}")
    st.stop()

with st.sidebar:
    st.header("Filtros")
    score_options = ["Todos"] + sorted(review_index.documents["review_score"].astype(str).unique())
    selected_score = st.selectbox("Nota", score_options)
    top_k = st.slider("Quantidade de evidências", min_value=3, max_value=8, value=5)
    st.caption(f"Base indexada: {len(review_index.documents):,} avaliações textuais.")
    st.caption(f"Gerador: {os.getenv('LLM_PROVIDER', 'offline')}")

question = st.text_input("Pergunta", placeholder="Ex.: O que os clientes relatam sobre atraso na entrega?")
if question:
    filters = {} if selected_score == "Todos" else {"review_score": selected_score}
    results = review_index.search(question, top_k=top_k, filters=filters)
    response, context = answer(question, results)
    st.subheader("Resposta")
    st.write(response)

    if response != NO_EVIDENCE:
        st.subheader("Evidências recuperadas")
        for position, item in enumerate(results, 1):
            with st.expander(f"{position}. {item.review_id} - similaridade {item.score:.2f}"):
                st.write(item.text)
                st.json(item.metadata)
        with st.expander("Contexto enviado ao gerador (auditoria)"):
            st.code(context, language="text")
else:
    st.info("Experimente perguntar sobre entrega, produto, atendimento, elogios ou insatisfação.")
