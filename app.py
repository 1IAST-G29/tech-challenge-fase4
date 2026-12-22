"""Interface para consultas ao sistema RAG."""

import streamlit as st

st.set_page_config(page_title="Consulta RAG", page_icon="📚")
st.title("Consulta à base de conhecimento")
st.warning(
    "Os resultados dependem da amostra indexada e podem não representar "
    "todo o conjunto de dados. Citações válidas não garantem que a resposta seja "
    "correta ou sustentada pelas evidências; confira os trechos antes de tirar conclusões. "
    "A busca exige distância cosseno; o limiar padrão é heurístico e requer calibração."
)

with st.sidebar:
    st.header("Configurações")
    index_dir = st.text_input("Diretório do índice", value="data/index")
    model = st.text_input("Modelo", value="llama3.2")
    base_url = st.text_input("URL do serviço de modelo", value="http://localhost:11434")
    top_k = st.number_input("Número de evidências", min_value=1, max_value=100, value=5)

with st.form("consulta"):
    question = st.text_area("Digite sua pergunta")
    submitted = st.form_submit_button("Consultar")

if submitted:
    if not question.strip():
        st.error("Digite uma pergunta para consultar a base.")
    else:
        try:
            from src.rag import answer

            with st.spinner("Consultando a base..."):
                result = answer(question.strip(), index_dir, model, base_url, top_k=int(top_k))
            st.subheader("Resposta")
            st.write(result["answer"])
            st.subheader("Evidências")
            evidence = result["evidence"]
            if not evidence:
                st.info("Nenhuma evidência foi retornada.")
            for item in evidence:
                with st.expander(f"Evidência: {item['id']}"):
                    st.write(item["text"])
                    st.write(f"ID: {item['id']}")
                    st.write(f"Nota da avaliação: {item['score'] if item['score'] is not None else 'não informada'}")
                    st.write(f"Distância cosseno: {item['distance']}")
        except Exception as exc:
            st.error(f"Não foi possível concluir a consulta: {exc}")
