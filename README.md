# Tech Challenge Fase 4 - Voice of Customer com RAG

Aplicação local para explorar avaliações da Olist em linguagem natural. A resposta só é exibida quando há avaliações relevantes e cada resultado deixa visível a evidência que o sustenta.

## Demonstração rápida com Docker

Com a base Olist em `data/raw/`, a aplicação a seleciona automaticamente. Se ela não estiver disponível, usa a pequena base sintética (`data/demo_reviews.csv`) para demonstrar o fluxo sem credenciais, downloads ou um modelo externo.

```bash
docker compose up --build
```

Abra http://localhost:8501 e experimente: **"O que os clientes relatam sobre atraso na entrega?"**. O índice é criado automaticamente no primeiro acesso e persistido em um volume Docker.

Para encerrar:

```bash
docker compose down
```

## Executar localmente

Requer Python 3.12 e [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups
uv run streamlit run app.py
```

Para criar o índice explicitamente ou usá-lo em outro processo:

```bash
uv run python -m src.create_index --input data/demo_reviews.csv --output artifacts/review_index.joblib
```

## Usar os dados oficiais da Olist

Baixe os dados públicos do Kaggle (uma conta/autenticação Kaggle pode ser solicitada):

```bash
uv run python scripts/download_olist.py
uv run python -m src.create_index \
  --input data/raw/olist_order_reviews_dataset.csv \
  --output artifacts/olist_index.joblib
```

Para iniciar a interface apontando para essa base:

```bash
DATASET_PATH=data/raw/olist_order_reviews_dataset.csv \
INDEX_PATH=artifacts/olist_index.joblib \
uv run streamlit run app.py
```

No Docker, a presença de `data/raw/olist_order_reviews_dataset.csv` já ativa a base oficial automaticamente. Os CSVs originais são ignorados pelo Git.

## Arquitetura

```text
CSV de avaliações -> limpeza -> documentos + metadados -> vetores TF-IDF
                                                         -> índice local
Pergunta + filtro -> vetor da pergunta -> similaridade do cosseno -> top-k evidências
                                                              -> guardrail -> resposta
```

O índice usa TF-IDF com unigramas e bigramas, uma representação vetorial esparsa local. Foi a escolha para um MVP leve e reprodutível em Docker, sem chave de API nem download de modelo. A classe `ReviewIndex` encapsula essa decisão, permitindo substituí-la por embeddings densos posteriormente sem alterar a interface ou os guardrails.

## Como o RAG responde com segurança

1. `src.preprocessing` normaliza espaços/caracteres, combina título e comentário, remove textos vazios e duplicidades por `review_id`.
2. `src.retrieval` transforma documentos e pergunta em vetores e ordena a similaridade do cosseno. A nota pode ser usada como filtro.
3. `src.rag` bloqueia a geração quando a melhor similaridade é inferior a `0,08` ou não há documentos após o filtro.
4. Com evidência suficiente, constrói um contexto com comentário, `review_id` e metadados. A interface sempre o exibe para auditoria.
5. Sem LLM configurado, gera um resumo extrativo determinístico para que o projeto funcione integralmente offline. Isso impede que o fallback invente fatos. Com OpenAI ou Ollama configurado, o contexto é enviado a um prompt restritivo e a resposta do modelo é usada.

### OpenAI - GPT-6 Luna

Copie o arquivo de exemplo e preencha **uma chave nova** somente no seu computador. O `.env` é ignorado pelo Git.

```bash
cp .env.example .env
```

O padrão já é `gpt-6-luna`. Para Docker, o `docker compose up --build` lê o mesmo `.env`; para execução direta, a aplicação o carrega automaticamente. O projeto usa a Responses API oficial e volta ao resumo extrativo se a API estiver indisponível, sem expor a chave na interface ou nos logs.

Para usar Ollama, execute um modelo local compatível e defina:

```bash
export OLLAMA_BASE_URL=http://host.docker.internal:11434
export OLLAMA_MODEL=llama3.2:3b
export LLM_PROVIDER=ollama
```

No Linux, ajuste a URL para um host acessível pelo container. O modelo é opcional: evidências, recusa segura e interface não dependem dele.

## Decisões de dados

- A fonte mínima é `olist_order_reviews_dataset.csv`, pois contém a voz do cliente, nota e data de criação.
- Comentários nulos ou curtos demais não são indexados: eles não são uma evidência textual útil.
- A avaliação original é preservada e nunca é reescrita para exibição.
- O CSV de demonstração inclui categoria e dias de atraso apenas para ilustrar como metadados adicionais podem enriquecer a recuperação. A base oficial mínima disponibiliza nota e data; junções com pedidos/produtos podem ser adicionadas como evolução.

## Estrutura

```text
app.py                    interface Streamlit
src/preprocessing.py      limpeza e documentos
src/retrieval.py          índice vetorial e busca
src/rag.py                contexto, guardrails e geração opcional
src/create_index.py       criação do índice por linha de comando
scripts/download_olist.py download da base pública
tests/                    testes do pipeline
```

## Testes e perguntas de avaliação

```bash
uv run pytest
```

Perguntas para a demonstração e avaliação:

- O que os clientes relatam sobre atraso na entrega?
- Quais problemas aparecem com produtos defeituosos?
- O que os clientes elogiam na experiência de compra?
- Quais relatos existem entre avaliações de nota 1? (selecione o filtro de nota)
- Qual é a previsão do tempo em São Paulo? (deve recusar por falta de evidência)

## Limitações e próximos passos

O resumo offline não substitui uma síntese generativa; o Ollama é o caminho opcional para ela. Para escala e melhor entendimento semântico, a evolução natural é trocar TF-IDF por embeddings multilíngues densos e adicionar reranking. Antes disso, devem ser medidos recall das evidências, taxa de recusa e fidelidade da resposta sobre um conjunto de perguntas anotadas.
