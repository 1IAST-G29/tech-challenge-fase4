# Plano de Solução — Voice of Customer com RAG

## Objetivo

Construir uma aplicação de **Voice of Customer Intelligence** baseada em RAG para permitir perguntas em linguagem natural sobre as avaliações de clientes da base Olist. Toda resposta deve ser sustentada por avaliações recuperadas e mostrar suas evidências.

## Princípios de qualidade

1. Recuperar avaliações semanticamente relevantes.
2. Gerar respostas coerentes apenas com as evidências recuperadas.
3. Exibir comentário, `review_id` e metadados que sustentam a resposta.
4. Informar quando não houver evidência suficiente, em vez de inventar uma resposta.
5. Garantir que o projeto seja reproduzível a partir do README.

## Arquitetura

```text
CSV da Olist
  → limpeza e enriquecimento
  → documentos de avaliação
  → embeddings + banco vetorial
  → pergunta do usuário
  → busca semântica (top-k)
  → validação de relevância
  → LLM com contexto recuperado
  → resposta + evidências
```

## Dados e base de conhecimento

Começar com `olist_order_reviews_dataset.csv` e enriquecer os documentos, quando possível, com dados de pedidos, entrega e categoria de produto.

Cada documento indexado deve conter:

```json
{
  "id": "review_id",
  "texto": "comentário original do cliente",
  "metadata": {
    "nota": 1,
    "data": "2017-01-01",
    "categoria": "cama_mesa_banho",
    "atraso_entrega": true
  }
}
```

### Preparação

1. Explorar volume de avaliações, notas e comentários vazios.
2. Remover duplicatas e comentários sem conteúdo útil.
3. Normalizar espaços e caracteres sem alterar o significado do texto.
4. Tratar valores ausentes e documentar as decisões.
5. Associar metadados relevantes, como nota, período, categoria e informações de entrega.
6. Preservar o comentário original para ser exibido como evidência.

## Stack sugerida

| Camada | Tecnologia | Finalidade |
| --- | --- | --- |
| Processamento | Python + Pandas | Leitura, limpeza e junção dos CSVs |
| Embeddings | Sentence Transformers | Representação vetorial e busca semântica |
| Banco vetorial | ChromaDB | Armazenar embeddings, textos e metadados |
| Geração | API de LLM ou Ollama | Produzir resposta fundamentada no contexto |
| Interface | Streamlit | Campo de pergunta, filtros e evidências |
| Qualidade | Pytest | Testes do pipeline |
| Reprodução | Docker (opcional) | Padronização do ambiente |

Não é necessário usar um framework grande de RAG no MVP. Implementar explicitamente a recuperação torna a solução mais simples de explicar, testar e depurar.

## Pipeline RAG

1. Receber a pergunta do usuário.
2. Gerar o embedding da pergunta.
3. Consultar o banco vetorial e recuperar os `top_k` comentários mais similares.
4. Aplicar filtros opcionais de metadados, como nota, categoria ou período.
5. Verificar se os resultados são relevantes e suficientes.
6. Montar um contexto contendo comentários, IDs e metadados.
7. Enviar o contexto e um prompt restritivo ao LLM.
8. Mostrar a resposta e as evidências usadas.

### Prompt base

> Responda apenas com base nas avaliações fornecidas. Se elas não forem suficientes para responder à pergunta, diga claramente que não há evidência suficiente. Não invente causas, números ou conclusões. Cite os IDs das avaliações utilizadas.

### Tratamento de ausência de evidência

Caso a similaridade dos resultados seja baixa, os documentos não abordem o tema ou a pergunta esteja fora do escopo, responder:

> Não encontrei avaliações suficientes na base para responder essa pergunta com segurança.

## Interface esperada

A interface pode ser uma única página Streamlit com:

- Campo de pergunta;
- Filtros opcionais por nota, período e categoria;
- Resposta sintetizada;
- Lista das 3 a 5 evidências mais relevantes;
- Para cada evidência: comentário, `review_id`, nota e metadados disponíveis;
- Opcionalmente, gráficos de notas ou temas recorrentes.

## Avaliação

Criar um conjunto de 15 a 20 perguntas de teste, incluindo:

- reclamações de entrega;
- qualidade ou defeito do produto;
- elogios;
- atendimento;
- avaliações de nota baixa;
- perguntas sem evidência ou fora de escopo.

Para cada pergunta, avaliar:

- As avaliações recuperadas respondem ao tema?
- A resposta é coerente com os comentários?
- As evidências são apresentadas?
- O sistema recusa corretamente quando não há suporte?

## Estrutura sugerida do repositório

```text
.
├── data/                 # dados ou instruções para baixá-los
├── notebooks/            # análise exploratória
├── src/
│   ├── preprocessing.py  # limpeza e construção dos documentos
│   ├── create_index.py   # embeddings e indexação
│   ├── retrieval.py      # busca semântica e filtros
│   ├── rag.py            # contexto, prompt e guardrails
│   └── prompts.py
├── tests/
├── app.py                # aplicação Streamlit
├── requirements.txt
├── README.md
└── Dockerfile            # opcional
```

## Etapas de execução

1. **Dados:** explorar e limpar os CSVs; documentar as decisões.
2. **Recuperação:** gerar embeddings, criar o índice e testar a busca sem LLM.
3. **RAG seguro:** montar o contexto, prompt e guardrails contra respostas sem evidência.
4. **Aplicação:** criar a interface com resposta e evidências visíveis.
5. **Avaliação:** executar as perguntas de teste e ajustar `top_k` e o limiar de similaridade.
6. **Entrega:** concluir README, vídeo e publicação do repositório público.

## Critérios de aceite do MVP

- [ ] Perguntas recuperam avaliações pertinentes.
- [ ] Cada resposta apresenta evidências rastreáveis.
- [ ] O sistema recusa perguntas sem suporte na base.
- [ ] A aplicação pode ser executada a partir das instruções do README.
- [ ] O repositório contém código, arquitetura, decisões técnicas e exemplos de uso.

## Roteiro do vídeo (até 7 minutos)

| Tempo | Conteúdo |
| --- | --- |
| 0:00–0:45 | Problema de negócio e objetivo da solução |
| 0:45–2:00 | Dados, preparação e arquitetura RAG |
| 2:00–5:30 | Demonstração com perguntas e evidências recuperadas |
| 5:30–6:15 | Pergunta fora de escopo e resposta segura |
| 6:15–7:00 | Decisões técnicas, limitações e próximos passos |

## Prioridade

Antes de adicionar gráficos, filtros avançados ou recursos extras, concluir e validar o núcleo: **busca correta, evidências visíveis e recusa segura**.
