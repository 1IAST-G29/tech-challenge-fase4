# Voice of Customer Intelligence com RAG

Aplicação para explorar comentários de clientes da Olist por meio de perguntas em português. A busca semântica recupera avaliações e um modelo de linguagem gera uma resposta baseada nesses trechos, apresentados como evidências.

## Arquitetura

CSV de avaliações → limpeza e seleção → embeddings multilíngues → índice ChromaDB → busca pela pergunta → contexto com identificadores → geração no Ollama → resposta e evidências no Streamlit.

Cada avaliação textual é um documento. Comentários vazios não são indexados; a nota é preservada quando disponível. Os embeddings são calculados pelo modelo `paraphrase-multilingual-MiniLM-L12-v2`, escolhido por suportar português e execução local. O ChromaDB mantém o índice localmente; o Ollama permite executar a geração sem depender de uma API comercial. O arquivo [PLANO.md](PLANO.md) descreve as etapas e critérios do trabalho.

## Preparação

1. Instale Python 3.10 ou superior e crie um ambiente virtual.
2. Instale as dependências com `pip install -r requirements.txt`.
3. Baixe o [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce/data) e extraia `olist_order_reviews_dataset.csv` em `data/`.
4. Instale e inicie o [Ollama](https://ollama.com/). Baixe um modelo, por exemplo com `ollama pull llama3.2`. O servidor local padrão é `http://localhost:11434`.

O download inicial do modelo de embeddings também requer acesso à internet. A base, os modelos e o índice não precisam ser incluídos no repositório.

## Execução

```bash
python -m src.index --csv data/olist_order_reviews_dataset.csv --index-dir data/index
streamlit run app.py
```

Para reindexar, escolha outro diretório de índice. Uma interrupção pode deixar uma coleção parcial; nesse caso, crie um índice em outro diretório. Não consulte o índice enquanto ele estiver sendo criado.

Na aplicação, configure o endereço e o nome do modelo Ollama se necessário. Exemplos de perguntas:

- O que clientes relatam sobre atrasos na entrega?
- Quais elogios aparecem nas avaliações recuperadas?
- Quais problemas de qualidade são mencionados nos comentários?
- Qual será a inflação no próximo ano? (fora do escopo)

As respostas dependem dos comentários recuperados e do modelo utilizado. Confira as evidências exibidas. A busca retorna uma amostra relevante, não uma contagem representativa de toda a base; ela não deve ser usada isoladamente para concluir quais problemas são mais frequentes.

## Verificação e limitações

Execute `python -m pytest` para os testes automatizados. Além disso, avalie manualmente perguntas de entrega, qualidade, elogios e perguntas fora do escopo, verificando pertinência das avaliações, suporte às afirmações e comportamento diante de evidência insuficiente. A distância cosseno máxima padrão é 0,5, configurável com `RAG_MAX_DISTANCE`. Esse limiar e a abstenção são heurísticos e requerem calibração com a base e o modelo reais; não garantem ausência de respostas incorretas. As citações são verificadas contra os IDs recuperados, mas isso não garante que o conteúdo das afirmações seja fiel.

O desafio solicita ainda um repositório público e um vídeo de até sete minutos mostrando o problema, a arquitetura, a recuperação, as evidências e as decisões técnicas. Metadados adicionais como categoria e dados de entrega são opcionais e não fazem parte da implementação inicial.
