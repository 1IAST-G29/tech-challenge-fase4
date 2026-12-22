# Plano — Voice of Customer Intelligence com RAG

## Objetivo

Permitir perguntas em português sobre avaliações de clientes da Olist, recuperando comentários relevantes e gerando respostas fundamentadas em evidências identificáveis. O sistema deve reconhecer perguntas fora do escopo ou sem evidências suficientes.

## Etapas

1. **Dados:** obter o Brazilian E-Commerce Public Dataset by Olist, explorar as avaliações e documentar a seleção, limpeza, ausências e duplicidades. Preservar os comentários originais e sua identificação.
2. **Busca:** gerar embeddings dos comentários, armazená-los em um índice persistente e testar a recuperação semântica com perguntas representativas.
3. **RAG:** transformar a pergunta, recuperar avaliações, construir contexto, gerar resposta fundamentada e apresentar os comentários utilizados. Tratar ausência de evidência e questões fora do escopo.
4. **Interface:** disponibilizar uma interface simples de pergunta, resposta e evidências rastreáveis.
5. **Avaliação:** testar reclamações, elogios, temas específicos, perguntas sem resposta e fora do escopo; avaliar recuperação, fidelidade, rastreabilidade e abstenção. Ajustar parâmetros usando evidências observadas.
6. **Enriquecimento opcional:** avaliar filtros e metadados de nota, período, entrega e categoria, cuidando da cardinalidade das junções.
7. **Entrega:** documentar arquitetura, decisões, instalação, dados, reprodução e exemplos; publicar o repositório e gravar vídeo de até sete minutos mostrando problema, arquitetura, demonstração, evidências e decisões técnicas.

## Escolhas iniciais

Python, Sentence Transformers para embeddings multilíngues, ChromaDB para busca vetorial, Ollama para geração e Streamlit para a interface. Essas escolhas devem ser verificadas na execução e justificadas na documentação. Priorizar implementação legível, direta e sem camadas desnecessárias.

## Limitações e critérios de aceite

- Respostas devem se apoiar nos comentários recuperados e apontar as avaliações relevantes.
- Uma amostra recuperada não comprova frequência na base inteira; afirmações gerais exigem análise quantitativa apropriada.
- O sistema deve indicar quando os dados não sustentam uma resposta; limiares de relevância precisam ser calibrados.
- A execução e a indexação devem ser reproduzíveis seguindo o README.
- Testes devem cobrir os riscos centrais, incluindo dados ausentes, recuperação e ausência de evidência.
- Revisar a implementação e corrigir problemas de qualidade antes da entrega.

## Entregáveis do curso

Repositório público com código, README, arquitetura, preparação da base, justificativas, exemplos e instruções de reprodução; vídeo de até sete minutos. A exploração de metadados é opcional. A trilha Databricks descrita no enunciado é uma atividade separada para eventual pontuação extra.
