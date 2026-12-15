# Arquitetura, ferramentas e referência da API

Este documento detalha as escolhas arquiteturais do agente F1Graph, as oito ferramentas expostas ao LLM, a stack de modelos locais, os endpoints da API HTTP e as limitações conhecidas.

## Ferramentas parametrizadas em vez de Text-to-Cypher livre

Em testes iniciais com modelos locais, a geração livre de Cypher falhou com frequência em três pontos: diferenças de dialeto entre Neo4j e Memgraph, invenção de nomes de relações e divergências entre nomes em português ("Mônaco", "Interlagos", "Senna") e os identificadores em inglês da base.

A arquitetura concentra o determinismo na camada Python.

- O LLM interpreta a intenção do usuário, escolhe uma ou mais ferramentas e redige a resposta final em português.
- O `EntityResolver` resolve apelidos em português e erros de digitação via `rapidfuzz` antes de consultar o grafo.
- Cada ferramenta de grafo executa Cypher parametrizado e validado por Pydantic, devolvendo os dados junto com a consulta exata executada para auditoria.

## Conjunto de 8 ferramentas

| # | Ferramenta | Parâmetros | Papel |
| :--- | :--- | :--- | :--- |
| 1 | `perfil_entidade` | `nome`, `tipo?` | Busca local no grafo (piloto, equipe com linhagem, circuito, motor ou Grande Prêmio). |
| 2 | `resultado_corrida` | `ano`, `gp_ou_circuito` | Classificação compactada (P1-P22 e DNFs), pole oficial, grid, Q3 e Sprint (quando houver). |
| 3 | `classificacao_temporada` | `ano`, `tipo?` | Tabela final oficial de pilotos e/ou construtores de uma temporada. |
| 4 | `grid_temporada` | `ano`, `equipe?` | Lista completa de pilotos e equipes de uma temporada a partir dos nós `Passagem`. |
| 5 | `desempenho_piloto` | `piloto`, `equipe?`, `circuito?`, `ano?`, `limite_corridas?` | Estatísticas, corridas e companheiros de equipe de um piloto. |
| 6 | `comparar_pilotos` | `piloto_a`, `piloto_b`, `ano?` | Confronto direto (`head-to-head`) nas corridas em comum e histórico como companheiros. |
| 7 | `ranking` | `alvo`, `metrica`, `circuito?`, `equipe?`, `ano?`, `limite?` | Ranking configurável (1-25, padrão 10) de pilotos, equipes ou motores por vitórias, pódios, poles ou títulos. |
| 8 | `buscar_regras_f1` | `pergunta`, `top_k?` | Busca híbrida (FAISS + BM25 via RRF, 1-6 trechos, padrão 3) nos documentos curados de regras e conceitos da F1. |

## Stack de modelos locais

- **LLM padrão.** `gemma4:12b` via Ollama (`~7,6 GB`, suporte nativo a tool calling). Alternativas configuráveis via `.env` incluem `qwen3.5:9b`, `qwen3.5:4b` e qualquer endpoint compatível com a API da OpenAI.
- **Embeddings e busca híbrida.** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via `fastembed` (ONNX em CPU) com índice de similaridade de cosseno no FAISS combinado a um índice léxico BM25 via Reciprocal Rank Fusion (RRF, `k = 10`).

## Endpoints da API

Ambas as rotas de perguntas aceitam o campo opcional `history` com uma lista de pares `question` e `answer` em ordem cronológica.

| Método | Rota | Descrição |
| :--- | :--- | :--- |
| `POST` | `/api/ask` | Recebe `{"question": "..."}` e retorna `answer`, `tool_calls`, `cypher_queries`, `vector_chunks`, `model` e `latency_ms`. |
| `POST` | `/api/ask/stream` | Envia eventos SSE em JSON com o campo `type`. O fluxo começa com `start`, emite `tool` e `result` por chamada e termina com `done` ou `error`. O texto completo chega em `done`. |
| `POST` | `/api/explore` | Recebe `tool`, `arguments`, `query_index` a partir de zero e `row`. Retorna nós e relações da exploração complementar, seus parâmetros, Cypher e o indicador `truncated`. |
| `GET` | `/api/schema` | Contagem atual de nós, relações e intervalo de temporadas no Memgraph. |
| `GET` | `/api/examples` | Lista de perguntas prontas para sugestão na API e no frontend. |
| `GET` | `/api/tools` | Esquema JSON das 8 ferramentas expostas ao agente. |
| `GET` | `/api/health` | Status de conectividade do Memgraph, da base vetorial e configuração do LLM. |

## Limitações e trabalhos futuros

- **Consultas ad-hoc fora das 7 ferramentas de grafo.** Perguntas muito específicas não previstas nas ferramentas (por exemplo, contagem de abandonos por tipo de falha mecânica em um ano específico) não são atendidas diretamente. O agente informa essa limitação em vez de inventar dados. Como trabalho futuro, um roteador híbrido pode manter as ferramentas parametrizadas como caminho principal e acionar Text-to-Cypher validado como fallback em modelos maiores.
- **Cobertura temporal estática.** O grafo reflete o snapshot carregado da F1DB (`v2026.23.0`). A atualização para corridas mais recentes depende da reexecução dos scripts de download e carga.
