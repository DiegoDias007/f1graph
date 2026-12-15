# F1Graph: sistema especialista híbrido em Fórmula 1

> **Disciplina:** Sistemas Baseados em Conhecimento (Projeto Final)\
> **Nome:** Diego de Carvalho Dias\
> **Matrícula:** 20230089696

O F1Graph é um sistema especialista em Fórmula 1 que combina um Knowledge Graph no Memgraph (Cypher), ferramentas de GraphRAG parametrizadas, RAG vetorial (FAISS) sobre regras oficiais e um agente com LLM local (Ollama).

Fatos estruturados e históricos (1950 a 2026, via F1DB) ficam no Memgraph para evitar alucinações numéricas e permitir agregações exatas. Regras e conceitos esportivos (FIA, Formula 1 e Pirelli) ficam em uma base vetorial FAISS. O LLM interpreta a pergunta em português, aciona as ferramentas adequadas e redige a resposta ancorada apenas nos dados retornados.

## Interface web e rastreabilidade

A interface web permite conversar com o agente a partir de perguntas livres ou sugestões prontas (grafo, RAG vetorial e híbrido) e inspecionar cada etapa da execução.

![Tela inicial do F1Graph com atalhos para consultas de grafo, RAG vetorial e híbridas](img/tela-inicial.png)

Ao enviar uma pergunta híbrida, o agente combina a busca vetorial com consultas no Memgraph e exibe o botão **Ver execução** para abrir o inspetor com a chamada do modelo, o retorno bruto da ferramenta, os trechos recuperados no FAISS e o Cypher executado.

![Chat do F1Graph respondendo a uma pergunta híbrida sobre DRS e vitórias em Monza](img/chat-hibrido.png)

Na aba de uma ferramenta de grafo, o inspetor mostra os argumentos enviados pelo modelo, a consulta Cypher parametrizada e os registros retornados em formato de tabela ou JSON.

![Inspetor de execução exibindo argumentos do modelo, retorno da ferramenta e consulta Cypher](img/inspetor-cypher.png)

Ao clicar em uma linha da tabela, a aba **Grafo** executa uma consulta complementar no Memgraph para visualizar os nós e relações que deram origem àquele resultado agregado.

![Visualização em grafo das vitórias de Lewis Hamilton em Monza no inspetor](img/inspetor-grafo.png)

## Visão geral da arquitetura

```mermaid
flowchart TD
    User["Usuário (chat web, CLI ou Swagger)"] --> API["FastAPI (/api/ask)"]
    API --> Agent["Agente Orquestrador (Ollama / OpenAI-compatible)"]
    Agent -->|Tool Calling| Registry["ToolRegistry (validação Pydantic)"]
    Registry --> Resolver["EntityResolver (fuzzy + apelidos PT-BR)"]
    Resolver --> GraphTools["7 Ferramentas GraphRAG (Cypher parametrizado)"]
    Registry --> RagTool["buscar_regras_f1 (FAISS + embeddings locais)"]
    GraphTools --> Memgraph["Memgraph (Bolt :7687)"]
    RagTool --> VectorDB["FAISS (data/vectorstore)"]
    Memgraph -->|Dados + Cypher| Agent
    VectorDB -->|Trechos + Fontes| Agent
    Agent --> Response["Resposta em português + rastreabilidade (tool_calls, cypher_queries, vector_chunks)"]
```

Para detalhes de design, consulte os entregáveis e a documentação técnica.

- [Relatório técnico em formato SBC (PDF)](artigo/main.pdf) apresenta o problema, a modelagem do Knowledge Graph, a arquitetura híbrida e os resultados experimentais (código-fonte em [artigo/main.tex](artigo/main.tex)).
- [Slides da apresentação (PDF)](apresentacao/F1Graph-17-slides.pdf) resume a modelagem, a arquitetura, o catálogo de ferramentas, o benchmark e o roteiro da demonstração ao vivo (versão HTML em [apresentacao/F1Graph.html](apresentacao/F1Graph.html)).
- [Modelagem do Knowledge Graph e fontes de dados](docs/modelagem.md) cobre as fontes (F1DB e regras curadas), o esquema do grafo, as decisões de modelagem, o volume no Memgraph e consultas Cypher de exemplo.
- [Arquitetura, ferramentas e referência da API](docs/arquitetura.md) cobre a escolha por ferramentas parametrizadas, o catálogo das 8 ferramentas, a stack de modelos locais, os endpoints HTTP e as limitações.

## Avaliação experimental

O diretório `benchmark/` avalia o F1Graph contra o mesmo modelo sem ferramentas (`baseline`) em 20 perguntas em português cobrindo fatos históricos (pré-2024), dados recentes (2025-2026), regras, perguntas híbridas e perguntas fora de escopo.

Resumo do relatório final em [report_final_20261214_154447.md](benchmark/results/report_final_20261214_154447.md) (120 execuções totais, zero truncamentos):

| Modelo | Modo | Acerto geral | Pré-2024 | Recente 2025-2026 | Regras + Híbridas | Fora de escopo | Citação RAG | Latência mediana (ms) | Truncados | Erros |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma4:12b` | `baseline` | 2/20 (10%) | 0/9 (0%) | 0/3 (0%) | 0/6 (0%) | 2/2 (100%) | 2/6 (33%) | 11.370 | 0 | 0 |
| `gemma4:12b` | `f1graph` | 20/20 (100%) | 9/9 (100%) | 3/3 (100%) | 6/6 (100%) | 2/2 (100%) | 6/6 (100%) | 19.918 | 0 | 0 |
| `qwen3.5:4b` | `baseline` | 1/20 (5%) | 1/9 (11%) | 0/3 (0%) | 0/6 (0%) | 0/2 (0%) | 2/6 (33%) | 13.518 | 0 | 0 |
| `qwen3.5:4b` | `f1graph` | 16/20 (80%) | 9/9 (100%) | 3/3 (100%) | 4/6 (67%) | 0/2 (0%) | 5/6 (83%) | 19.933 | 0 | 0 |
| `qwen3.5:9b` | `baseline` | 1/20 (5%) | 0/9 (0%) | 0/3 (0%) | 0/6 (0%) | 1/2 (50%) | 2/6 (33%) | 28.183 | 0 | 1 |
| `qwen3.5:9b` | `f1graph` | 16/20 (80%) | 8/9 (89%) | 3/3 (100%) | 3/6 (50%) | 2/2 (100%) | 3/6 (50%) | 29.440 | 0 | 0 |

Para reproduzir o benchmark localmente:

```bash
uv run python benchmark/run_benchmark.py --models gemma4:12b qwen3.5:4b qwen3.5:9b
```

## Exemplos de perguntas

- *"Quem fez a pole position e quem venceu o GP de Mônaco de 2024?"* (`resultado_corrida`)
- *"Quem foram os companheiros de equipe do Max Verstappen em 2016 e por quais equipes ele correu naquele ano?"* (`desempenho_piloto`)
- *"Compare Ayrton Senna e Alain Prost nas corridas em comum e diga quando foram companheiros de equipe."* (`comparar_pilotos`)
- *"Como ficou o top 5 do campeonato de pilotos e construtores em 2021?"* (`classificacao_temporada`)
- *"Como funciona o DRS e quais pilotos mais venceram em Monza?"* (`buscar_regras_f1` + `ranking`)

## Como executar

### Pré-requisitos

- Docker e Docker Compose
- Python 3.12+ e `uv`
- Node.js 22.12+ e `npm`
- Ollama instalado localmente

### 1. Subir o Memgraph e baixar o modelo local

```bash
docker compose up -d
ollama pull gemma4:12b
ollama serve
```

### 2. Configurar ambiente e dependências

```bash
cp .env.example .env
uv sync --python 3.12 --extra dev
```

### 3. Popular o Knowledge Graph e o índice vetorial

```bash
uv run python scripts/download_f1db.py
uv run python scripts/load_graph.py
uv run python scripts/build_vectorstore.py
```

### 4. Executar o chat e a API

Com o Memgraph e o Ollama em execução e os índices carregados, compile o frontend e inicie a API a partir do diretório `projeto-final`:

```bash
npm --prefix frontend ci
npm --prefix frontend run build
uv run uvicorn f1graph.api.app:app --reload
```

Abra [o chat](http://localhost:8000) ou a [documentação da API](http://localhost:8000/docs). A API serve `frontend/dist` quando o diretório existe na inicialização. Para desenvolver com recarga automática, mantenha a API na porta 8000 e execute `npm --prefix frontend run dev` em outro terminal.

O navegador armazena conversas e evidências localmente até a exclusão ou limpeza dos dados do site. A cada pergunta, o chat envia até quatro trocas anteriores, limitando cada resposta anterior a 4.000 caracteres.

Para consultas diretas pelo terminal (modo interativo ou pergunta única):

```bash
uv run f1graph "Quem fez a pole position e quem venceu o GP de Mônaco de 2024?"
```

### 5. Executar testes e lint

```bash
uv run pytest -v
uv run ruff check src scripts tests
npm --prefix frontend test
```

Os testes de interface usam Google Chrome instalado localmente e respostas simuladas da API.
