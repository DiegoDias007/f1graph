# F1Graph: Sistema Especialista Hibrido em Formula 1

Sistema especialista em Formula 1 que combina um **Knowledge Graph** no Memgraph (Cypher), ferramentas de **GraphRAG** parametrizadas, **RAG vetorial** (FAISS) sobre regras oficiais e um agente com LLM local (Ollama).

Este README esta organizado na ordem da apresentacao do projeto (15 minutos), cobrindo problema, modelagem do conhecimento, arquitetura, demonstracao ao vivo, execucao reprodutivel e limitacoes.

---

## 1. Problema e motivacao

A Formula 1 acumula mais de sete decadas de historico (1950 a 2026) com relacoes densas entre pilotos, equipes, motores, circuitos, temporadas, classificacoes e resultados de corridas.

Abordagens tradicionais falham nesse dominio por dois motivos distintos:

- **LLMs puros alucinam fatos e numeros.** Modelos de linguagem sem ancoragem externa confundem anos de titulos, trocas de equipe no meio da temporada, poles versus posicoes de largada e estatisticas de confronto direto.
- **RAG vetorial puro fragmenta relacoes.** Quebrar dados historicos em trechos de texto impede agregacoes exatas, rankings filtrados e comparacoes diretas nas mesmas corridas.

O **F1Graph** separa os dois tipos de conhecimento: fatos estruturados e relacionais vivem no **Knowledge Graph** (Memgraph), enquanto conceitos e regras textuais vivem em uma **base vetorial** (FAISS). O LLM atua como interface em linguagem natural e sintetizador, ancorado exclusivamente nos resultados retornados pelas ferramentas.

---

## 2. Fontes de dados

O sistema combina duas fontes complementares e identificadas:

1. **Base publica estruturada F1DB (`github.com/f1db/f1db`, licenca CC BY 4.0).** Alimenta todo o Knowledge Graph por meio de scripts reproduziveis (`scripts/download_f1db.py` e `scripts/load_graph.py`). A carga atual usa a release `v2026.23.0` (temporadas de 1950 a 2026).
2. **Base documental curada de regras em portugues (`data/docs/*.md`).** Sete documentos enxutos sintetizados a partir de fontes oficiais, com a referencia de origem declarada no cabecalho de cada arquivo:
   - Regulamento Esportivo da FIA (`fia.com/regulation/category/110`) para pontuacao, classificacao, Sprint, Safety Car, bandeiras e punicoes.
   - Guias oficiais da Formula 1 (`formula1.com`) para funcionamento do DRS e caracteristicas de circuitos.
   - Documentacao tecnica da Pirelli (`pirelli.com/tyres/en-ww/motorsport/f1/tyres`) para compostos de pneus e regras de uso.

A curadoria em portugues substitui a indexacao direta do PDF bruto da FIA (mais de 100 paginas em ingles juridico com secoes administrativas), evitando ruido nos trechos recuperados e mantendo alinhamento semantico com perguntas em portugues.

---

## 3. Modelagem do Knowledge Graph

O grafo segue a Trilha B (Grafo de Propriedades no Memgraph com consultas em Cypher).

```mermaid
flowchart LR
    Piloto -->|OBTEVE| Resultado
    Piloto -->|OBTEVE_SPRINT| ResultadoSprint
    Resultado -->|NA_CORRIDA| Corrida
    Resultado -->|PELA_EQUIPE| Equipe
    Resultado -->|COM_MOTOR| Motor
    ResultadoSprint -->|NA_CORRIDA| Corrida
    ResultadoSprint -->|PELA_EQUIPE| Equipe
    ResultadoSprint -->|COM_MOTOR| Motor
    Corrida -->|DISPUTADA_EM| Circuito
    Corrida -->|PERTENCE_A| Temporada
    Corrida -->|EDICAO_DE| GrandePremio
    Piloto -->|CLASSIFICOU_EM| Temporada
    Equipe -->|CLASSIFICOU_EM| Temporada
    Equipe -->|SUCEDEU| Equipe
    Piloto -->|TEVE_PASSAGEM| Passagem
    Passagem -->|PELA_EQUIPE| Equipe
    Passagem -->|NA_TEMPORADA| Temporada
    Passagem -->|COMPANHEIRO_DE| Passagem
```

### Decisoes de modelagem

1. **Reificacao do evento de corrida em `Resultado` e `ResultadoSprint`.** Um resultado conecta simultaneamente piloto, equipe, motor e corrida por arestas reais (`OBTEVE`, `NA_CORRIDA`, `PELA_EQUIPE`, `COM_MOTOR`). Cada resultado registra `categoria_status`, `largou`, `motivo_abandono` e `carro_compartilhado`, evitando que nao-largadas (`DNQ`, `DNS`) contaminem estatisticas.
2. **Classificacao oficial separada do grid de largada.** O no `Resultado` guarda `posicao_classificacao`, `pole_position` (flag oficial da F1DB), `tempo_classificacao`, `tempo_classificacao_ms` e `grid`. Isso diferencia o dono da pole oficial no sabado de quem largou em primeiro no domingo apos punicoes de grid.
3. **Classificacao oficial de temporada em `CLASSIFICOU_EM`.** Na historia da F1 houve descarte de pontos, meia pontuacao e corridas Sprint, entao somar pontos de corridas nao reproduz sempre a tabela oficial. A aresta `CLASSIFICOU_EM` registra os campeonatos oficiais de pilotos (`{posicao, pontos, campeao}`) e construtores (`{posicao, pontos, campeao, motor_id}`) por `Temporada`.
4. **Reificacao de passagens em `Passagem` e companheiros de equipe.** Como um piloto pode trocar de equipe no meio do ano ou retornar a mesma equipe em trechos separados, o vinculo ternario entre piloto, equipe e temporada e modelado no no `Passagem {id, etapa_inicio, etapa_fim, corridas}` conectado por `TEVE_PASSAGEM`, `PELA_EQUIPE` e `NA_TEMPORADA` (derivado apenas de corridas com `largou = true`). A aresta `COMPANHEIRO_DE {etapa_inicio, etapa_fim, corridas}` liga diretamente os nos `Passagem` que dividiram garagem, sem duplicar ano nem nome de equipe em string.
5. **Desambiguacao entre `GrandePremio` e `Circuito` e linhagem de equipes.** `GrandePremio` e um no proprio conectado por `(:Corrida)-[:EDICAO_DE]->(:GrandePremio)`, distinguindo GPs que mudaram de circuito (como o GP do Brasil em Jacarepagua e Interlagos) e rodadas duplas no mesmo circuito (como 2020 e 2021). A aresta `(:Equipe)-[:SUCEDEU {ano_transicao}]->(:Equipe)` modela a linhagem historica dos construtores.
6. **Atributos geograficos como propriedades.** Nacionalidade e pais ficam como propriedades nos nos para evitar supernos (como "United Kingdom") conectando grande parte do grafo.

### Volume atual no Memgraph (`F1DB v2026.23.0`)

| Nos (10 labels) | Quantidade | Relacoes (13 tipos) | Quantidade |
| :--- | ---: | :--- | ---: |
| `Resultado` | 27.797 | `PELA_EQUIPE` | 31.782 |
| `Passagem` | 3.373 | `COM_MOTOR` | 28.409 |
| `Corrida` | 1.172 | `NA_CORRIDA` | 28.409 |
| `Piloto` | 921 | `OBTEVE` | 27.797 |
| `ResultadoSprint` | 612 | `COMPANHEIRO_DE` | 6.613 |
| `Equipe` | 187 | `TEVE_PASSAGEM` | 3.373 |
| `Circuito` | 78 | `NA_TEMPORADA` | 3.373 |
| `Motor` | 78 | `CLASSIFICOU_EM` | 2.404 |
| `Temporada` | 77 | `PERTENCE_A` | 1.172 |
| `GrandePremio` | 54 | `DISPUTADA_EM` | 1.172 |
| | | `EDICAO_DE` | 1.172 |
| | | `OBTEVE_SPRINT` | 612 |
| | | `SUCEDEU` | 39 |

---

## 4. Arquitetura hibrida (Agente + GraphRAG + RAG Vetorial)

```mermaid
flowchart TD
    User["Usuario (chat web, CLI ou Swagger)"] --> API["FastAPI (/api/ask)"]
    API --> Agent["Agente Orquestrador (Ollama / OpenAI-compatible)"]
    Agent -->|Tool Calling| Registry["ToolRegistry (validacao Pydantic)"]
    Registry --> Resolver["EntityResolver (fuzzy + apelidos PT-BR)"]
    Resolver --> GraphTools["7 Ferramentas GraphRAG (Cypher parametrizado)"]
    Registry --> RagTool["buscar_regras_f1 (FAISS + embeddings locais)"]
    GraphTools --> Memgraph["Memgraph (Bolt :7687)"]
    RagTool --> VectorDB["FAISS (data/vectorstore)"]
    Memgraph -->|Dados + Cypher| Agent
    VectorDB -->|Trechos + Fontes| Agent
    Agent --> Response["Resposta em portugues + rastreabilidade (tool_calls, cypher_queries, vector_chunks)"]
```

### Por que ferramentas parametrizadas no lugar de Text-to-Cypher livre

Em testes iniciais com modelos locais, a geracao livre de Cypher falhou com frequencia em tres pontos: diferencas de dialeto entre Neo4j e Memgraph (como funcoes de agregacao e arredondamento), invencao de nomes de relacoes e divergencias entre nomes em portugues ("Monaco", "Interlagos", "Senna") e os identificadores em ingles da base.

A solucao adotada concentra o determinismo na camada Python:
- O **LLM** interpreta a intencao do usuario, escolhe uma ou mais ferramentas e sintetiza a resposta final em portugues.
- O **EntityResolver** resolve apelidos em portugues e erros de digitacao via `rapidfuzz` antes de consultar o grafo.
- Cada ferramenta de grafo executa **Cypher parametrizado e validado**, devolvendo os dados junto com a consulta Cypher exata executada para auditoria.

### Conjunto de 8 ferramentas

| # | Ferramenta | Parametros | Papel |
| :--- | :--- | :--- | :--- |
| 1 | `perfil_entidade` | `nome`, `tipo?` | Busca local no grafo (piloto, equipe com linhagem, circuito, motor ou grande premio). |
| 2 | `resultado_corrida` | `ano`, `gp_ou_circuito` | Podio, pole oficial, quem largou em 1o, melhor tempo, Sprint (quando houver) e top 10. |
| 3 | `classificacao_temporada` | `ano`, `tipo?` | Tabela final oficial de pilotos e/ou construtores de uma temporada. |
| 4 | `grid_temporada` | `ano`, `equipe?` | Lista completa de pilotos e equipes de uma temporada a partir dos nos `Passagem`. |
| 5 | `desempenho_piloto` | `piloto`, `equipe?`, `circuito?`, `ano?` | Estatisticas, corridas e companheiros de equipe de um piloto. |
| 6 | `comparar_pilotos` | `piloto_a`, `piloto_b`, `ano?` | Confronto direto (`head-to-head`) nas corridas em comum e historico como companheiros. |
| 7 | `ranking` | `alvo`, `metrica`, `circuito?`, `equipe?`, `ano?` | Top 10 de pilotos, equipes ou motores por vitorias, podios, poles ou titulos. |
| 8 | `buscar_regras_f1` | `pergunta` | Busca vetorial (FAISS) nos documentos curados de regras e conceitos da F1. |

### Stack de modelos locais

- **LLM padrao:** `gemma4:12b` via Ollama (`~7.6 GB`, suporte nativo a tool calling, rapido em Apple Silicon com 24 GB de memoria unificada). Alternativas diretas via `.env`: `qwen3:14b` ou `qwen3:8b`, alem de qualquer endpoint compativel com a API da OpenAI.
- **Embeddings locais:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via `fastembed` (ONNX em CPU) com indice de similaridade de cosseno no `FAISS`.

---

## 5. Roteiro de demonstracao ao vivo

### Perguntas para demonstrar na API ou CLI

1. **Classificacao e corrida:** *"Quem fez a pole position e quem venceu o GP de Monaco de 2024?"*
   - Ferramenta esperada: `resultado_corrida`. Mostra Charles Leclerc (Ferrari, `1:10.270`, pole e vitoria).
2. **Companheiros e troca de equipe no mesmo ano:** *"Quem foram os companheiros de equipe do Max Verstappen em 2016 e por quais equipes ele correu naquele ano?"*
   - Ferramenta esperada: `desempenho_piloto`. Mostra Carlos Sainz Jr. (Toro Rosso, etapas 1 a 4, 4 corridas) e Daniel Ricciardo (Red Bull, etapas 5 a 21, 17 corridas).
3. **Confronto direto no grafo (`head-to-head`):** *"Compare Ayrton Senna e Alain Prost nas corridas em comum e diga quando foram companheiros de equipe."*
   - Ferramenta esperada: `comparar_pilotos`. Mostra corrida 40 a 36 para Senna, classificacao 91 a 51 para Senna, e parceria na McLaren em 1988 e 1989.
4. **Campeonato oficial:** *"Como ficou o top 5 do campeonato de pilotos e construtores em 2021?"*
   - Ferramenta esperada: `classificacao_temporada`. Mostra Verstappen (395.5 pts) e Hamilton (387.5 pts).
5. **Hibrido (RAG vetorial + grafo):** *"Como funciona o DRS e quais pilotos mais venceram em Monza?"*
   - Ferramentas esperadas: `buscar_regras_f1` e `ranking`. Combina os trechos com fonte FIA/Formula1.com e o ranking em Cypher no mesmo retorno.

### Consultas para mostrar no Memgraph Lab (`http://localhost:3000`)

Visualizar as passagens e companheiros do Verstappen em 2016:

```cypher
MATCH (p:Piloto {id: 'max-verstappen'})-[:TEVE_PASSAGEM]->(pa:Passagem)-[:NA_TEMPORADA]->(t:Temporada {ano: 2016})
MATCH (pa)-[:PELA_EQUIPE]->(e:Equipe)
OPTIONAL MATCH (pa)-[c:COMPANHEIRO_DE]-(pa2:Passagem)<-[:TEVE_PASSAGEM]-(comp:Piloto)
RETURN p, pa, t, e, c, pa2, comp;
```

Visualizar os resultados e motores do GP de Monaco de 2024:

```cypher
MATCH (p:Piloto)-[:OBTEVE]->(r:Resultado)-[:NA_CORRIDA]->(c:Corrida {ano: 2024})-[:DISPUTADA_EM]->(cir:Circuito {id: 'monaco'})
MATCH (r)-[:PELA_EQUIPE]->(e:Equipe)
WHERE r.posicao <= 5
RETURN p, r, c, cir, e;
```

---

## 6. Como executar (passo a passo reprodutivel)

### Pre-requisitos

- Docker e Docker Compose
- Python 3.12+ e `uv`
- Ollama instalado localmente (para o LLM)

### 1. Subir o Memgraph e baixar o modelo local

```bash
docker compose up -d
ollama pull gemma4:12b
ollama serve
```

### 2. Configurar ambiente e dependencias

```bash
cp .env.example .env
uv sync --python 3.12 --extra dev
```

### 3. Popular o Knowledge Graph e o indice vetorial

```bash
uv run python scripts/download_f1db.py
uv run python scripts/load_graph.py
uv run python scripts/build_vectorstore.py
```

### 4. Executar o chat e a API

Com o Memgraph e o Ollama em execução e os índices carregados, instale o frontend com Node.js 22.12+ e npm. Execute a partir da raiz do repositório.

```bash
npm --prefix frontend ci
npm --prefix frontend run build
uv run uvicorn f1graph.api.app:app --reload
```

Abra [o chat](http://localhost:8000) ou a [documentação da API](http://localhost:8000/docs). A API serve o diretório `frontend/dist` se ele existir na inicialização. Para desenvolver com recarga automática, mantenha a API na porta 8000 e execute `npm --prefix frontend run dev` em outro terminal. O Vite encaminha `/api` para a API.

Selecione **Híbrido** para perguntar sobre DRS e vitórias em Monza. Clique em **Ver execução** para abrir o inspetor no espaço do chat. A barra lateral continua disponível. Escolha a aba de uma chamada para ver os argumentos do modelo.

- Em `buscar_regras_f1`, confira a consulta, o modelo de embeddings, o número de trechos solicitado e as fontes. A similaridade de cosseno mede a proximidade entre a busca e o trecho. Ela não indica a probabilidade de acerto da resposta.
- Em `ranking`, compare o Cypher e os parâmetros da ferramenta com a chamada do modelo. **Tabela** e **JSON** exibem os registros do banco. O retorno enviado ao modelo aparece no topo, junto à chamada.
- Clique no nome de um piloto para abrir **Grafo**. A API repete a ferramenta com os argumentos originais, confere a linha na base atual e busca até dez correspondências antes da agregação. O inspetor identifica essa consulta complementar e exibe seu Cypher. O agente não recebe os dados da exploração. Se o resultado tiver mudado, repita a pergunta.
- Selecione um nó ou uma relação para ver suas propriedades. Em rankings de pilotos, marque **Mostrar equipes** para incluir as equipes na visualização.
- Use **Resposta final** para conferir o texto gerado ou **Voltar ao chat** para continuar a conversa.

O navegador armazena conversas e evidências localmente até a exclusão ou limpeza dos dados do site. A cada pergunta, o chat envia até quatro trocas anteriores, limitando cada resposta anterior a 4.000 caracteres. O modelo é acionado ao enviar uma pergunta.

Consulta direta pelo terminal (modo interativo ou pergunta unica):

```bash
uv run f1graph "Quem fez a pole position e quem venceu o GP de Monaco de 2024?"
```

### 5. Executar testes e lint

```bash
uv run pytest -v
uv run ruff check src scripts tests
```

Os testes de interface usam Google Chrome instalado localmente e respostas simuladas da API. Execute `npm --prefix frontend test` após instalar as dependências.

### Endpoints da API

Ambas as rotas de perguntas aceitam o campo opcional `history` com uma lista de pares `question` e `answer` em ordem cronológica.

| Metodo | Rota | Descricao |
| :--- | :--- | :--- |
| `POST` | `/api/ask` | Recebe `{"question": "..."}` e retorna `answer`, `tool_calls`, `cypher_queries`, `vector_chunks`, `model` e `latency_ms`. |
| `POST` | `/api/ask/stream` | Envia eventos SSE em JSON com o campo `type`. O fluxo começa com `start`, emite `tool` e `result` por chamada e termina com `done` ou `error`. O texto completo chega em `done`. |
| `POST` | `/api/explore` | Recebe `tool`, `arguments`, `query_index` a partir de zero e `row`. Retorna nós e relações da exploração complementar, seus parâmetros, Cypher e o indicador `truncated`. |
| `GET` | `/api/schema` | Contagem atual de nos, relacoes e intervalo de temporadas no Memgraph. |
| `GET` | `/api/examples` | Lista de perguntas prontas para demonstracao e botoes de sugestao no frontend. |
| `GET` | `/api/tools` | Esquema JSON das 8 ferramentas expostas ao agente. |
| `GET` | `/api/health` | Status de conectividade do Memgraph, da base vetorial e configuracao do LLM. |

---

## 7. Limitacoes e proximos passos

- **Consultas ad-hoc fora das 7 ferramentas.** Perguntas muito especificas nao previstas nas ferramentas (por exemplo, contagem de abandonos por tipo de falha mecanica em um ano especifico) nao sao atendidas diretamente; o agente informa essa limitacao em vez de inventar dados. Como trabalho futuro, um roteador hibrido pode manter as ferramentas parametrizadas como caminho principal e acionar Text-to-Cypher validado como fallback em modelos maiores.
- **Avaliacao quantitativa para o artigo SBC.** A proxima etapa experimental e comparar a taxa de acerto entre Text-to-Cypher livre e a arquitetura agêntica parametrizada sobre um conjunto fixo de perguntas em portugues.
