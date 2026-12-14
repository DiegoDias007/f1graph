# Modelagem do Knowledge Graph e fontes de dados

Este documento descreve as fontes de dados do F1Graph, o esquema do Knowledge Graph no Memgraph, as decisões de modelagem e exemplos de consultas Cypher.

## Fontes de dados

O sistema combina duas fontes complementares.

1. **Base pública estruturada F1DB (`github.com/f1db/f1db`, licença CC BY 4.0).** Alimenta todo o Knowledge Graph por meio dos scripts `scripts/download_f1db.py` e `scripts/load_graph.py`. A carga atual usa a release `v2026.23.0` (temporadas de 1950 a 2026).
2. **Base documental curada de regras em português (`data/docs/*.md`).** Sete documentos enxutos sintetizados a partir de fontes oficiais, com a referência de origem declarada no cabeçalho de cada arquivo.
   - Regulamento Esportivo da FIA (`fia.com/regulation/category/110`) para pontuação, classificação, Sprint, Safety Car, bandeiras e punições.
   - Guias oficiais da Fórmula 1 (`formula1.com`) para funcionamento do DRS e características de circuitos.
   - Documentação técnica da Pirelli (`pirelli.com/tyres/en-ww/motorsport/f1/tyres`) para compostos de pneus e regras de uso.

A curadoria em português substitui a indexação direta do PDF bruto da FIA (mais de 100 páginas em inglês jurídico com seções administrativas). Isso reduz o ruído nos trechos recuperados e melhora o alinhamento semântico com perguntas em português.

## Esquema do grafo

O grafo usa o modelo de grafo de propriedades no Memgraph com consultas em Cypher.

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

## Decisões de modelagem

1. **Reificação do evento de corrida em `Resultado` e `ResultadoSprint`.** Um resultado conecta piloto, equipe, motor e corrida por arestas explícitas (`OBTEVE`, `NA_CORRIDA`, `PELA_EQUIPE`, `COM_MOTOR`). Cada nó registra `categoria_status`, `largou`, `motivo_abandono` e `carro_compartilhado`, evitando que não-largadas (`DNQ`, `DNS`) contaminem estatísticas.
2. **Classificação oficial separada do grid de largada.** O nó `Resultado` guarda `posicao_classificacao`, `pole_position` (flag oficial da F1DB), `tempo_classificacao`, `tempo_classificacao_ms` e `grid`. Isso diferencia o dono da pole oficial no sábado de quem largou em primeiro no domingo após punições de grid.
3. **Classificação oficial de temporada em `CLASSIFICOU_EM`.** Ao longo da história da F1 houve descarte de pontos, meia pontuação e corridas Sprint, então somar pontos de corridas nem sempre reproduz a tabela oficial. A aresta `CLASSIFICOU_EM` registra os campeonatos oficiais de pilotos (`{posicao, pontos, campeao}`) e construtores (`{posicao, pontos, campeao, motor_id}`) por `Temporada`.
4. **Reificação de passagens em `Passagem` e companheiros de equipe.** Um piloto pode trocar de equipe no meio do ano ou retornar à mesma equipe em trechos separados. O vínculo ternário entre piloto, equipe e temporada fica no nó `Passagem {id, etapa_inicio, etapa_fim, corridas}`, conectado por `TEVE_PASSAGEM`, `PELA_EQUIPE` e `NA_TEMPORADA` (derivado apenas de corridas com `largou = true`). A aresta `COMPANHEIRO_DE {etapa_inicio, etapa_fim, corridas}` liga os nós `Passagem` que dividiram garagem sem duplicar ano nem nome de equipe em texto livre.
5. **Desambiguação entre `GrandePremio` e `Circuito` e linhagem de equipes.** `GrandePremio` é um nó próprio conectado por `(:Corrida)-[:EDICAO_DE]->(:GrandePremio)`, distinguindo GPs que mudaram de circuito (como o GP do Brasil em Jacarepaguá e Interlagos) e rodadas duplas no mesmo circuito (como em 2020 e 2021). A aresta `(:Equipe)-[:SUCEDEU {ano_transicao}]->(:Equipe)` modela a linhagem histórica dos construtores.
6. **Atributos geográficos como propriedades.** Nacionalidade e país ficam como propriedades nos nós para evitar supernós (como `"United Kingdom"`) conectados a grande parte do grafo.

## Volume atual no Memgraph (`F1DB v2026.23.0`)

Os números abaixo podem ser verificados a qualquer momento pelo endpoint `GET /api/schema`.

| Nós (10 labels) | Quantidade | Relações (13 tipos) | Quantidade |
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

## Consultas de exemplo no Memgraph Lab

Com o Memgraph Lab aberto em `http://localhost:3000`, você pode inspecionar subgrafos diretamente com Cypher.

Visualizar as passagens e companheiros de Max Verstappen em 2016:

```cypher
MATCH (p:Piloto {id: 'max-verstappen'})-[:TEVE_PASSAGEM]->(pa:Passagem)-[:NA_TEMPORADA]->(t:Temporada {ano: 2016})
MATCH (pa)-[:PELA_EQUIPE]->(e:Equipe)
OPTIONAL MATCH (pa)-[c:COMPANHEIRO_DE]-(pa2:Passagem)<-[:TEVE_PASSAGEM]-(comp:Piloto)
RETURN p, pa, t, e, c, pa2, comp;
```

Visualizar o top 5 do GP de Mônaco de 2024:

```cypher
MATCH (p:Piloto)-[:OBTEVE]->(r:Resultado)-[:NA_CORRIDA]->(c:Corrida {ano: 2024})-[:DISPUTADA_EM]->(cir:Circuito {id: 'monaco'})
MATCH (r)-[:PELA_EQUIPE]->(e:Equipe)
WHERE r.posicao <= 5
RETURN p, r, c, cir, e;
```
