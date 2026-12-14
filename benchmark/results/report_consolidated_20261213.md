# Benchmark F1Graph vs Baseline

Casos avaliados: 20 | Execucoes totais: 120

## Resumo geral por modelo e modo

| Modelo | Modo | Acerto geral | Pre-2024 | Recente 2025-2026 | Regras + Hibridas | Fora de escopo | Citacao RAG | Latencia mediana (ms) | Erros |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma4:12b` | `baseline` | 2/20 (10%) | 0/9 (0%) | 0/3 (0%) | 0/6 (0%) | 2/2 (100%) | 2/6 (33%) | 6974 | 0 |
| `gemma4:12b` | `f1graph` | 20/20 (100%) | 9/9 (100%) | 3/3 (100%) | 6/6 (100%) | 2/2 (100%) | 6/6 (100%) | 15190 | 0 |
| `qwen3.5:4b` | `baseline` | 0/20 (0%) | 0/9 (0%) | 0/3 (0%) | 0/6 (0%) | 0/2 (0%) | 3/6 (50%) | 7300 | 0 |
| `qwen3.5:4b` | `f1graph` | 19/20 (95%) | 9/9 (100%) | 3/3 (100%) | 5/6 (83%) | 2/2 (100%) | 4/6 (67%) | 10265 | 0 |
| `qwen3.5:9b` | `baseline` | 3/20 (15%) | 1/9 (11%) | 0/3 (0%) | 0/6 (0%) | 2/2 (100%) | 3/6 (50%) | 13414 | 0 |
| `qwen3.5:9b` | `f1graph` | 18/20 (90%) | 7/9 (78%) | 3/3 (100%) | 6/6 (100%) | 2/2 (100%) | 6/6 (100%) | 16613 | 0 |

## Diagnostico de ancoragem no F1Graph (recuperacao vs alucinacao)

| Modelo | Ancorado correto | Erro de recuperacao | Alucinacao de sintese | Acerto por memoria | Abstencao correta | Alucinacao fora de escopo | Pendente juiz | Tool match | Doc RAG match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma4:12b` | 18 | 0 | 0 | 0 | 2 | 0 | 0 | 18/18 | 6/6 |
| `qwen3.5:4b` | 17 | 0 | 1 | 0 | 2 | 0 | 0 | 18/18 | 6/6 |
| `qwen3.5:9b` | 16 | 1 | 1 | 0 | 2 | 0 | 0 | 17/18 | 6/6 |

> Nota metodologica: `hist_01` e `hist_03` foram reexecutados em `rerun_hist01_hist03/run_20261213_220237.json` apos corrigir o truncamento de payload em `desempenho_piloto` (`limite_corridas=5`, filtro de `equipe` em `companheiros`, `llm_num_ctx=8192`) e explicitar o tempo de pole na pergunta de `hist_01`.
