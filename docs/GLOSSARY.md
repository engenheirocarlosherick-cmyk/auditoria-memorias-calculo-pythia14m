# Glossary of Portuguese terms

The dataset, prompts, answer labels and several file and folder names are in Portuguese, the language of the original study. This glossary translates every term you will meet in the repository.

## Folders

| Portuguese | English | Content |
| --- | --- | --- |
| `fontes/` | sources | Frozen inputs used by the reproduction script (hash-checked). |
| `dados/` | data | Questions, answer keys and training targets. |
| `corretor/` | grader | The scoring code used in all campaigns. |
| `codigo_v25/` | V25 code | Historical training code, kept only for hash comparison. |
| `rodada_0001/`, `rodada_0002/`, `rodada_0003/` | round 1, 2, 3 | Records of the three V25 evaluation rounds that reached 60/60. |
| `resultados_reproduzidos/` | reproduced results | Outputs written by the reproduction script. |
| `baseline_constante/` | constant baseline | Outputs of the rule that always answers "indeterminado". |

## Files

| Portuguese name | English meaning |
| --- | --- |
| `treino_perguntas.jsonl` | training questions (60) |
| `treino_gabaritos.jsonl` | training answer keys |
| `treino_repeticao.jsonl` | training questions with their supervised targets |
| `transferencia_perguntas.jsonl` | monitoring ("transfer") questions (48) |
| `transferencia_gabaritos.jsonl` | monitoring answer keys |
| `PRATICADAS_RESPOSTAS_BRUTAS.jsonl` | raw model answers on the practised (training) questions |
| `PRATICADAS_CORRECAO.jsonl` | grading of those answers |
| `TRANSFERENCIA_RESPOSTAS_BRUTAS.jsonl` | raw model answers on the monitoring questions |
| `TRANSFERENCIA_CORRECAO.jsonl` | grading of those answers |
| `*_METRICAS.json` | metrics |
| `RESPOSTAS_BRUTAS.jsonl` | raw answers |
| `RESPOSTAS_REGRA.jsonl` | answers produced by the baseline rule |
| `RESUMO.json` | run summary |
| `SELECAO_V24.json`, `SELECAO_V25.json` | checkpoint selection record |
| `CONFIG_CONGELADA.json`, `CONFIG_PACOTE_V24.json` | frozen configuration |
| `METADADOS.json` | metadata |
| `ORIGEM.json` | origin (starting checkpoint) |
| `PROVENIENCIA*.json` | provenance (hashes of data, code and weights) |
| `INTEGRIDADE_FINAL.json` | final integrity record |
| `AMBIENTE_GPU.json` | GPU / software environment |
| `ENSINO_PLANEJADO.json`, `PLANO_ENSINO.jsonl` | planned teaching (which examples were repeated) |
| `MANIFESTO_FONTES.json`, `MANIFESTO_DADOS.json` | manifest (file sizes and SHA-256) |
| `FONTES_PUBLICAS.json` | public source links and hashes |
| `REFERENCIA_NUMERICA.json` | reference numbers used in the paper and slides |
| `TABELA_COMPARACAO.csv` | comparison table (baseline, V23, V24, V25) |
| `TABELA_COMPLEXIDADE.csv` | results by number of steps |
| `VALIDACAO_REPRODUCAO.json` | reproduction validation report |
| `reproduzir_resultados.py` | reproduce results |
| `baseline_regra_constante.py` | constant-rule baseline |
| `avaliacao.py` | evaluation / grading |
| `CASOS_ILUSTRADOS.json` | illustrated cases (Figures 3–4) |
| `DADOS_FIGURA.json` | data behind Figures 1–2 |
| `FONTES_DAS_AUDITORIAS.json` | sources of the audit figures |
| `00_LEIA_PRIMEIRO.md` | "read me first" (original Portuguese notes) |

## Answer fields and values

| Portuguese | English |
| --- | --- |
| `status` | verdict |
| `consistente` | consistent — every step is valid |
| `inconsistente` | inconsistent — there is a demonstrable error |
| `indeterminado` | undetermined — a required datum is missing and no error can be shown |
| `primeiro_passo_inconsistente` | first inconsistent step |
| `tipo_erro` | error type |
| `nenhum` | none |
| `aritmetica` | arithmetic |
| `sinal` | sign |
| `unidade` | unit |
| `hipotese` | assumption / modelling hypothesis |
| `dados_ausentes` | missing data |
| `valor_corrigido` | corrected final value |
| `unidade` (field) | unit of the final value |

## Data fields

| Portuguese | English |
| --- | --- |
| `bloco` | block: `auditoria` (audit) or `conceitos` (conceptual question) |
| `familia` | calculation family (see below) |
| `cenario` | scenario (e.g. `longarina_ponte_rodoviaria`, highway bridge girder) |
| `n_passos` | number of calculation steps |
| `n_dados`, `n_dados_entrada` | number of input data |
| `n_dados_disponiveis` | number of input data actually given (fewer when one is missing) |
| `n_operacoes` | number of arithmetic operations |
| `memoria` | structured version of the calculation report |
| `uso` | role of the question (`treino_praticado` = training; `monitor_transferencia_desenvolvimento` = development monitoring) |
| `justificativa` | justification of the answer key |
| `erro_compensatorio` | whether the error is compensated in the final result |
| `unidades_aceitas` | accepted units |
| `expected_answers` | accepted answers for conceptual questions |

## Calculation families

| Portuguese | English | Structure |
| --- | --- | --- |
| `reacao_apoio` | support reaction | highway bridge girder |
| `tensao_axial` | axial (normal) stress | footbridge tie rod |
| `alongamento_serie` | elongation of segments in series | footbridge link bar |
| `rigidez_axial` | axial stiffness | bracing member |

## Other terms

| Portuguese | English |
| --- | --- |
| memória de cálculo | calculation report |
| auditoria | audit |
| gabarito | answer key |
| rodada | round |
| acompanhamento / monitor / transferência | monitoring set (unseen during training updates) |
| praticadas | practised (training) questions |
| regra constante | constant rule (baseline) |
| ponte / passarela | bridge / footbridge |
| longarina | girder |
| tirante | tie rod |
| contraventamento | bracing |
