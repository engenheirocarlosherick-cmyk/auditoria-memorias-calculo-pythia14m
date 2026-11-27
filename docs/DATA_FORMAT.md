# Data format

All data files are UTF-8 [JSON Lines](https://jsonlines.org/) (one JSON object per line) and live in [`reproducibility/fontes/dados/`](../reproducibility/fontes/dados/). Portuguese terms are translated in [`GLOSSARY.md`](GLOSSARY.md).

## The battery at a glance

| Set | File | Items | Composition |
| --- | --- | ---: | --- |
| Training | `treino_perguntas.jsonl` | 60 | 12 conceptual questions + 48 audits |
| Monitoring | `transferencia_perguntas.jsonl` | 48 | 48 audits, never used to update the weights, pick examples, select the checkpoint or stop training |

The 48 audits of each set cover **4 families × 4 lengths × 3 versions**:

- Families: support reaction (bridge girder), axial stress (tie rod), elongation of segments in series (link bar), axial stiffness (bracing).
- Lengths: 2, 5, 10 and 20 calculation steps.
- Versions: consistent, inconsistent (one demonstrable error: arithmetic, sign, unit or assumption) and undetermined (one required datum omitted).

So each set holds 16 consistent, 16 inconsistent and 16 undetermined audits. Numeric values can be checked in the 32 determined ones. All reports are synthetic; no field measurements or real projects are included. A reserved final test set exists but is **not** part of this repository.

## Question files (`*_perguntas.jsonl`)

| Field | Type | Description |
| --- | --- | --- |
| `id` | string | Unique id. `ATE-A…` training audits, `ATE-C…` training conceptual questions, `V24-T…` monitoring audits. |
| `group_id` | string | Groups the three versions (consistent / inconsistent / undetermined) of the same situation. |
| `bloco` | string | `auditoria` or `conceitos`. |
| `familia`, `cenario` | string | Calculation family and physical scenario. |
| `n_passos`, `n_dados`, `n_operacoes` | int | Steps, input data and operations. |
| `prompt` | string | **The exact text given to the model** (without the `Pergunta: … Resposta:` wrapper). |
| `memoria` | object | Structured inputs and steps used to generate the prompt. |
| `uso`, `exposure`, `source_cards` | — | Provenance of the question. |

## Answer-key files (`*_gabaritos.jsonl`)

Audits:

| Field | Description |
| --- | --- |
| `status`, `primeiro_passo_inconsistente`, `tipo_erro`, `valor_corrigido`, `unidade` | The five expected answer fields. |
| `unidades_aceitas` | Units accepted as equivalent. |
| `justificativa` | Why this is the answer (Portuguese). |
| `erro_compensatorio` | `true` when the error is compensated and the stated final value is still correct. |
| `verification_spec` | Data used to recompute the answer deterministically. |

Conceptual questions: `expected_answers` (list of accepted answers), `target_kind`, `justificativa`.

## Training targets (`treino_repeticao.jsonl`)

Same fields as the training questions plus `target` (the exact JSON string the model was trained to produce), `explicacao` and `gold`.

## Prompt wrapper used by the model

```text
Pergunta: {prompt}
Resposta:
```

The model continues after `Resposta:` with a single-line JSON object. Decoding is greedy, FP32, at most 192 new tokens.

## Recorded answers and grading

- `reproducibility/fontes/v2x/**/…_RESPOSTAS_BRUTAS.jsonl`: `id`, `prompt` (with wrapper), `generated` (raw model text) and generation metadata.
- `…_CORRECAO.jsonl`: grading of each answer by `fontes/corretor/avaliacao.py`: `format_valid`, `parsed`, per-field `facets`, `complete` (all five fields right) and more.

## Metrics used in the paper

| Metric | Denominator | Requires |
| --- | ---: | --- |
| Status (classification) | 48 | valid JSON and correct `status` |
| Detection and localisation | 16 inconsistent | correct `status` and correct first wrong step |
| Fully correct answer | 48 | valid JSON and all five fields correct |
| Numeric value | 32 determined | correct `valor_corrigido` |
