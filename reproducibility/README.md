# Reproducibility

Recomputes every metric reported in the paper from the frozen data and the recorded model answers. It needs **only the Python 3 standard library**: no GPU, no weights, no internet, no package installs. The original Portuguese guide is in `00_LEIA_PRIMEIRO.md`.

## Run

From the repository root:

```bash
python reproducibility/reproduzir_resultados.py
```

On Windows you can also run `powershell -ExecutionPolicy Bypass -File .\reproducibility\00_REPRODUZIR_RESULTADOS.ps1`.

Expected last lines:

```text
REPRODUCAO_CONFIRMADA: fontes e resultados conferem com a oficina e o paper.
Arquivos gerados em: …/reproducibility/resultados_reproduzidos
```

("Reproduction confirmed: sources and results match the workshop and the paper.")

## What the script does

1. Checks the size and SHA-256 of the 56 frozen sources listed in `MANIFESTO_FONTES.json`.
2. Runs the constant baseline rule on the 48 training audits and the 48 monitoring audits. The rule reads only the prompt; answer keys are read afterwards, for grading.
3. Re-grades the 60 answers of checkpoint V23, the 108 final answers of V24 and the 228 answers of V25 (60 training answers in each of three rounds plus 48 monitoring answers).
4. Compares 336 saved V24/V25 gradings with the recomputed ones and checks the aggregated metrics.
5. Verifies the provenance of the three perfect V25 rounds and the identity of the data and code recorded in the campaign.
6. Writes metrics, tables and a validation report, comparing the results with the reference numbers used in the paper and slides.

It works on saved text and numbers only. It does **not** train, load weights or generate new model answers. To regenerate the answers with the neural network, use [`../model/verify_answers.py`](../model/verify_answers.py).

## Contents

| Item | Purpose |
| --- | --- |
| `reproduzir_resultados.py` | Main script: integrity check and metric recomputation. |
| `baseline_regra_constante.py` | Constant baseline: always answers `indeterminado` (undetermined), with the unit taken from the prompt. |
| `00_REPRODUZIR_RESULTADOS.ps1` | Windows launcher for the main script. |
| `MANIFESTO_FONTES.json` | Manifest of the 56 frozen sources: path, origin, size and SHA-256. |
| `FONTES_PUBLICAS.json` | Public links and hashes of the V25 records. |
| `REFERENCIA_NUMERICA.json` | Reference numbers used in the paper and slides. |
| [`fontes/`](fontes/) | Frozen sources (data, grader, recorded answers V23/V24/V25, historical code). |
| [`resultados_reproduzidos/`](resultados_reproduzidos/) | Outputs of the script, overwritten on each run. |

Portuguese file and folder names are kept because they are part of the hashed manifest; see [`../docs/GLOSSARY.md`](../docs/GLOSSARY.md) for translations.

## Reference results

| Set and system | Fully correct audit | Detection and localisation | Correct numeric value |
| --- | ---: | ---: | ---: |
| Training — V23 | 0/48 | 0/16 | 0/32 |
| Training — V24 | 47/48 | 15/16 | 32/32 |
| Training — V25 | 48/48 | 16/16 | 32/32 |
| Monitoring — V24 | 16/48 | 4/16 | 0/32 |
| Monitoring — V25 | 16/48 | 4/16 | 0/32 |
| Constant rule — each set | 16/48 | 0/16 | 0/32 |

V25 reached 60/60 on the training questions (including the 12 conceptual ones) in three rounds with training in between; final status `META_ATINGIDA` (target reached). On the monitoring set, status accuracy was 36/48; the 16 fully correct answers are all undetermined cases.

## Integrity

- Grader `fontes/corretor/avaliacao.py`: `6bdde5435d2bc7241d211d6cc045d9aa78c83a95dddffa910f439f72cf3cc624`
- Final V25 weights: `e0e2dcb72d778c44cecdd5bb440b3b67865195c86a4e276a374530a1743c2623`
- Originating V24 weights: `3d1f66685a551abdbd08a2c015ac036f73c465dcdd5f1e96f1df48047950698b`

The repository has a `.gitattributes` file that disables line-ending conversion, so the hashes match on every operating system.
