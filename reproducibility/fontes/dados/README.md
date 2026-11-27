# Dataset

Questions, answer keys, training targets and the data manifest for the 60 training items and the 48 monitoring audits. All items are synthetic. The reserved final test set is **not** included. Field-by-field description: [`docs/DATA_FORMAT.md`](../../../docs/DATA_FORMAT.md).

| Item | Content |
| --- | --- |
| `treino_perguntas.jsonl` | 60 training questions (12 conceptual, 48 audits). |
| `treino_gabaritos.jsonl` | Answer keys for the training questions. |
| `treino_repeticao.jsonl` | Training questions with the exact supervised target string. |
| `transferencia_perguntas.jsonl` | 48 monitoring audits (never used to update weights or select checkpoints). |
| `transferencia_gabaritos.jsonl` | Answer keys for the monitoring audits. |
| `MANIFESTO_DADOS.json` | Data manifest (counts, design and hashes). |


The original Portuguese note is `00_LEIA_PRIMEIRO.md`. Term translations: [`docs/GLOSSARY.md`](../../../docs/GLOSSARY.md).
