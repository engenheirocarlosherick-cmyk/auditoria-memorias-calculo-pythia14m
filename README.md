# Auditing Calculation Reports with Pythia-14M

**A pocket-sized auditor for the calculation reports of bridges and footbridges.**

This repository accompanies the short paper *Auditoria de memórias de cálculo com Pythia-14M em estruturas de transporte* (Auditing calculation reports with Pythia-14M in transportation structures), by Carlos Herick Oliveira da Costa Silva, Instituto Militar de Engenharia (IME), Master's in Transportation Engineering, course ET 261400 (Artificial Intelligence Applied to Transportation), 2026.

It contains everything needed to read, check and reuse the work: the paper, the synthetic dataset with answer keys, the grader, every recorded model answer, the trained weights and scripts that reproduce every number in the paper.

📄 **Paper (PDF, Portuguese with English abstract):** [`paper/SHORT_PAPER_PYTHIA_14M.pdf`](paper/SHORT_PAPER_PYTHIA_14M.pdf)
🧠 **Trained weights (V25, 56 MB):** [Releases page](../../releases/tag/v25)
🇧🇷 **Versão em português:** [`README.pt-BR.md`](README.pt-BR.md)

---

## The problem

A structural calculation report (*memória de cálculo*) lists data, assumptions, units and dozens of chained operations. Two errors can cancel out and still produce a correct final value, so **checking only the final number is not enough**. A useful review tool must say *whether* the report is valid, *where* it first goes wrong and *what* the correct result is.

This work asks whether a very small language model — 14 million parameters, trainable on a personal GPU and runnable on a laptop CPU — can learn that audit task.

## What the model does

Input: a calculation report in text (scenario, input data, numbered steps and an audit instruction).
Output: a JSON object with five fields.

| Field | Meaning | Possible values |
| --- | --- | --- |
| `status` | Overall verdict | `consistente` (consistent), `inconsistente` (inconsistent), `indeterminado` (missing data) |
| `primeiro_passo_inconsistente` | First wrong step | integer or `null` |
| `tipo_erro` | Error type | `nenhum` (none), `aritmetica` (arithmetic), `sinal` (sign), `unidade` (unit), `hipotese` (assumption), `dados_ausentes` (missing data) |
| `valor_corrigido` | Corrected **final** value | string or `null` |
| `unidade` | Unit of the final value | e.g. `kN`, `MPa`, `mm` |

Example — bridge girder report ATE-A011, where step 5 is wrong but the error is compensated in the final result:

```json
{"status": "inconsistente", "primeiro_passo_inconsistente": 5, "tipo_erro": "aritmetica", "valor_corrigido": "197.75", "unidade": "kN"}
```

The prompts and answer labels are in **Portuguese** because that is the language of the training battery. See [`docs/GLOSSARY.md`](docs/GLOSSARY.md) for translations of every Portuguese term used in files and folders.

## Key results

| Set | Status correct | First error located | Fully correct answer | Correct numeric value |
| --- | ---: | ---: | ---: | ---: |
| Training audits — V25 | 48/48 | 16/16 | 48/48 | 32/32 |
| Monitoring audits — V25 | 36/48 | 4/16 | 16/48 | 0/32 |
| Monitoring audits — constant baseline | 16/48 | 0/16 | 16/48 | 0/32 |

- **Working hypothesis (technical-operational / feasibility), confirmed on the training set:** fully correct answers went from 1/60 to 60/60 and stayed there for three consecutive rounds, with no change to the architecture or size.
- **Exploratory question (transfer), partial:** on 48 unseen reports the model recognises the situation (75% vs. 33.3% for the baseline) but does not yet redo the calculation.
- **Cost:** about 44 minutes of training (campaigns V24 + V25) on an RTX 4070 Ti. The 108 final-round answers are regenerated in about 5 s on that GPU or about 100 s on a CPU.

## Repository layout

```text
.
├── paper/               The short paper (PDF, Word, LaTeX), bibliography and figures
│   └── figures/         Figures 1–4 (PNG and SVG) and the data behind them
├── model/               Run the trained model
│   ├── audit.py         Audit one report (by dataset id or from a text file)
│   ├── verify_answers.py  Regenerate the 108 recorded answers and compare
│   ├── examples/        Ready-to-use prompt files
│   └── runtime/         Pythia-14M config, tokenizer and PyTorch implementation
├── reproducibility/     Recompute every metric in the paper (no GPU, no dependencies)
│   ├── reproduzir_resultados.py   Main reproduction script
│   ├── fontes/          Frozen sources: data, grader, recorded answers (V23, V24, V25)
│   └── resultados_reproduzidos/   Outputs written by the reproduction script
└── docs/                Data format and glossary of Portuguese terms
```

Each folder has its own `README.md` in English. Files named `00_LEIA_PRIMEIRO.md` are the original Portuguese notes and are kept for traceability.

## Quick start

### 1. Reproduce all metrics (Python 3 standard library only)

```bash
git clone https://github.com/engenheirocarlosherick-cmyk/auditoria-memorias-calculo-pythia14m.git
cd auditoria-memorias-calculo-pythia14m
python reproducibility/reproduzir_resultados.py
```

Expected last line: `REPRODUCAO_CONFIRMADA: fontes e resultados conferem com a oficina e o paper.` (reproduction confirmed). Details: [`reproducibility/README.md`](reproducibility/README.md).

### 2. Run the trained model

```bash
pip install -r model/requirements.txt
gh release download v25 -D model          # or download the .safetensors file manually from Releases
python model/audit.py --id ATE-A011
python model/audit.py --file model/examples/tirante_ATE-A014.txt --device cpu
```

Details: [`model/README.md`](model/README.md).

### 3. Check that the published weights reproduce the recorded answers

```bash
python model/verify_answers.py            # expected: 108/108 answers identical
```

## Integrity

| Item | SHA-256 |
| --- | --- |
| V25 weights `rodada_0003_cb0ada6fda.safetensors` | `e0e2dcb72d778c44cecdd5bb440b3b67865195c86a4e276a374530a1743c2623` |
| Grader `reproducibility/fontes/corretor/avaliacao.py` | `6bdde5435d2bc7241d211d6cc045d9aa78c83a95dddffa910f439f72cf3cc624` |

## Limitations

The reports are synthetic; the monitoring set was observed during development and is not a held-out final test; the 60 training questions were fixed; there was a single training trajectory. **Do not use this model to approve real calculation reports.** It is a research prototype.

## How to cite

```text
Silva, C. H. O. da C. (2026). Auditoria de memórias de cálculo com Pythia-14M em estruturas de transporte
[Short paper]. Instituto Militar de Engenharia.
https://github.com/engenheirocarlosherick-cmyk/auditoria-memorias-calculo-pythia14m
```

Citation metadata: [`CITATION.cff`](CITATION.cff).

## Licenses

- Code: [MIT](LICENSE).
- Data, figures and paper text: [CC BY 4.0](LICENSE-DATA.md).
- Weights: derived from [EleutherAI Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m) (Apache 2.0). The config and tokenizer in `model/runtime/` keep their original Apache 2.0 license.

## AI use

ChatGPT (OpenAI) and Claude (Anthropic) supported data organisation, programming, analysis, text revision and the preparation of this repository. Training runs were executed by the author on a personal GPU. The author is responsible for the content.
