# Model

Run the fine-tuned Pythia-14M (version V25) that audits calculation reports.

| File | Purpose |
| --- | --- |
| `audit.py` | Audit one report, selected by dataset id or read from a text file. |
| `verify_answers.py` | Regenerate the 108 final-round answers and compare them with the recorded ones. |
| `requirements.txt` | Python dependencies (`torch`, `safetensors`, `tokenizers`). |
| [`examples/`](examples/) | Ready-to-use prompt files. |
| [`runtime/`](runtime/) | Pythia-14M configuration, tokenizer and compact PyTorch implementation. |

All commands below are run from the repository root.

## 1. Install

Python 3.10 or newer. A GPU is optional; on a CPU one audit takes a few seconds.

```bash
pip install -r model/requirements.txt
```

## 2. Download the weights

The weights are not stored in git. Download `rodada_0003_cb0ada6fda.safetensors` (56 MB) from the [v25 release](https://github.com/engenheirocarlosherick-cmyk/auditoria-memorias-calculo-pythia14m/releases/tag/v25) and put it in this folder, for example with the GitHub CLI:

```bash
gh release download v25 -D model
```

SHA-256: `e0e2dcb72d778c44cecdd5bb440b3b67865195c86a4e276a374530a1743c2623` (checked automatically by the scripts).

## 3. Audit a report

```bash
# a question from the dataset (training ids ATE-A…/ATE-C…, monitoring ids V24-T…)
python model/audit.py --id ATE-A011

# your own text file
python model/audit.py --file model/examples/tirante_ATE-A014.txt

# force CPU
python model/audit.py --id V24-T011 --device cpu
```

Output for `ATE-A011`:

```json
{
  "status": "inconsistente",
  "primeiro_passo_inconsistente": 5,
  "tipo_erro": "aritmetica",
  "valor_corrigido": "197.75",
  "unidade": "kN"
}
```

Field meanings are in the [main README](../README.md#what-the-model-does) and in [`docs/GLOSSARY.md`](../docs/GLOSSARY.md).

### Writing your own report

The model was trained only on the format of this battery. For meaningful answers, follow the structure of the files in [`examples/`](examples/): a Portuguese description of the structural idealisation, a `Dados de entrada:` (input data) line, a numbered `Memória de cálculo apresentada:` (calculation steps) list and the audit instruction at the end. Reports with a different structure, other structural problems or another language are outside what the model learned and will give unreliable answers. This is the transfer limitation discussed in the paper.

## 4. Verify the published weights

```bash
python model/verify_answers.py
python model/verify_answers.py --device cpu
```

Result obtained on 27 November 2026: `108/108 answers identical to the recorded ones` on both GPU (about 5 s) and CPU (about 100 s).

## Model card

| Item | Value |
| --- | --- |
| Base model | [EleutherAI/pythia-14m](https://huggingface.co/EleutherAI/pythia-14m), GPT-NeoX architecture |
| Parameters | 14,067,712 (unchanged by fine-tuning) |
| Layers / hidden size / attention heads | 6 / 128 / 4 |
| Vocabulary / context | 50,304 tokens / 2,048 tokens |
| Fine-tuning | Supervised, loss on answer tokens only. V24: corrective repetition of wrong examples. V25: the three versions of each case taught together, AdamW restarted, learning rate 1e-5. |
| Stopping criterion | 60/60 fully correct answers in three consecutive rounds |
| Training hardware | NVIDIA RTX 4070 Ti, Python 3.13.7, PyTorch 2.11.0, CUDA 12.8 |
| Weights format | `safetensors`, FP32, tensor names compatible with Hugging Face `GPTNeoXForCausalLM` |
| Intended use | Research on auditing structured calculation reports |
| Not intended for | Approving or rejecting real engineering calculations |
| License | Apache 2.0 (derived from Pythia-14M) |
