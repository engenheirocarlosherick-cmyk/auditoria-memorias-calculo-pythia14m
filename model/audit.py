"""Audit a calculation report with the fine-tuned Pythia-14M (V25).

Usage:
    python model/audit.py --id ATE-A011
    python model/audit.py --file model/examples/tirante_ATE-A014.txt
    python model/audit.py --id V24-T011 --device cpu

The model reads the full prompt (scenario, input data, calculation steps and the
audit instruction, all in Portuguese, as in the training battery) and answers
with a JSON object holding five fields:
    status                        consistente | inconsistente | indeterminado
    primeiro_passo_inconsistente  first wrong step (integer) or null
    tipo_erro                     nenhum | aritmetica | sinal | unidade | hipotese | dados_ausentes
    valor_corrigido               corrected FINAL value (string) or null
    unidade                       unit of the final value

Weights: download rodada_0003_cb0ada6fda.safetensors from the repository
Releases page and place it in this folder, or pass --weights.
Decoding: greedy, FP32, no KV cache, at most 192 new tokens (as in the paper).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
DATA = HERE.parent / "reproducibility" / "fontes" / "dados"
DEFAULT_WEIGHTS = HERE / "rodada_0003_cb0ada6fda.safetensors"
WEIGHTS_SHA256 = "e0e2dcb72d778c44cecdd5bb440b3b67865195c86a4e276a374530a1743c2623"
PROMPT_FORMAT = "Pergunta: {prompt}\nResposta:"
PARAMETERS = 14_067_712


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(weights: Path, device: str):
    """Return (model, tokenizer, inference_module) ready for generation."""
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    if not weights.is_file():
        sys.exit(f"Weights not found: {weights}\nDownload them from the repository Releases page.")
    if _sha256(weights) != WEIGHTS_SHA256:
        print("Warning: weights SHA-256 differs from the published V25 file.", file=sys.stderr)
    config = json.loads((RUNTIME / "config.json").read_text(encoding="utf-8"))
    neox = _load_module(RUNTIME / "neox_torch.py", "neox_torch")
    inference = _load_module(RUNTIME / "inference.py", "inference")
    model = neox.GPTNeoX(config)
    model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    assert sum(p.numel() for p in model.parameters()) == PARAMETERS
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = model.to(torch.device(device)).eval()
    tokenizer = Tokenizer.from_file(str(RUNTIME / "tokenizer.json"))
    return model, tokenizer, inference


def prompt_from_id(question_id: str) -> str:
    for name in ("treino_perguntas.jsonl", "transferencia_perguntas.jsonl"):
        for line in (DATA / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["id"] == question_id:
                    return row["prompt"]
    sys.exit(f"Question id not found in the data files: {question_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--id", help="question id from the dataset (e.g. ATE-A011, V24-T011)")
    source.add_argument("--file", type=Path, help="UTF-8 text file with a full audit prompt")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    args = parser.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prompt = prompt_from_id(args.id) if args.id else args.file.read_text(encoding="utf-8").strip()
    model, tokenizer, inference = load_model(args.weights, device)
    with torch.no_grad():
        output = inference.generate_batch(
            model, tokenizer, [PROMPT_FORMAT.format(prompt=prompt)],
            max_new_tokens=192, batch_size=1, use_cache=False)[0]["text"]
    text = output.strip()
    try:
        print(json.dumps(json.loads(text), ensure_ascii=False, indent=2))
    except json.JSONDecodeError:
        print(text)


if __name__ == "__main__":
    main()
