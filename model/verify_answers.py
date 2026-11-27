"""Regenerate the 108 final-round V25 answers and compare them with the recorded ones.

Usage:
    python model/verify_answers.py
    python model/verify_answers.py --device cpu

Requires the V25 weights in model/ (see model/README.md).
Expected result: 108/108 identical answers (60 training + 48 monitoring prompts).
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    args = parser.parse_args()
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, inference = audit.load_model(audit.DEFAULT_WEIGHTS, device)
    records = HERE.parent / "reproducibility" / "fontes" / "v25" / "rodada_0003"
    same = total = 0
    start = time.time()
    for name in ("PRATICADAS_RESPOSTAS_BRUTAS.jsonl", "TRANSFERENCIA_RESPOSTAS_BRUTAS.jsonl"):
        rows = [json.loads(l) for l in (records / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        with torch.no_grad():
            outputs = inference.generate_batch(model, tokenizer, [r["prompt"] for r in rows],
                                               max_new_tokens=192, batch_size=8, use_cache=False)
        for row, out in zip(rows, outputs):
            total += 1
            if out["text"].strip() == row["generated"].strip():
                same += 1
            else:
                print("Different:", row["id"])
    print(f"{same}/{total} answers identical to the recorded ones ({time.time() - start:.1f} s, {device}).")


if __name__ == "__main__":
    main()
