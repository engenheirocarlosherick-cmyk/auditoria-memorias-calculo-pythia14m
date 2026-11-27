"""Regenera as 108 respostas da rodada final da V25 e compara com as registradas.

Uso: python modelo/verificar_respostas.py [--dispositivo cpu]
Requer os pesos V25 em modelo/ (veja o README).
"""
import argparse
import json
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import auditar  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dispositivo", default=None)
    args = parser.parse_args()
    import torch

    dispositivo = args.dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    modelo, tokenizador, inferencia = auditar.carregar_modelo(auditar.PESOS_PADRAO, dispositivo)
    pasta = AQUI.parent / "reprodutibilidade" / "fontes" / "v25" / "rodada_0003"
    iguais = total = 0
    inicio = time.time()
    for nome in ("PRATICADAS_RESPOSTAS_BRUTAS.jsonl", "TRANSFERENCIA_RESPOSTAS_BRUTAS.jsonl"):
        linhas = [json.loads(l) for l in (pasta / nome).read_text(encoding="utf-8").splitlines() if l.strip()]
        with torch.no_grad():
            saidas = inferencia.generate_batch(modelo, tokenizador, [r["prompt"] for r in linhas],
                                               max_new_tokens=192, batch_size=8, use_cache=False)
        for registro, saida in zip(linhas, saidas):
            total += 1
            if saida["text"].strip() == registro["generated"].strip():
                iguais += 1
            else:
                print("Diferente:", registro["id"])
    print(f"{iguais}/{total} respostas idênticas às registradas ({time.time() - inicio:.1f} s, {dispositivo}).")


if __name__ == "__main__":
    main()
