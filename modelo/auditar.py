"""Audita uma memória de cálculo com o Pythia-14M ajustado (V25).

Uso:
    python auditar.py --id ATE-A014
    python auditar.py --arquivo minha_memoria.txt
    python auditar.py --id V24-T011 --dispositivo cpu

O modelo recebe o enunciado completo (cenário, dados, passos e instrução de
auditoria) e responde em JSON com cinco campos: status,
primeiro_passo_inconsistente, tipo_erro, valor_corrigido e unidade.

Os pesos (rodada_0003_cb0ada6fda.safetensors) estão na página de Releases do
repositório. Coloque o arquivo nesta pasta ou informe --pesos.
Geração gulosa em FP32, sem cache, com no máximo 192 novos tokens, como nas
avaliações registradas no artigo.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RUNTIME = AQUI / "runtime"
DADOS = AQUI.parent / "reprodutibilidade" / "fontes" / "dados"
PESOS_PADRAO = AQUI / "rodada_0003_cb0ada6fda.safetensors"
SHA256_PESOS = "e0e2dcb72d778c44cecdd5bb440b3b67865195c86a4e276a374530a1743c2623"
FORMATO = "Pergunta: {prompt}\nResposta:"
PARAMETROS = 14_067_712


def _modulo(caminho: Path, nome: str):
    spec = importlib.util.spec_from_file_location(nome, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def _sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def carregar_modelo(pesos: Path, dispositivo: str):
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    if not pesos.is_file():
        sys.exit(f"Pesos não encontrados: {pesos}\nBaixe-os na página de Releases do repositório.")
    if _sha256(pesos) != SHA256_PESOS:
        print("Aviso: o SHA-256 dos pesos difere do arquivo V25 publicado.", file=sys.stderr)
    config = json.loads((RUNTIME / "config.json").read_text(encoding="utf-8"))
    neox = _modulo(RUNTIME / "neox_torch.py", "neox_torch")
    inferencia = _modulo(RUNTIME / "inference.py", "inference")
    modelo = neox.GPTNeoX(config)
    modelo.load_state_dict(load_file(str(pesos), device="cpu"), strict=True)
    assert sum(p.numel() for p in modelo.parameters()) == PARAMETROS
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    modelo = modelo.to(torch.device(dispositivo)).eval()
    tokenizador = Tokenizer.from_file(str(RUNTIME / "tokenizer.json"))
    return modelo, tokenizador, inferencia


def enunciado_por_id(identificador: str) -> str:
    for nome in ("treino_perguntas.jsonl", "transferencia_perguntas.jsonl"):
        for linha in (DADOS / nome).read_text(encoding="utf-8").splitlines():
            if linha.strip():
                registro = json.loads(linha)
                if registro["id"] == identificador:
                    return registro["prompt"]
    sys.exit(f"Identificador não encontrado nos dados: {identificador}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    origem = parser.add_mutually_exclusive_group(required=True)
    origem.add_argument("--id", help="identificador de uma pergunta dos dados (ex.: ATE-A014)")
    origem.add_argument("--arquivo", type=Path, help="arquivo .txt com o enunciado completo")
    parser.add_argument("--pesos", type=Path, default=PESOS_PADRAO)
    parser.add_argument("--dispositivo", default=None, help="cuda ou cpu (padrão: cuda se disponível)")
    args = parser.parse_args()

    import torch

    dispositivo = args.dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    enunciado = enunciado_por_id(args.id) if args.id else args.arquivo.read_text(encoding="utf-8").strip()
    modelo, tokenizador, inferencia = carregar_modelo(args.pesos, dispositivo)
    with torch.no_grad():
        saida = inferencia.generate_batch(
            modelo, tokenizador, [FORMATO.format(prompt=enunciado)],
            max_new_tokens=192, batch_size=1, use_cache=False)[0]["text"]
    texto = saida.strip()
    try:
        print(json.dumps(json.loads(texto), ensure_ascii=False, indent=2))
    except json.JSONDecodeError:
        print(texto)


if __name__ == "__main__":
    main()
