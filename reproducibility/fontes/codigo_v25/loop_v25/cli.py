"""Entrada verificável do V25. Nenhuma seleção por data de modificação."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import platform
import signal
import sys
import uuid

from .common import (BASELINE_SHA256, ANCESTOR_SHA256, V24_SIGNATURE, CAMPAIGN, DATA_FILES, DIAGNOSTIC_NAME, V23_CODE_SHA256,
                     V23_NAME, V24_NAME, SCORER_SHA256, CheckpointJournal, ProcessLock, atomic_bytes,
                     atomic_json, canonical_hash, digest, load_module, now, read_json,
                     read_jsonl, validate_config)
from .engine import train_loop
from .reporting import publish

PACKAGE = Path(__file__).resolve().parent.parent


def dependency_manifest(v23, diagnostic):
    paths = sorted(v23.glob("v23/*.py")) + sorted(v23.glob("runtime/src/*.py"))
    value = canonical_hash({p.relative_to(v23).as_posix(): digest(p) for p in paths})
    if value != V23_CODE_SHA256:
        raise ValueError("Código V23 difere da versão preservada")
    scorer_path = diagnostic / "avaliacao.py"
    if digest(scorer_path) != SCORER_SHA256:
        raise ValueError("Corretor do diagnóstico foi alterado")
    runtime = load_module(v23 / "v23/runtime.py", "runtime")
    runtime.verify_runtime(v23 / "runtime")
    return {"v23_code_sha256": value, "scorer_sha256": SCORER_SHA256,
            "runtime_provenance_sha256": digest(v23 / "runtime/PROVENANCE.json")}


def verify_files(package, config_path):
    package = Path(package).resolve()
    v23, diagnostic = package.parent / V23_NAME, package.parent / DIAGNOSTIC_NAME
    v24 = package.parent / V24_NAME
    config = validate_config(read_json(config_path))
    dependencies = dependency_manifest(v23, diagnostic)
    data_hashes = {name: digest(v24 / "dados" / name) for name in DATA_FILES}
    legacy_code = [v24 / "executar_treino.py"] + sorted((v24 / "loop_v24").glob("*.py"))
    legacy_fingerprint = {
        "schema": "loop-v24-fingerprint-1", "origin_sha256": ANCESTOR_SHA256,
        "config": read_json(v24 / "config_v24.json"), "dependencies": dependencies,
        "data_files": data_hashes,
        "code_files": {p.relative_to(v24).as_posix(): digest(p) for p in legacy_code},
        "practice_use": "TREINO_PRATICADO", "transfer_use": "MONITOR_TRANSFERENCIA_DESENVOLVIMENTO"}
    if canonical_hash(legacy_fingerprint) != V24_SIGNATURE:
        raise ValueError("Código, configuração ou dados da V24 diferem da campanha avaliada; origem histórica preservada")
    verifier = load_module(v24 / "dados/verificar_dados.py", "verify_data")
    data_check = verifier.verify(destination=v24 / "dados", source=diagnostic, write_receipt=False)
    dependencies = {**dependencies, "v24_signature": V24_SIGNATURE}
    code_paths = [package / "executar_treino.py"] + sorted((package / "loop_v25").glob("*.py"))
    code_hashes = {path.relative_to(package).as_posix(): digest(path) for path in code_paths}
    fingerprint = {"schema": "loop-v25-fingerprint-1", "origin_sha256": BASELINE_SHA256,
                   "ancestor_sha256": ANCESTOR_SHA256,
                   "config": config, "dependencies": dependencies, "data_files": data_hashes,
                   "code_files": code_hashes, "practice_use": "TREINO_PRATICADO",
                   "transfer_use": "MONITOR_TRANSFERENCIA_DESENVOLVIMENTO"}
    return {"config": config, "fingerprint": fingerprint, "signature": canonical_hash(fingerprint),
            "data_check": data_check, "v23": v23, "v24": v24, "data_source": v24 / "dados", "diagnostic": diagnostic}


def selected_origin(selection_path):
    selection_path = Path(selection_path).resolve()
    selected = read_json(selection_path)
    snapshot = selected.get("snapshot", {})
    if (selected.get("track") != "estruturas" or selected.get("parameters") != 14_067_712
            or snapshot.get("sha256") != BASELINE_SHA256
            or snapshot.get("parameters") != 14_067_712
            or snapshot.get("origin_checkpoint_sha256") != ANCESTOR_SHA256
            or selected.get("round") != 40 or selected.get("global_step") != 1546
            or selected.get("selection_scope") != "TREINO_PRATICADO"):
        raise ValueError("Seleção deve identificar exatamente a rodada 40 da V24 já avaliada, com 59/60")
    terminal = {"ESTAGNACAO_DEV", "META_ATINGIDA", "LIMITE_RODADAS", "LIMITE_TEMPO", "CONCLUIDO", "ORCAMENTO_ESGOTADO"}
    if selected.get("status") not in terminal:
        raise ValueError("Seleção V24 ainda não está em estado terminal")
    campaign_meta = read_json(selection_path.parent / "METADADOS.json")
    if campaign_meta.get("signature") != V24_SIGNATURE:
        raise ValueError("A seleção não pertence à campanha V24 preservada")
    source = Path(snapshot["path"]).expanduser().resolve()
    if source.suffix != ".safetensors" or digest(source) != BASELINE_SHA256:
        raise ValueError("Pesos de origem não conferem com o checkpoint avaliado")
    return {"source_path": str(source), "source_sha256": BASELINE_SHA256,
            "ancestor_checkpoint_sha256": ANCESTOR_SHA256,
            "source_campaign": CAMPAIGN, "source_campaign_signature": V24_SIGNATURE,
            "selection_path": str(selection_path), "selection_sha256": digest(selection_path),
            "selected_best_round": selected["round"], "selected_step": selected["global_step"],
            "selected_practice": selected.get("practice"),
            "parameters": selected["parameters"]}


def run_directory(package, checked, selection_path):
    output = package / "execucoes"
    pointer = output / "ATUAL.json"
    signature = checked["signature"]
    if pointer.is_file():
        current = read_json(pointer)
        if current.get("signature") != signature:
            raise ValueError("Código, configuração ou dados mudaram desde esta campanha. Não misturar resultados; preserve a execução atual.")
        run = (output / current["run_name"]).resolve()
        if not run.is_relative_to(output.resolve()):
            raise ValueError("Ponteiro de execução fora da pasta")
        meta = read_json(run / "METADADOS.json")
        if meta.get("signature") != signature or meta.get("fingerprint") != checked["fingerprint"]:
            raise ValueError("Metadados congelados divergentes")
        for name, expected in checked["fingerprint"]["data_files"].items():
            if digest(run / "dados" / name) != expected:
                raise ValueError("Dados congelados da execução foram alterados")
        if read_json(run / "CONFIG_CONGELADA.json") != checked["config"]:
            raise ValueError("Configuração congelada alterada")
        origin = read_json(run / "ORIGEM.json")
        if digest(origin["path"]) != BASELINE_SHA256 or origin["sha256"] != BASELINE_SHA256:
            raise ValueError("Snapshot da origem foi alterado")
        return run, origin
    # V24 deixa o arquivo de lock no disco; importa o bloqueio do SO, não a existência.
    with ProcessLock(checked["v24"] / "execucoes/TREINO_V24.lock"):
        selected = selected_origin(selection_path)
        run = output / ("V25_" + datetime.now().strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6])
        run.mkdir(parents=True, exist_ok=False)
        origin_path = run / "origem/model.safetensors"
        atomic_bytes(origin_path, Path(selected["source_path"]).read_bytes())
        if digest(origin_path) != BASELINE_SHA256 or digest(selected["source_path"]) != BASELINE_SHA256:
            raise ValueError("Origem mudou durante a cópia; treino não iniciado")
    origin = {**selected, "path": str(origin_path.resolve()), "sha256": BASELINE_SHA256}
    atomic_json(run / "ORIGEM.json", origin)
    for name, expected in checked["fingerprint"]["data_files"].items():
        atomic_bytes(run / "dados" / name, (checked["data_source"] / name).read_bytes())
        if digest(run / "dados" / name) != expected:
            raise ValueError("Banco mudou durante o congelamento")
    atomic_json(run / "CONFIG_CONGELADA.json", checked["config"])
    atomic_json(run / "METADADOS.json", {"signature": signature, "fingerprint": checked["fingerprint"],
                "created_at": now(), "python": sys.version, "platform": platform.platform(),
                "problem_unchanged": True, "practice_count": 60, "monitor_count": 48,
                "intervention": "Variantes equilibradas por grupo no mesmo optimizer.step; retenção do reforço por três confirmações treinadas",
                "authorization": "Usuário solicitou correção e treino em loop nas mesmas perguntas.",
                "practice_use": "TREINO_PRATICADO", "final_test_opened": False})
    atomic_json(pointer, {"signature": signature, "run_name": run.name})
    return run, origin


class StopFlag:
    def __init__(self):
        self.requested = False

    def __call__(self):
        return self.requested

    def handle(self, signum, frame):
        self.requested = True
        print("\nPausa solicitada: aguardando a fronteira segura da atualização para salvar a retomada.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Treino corretivo V25: mesmas perguntas, GPU e retomada.")
    parser.add_argument("--config", type=Path, default=PACKAGE / "config_v25.json")
    parser.add_argument("--selection", type=Path, default=PACKAGE.parent / V24_NAME / "execucoes" / CAMPAIGN / "SELECAO_V24.json")
    parser.add_argument("--verify-only", action="store_true", help="Verifica código/dados/configuração, sem Torch, modelo, GPU ou pesos locais")
    parser.add_argument("--continuar", action="store_true", help="Após limite, concede outro bloco; nunca reinicia uma meta já atingida")
    args = parser.parse_args(argv)
    try:
        checked = verify_files(PACKAGE, args.config)
        if args.verify_only:
            print("VERIFICACAO_CONCLUIDA: 60 perguntas de treino repetido + 48 de monitor, alvos/oráculo/dependências conferidos.")
            print("Nenhum modelo, Torch, treinamento, inferência ou teste final foi executado.")
            print("Assinatura: " + checked["signature"])
            return 0
        with ProcessLock(PACKAGE / "execucoes/TREINO_V25.lock"):
            run, origin = run_directory(PACKAGE, checked, args.selection)
            record = CheckpointJournal(run).record()
            if record:
                status = record["summary"]["status"]
                if status == "META_ATINGIDA" or status in {"LIMITE_RODADAS", "LIMITE_TEMPO"} and not args.continuar:
                    # Um crash pode ocorrer entre commit terminal e publicação dos arquivos legíveis.
                    # O recibo confirmado basta para reconstruí-los, sem recarregar a GPU.
                    best = record["summary"].get("best")
                    if best and digest(best["snapshot"]["path"]) != best["snapshot"]["sha256"]:
                        raise ValueError("Pesos do melhor checkpoint foram alterados")
                    publish(run, record["summary"])
                    print(f"{status}: {run / 'RELATORIO.html'}")
                    return 0
                print(f"Retomada do último estado confirmado: update {record['summary']['global_step']}. Atualizações posteriores a esse commit podem ser repetidas.", flush=True)
            data = tuple(read_jsonl(run / "dados" / name) for name in DATA_FILES)
            # O import abaixo só ocorre ao executar treino solicitado, depois de verificar os arquivos.
            from .backend import GPUBackend
            backend = GPUBackend(Path(origin["path"]), checked["v23"], checked["config"])
            environment = backend.prepare(data[0], data[1])
            environment["python"] = sys.version
            environment_path = run / "AMBIENTE_GPU.json"
            if environment_path.is_file() and read_json(environment_path) != environment:
                raise ValueError("Ambiente GPU mudou; não misturar resultados na retomada desta campanha")
            if not environment_path.is_file():
                atomic_json(environment_path, environment)
            scorer = load_module(checked["diagnostic"] / "avaliacao.py", "scorer")
            flag = StopFlag()
            previous = signal.signal(signal.SIGINT, flag.handle)
            try:
                print("Treino corretivo V25 | 14.067.712 parâmetros | FP32 | GPU " + environment["gpu"], flush=True)
                print("As mesmas 60 perguntas agora são TREINO_PRATICADO. O monitor de 48 casos não escolhe pesos nem metas.", flush=True)
                result = train_loop(run, checked["config"], data, backend, scorer, checked["signature"], origin,
                                    continue_budget=args.continuar, stop_requested=flag)
            finally:
                signal.signal(signal.SIGINT, previous)
            if digest(origin["path"]) != BASELINE_SHA256:
                raise ValueError("A cópia de origem foi alterada")
            print(f"\n{result['status']}: {run / 'RELATORIO.html'}", flush=True)
            print("Melhor checkpoint: " + str(run / "SELECAO_V25.json"), flush=True)
            return 0
    except KeyboardInterrupt:
        print("\nInterrupção recebida. O mesmo comando restaura o último checkpoint confirmado.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nERRO: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
