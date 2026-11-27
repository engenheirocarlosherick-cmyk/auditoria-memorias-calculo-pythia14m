"""I/O atômico, contratos e retomada local sem importação de Torch."""
from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import uuid

BASELINE_SHA256 = "3d1f66685a551abdbd08a2c015ac036f73c465dcdd5f1e96f1df48047950698b"
ANCESTOR_SHA256 = "b8899ff810d985b8b22c5ed5e6d7e03000bcad49b9de7539b7879c27b7922f40"
V24_SIGNATURE = "2f7129ce73b75961ae95f43d403789fe0ff9668efd84a36c055797b533e5f2d3"
V23_CODE_SHA256 = "a72e3f5462e6cceb4ccc9539fc74bfdebb368799b20ad770f43c69800d4bb622"
SCORER_SHA256 = "6bdde5435d2bc7241d211d6cc045d9aa78c83a95dddffa910f439f72cf3cc624"
CAMPAIGN = "V24_20261112T113931_1fe50c"
V23_NAME = "21_FISICA_E_ESTRUTURAS_GPU_V23"
V24_NAME = "23_TREINO_CORRETIVO_TRANSPORTES_V24"
DIAGNOSTIC_NAME = "22_AVALIACAO_TRANSPORTES_ESTRUTURAS"
PROMPT_FORMAT = "Pergunta: {prompt}\nResposta:"
DATA_FILES = ("treino_repeticao.jsonl", "transferencia_perguntas.jsonl", "transferencia_gabaritos.jsonl")
DEFAULT_CONFIG = {
    "schema": "refino-grupos-v25-1", "seed": 1427, "max_rounds": 40,
    "max_hours": 6.0, "epochs_per_round": 2, "effective_batch_size": 3,
    "microbatch_size": 1, "learning_rate": 0.00001, "min_learning_rate": 0.000002,
    "lr_factor": 0.5, "patience_rounds": 4, "weight_decay": 0.01,
    "grad_clip": 1.0, "goal_consecutive_rounds": 3, "reinforce_group_copies": 2,
    "group_release_rounds": 3,
    "explanation_copies": 1, "checkpoint_every_updates": 20,
    "max_new_tokens": 192, "projection_chunk": 128, "precision": "fp32",
}


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def atomic_jsonl(path, values):
    atomic_bytes(path, "".join(json.dumps(v, ensure_ascii=False, allow_nan=False) + "\n" for v in values).encode("utf-8"))


def append_record(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        stream.write((json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def load_module(path, label):
    path = Path(path).resolve()
    name = "_v25_" + label + "_" + digest(path)[:12]
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_config(config):
    if set(config) != set(DEFAULT_CONFIG):
        raise ValueError("Configuração V25 contém campos ausentes ou desconhecidos: " +
                         str(set(config).symmetric_difference(DEFAULT_CONFIG)))
    if config["schema"] != DEFAULT_CONFIG["schema"] or config["precision"] != "fp32":
        raise ValueError("Schema V25 e precisão FP32 devem permanecer explícitos")
    integer_keys = ("seed", "max_rounds", "epochs_per_round", "effective_batch_size", "microbatch_size",
                    "patience_rounds", "goal_consecutive_rounds", "group_release_rounds", "checkpoint_every_updates", "max_new_tokens", "projection_chunk")
    for key in integer_keys:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError("Inteiro positivo esperado: " + key)
    for key in ("reinforce_group_copies", "explanation_copies"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError("Inteiro não negativo esperado: " + key)
    for key in ("max_hours", "learning_rate", "min_learning_rate", "lr_factor", "weight_decay", "grad_clip"):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError("Número finito não negativo esperado: " + key)
    if (config["max_hours"] <= 0 or not 0 < config["min_learning_rate"] <= config["learning_rate"]
            or not 0 < config["lr_factor"] < 1 or config["grad_clip"] <= 0
            or config["microbatch_size"] > config["effective_batch_size"]):
        raise ValueError("Limites, taxa de aprendizado, redução ou batches inválidos")
    if config["effective_batch_size"] != 3 or config["microbatch_size"] != 1:
        raise ValueError("V25 exige batch efetivo 3 e microbatch 1, sem dividir o grupo entre updates")
    return config


class ProcessLock(AbstractContextManager):
    """Bloqueio do SO: liberado após encerramento, sem stale lock por arquivo."""
    def __init__(self, path):
        self.path, self.stream = Path(path), None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        self.stream.seek(0, os.SEEK_END)
        if not self.stream.tell():
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            self.stream = None
            raise RuntimeError("Já existe um treino V25 ativo nesta pasta") from exc
        return self

    def __exit__(self, *args):
        if self.stream is not None:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()
        return False


def public_state(state):
    return {k: v for k, v in state.items() if k not in {"rng", "plan"}}


class CheckpointJournal:
    """Dois slots: o ponteiro só muda depois de modelo/Adam/RNG/cursor duráveis."""
    def __init__(self, run):
        self.run = Path(run)
        self.pointer = self.run / "RETOMADA.json"

    def record(self):
        if not self.pointer.is_file():
            return None
        receipt = read_json(self.pointer)
        path = (self.run / receipt["relative_path"]).resolve()
        if not path.is_relative_to(self.run.resolve()) or receipt.get("slot") not in (0, 1):
            raise ValueError("Ponteiro de retomada inválido")
        if digest(path) != receipt["sha256"]:
            raise ValueError("Checkpoint confirmado foi alterado; retomada recusada")
        return {**receipt, "path": str(path)}

    def commit(self, backend, state):
        previous = self.record()
        slot = 1 - previous["slot"] if previous else 0
        path = self.run / "estado" / f"slot_{slot}.pt"
        state["rng"] = backend.capture_rng()
        written = backend.save(path, state)
        if digest(path) != written["sha256"]:
            raise ValueError("Falha na conferência do checkpoint recém-gravado")
        receipt = {"slot": slot, "relative_path": path.relative_to(self.run).as_posix(),
                   "sha256": written["sha256"], "committed_at": now(),
                   "summary": public_state(state)}
        atomic_json(self.pointer, receipt)
        return receipt

    def restore(self, backend):
        receipt = self.record()
        if receipt is None:
            raise FileNotFoundError("Nenhum checkpoint confirmado")
        state = backend.restore(Path(receipt["path"]), receipt["sha256"])
        if public_state(state) != receipt["summary"]:
            raise ValueError("Estado interno difere do recibo de confirmação")
        backend.restore_rng(state["rng"])
        return state
