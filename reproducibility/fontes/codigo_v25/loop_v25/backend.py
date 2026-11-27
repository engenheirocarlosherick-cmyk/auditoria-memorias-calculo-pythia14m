"""Única fronteira que carrega Torch, exclusivamente durante treino GPU solicitado."""
from __future__ import annotations

import math
from pathlib import Path
import random

from .common import PROMPT_FORMAT, load_module


def explanation_prompt(row):
    raw = row["prompt"]
    if row["bloco"] == "auditoria":
        raw = raw.split("\nAudite os dados, as hipóteses e todos os passos.", 1)[0]
    else:
        raw = raw.split(" Responda somente", 1)[0]
    return raw + ("\nAtividade de ensino: explique a solução correta deste exercício. "
                  "Ao final, apresente a resposta correta depois de 'Resposta correta:'.")


def encode_training_row(runtime, row, kind):
    if kind == "exact":
        prompt, target = row["prompt"], row["target"]
    elif kind == "explanation":
        prompt = explanation_prompt(row)
        target = row["explicacao"] + "\nResposta correta: " + row["target"]
    else:
        raise ValueError("Tipo de ensino desconhecido")
    prefix = runtime.encode(PROMPT_FORMAT.format(prompt=prompt))
    answer = runtime.encode(" " + target)
    if not prefix or not answer:
        raise ValueError("Prompt ou resposta vazia")
    if any(token in {runtime.eos_id, runtime.pad_id} for token in prefix + answer):
        raise ValueError("Token reservado de EOS/padding no conteúdo: " + row["id"])
    ids = prefix + answer + [runtime.eos_id]
    if len(ids) > runtime.max_context:
        raise ValueError("Exemplo excede contexto; nenhum truncamento: " + row["id"])
    return {"id": row["id"], "kind": kind, "input_ids": ids, "answer_start": len(prefix)}


class GPUBackend:
    def __init__(self, checkpoint, v23, config):
        module = load_module(Path(v23) / "v23/runtime.py", "runtime")
        self.runtime = module.Runtime(checkpoint, Path(v23) / "runtime", "cuda",
                                      projection_chunk=config["projection_chunk"], generation_batch_size=1)
        self.runtime.precision = "fp32"
        self.torch = self.runtime.torch
        self.config = config
        self.optimizer = self.torch.optim.AdamW(self.runtime.model.parameters(),
                                                lr=config["learning_rate"], weight_decay=config["weight_decay"])
        random.seed(config["seed"])
        self.torch.manual_seed(config["seed"])
        self.torch.cuda.manual_seed_all(config["seed"])
        self.samples = {}

    def prepare(self, rows, transfer):
        for row in rows:
            for kind in ("exact", "explanation"):
                self.samples[row["id"], kind] = encode_training_row(self.runtime, row, kind)
        lengths = [len(self.runtime.encode(PROMPT_FORMAT.format(prompt=row["prompt"]))) for row in rows + transfer]
        if max(lengths) + self.config["max_new_tokens"] > self.runtime.max_context:
            raise ValueError("Orçamento de geração excede contexto; nenhum truncamento permitido")
        return {"gpu": self.torch.cuda.get_device_name(0), "torch": self.torch.__version__,
                "cuda": self.torch.version.cuda, "parameters": self.runtime.nparams,
                "precision_training": "fp32", "precision_generation": "fp32", "generation_batch_size": 1,
                "max_context": self.runtime.max_context, "max_prompt_tokens": max(lengths),
                "max_training_tokens": max(len(row["input_ids"]) for row in self.samples.values()),
                "optimizer": "AdamW", "objective": "média por exemplo da CE dos tokens da resposta e EOS; prompt/padding excluídos"}

    def update(self, items, lr):
        rows = [self.samples[item["id"], item["kind"]] for item in items]
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        loss, target_tokens = 0.0, 0
        try:
            for start in range(0, len(rows), self.config["microbatch_size"]):
                micro = rows[start:start + self.config["microbatch_size"]]
                part = self.runtime.backward_batch(micro, loss_scale=len(micro) / len(rows))
                value = float(part["loss"])
                if not math.isfinite(value):
                    raise FloatingPointError("Loss não finita; update recusado")
                loss += value * len(micro) / len(rows)
                target_tokens += int(part["n_supervised"])
            norm = self.torch.nn.utils.clip_grad_norm_(self.runtime.model.parameters(), self.config["grad_clip"])
            if not bool(self.torch.isfinite(norm)):
                raise FloatingPointError("Gradiente não finito; update recusado")
            self.optimizer.step()
        except BaseException:
            self.optimizer.zero_grad(set_to_none=True)
            raise
        return {"loss": loss, "gradient_norm": float(norm), "examples": len(rows),
                "target_tokens": target_tokens, "sequence_tokens": sum(len(row["input_ids"]) for row in rows)}

    def generate(self, prompt, max_new_tokens):
        text = self.runtime.generate([prompt], max_new_tokens=max_new_tokens)[0]
        return text, self.runtime.last_generation_metadata[0]

    def nll(self, rows):
        values = self.runtime.nll([self.samples[row["id"], "exact"] for row in rows], batch_size=1)
        result = float(values["example_nll"])
        if not math.isfinite(result):
            raise FloatingPointError("NLL não finita na avaliação do treino")
        return result

    def export(self, path):
        return self.runtime.save_weights(path)

    def save(self, path, state):
        return self.runtime.save_training_state(path, self.optimizer, state, overwrite=True)

    def restore(self, path, expected):
        return self.runtime.load_training_state(path, self.optimizer, expected_sha256=expected)

    def capture_rng(self):
        return {"python": random.getstate(), "torch": self.torch.get_rng_state(),
                "cuda": self.torch.cuda.get_rng_state_all()}

    def restore_rng(self, state):
        random.setstate(state["python"])
        self.torch.set_rng_state(state["torch"])
        self.torch.cuda.set_rng_state_all(state["cuda"])
