"""Controlador de ciclos; o backend real ou falso é injetado explicitamente."""
from __future__ import annotations

import math
from pathlib import Path
import time
import uuid

from .common import (CheckpointJournal, PROMPT_FORMAT, append_record, atomic_bytes, atomic_json,
                     atomic_jsonl, canonical_hash, digest, now, read_json, read_jsonl)
from .controller import build_plan, extend_budget, initial_state, update_after_evaluation, validate_plan
from .reporting import publish


class PauseRequested(Exception):
    pass


def question_only(row):
    keys = ("id", "group_id", "bloco", "familia", "n_passos", "n_dados", "prompt",
            "n_operacoes", "target_kind", "cenario")
    return {key: row[key] for key in keys if key in row}


def summarized(scores, nll=None):
    concepts = [r for r in scores if r["bloco"] == "conceitos"]
    audits = [r for r in scores if r["bloco"] == "auditoria"]
    return {"n": len(scores), "complete": sum(bool(r["complete"]) for r in scores),
            "concept_n": len(concepts), "concept_complete": sum(bool(r["complete"]) for r in concepts),
            "audit_n": len(audits), "audit_complete": sum(bool(r["complete"]) for r in audits),
            "format_valid": sum(bool(r["format_valid"]) for r in audits),
            "status_correct": sum(bool(r["facets"]["status"]) for r in audits),
            "facets_correct": sum(sum(bool(x) for x in r["facets"].values()) for r in scores),
            "wrong_ids": [r["id"] for r in scores if not r["complete"]], "nll": nll}


def committed_answers(path, questions, signature, snapshot):
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        boundary = raw.rfind(b"\n") + 1
        atomic_bytes(path.with_name(path.name + ".cauda_" + uuid.uuid4().hex + ".bin"), raw[boundary:])
        with path.open("rb+") as stream:
            stream.truncate(boundary)
            stream.flush()
            import os
            os.fsync(stream.fileno())
        raw = raw[:boundary]
    records = [__import__("json").loads(line) for line in raw.splitlines() if line.strip()]
    if len(records) > len(questions):
        raise ValueError("Respostas excedem as perguntas")
    for question, answer in zip(questions, records):
        if (answer.get("id") != question["id"] or answer.get("signature") != signature
                or answer.get("checkpoint_sha256") != snapshot["sha256"]
                or answer.get("prompt_sha256") != canonical_hash(PROMPT_FORMAT.format(prompt=question["prompt"]))
                or not isinstance(answer.get("generated"), str)):
            raise ValueError("Respostas não correspondem ao prefixo congelado desta avaliação")
    return records


def evaluate_set(backend, scorer, questions, golds, directory, name, signature, snapshot,
                 config, stop_requested=lambda: False):
    """Só prompts chegam à geração; a correção ocorre após todas as saídas gravadas."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    raw_path = directory / f"{name}_RESPOSTAS_BRUTAS.jsonl"
    answers = committed_answers(raw_path, questions, signature, snapshot)
    for index in range(len(answers), len(questions)):
        if stop_requested():
            raise PauseRequested("Pausa solicitada durante avaliação")
        question = questions[index]
        prompt = PROMPT_FORMAT.format(prompt=question["prompt"])
        generated, generation = backend.generate(prompt, config["max_new_tokens"])
        record = {"id": question["id"], "group_id": question["group_id"], "prompt": prompt,
                  "prompt_sha256": canonical_hash(prompt), "generated": generated, "generation": generation,
                  "signature": signature, "checkpoint_sha256": snapshot["sha256"], "at": now()}
        append_record(raw_path, record)
        answers.append(record)
    gold_by_id = {r["id"]: r for r in golds}
    scores = [scorer.score(q, answer["generated"], gold_by_id[q["id"]]) for q, answer in zip(questions, answers)]
    metrics = scorer.aggregate(scores)
    metrics["finalidade"] = "TREINO_PRATICADO" if name == "PRATICADAS" else "MONITOR_TRANSFERENCIA_DESENVOLVIMENTO"
    metrics["nota_escopo"] = ("Gabaritos usados em otimização; desempenho sobre as mesmas perguntas repetidas."
                              if name == "PRATICADAS" else
                              "Casos novos observados, sem otimização nem seleção/parada por seus resultados; não é teste final.")
    atomic_jsonl(directory / f"{name}_CORRECAO.jsonl", scores)
    atomic_json(directory / f"{name}_METRICAS.json", metrics)
    return scores, answers


def train_loop(run, config, data, backend, scorer, signature, origin,
               continue_budget=False, stop_requested=lambda: False, clock=time.monotonic):
    """Executa ciclos com retomada em fronteiras confirmadas, sem executar em import."""
    run = Path(run)
    journal = CheckpointJournal(run)
    train_rows, transfer, transfer_golds = data
    train_questions = [question_only(row) for row in train_rows]
    train_golds = [row["gold"] for row in train_rows]
    state = journal.restore(backend) if journal.pointer.is_file() else initial_state(signature, config)
    if state["signature"] != signature:
        raise ValueError("Código/configuração/dados mudaram; retomada recusada")
    if state.get("best"):
        best_snapshot = state["best"]["snapshot"]
        if digest(best_snapshot["path"]) != best_snapshot["sha256"]:
            raise ValueError("Melhor checkpoint confirmado foi alterado")
    if state["status"] == "META_ATINGIDA":
        return publish(run, state)
    if state["status"] in {"LIMITE_RODADAS", "LIMITE_TEMPO"}:
        if not continue_budget:
            return publish(run, state)
        extend_budget(state, config)
        print(f"Continuando do estado mais recente: bloco {state['block']}, limite até rodada {state['block_end_round']}.", flush=True)
    state["status"] = "EM_EXECUCAO"
    tick = clock()

    def account_time():
        nonlocal tick
        moment = clock()
        state["elapsed_seconds"] += max(0.0, moment - tick)
        tick = moment

    def checkpoint():
        account_time()
        journal.commit(backend, state)
        publish(run, state)

    def limited():
        account_time()
        return state["elapsed_seconds"] - state["block_start_elapsed"] >= config["max_hours"] * 3600

    if not journal.pointer.is_file():
        checkpoint()
    try:
        while True:
            if stop_requested():
                state["status"] = "PAUSADO"
                checkpoint()
                break
            if limited():
                state["status"] = "LIMITE_TEMPO"
                checkpoint()
                break
            if state["phase"] == "prepare":
                if state["completed_rounds"] >= state["block_end_round"]:
                    state["status"] = "LIMITE_RODADAS"
                    checkpoint()
                    break
                state["round"] = state["completed_rounds"] + 1
                state["plan"] = build_plan(train_rows, state["wrong_ids"], state["round"], config, state["hard_groups"])
                state["cursor"], state["phase"], state["pending_snapshot"] = 0, "training", None
                teaching_dir = run / "avaliacoes" / f"rodada_{state['round']:04d}"
                atomic_jsonl(teaching_dir / "PLANO_ENSINO.jsonl", state["plan"])
                atomic_json(teaching_dir / "ENSINO_PLANEJADO.json", {
                    "round": state["round"], "wrong_ids_before_round": state["wrong_ids"],
                    "hard_groups_before_round": state["hard_groups"],
                    "optimizer_batches": len(state["plan"]) // 3,
                    "effective_batch_size": 3, "variants_together_in_same_update": True,
                    "exact_target_exposures": sum(item["kind"] == "exact" for item in state["plan"]),
                    "explanation_exposures": sum(item["kind"] == "explanation" for item in state["plan"]),
                    "total_exposures": len(state["plan"]), "unique_practiced_questions": len(train_rows),
                    "epochs": config["epochs_per_round"], "transfer_examples_in_training": 0,
                    "plan_sha256": digest(teaching_dir / "PLANO_ENSINO.jsonl")})
                checkpoint()
                print(f"\nRODADA {state['round']} | {len(state['wrong_ids'])} erros | {len(state['hard_groups'])} grupos em reforço equilibrado | "
                      f"{len(state['plan'])} exemplos com repetições | LR {state['lr']:.2g}", flush=True)
            if state["phase"] == "training":
                validate_plan(state["plan"], config["effective_batch_size"])
                if state["cursor"] % 3:
                    raise ValueError("Cursor de retomada divide um grupo; atualização recusada")
                while state["cursor"] < len(state["plan"]):
                    if stop_requested():
                        state["status"] = "PAUSADO"
                        checkpoint()
                        return publish(run, state)
                    if limited():
                        state["status"] = "LIMITE_TEMPO"
                        checkpoint()
                        return publish(run, state)
                    start = state["cursor"]
                    items = state["plan"][start:start + config["effective_batch_size"]]
                    # Só avançar cursor e contadores depois que o update inteiro terminou.
                    result = backend.update(items, state["lr"])
                    state["cursor"] += len(items)
                    state["global_step"] += 1
                    state["examples_seen"] += result["examples"]
                    state["target_tokens"] += result["target_tokens"]
                    state["sequence_tokens"] += result["sequence_tokens"]
                    state["last_loss"] = result["loss"]
                    if state["global_step"] % config["checkpoint_every_updates"] == 0:
                        checkpoint()
                        print(f"  update {state['global_step']} | exemplos {state['cursor']}/{len(state['plan'])} | loss {result['loss']:.5f}", flush=True)
                state["phase"] = "evaluate"
                checkpoint()
            if state["phase"] == "evaluate":
                if state["pending_snapshot"] is None:
                    if state["round"] == 0:
                        state["pending_snapshot"] = dict(origin)
                    else:
                        path = run / "pesos" / f"rodada_{state['round']:04d}_{uuid.uuid4().hex[:10]}.safetensors"
                        state["pending_snapshot"] = backend.export(path)
                    checkpoint()
                snapshot = state["pending_snapshot"]
                if digest(snapshot["path"]) != snapshot["sha256"]:
                    raise ValueError("Pesos congelados da avaliação foram alterados")
                directory = run / "avaliacoes" / f"rodada_{state['round']:04d}"
                print(f"\nAVALIANDO RODADA {state['round']} | mesmas 60 perguntas + monitor separado", flush=True)
                scores, answers = evaluate_set(backend, scorer, train_questions, train_golds, directory,
                                                "PRATICADAS", signature, snapshot, config, stop_requested)
                practice = summarized(scores, backend.nll(train_rows))
                monitor_scores, _ = evaluate_set(backend, scorer, transfer, transfer_golds, directory,
                                                 "TRANSFERENCIA", signature, snapshot, config, stop_requested)
                monitor = summarized(monitor_scores)
                correction_rows = [{"id": row["id"], "prompt": row["prompt"], "generated": answer["generated"],
                                    "target": row["target"], "explicacao": row["explicacao"],
                                    "complete": scored["complete"], "facets": scored["facets"],
                                    "uso": "TREINO_PRATICADO"}
                                   for row, answer, scored in zip(train_rows, answers, scores)]
                atomic_jsonl(directory / "CORRECOES_DIDATICAS.jsonl", correction_rows)
                decision = update_after_evaluation(state, practice, snapshot, config, train_rows)
                state["last_transfer"] = monitor
                state["history"].append({"round": state["round"], "global_step": state["global_step"],
                                          "practice": practice, "transfer": monitor,
                                          "perfect_streak": state["perfect_streak"], "lr": state["lr"],
                                          "hard_groups": {k: dict(v) for k, v in state["hard_groups"].items()},
                                          "snapshot": snapshot, "decision": decision})
                atomic_json(directory / "PROVENIENCIA.json", {"signature": signature, "snapshot": snapshot,
                            "round": state["round"], "global_step": state["global_step"],
                            "practice": practice, "transfer": monitor, "transfer_used_for_selection": False,
                            "answers_sha256": {name: digest(directory / f"{name}_RESPOSTAS_BRUTAS.jsonl")
                                               for name in ("PRATICADAS", "TRANSFERENCIA")},
                            "completed_at": now()})
                state["phase"], state["plan"], state["cursor"] = "prepare", [], 0
                if decision["goal_reached"]:
                    state["status"] = "META_ATINGIDA"
                checkpoint()
                print(f"RESULTADO {state['round']} | praticadas {practice['complete']}/{practice['n']} | "
                      f"conceitos {practice['concept_complete']}/{practice['concept_n']} | auditorias {practice['audit_complete']}/{practice['audit_n']} | "
                      f"transferência {monitor['complete']}/{monitor['n']} | sequência perfeita {state['perfect_streak']}/{config['goal_consecutive_rounds']}", flush=True)
                for item in [r for r in correction_rows if not r["complete"]][:6]:
                    print(f"  {item['id']} | produzido: {item['generated']!r}\n    correto: {item['target']}\n    ensino: {item['explicacao']}", flush=True)
                if decision["lr_reduced"]:
                    print(f"  Sem avanço semântico na janela; LR reduzido para {state['lr']:.2g}.", flush=True)
                if state["status"] == "META_ATINGIDA":
                    break
    except PauseRequested:
        # Avaliação não modifica pesos. Prefixo bruto preservado para retomada.
        state["status"] = "PAUSADO"
        checkpoint()
    except BaseException as exc:
        # Não salvar um possível update interrompido/NaN/OOM. O recibo anterior continua válido.
        record = journal.record()
        confirmed = record["summary"] if record else {"global_step": 0, "cursor": 0}
        atomic_json(run / "INTERRUPCAO.json", {"at": now(), "status": "PAUSADO_POR_ERRO",
                    "error_type": type(exc).__name__, "error": str(exc),
                    "last_committed_step": confirmed["global_step"],
                    "last_committed_cursor": confirmed["cursor"],
                    "note": "Não foi confirmado o estado potencialmente parcial. O próximo comando restaura o último commit."})
        raise
    return publish(run, state)
