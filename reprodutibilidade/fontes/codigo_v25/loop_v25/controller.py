"""Refino equilibrado: variantes da mesma memória no mesmo update."""
from __future__ import annotations

import random


def initial_state(signature, config):
    return {"signature": signature, "status": "EM_EXECUCAO", "phase": "evaluate",
            "round": 0, "completed_rounds": 0, "global_step": 0, "cursor": 0,
            "plan": [], "elapsed_seconds": 0.0, "block": 1,
            "block_end_round": config["max_rounds"], "block_start_elapsed": 0.0,
            "lr": config["learning_rate"], "perfect_streak": 0,
            "last_counted_step": 0, "stagnant_rounds": 0, "semantic_best": None,
            "best": None, "last_practice": None, "last_transfer": None,
            "wrong_ids": [], "hard_groups": {}, "history": [], "examples_seen": 0,
            "target_tokens": 0, "sequence_tokens": 0,
            "pending_snapshot": None, "last_loss": None}


def teaching_groups(rows):
    """Auditorias: três classes da mesma raiz; conceitos: blocos fixos de três."""
    ids = [row["id"] for row in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError("IDs de treino vazios ou duplicados")
    groups, concepts = {}, []
    for row in rows:
        if row["bloco"] == "auditoria":
            groups.setdefault(row["group_id"], []).append(row)
        elif row["bloco"] == "conceitos":
            concepts.append(row)
        else:
            raise ValueError("Bloco fora do treino praticado")
    for key, values in groups.items():
        if len(values) != 3 or {v["gold"]["status"] for v in values} != {
                "consistente", "inconsistente", "indeterminado"}:
            raise ValueError("Grupo de auditoria deve conter exatamente as três classes: " + key)
        values.sort(key=lambda row: row["id"])
    concepts.sort(key=lambda row: row["id"])
    if len(concepts) % 3:
        raise ValueError("Conceitos devem formar blocos completos de três")
    for offset in range(0, len(concepts), 3):
        key = f"conceitos:{offset // 3:03d}"
        if key in groups:
            raise ValueError("Identificador de grupo colide com bloco conceitual")
        groups[key] = concepts[offset:offset + 3]
    return dict(sorted(groups.items()))


def _wrong_groups(groups, wrong_ids):
    membership = {row["id"]: key for key, values in groups.items() for row in values}
    wrong = set(wrong_ids)
    if wrong - membership.keys():
        raise ValueError("ID de erro fora do conjunto de treino")
    return {membership[item] for item in wrong}


def validate_plan(plan, batch_size=3):
    """Cada fatia entregue ao otimizador é um bloco inteiro e equilibrado."""
    if batch_size != 3 or not plan or len(plan) % 3:
        raise ValueError("O plano V25 exige batches completos de três")
    for start in range(0, len(plan), 3):
        batch = plan[start:start + 3]
        if (len({x["id"] for x in batch}) != 3
                or len({x["group_id"] for x in batch}) != 1
                or len({x["batch_id"] for x in batch}) != 1
                or len({x["kind"] for x in batch}) != 1
                or len({x["epoch"] for x in batch}) != 1):
            raise ValueError("Um grupo foi dividido ou misturado no plano de treino")
    return plan


def build_plan(rows, wrong_ids, round_number, config, hard_groups=None):
    """Embaralha blocos e sua ordem interna sem espalhar variantes por updates."""
    if config["effective_batch_size"] != 3:
        raise ValueError("Batch efetivo V25 deve ser três")
    groups = teaching_groups(rows)
    difficult = set(hard_groups or {}) | _wrong_groups(groups, wrong_ids)
    if difficult - groups.keys():
        raise ValueError("Grupo difícil fora dos dados de treino")
    rng = random.Random(config["seed"] + round_number * 1009)
    plan, serial = [], 0
    for epoch in range(config["epochs_per_round"]):
        blocks = []
        for key, values in groups.items():
            exact_copies = 1 + (config["reinforce_group_copies"] if key in difficult else 0)
            kinds = ["exact"] * exact_copies
            if round_number == 1 or key in difficult:
                kinds.extend(["explanation"] * config["explanation_copies"])
            for kind in kinds:
                serial += 1
                block = [{"id": row["id"], "kind": kind, "epoch": epoch,
                          "group_id": key, "batch_id": serial} for row in values]
                rng.shuffle(block)
                blocks.append(block)
        rng.shuffle(blocks)
        for block in blocks:
            plan.extend(block)
    return validate_plan(plan, config["effective_batch_size"])


def metric_rank(summary):
    """Somente treino praticado. Monitor de transferência não é argumento."""
    nll = summary.get("nll")
    return (summary["complete"], summary["audit_complete"], summary["concept_complete"],
            summary["facets_correct"], summary["format_valid"],
            -nll if nll is not None else float("-inf"))


def update_after_evaluation(state, practice, snapshot, config, rows):
    """Grupos errados permanecem reforçados até três confirmações com treino."""
    groups = teaching_groups(rows)
    wrong_groups = _wrong_groups(groups, practice["wrong_ids"])
    fresh = state["round"] > 0 and state["global_step"] > state["last_counted_step"]
    active = state["hard_groups"]
    if set(active) - groups.keys():
        raise ValueError("Retomada contém grupo difícil desconhecido")
    added, released = [], []
    for key in sorted(wrong_groups):
        if key not in active:
            active[key] = {"introduced_round": state["round"], "success_streak": 0,
                           "last_error_round": state["round"]}
            added.append(key)
        active[key]["success_streak"] = 0
        active[key]["last_error_round"] = state["round"]
    if fresh:
        for key in sorted(set(active) - wrong_groups):
            active[key]["success_streak"] += 1
            if active[key]["success_streak"] >= config["group_release_rounds"]:
                released.append(key)
        for key in released:
            del active[key]
        perfect = practice["complete"] == practice["n"] and practice["n"] > 0
        state["perfect_streak"] = state["perfect_streak"] + 1 if perfect else 0
        state["last_counted_step"] = state["global_step"]
    rank = metric_rank(practice)
    best = state.get("best")
    selected = best is None or rank > metric_rank(best["practice"])
    if selected:
        state["best"] = {"round": state["round"], "global_step": state["global_step"],
                         "snapshot": snapshot, "practice": practice}
    semantic = list(rank[:-1])
    if state["semantic_best"] is None or semantic > state["semantic_best"]:
        state["semantic_best"], state["stagnant_rounds"] = semantic, 0
    elif fresh:
        state["stagnant_rounds"] += 1
    old_lr = state["lr"]
    if fresh and state["stagnant_rounds"] >= config["patience_rounds"]:
        state["lr"] = max(config["min_learning_rate"], state["lr"] * config["lr_factor"])
        state["stagnant_rounds"] = 0
    state["last_practice"] = practice
    state["wrong_ids"] = list(practice["wrong_ids"])
    state["completed_rounds"] = state["round"]
    reached = fresh and state["perfect_streak"] >= config["goal_consecutive_rounds"]
    return {"selected": selected, "goal_reached": reached, "lr_reduced": state["lr"] < old_lr,
            "fresh_training_evaluation": fresh, "hard_groups_added": added,
            "hard_groups_released": released, "hard_groups_active": sorted(active)}


def extend_budget(state, config):
    if state["status"] not in {"LIMITE_RODADAS", "LIMITE_TEMPO"}:
        return False
    state["block"] += 1
    state["block_end_round"] = state["completed_rounds"] + config["max_rounds"]
    state["block_start_elapsed"] = state["elapsed_seconds"]
    state["status"] = "EM_EXECUCAO"
    return True
