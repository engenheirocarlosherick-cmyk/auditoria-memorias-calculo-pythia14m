"""Correção determinística, sem modelo, de um diagnóstico de desenvolvimento.

Este módulo não abre dados de treino/teste e nunca gera respostas. A correção
recebe apenas as respostas brutas já registradas pelo executor de inferência.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import html
import json
import re
import unicodedata

STATUS = {"consistente", "inconsistente", "indeterminado"}
ERROR_TYPES = {"nenhum", "aritmetica", "sinal", "unidade", "hipotese", "dados_ausentes"}
AUDIT_FIELDS = {"status", "primeiro_passo_inconsistente", "tipo_erro", "valor_corrigido", "unidade"}


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", str(value)).strip().casefold().split())


def normalize_answer(value):
    return normalize(value).rstrip(".!?; ")


def numeric_value(value):
    """Accept bounded decimal/scientific/fraction spellings; never eval()."""
    if value is None or isinstance(value, bool):
        return None
    s = str(value).strip().replace("−", "-").replace(",", ".")
    atom = r"[+-]?\d{1,30}(?:\.\d{1,30})?(?:[eE][+-]?\d{1,2})?"
    try:
        if re.fullmatch(atom, s):
            return Fraction(Decimal(s))
        if re.fullmatch(atom + r"\s*/\s*" + atom, s):
            left, right = s.split("/")
            return Fraction(Decimal(left.strip())) / Fraction(Decimal(right.strip()))
    except (InvalidOperation, ValueError, ZeroDivisionError, OverflowError):
        pass
    return None


def same_number(generated, expected):
    if expected is None:
        return generated is None
    actual, target = numeric_value(generated), numeric_value(expected)
    return actual is not None and target is not None and actual == target


def normalize_unit(value):
    # Prefixos SI são sensíveis à caixa: mPa não é MPa.
    s = "".join(unicodedata.normalize("NFKC", str(value)).strip().split()).replace("**", "^")
    return {"N/mm2": "MPa", "N/mm^2": "MPa", "kN/mm2": "GPa", "kN/mm^2": "GPa",
            "adimensional": "1", "semunidade": "1"}.get(s, s)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Chave JSON duplicada: " + key)
        result[key] = value
    return result


def parse_audit(raw):
    """Separate exact JSON, fenced JSON and a lone status; no substring scoring."""
    text = raw.strip()
    candidate, method = text, "json_exato"
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, flags=re.S | re.I)
    if fence:
        candidate, method = fence.group(1).strip(), "json_em_bloco"
    try:
        value = json.loads(candidate, object_pairs_hook=_unique_object,
                           parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Não finito")))
        if not isinstance(value, dict):
            raise ValueError("Objeto esperado")
    except (ValueError, TypeError, json.JSONDecodeError):
        lone = normalize_answer(text)
        if lone in STATUS:
            return {"status": lone}, False, "status_solitario"
        return {}, False, "nao_interpretavel"
    first = value.get("primeiro_passo_inconsistente")
    valid = (
        method == "json_exato" and set(value) == AUDIT_FIELDS
        and isinstance(value.get("status"), str) and value.get("status") in STATUS
        and isinstance(value.get("tipo_erro"), str) and value.get("tipo_erro") in ERROR_TYPES
        and (first is None or type(first) is int and first >= 1)
        and (value.get("valor_corrigido") is None or isinstance(value.get("valor_corrigido"), str))
        and isinstance(value.get("unidade"), str)
    )
    return value, bool(valid), method


def score(question, raw, gold):
    if question["id"] != gold["id"]:
        raise ValueError("Gabarito de outro caso")
    base = {k: question[k] for k in ("id", "group_id", "bloco", "familia", "n_passos", "n_dados")}
    for optional in ("n_operacoes", "prompt_tokens"):
        if optional in question:
            base[optional] = question[optional]
    if question["bloco"] == "conceitos":
        norm = normalize_unit if question.get("target_kind", gold.get("target_kind")) == "unidade" else normalize_answer
        correct = norm(raw) in {norm(x) for x in gold["expected_answers"]}
        return {**base, "complete": correct, "content_complete": correct,
                "format_valid": None, "parse_method": "resposta_curta",
                "generated_status": None, "expected_status": None,
                "facets": {"resposta": correct}}
    parsed, format_valid, method = parse_audit(raw)
    status = normalize(parsed.get("status", ""))
    status = status if status in STATUS else None
    actual_first = parsed.get("primeiro_passo_inconsistente", "campo_ausente")
    expected_first = gold["primeiro_passo"]
    first_ok = ((actual_first is None and expected_first is None)
                or type(actual_first) is int and actual_first == expected_first)
    facets = {
        "status": status == gold["status"],
        "primeiro_passo": first_ok,
        "tipo_erro": normalize(parsed.get("tipo_erro", "")) == gold["tipo_erro"],
        "valor_corrigido": "valor_corrigido" in parsed and same_number(parsed["valor_corrigido"], gold["valor_corrigido"]),
        "unidade": isinstance(parsed.get("unidade"), str) and normalize_unit(parsed["unidade"]) in
                   {normalize_unit(u) for u in gold.get("unidades_aceitas", [gold["unidade"]])},
    }
    content = all(facets.values())
    return {**base, "complete": bool(format_valid and content), "content_complete": content,
            "format_valid": format_valid, "parse_method": method, "parsed": parsed,
            "generated_status": status, "expected_status": gold["status"], "facets": facets}


def rate(numerator, denominator):
    return {"numerador": numerator, "denominador": denominator,
            "taxa": numerator / denominator if denominator else None}


def summarize_audits(rows):
    n = len(rows)
    buckets = {s: [r for r in rows if r["expected_status"] == s] for s in sorted(STATUS)}
    recalls = {s: rate(sum(r["format_valid"] and r["facets"]["status"] for r in group), len(group))
               for s, group in buckets.items()}
    content_recalls = {s: rate(sum(r["facets"]["status"] for r in group), len(group))
                       for s, group in buckets.items()}
    inc, con, ind = buckets["inconsistente"], buckets["consistente"], buckets["indeterminado"]
    recalls_present = [v["taxa"] for v in recalls.values() if v["taxa"] is not None]
    content_recalls_present = [v["taxa"] for v in content_recalls.values() if v["taxa"] is not None]
    confusion = {s: dict(Counter(r["generated_status"] or "nao_interpretavel" for r in group))
                 for s, group in buckets.items()}
    return {
        "n": n, "grupos_base": len({r["group_id"] for r in rows}),
        "acerto_completo_estrito": rate(sum(r["complete"] for r in rows), n),
        "conteudo_completo_extraivel": rate(sum(r["content_complete"] for r in rows), n),
        "formato_json_valido": rate(sum(r["format_valid"] for r in rows), n),
        "status_estrito": rate(sum(r["format_valid"] and r["facets"]["status"] for r in rows), n),
        "status_extraivel": rate(sum(r["facets"]["status"] for r in rows), n),
        "acuracia_balanceada_status_estrito": sum(recalls_present) / len(recalls_present) if recalls_present else None,
        "acuracia_balanceada_status_extraivel": sum(content_recalls_present) / len(content_recalls_present) if content_recalls_present else None,
        "recall_status_estrito": recalls,
        "recall_status_extraivel": content_recalls,
        "primeiro_erro_todos_inconsistentes": rate(sum(r["format_valid"] and r["facets"]["primeiro_passo"] for r in inc), len(inc)),
        "primeiro_erro_conteudo_extraivel": rate(sum(r["facets"]["primeiro_passo"] for r in inc), len(inc)),
        "detecao_e_localizacao_estrita": rate(sum(r["format_valid"] and r["facets"]["status"] and r["facets"]["primeiro_passo"] for r in inc), len(inc)),
        "detecao_e_localizacao_extraivel": rate(sum(r["facets"]["status"] and r["facets"]["primeiro_passo"] for r in inc), len(inc)),
        "falso_aceite_inconsistentes": rate(sum(r["generated_status"] == "consistente" for r in inc), len(inc)),
        "aceitacao_indevida_indeterminados": rate(sum(r["generated_status"] == "consistente" for r in ind), len(ind)),
        "falso_alarme_consistentes": rate(sum(r["generated_status"] == "inconsistente" for r in con), len(con)),
        "status_nao_interpretavel": rate(sum(r["generated_status"] is None for r in rows), n),
        "confusao_status_extraivel": confusion,
        "nota_falso_aceite": "Inclui status consistente extraível, mesmo sem JSON completo; ausência de status interpretável não demonstra rejeição correta.",
    }


def aggregate(scores):
    concepts = [r for r in scores if r["bloco"] == "conceitos"]
    audits = [r for r in scores if r["bloco"] == "auditoria"]
    result = {
        "schema": "diagnostico-transportes-metricas-v1",
        "finalidade": "diagnostico_de_desenvolvimento",
        "conceitos": {"n": len(concepts), "grupos_base": len({r["group_id"] for r in concepts}),
                      "acerto": rate(sum(r["complete"] for r in concepts), len(concepts))},
        "auditoria": summarize_audits(audits),
        "nota_escopo": "Conceitos e auditoria são relatados separadamente. As etapas efetivamente ensinadas no checkpoint constam da proveniência desta execução.",
        "nota_independencia": "Variantes da mesma memória compartilham group_id. Não são observações independentes.",
        "nota_complexidade": "Número de dados e número de passos podem covariar. As tabelas são descritivas e não isolam efeitos causais.",
    }
    for key in ("familia", "n_passos", "n_dados"):
        groups = defaultdict(list)
        for row in audits:
            groups[str(row[key])].append(row)
        result["auditoria_por_" + key] = {k: summarize_audits(v) for k, v in sorted(groups.items())}
    if audits and all("n_operacoes" in row for row in audits):
        groups = defaultdict(list)
        for row in audits:
            groups[str(row["n_operacoes"])].append(row)
        result["auditoria_por_n_operacoes"] = {k: summarize_audits(v) for k, v in sorted(groups.items())}
    return result


def render_html(metadata, questions, answers, golds, scores, metrics):
    esc = lambda value: html.escape(str(value), quote=True)
    def percent(value):
        return "—" if value is None else f"{100 * value:.1f}%".replace(".", ",")
    def ratio(value):
        return f'{percent(value["taxa"])} ({value["numerador"]}/{value["denominador"]})'
    def metrics_table(title, groups):
        rows = []
        for key, m in sorted(groups.items(), key=lambda pair: (0, int(pair[0])) if pair[0].isdigit() else (1, pair[0])):
            rows.append(f'<tr><td>{esc(key)}</td><td>{m["n"]}</td><td>{m["grupos_base"]}</td>'
                        f'<td>{ratio(m["acerto_completo_estrito"])}</td>'
                        f'<td>{percent(m["acuracia_balanceada_status_estrito"])}</td>'
                        f'<td>{ratio(m["detecao_e_localizacao_estrita"])}</td>'
                        f'<td>{ratio(m["falso_aceite_inconsistentes"])}</td></tr>')
        return f'<h2>{esc(title)}</h2><div class="scroll"><table><thead><tr><th>Grupo</th><th>Respostas</th><th>Memórias-base</th><th>Auditoria completa</th><th>Status balanceado</th><th>Detecta e localiza</th><th>Falso aceite</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>'
    question_map = {q["id"]: q for q in questions}
    answer_map = {r["id"]: r for r in answers}
    gold_map = {g["id"]: g for g in golds}
    audit = metrics["auditoria"]
    trained = metadata.get("selected_trained_stages", [])
    trained_note = "Etapas registradas como treinadas no checkpoint: " + (", ".join(trained) if trained else "não informadas") + ". "
    if trained and not any(stage.endswith("_auditoria") for stage in trained):
        trained_note += "Não há etapa de treinamento de auditoria registrada nesta seleção. "
    cards = [
        ("Conceitos", ratio(metrics["conceitos"]["acerto"])),
        ("Auditoria completa", ratio(audit["acerto_completo_estrito"])),
        ("Detecta e localiza", ratio(audit["detecao_e_localizacao_estrita"])),
        ("Falso aceite", ratio(audit["falso_aceite_inconsistentes"])),
        ("Formato JSON válido", ratio(audit["formato_json_valido"])),
        ("Status não interpretável", ratio(audit["status_nao_interpretavel"])),
    ]
    cards_html = '<div class="cards">' + "".join(f'<div class="card"><span>{esc(title)}</span><strong>{esc(value)}</strong></div>' for title, value in cards) + '</div>'
    sections = []
    for score_row in scores:
        qid = score_row["id"]
        q, a, g = question_map[qid], answer_map[qid], gold_map[qid]
        state = "Correta" if score_row["complete"] else "Revisar"
        if q["bloco"] == "conceitos":
            expected = " / ".join(g["expected_answers"])
        else:
            first = g["primeiro_passo"] if g["primeiro_passo"] is not None else "nenhum"
            correction = g["valor_corrigido"] if g["valor_corrigido"] is not None else "não calculável"
            expected = f'{g["status"]}; primeiro erro: {first}; tipo: {g["tipo_erro"]}; resultado correto: {correction} {g["unidade"]}'
        dimensions = f'{q["n_passos"]} passos · {q["n_dados"]} dados'
        if "n_operacoes" in q:
            dimensions += f' · {q["n_operacoes"]} operações'
        dimensions += f' · {a.get("prompt_tokens", "—")} tokens de entrada'
        sections.append(
            f'<article><h3>{esc(qid)} · {esc(q["bloco"])} <span class="badge">{state}</span></h3>'
            f'<p>{esc(q["cenario"])}<br>{esc(dimensions)}</p>'
            f'<details><summary>Pergunta completa enviada</summary><pre>{esc(q["prompt"])}</pre></details>'
            f'<p><b>Resposta bruta do Pythia</b></p><pre class="answer">{esc(a["generated"]) or "(resposta vazia)"}</pre>'
            f'<p><b>Referência:</b> {esc(expected)}</p>'
            f'<details><summary>Gabarito explicado e correção por campo</summary><pre>{esc(json.dumps(g, ensure_ascii=False, indent=2))}</pre>'
            f'<pre>{esc(json.dumps(score_row, ensure_ascii=False, indent=2))}</pre></details></article>')
    return '''<!doctype html><html lang="pt-BR"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Diagnóstico · estruturas aplicadas a transportes</title>
<style>body{font:17px/1.6 system-ui,sans-serif;max-width:1180px;margin:40px auto;padding:0 22px;color:#172638;background:#f5f6f8}h1{line-height:1.2}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#fff;padding:16px;border:1px solid #d5dbe2;font-size:14px}details{margin:14px 0}summary{cursor:pointer;font-weight:700}.nota{background:#fff8df;padding:18px;border-left:4px solid #ad8422}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:24px 0}.card,article{background:#fff;border:1px solid #d5dbe2;padding:20px;margin-bottom:14px}.card span{display:block;color:#546173}.card strong{display:block;font-size:25px;margin-top:5px}.badge{font-size:14px;background:#edf1f6;border-radius:20px;padding:4px 12px;float:right}.scroll{overflow:auto}table{border-collapse:collapse;background:#fff;width:100%;font-size:15px}td,th{padding:12px;text-align:left;border-bottom:1px solid #d5dbe2;vertical-align:top}th{background:#e8edf3}article h3{margin-top:0}.answer{border-left:4px solid #245c71;background:#f8fbfc}a{color:#17577c}</style>
<h1>Estruturas aplicadas à Engenharia de Transportes</h1>
<p>Diagnóstico do modelo atual · perguntas e respostas preservadas</p>
<div class="nota">Esta avaliação é de desenvolvimento. A problemática de pesquisa permanece a auditoria de memórias de cálculo técnico-científicas. ''' + esc(trained_note) + '''Os resultados abaixo não representam avaliação final independente.</div>
<h2>Resultado desta execução</h2><p>''' + esc(f'Checkpoint {metadata.get("checkpoint_sha256", "")} · rodada selecionada {metadata.get("selected_best_round", "—")}') + '''</p>''' + cards_html + '''
<p>Os denominadores incluem respostas inválidas. Acerto estrito exige formato e conteúdo corretos. Falso aceite deve ser interpretado junto à taxa de respostas não interpretáveis.</p>
<p>Status balanceado: <b>''' + percent(audit["acuracia_balanceada_status_estrito"]) + '''</b> com formato exigido; <b>''' + percent(audit["acuracia_balanceada_status_extraivel"]) + '''</b> considerando o status extraível. Conceitos e auditoria permanecem separados.</p>''' + metrics_table("Auditoria por família", metrics["auditoria_por_familia"]) + metrics_table("Auditoria por número de passos", metrics["auditoria_por_n_passos"]) + '''
<p>As variantes de cada memória compartilham dados-base. Número de passos, dados e operações podem variar juntos; estas comparações são descritivas.</p>
<h2>Perguntas, respostas e correção</h2>''' + "\n".join(sections) + '''
<details><summary>Proveniência e métricas completas</summary><h3>Origem e protocolo</h3><pre>''' + esc(json.dumps(metadata, ensure_ascii=False, indent=2)) + '''</pre><h3>Métricas detalhadas</h3><pre>''' + esc(json.dumps(metrics, ensure_ascii=False, indent=2)) + '</pre></details></html>'
