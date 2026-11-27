"""Relatório legível, com rótulos de prática e transferência observacional."""
from __future__ import annotations

import html
from pathlib import Path

from .common import atomic_bytes, atomic_json, public_state, read_jsonl


def publish(run, state):
    run = Path(run)
    summary = {"schema": "resultado-loop-v25-1", **public_state(state),
               "scope": "TREINO_PRATICADO: mesmas 60 perguntas com gabaritos usados em otimização",
               "intervention": "Reforço igual das variantes do grupo no mesmo update; grupo retido por três confirmações treinadas",
               "transfer_scope": "MONITOR_TRANSFERENCIA_DESENVOLVIMENTO: 48 casos não otimizados, sem influência na seleção/meta",
               "not_final_independent_test": True,
               "resume_rule": "Retoma o último checkpoint confirmado; atualizações posteriores não confirmadas podem ser repetidas."}
    atomic_json(run / "RESUMO.json", summary)
    if state.get("best"):
        atomic_json(run / "SELECAO_V25.json", {
            "track": "estruturas", "parameters": 14_067_712,
            "selection_scope": "TREINO_PRATICADO", "status": state["status"],
            **state["best"], "transfer_used_for_selection": False,
        })
    esc = lambda value: html.escape(str(value), quote=True)
    rows = []
    for event in state.get("history", []):
        practice, transfer = event["practice"], event["transfer"]
        rows.append("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in (
            event["round"], event["global_step"], f"{practice['complete']}/{practice['n']}",
            f"{practice['concept_complete']}/{practice['concept_n']}",
            f"{practice['audit_complete']}/{practice['audit_n']}", f"{transfer['complete']}/{transfer['n']}",
            event["perfect_streak"], format(event["lr"], ".2g"))) + "</tr>")
    corrections = []
    correction_path = run / "avaliacoes" / f"rodada_{state['completed_rounds']:04d}" / "CORRECOES_DIDATICAS.jsonl"
    if correction_path.is_file():
        for entry in read_jsonl(correction_path):
            corrections.append(f"<details><summary>{esc(entry['id'])} · {'CERTO' if entry['complete'] else 'CORRIGIR'}</summary>"
                               f"<h4>Pergunta</h4><pre>{esc(entry['prompt'])}</pre>"
                               f"<h4>Resposta produzida</h4><pre>{esc(entry['generated'])}</pre>"
                               f"<h4>Resposta correta ensinada</h4><pre>{esc(entry['target'])}</pre>"
                               f"<p>{esc(entry['explicacao'])}</p></details>")
    best = state.get("best")
    best_text = f"Rodada {best['round']}: {best['practice']['complete']}/{best['practice']['n']} nas perguntas praticadas" if best else "Ainda não selecionado"
    content = """<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V25 · Aprendizagem por correção</title><style>
body{font-family:system-ui,sans-serif;line-height:1.55;color:#17242f;background:#f5f4ef;max-width:1150px;margin:32px auto;padding:0 24px}
h1,h2{color:#163e49}table{border-collapse:collapse;width:100%;background:white}td,th{padding:10px;border:1px solid #c9cfcc;text-align:left}
th{background:#e0e9e6}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#fff;padding:14px;border:1px solid #d2d7d3}
.note{background:#fff5d8;border-left:5px solid #ab8737;padding:16px}details{background:white;border:1px solid #ccd3cd;margin:12px 0;padding:12px}summary{cursor:pointer;font-weight:650}
</style><h1>Aprendizagem por correção · V25</h1>"""
    content += f"<p><strong>Estado:</strong> {esc(state['status'])} · <strong>Rodadas concluídas:</strong> {state['completed_rounds']} · <strong>Atualizações:</strong> {state['global_step']}</p>"
    content += f"<p><strong>Melhor checkpoint:</strong> {esc(best_text)}</p>"
    content += f"<p><strong>Grupos em reforço equilibrado:</strong> {len(state.get('hard_groups', {}))}. Cada batch efetivo contém as três variantes da mesma memória. Um grupo permanece reforçado até três avaliações com treino em que todas as variantes estejam corretas.</p>"
    if state.get("hard_groups"):
        content += "<ul>" + "".join(f"<li>{esc(key)}: {info['success_streak']} confirmações consecutivas</li>" for key, info in sorted(state["hard_groups"].items())) + "</ul>"
    content += "<p class='note'><strong>As 60 perguntas são treino praticado.</strong> Seus gabaritos entram no aprendizado por solicitação do usuário. Acertá-las demonstra desempenho no material repetido. O monitor tem 48 memórias novas e não participa da otimização, escolha de pesos ou parada; é desenvolvimento observado, não o teste final do artigo.</p>"
    content += "<h2>Evolução</h2><table><thead><tr><th>Rodada</th><th>Updates</th><th>Praticadas</th><th>Conceitos</th><th>Auditorias</th><th>Transferência</th><th>Rodadas perfeitas seguidas</th><th>LR</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    content += "<p>Rodada 0 é a medição antes do treino V25. Repetir geração no mesmo estado não aumenta a sequência da meta. A falsa aceitação deve ser lida junto com a cobertura; respostas sem classificação não comprovam confiabilidade.</p>"
    content += "<h2>Últimas perguntas, respostas e correções</h2>" + "".join(corrections)
    content += "<h2>Retomada</h2><p>O mesmo comando retoma o último estado confirmado, inclusive a memória dos grupos difíceis. Em caso de queda abrupta, podem ser repetidos os updates posteriores à última confirmação. A origem imediata é a seleção V24, rodada 40, e permanece preservada. O melhor checkpoint e o estado mais recente são registrados separadamente.</p></html>"
    atomic_bytes(run / "RELATORIO.html", content.encode("utf-8"))
    return summary
