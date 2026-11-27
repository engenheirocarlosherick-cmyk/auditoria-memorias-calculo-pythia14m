"""Recalcula as métricas de respostas já registradas, sem modelo ou treino."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import argparse
import hashlib
import importlib.util
import json
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / 'fontes'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--saida', type=Path, default=HERE / 'resultados_reproduzidos')
args = parser.parse_args()
OUT = args.saida.resolve()
DATA = BASE / 'dados'
V25 = BASE / 'v25'
SCORER = BASE / 'corretor/avaliacao.py'
sys.dont_write_bytecode = True

# Integridade de todas as fontes antes de gerar qualquer resultado.
source_manifest = json.loads((HERE / 'MANIFESTO_FONTES.json').read_text(encoding='utf-8'))
for entry in source_manifest['files']:
    source_path = BASE / entry['path']
    if source_path.stat().st_size != entry['bytes'] or hashlib.sha256(source_path.read_bytes()).hexdigest() != entry['sha256']:
        raise RuntimeError('Fonte alterada: ' + entry['path'])
OUT.mkdir(parents=True, exist_ok=True)
from baseline_regra_constante import main as baseline_main
baseline_main(['--project-root', str(BASE), '--saida', str(OUT / 'baseline_constante')])

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def jsonl(path): return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
def idx(rows):
    result = {r['id']: r for r in rows}
    assert len(result) == len(rows)
    return result
def save(name, value): (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
def frac(a, b): return {'n': a, 'total': b, 'rate': a / b if b else None}

assert sha(SCORER) == '6bdde5435d2bc7241d211d6cc045d9aa78c83a95dddffa910f439f72cf3cc624'
spec = importlib.util.spec_from_file_location('avaliacao_congelada', SCORER)
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)
assert 'torch' not in sys.modules

questions = {
    'practice': idx(jsonl(DATA / 'treino_perguntas.jsonl')),
    'monitor': idx(jsonl(DATA / 'transferencia_perguntas.jsonl')),
}
golds = {
    'practice': idx(jsonl(DATA / 'treino_gabaritos.jsonl')),
    'monitor': idx(jsonl(DATA / 'transferencia_gabaritos.jsonl')),
}

def measure(scores):
    audits = [s for s in scores if s['bloco'] == 'auditoria']
    concepts = [s for s in scores if s['bloco'] == 'conceitos']
    inc = [s for s in audits if s['expected_status'] == 'inconsistente']
    numeric = [s for s in audits if s['expected_status'] != 'indeterminado']
    groups = defaultdict(list)
    for s in audits: groups[s['group_id']].append(s)
    result = {
        'all_complete': frac(sum(s['complete'] for s in scores), len(scores)),
        'concept_complete': frac(sum(s['complete'] for s in concepts), len(concepts)),
        'audit_complete': frac(sum(s['complete'] for s in audits), len(audits)),
        'audit_json_valid': frac(sum(s['format_valid'] for s in audits), len(audits)),
        'audit_status_correct': frac(sum(s['format_valid'] and s['facets']['status'] for s in audits), len(audits)),
        'inconsistency_detected': frac(sum(s['format_valid'] and s['facets']['status'] for s in inc), len(inc)),
        'detection_and_localization': frac(sum(s['format_valid'] and s['facets']['status'] and s['facets']['primeiro_passo'] for s in inc), len(inc)),
        'detection_localization_type': frac(sum(s['format_valid'] and all(s['facets'][k] for k in ['status', 'primeiro_passo', 'tipo_erro']) for s in inc), len(inc)),
        'numeric_value_correct': frac(sum(s['facets']['valor_corrigido'] for s in numeric), len(numeric)),
        'false_accept_inconsistent': frac(sum(s['generated_status'] == 'consistente' for s in inc), len(inc)),
        'group_complete': frac(sum(all(s['complete'] for s in rows) for rows in groups.values()), len(groups)),
        'confusion': {status: dict(Counter(s['generated_status'] or 'nao_interpretavel' for s in audits if s['expected_status'] == status)) for status in ['consistente', 'inconsistente', 'indeterminado']},
        'by_status': {},
    }
    for status in ['consistente', 'inconsistente', 'indeterminado']:
        rows = [s for s in audits if s['expected_status'] == status]
        result['by_status'][status] = {
            'complete': frac(sum(s['complete'] for s in rows), len(rows)),
            'status': frac(sum(s['facets']['status'] for s in rows), len(rows)),
            'first': frac(sum(s['facets']['primeiro_passo'] for s in rows), len(rows)),
            'type': frac(sum(s['facets']['tipo_erro'] for s in rows), len(rows)),
            'value': frac(sum(s['facets']['valor_corrigido'] for s in rows), len(rows)),
            'unit': frac(sum(s['facets']['unidade'] for s in rows), len(rows)),
        }
    return result

outputs = {}
scored = {}
verified_count = 0
raw_sources = []

def assess(label, split, folder, stem, correction=True):
    global verified_count
    raw_path = folder / (stem + '_RESPOSTAS_BRUTAS.jsonl') if stem else folder / 'RESPOSTAS_BRUTAS.jsonl'
    raw = idx(jsonl(raw_path))
    assert set(raw) == set(questions[split])
    scores = []
    for identifier, q in questions[split].items():
        assert raw[identifier]['prompt'] == 'Pergunta: ' + q['prompt'] + '\nResposta:'
        scores.append(scorer.score(q, raw[identifier]['generated'], golds[split][identifier]))
    if correction:
        old = idx(jsonl(folder / (stem + '_CORRECAO.jsonl')))
        for s in scores: assert s == old[s['id']], (label, s['id'])
        verified_count += len(scores)
    metrics = scorer.aggregate(scores)
    metric_path = folder / (stem + '_METRICAS.json') if stem else folder / 'METRICAS.json'
    if metric_path.exists():
        saved_metrics = json.loads(metric_path.read_text(encoding='utf-8'))
        # O motor atualiza os dois rótulos de escopo do antigo diagnóstico.
        # Todos os campos numéricos e demais campos devem continuar idênticos.
        assert {k: v for k, v in metrics.items() if k not in ['finalidade', 'nota_escopo']} == {k: v for k, v in saved_metrics.items() if k not in ['finalidade', 'nota_escopo']}
    scored[label] = scores
    outputs[label] = measure(scores)
    outputs[label]['by_family'] = {k: measure([s for s in scores if s['bloco'] == 'auditoria' and s['familia'] == k]) for k in sorted({q['familia'] for q in questions[split].values() if q['bloco'] == 'auditoria'})}
    outputs[label]['by_steps'] = {str(k): measure([s for s in scores if s['bloco'] == 'auditoria' and s['n_passos'] == k]) for k in [2, 5, 10, 20]}
    outputs[label]['by_group'] = {k: measure([s for s in scores if s['bloco'] == 'auditoria' and s['group_id'] == k]) for k in sorted({q['group_id'] for q in questions[split].values() if q['bloco'] == 'auditoria'})}
    outputs[label]['checkpoint_sha256'] = sorted({r['checkpoint_sha256'] for r in raw.values()})
    outputs[label]['raw_answers_sha256'] = sha(raw_path)
    raw_sources.append({'label': label, 'path': str(raw_path.relative_to(BASE)), 'sha256': sha(raw_path)})
    return raw

assess('v23_practice_before_correction', 'practice', BASE / 'v23', '', correction=False)
assess('v24_practice', 'practice', BASE / 'v24', 'PRATICADAS')
assess('v24_monitor', 'monitor', BASE / 'v24', 'TRANSFERENCIA')
for round_number in [1, 2, 3]:
    folder = V25 / f'rodada_{round_number:04d}'
    raw = assess(f'v25_round_{round_number}_practice', 'practice', folder, 'PRATICADAS')
    prov = json.loads((folder / 'PROVENIENCIA.json').read_text(encoding='utf-8'))
    assert sha(folder / 'PRATICADAS_RESPOSTAS_BRUTAS.jsonl') == prov['answers_sha256']['PRATICADAS']
    assert all(r['checkpoint_sha256'] == prov['snapshot']['sha256'] for r in raw.values())
final_monitor_raw = assess('v25_monitor', 'monitor', V25 / 'rodada_0003', 'TRANSFERENCIA')
final_prov = json.loads((V25 / 'rodada_0003/PROVENIENCIA.json').read_text(encoding='utf-8'))
assert sha(V25 / 'rodada_0003/TRANSFERENCIA_RESPOSTAS_BRUTAS.jsonl') == final_prov['answers_sha256']['TRANSFERENCIA']

for split, label in [('PRATICADAS', 'constant_practice'), ('TRANSFERENCIA', 'constant_monitor')]:
    scores = jsonl(OUT / f'baseline_constante/{split}_CORRECAO.jsonl')
    outputs[label] = measure(scores)

metadata = json.loads((V25 / 'METADADOS.json').read_text(encoding='utf-8'))
summary = json.loads((V25 / 'RESUMO.json').read_text(encoding='utf-8'))
selection = json.loads((V25 / 'SELECAO_V25.json').read_text(encoding='utf-8'))
summary24 = json.loads((BASE / 'v24/RESUMO.json').read_text(encoding='utf-8'))
assert summary['status'] == selection['status'] == 'META_ATINGIDA'
assert summary['perfect_streak'] == 3
assert summary['best']['round'] == selection['round'] == 3
assert summary['best']['snapshot'] == selection['snapshot'] == final_prov['snapshot']
assert summary['best']['snapshot']['origin_checkpoint_sha256'] == summary24['best']['snapshot']['sha256']
assert all(r['practice']['complete'] == 60 and r['decision']['fresh_training_evaluation'] for r in summary['history'][1:])
assert [r['global_step'] for r in summary['history']] == [0, 84, 130, 176]
for name, expected in metadata['fingerprint']['data_files'].items(): assert sha(DATA / name) == expected
for name, expected in metadata['fingerprint']['code_files'].items(): assert sha(BASE / 'codigo_v25' / name) == expected

plans = [json.loads((V25 / f'rodada_{i:04d}/ENSINO_PLANEJADO.json').read_text()) for i in [1, 2, 3]]
assert sum(r['total_exposures'] for r in plans) == summary['examples_seen']
assert sum(r['optimizer_batches'] for r in plans) == summary['global_step']
assert all(r['variants_together_in_same_update'] and r['transfer_examples_in_training'] == 0 for r in plans)

complexity = {}
for split, qs in questions.items():
    complexity[split] = {}
    for steps in [2, 5, 10, 20]:
        rows = [q for q in qs.values() if q['bloco'] == 'auditoria' and q['n_passos'] == steps]
        complexity[split][str(steps)] = {k: {'min': min(q[k] for q in rows), 'max': max(q[k] for q in rows)} for k in ['n_dados_entrada', 'n_dados_disponiveis', 'n_operacoes']}

numeric_twin_matches = []
for identifier, raw in final_monitor_raw.items():
    gold = golds['monitor'][identifier]
    if gold['status'] == 'indeterminado': continue
    twin = 'ATE-A' + identifier[-3:]
    parsed = json.loads(raw['generated'])
    if scorer.same_number(parsed['valor_corrigido'], golds['practice'][twin]['valor_corrigido']): numeric_twin_matches.append(identifier)

public_sources = json.loads((HERE / 'FONTES_PUBLICAS.json').read_text(encoding='utf-8'))
for item in public_sources:
    assert sha(V25 / item['name']) == item['sha256']

result = {
    'schema': 'auditoria-resultados-v25-oficina3-1',
    'run_id': 'V25_20261112T141803_0618c7',
    'run_url': 'https://drive.google.com/drive/folders/1S-wvC9aeeQUo5rToV2QJeqWGpJTELRlV',
    'status': summary['status'],
    'goal': {'practice_complete': 60, 'practice_total': 60, 'fresh_training_rounds_consecutive': 3},
    'rounds': [{'round': h['round'], 'updates': h['global_step'], 'practice_complete': h['practice']['complete'], 'monitor_complete': h['transfer']['complete'], 'perfect_streak': h['perfect_streak'], 'checkpoint_sha256': h['snapshot']['sha256']} for h in summary['history']],
    'selected_checkpoint_sha256': selection['snapshot']['sha256'],
    'origin_checkpoint_sha256': selection['snapshot']['origin_checkpoint_sha256'],
    'cost_v25': {k: summary[k] for k in ['completed_rounds', 'global_step', 'elapsed_seconds', 'examples_seen', 'target_tokens', 'sequence_tokens']},
    'cost_v24': {k: summary24[k] for k in ['completed_rounds', 'global_step', 'elapsed_seconds', 'examples_seen', 'target_tokens', 'sequence_tokens']},
    'cost_v24_plus_v25': {k: summary24[k] + summary[k] for k in ['completed_rounds', 'global_step', 'elapsed_seconds', 'examples_seen', 'target_tokens', 'sequence_tokens']},
    'plans': plans,
    'metrics': outputs,
    'complexity_by_steps': complexity,
    'numeric_monitor_matching_practiced_twin': {'matches': len(numeric_twin_matches), 'total': 32, 'ids': numeric_twin_matches, 'interpretation': 'Compatível com reutilização de valores praticados; não identifica sozinho o mecanismo interno.'},
    'verification': {'saved_corrections_recomputed_and_equal': verified_count, 'baseline_v23_outputs_recomputed': 60, 'frozen_aggregates_match_where_available': True, 'prompts_match_frozen_questions': True, 'answer_hashes_match_provenance': True, 'data_hashes_match_metadata': True, 'code_hashes_match_metadata': True, 'torch_loaded': 'torch' in sys.modules, 'model_training_executed': False, 'model_inference_executed': False, 'checkpoint_bytes_downloaded': False},
    'limits': ['60 itens praticados com respostas usadas em treino.', '48 itens do monitor têm 16 grupos dependentes e a mesma gramática/famílias.', 'Teste final reservado não aberto.', 'Uma trajetória de treinamento; não há replicações independentes.', 'Dados, passos, operações e tipo de erro covariam; não há isolamento causal.', 'V25 alterou agrupamento, lote, taxa de aprendizado e reiniciou AdamW; efeito não atribuível apenas ao agrupamento.', 'Tempo reportado inclui treino, avaliação e I/O do laço, e não é cronômetro isolado do treino.'],
    'sources': public_sources,
    'local_raw_sources': raw_sources,
}
reference = json.loads((HERE / 'REFERENCIA_NUMERICA.json').read_text(encoding='utf-8'))
for key, expected in reference.items():
    if result[key] != expected:
        raise RuntimeError('Divergência em relação aos resultados usados na oficina: ' + key)
result['verification']['portable_sources_verified'] = len(source_manifest['files'])
result['verification']['matches_office_and_paper_reference'] = True
save('METRICAS_VERIFICADAS_V25.json', result)
save('FONTES_PUBLICAS.json', public_sources)

with (OUT / 'TABELA_COMPARACAO.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    keys = ['audit_complete', 'audit_status_correct', 'detection_and_localization', 'numeric_value_correct']
    writer.writerow(['registro'] + [x for k in keys for x in [k + '_n', k + '_total']])
    for label in ['constant_practice', 'v23_practice_before_correction', 'v24_practice', 'v25_round_3_practice', 'constant_monitor', 'v24_monitor', 'v25_monitor']:
        writer.writerow([label] + [x for k in keys for x in [outputs[label][k]['n'], outputs[label][k]['total']]])

print(json.dumps({'status': result['status'], 'verified_corrections': verified_count, 'numeric_monitor_matches_practiced_twin': len(numeric_twin_matches), 'costs_v24_plus_v25': result['cost_v24_plus_v25'], 'monitor': {k: outputs['v25_monitor'][k] for k in ['audit_complete', 'audit_status_correct', 'detection_and_localization', 'numeric_value_correct', 'confusion']}}, ensure_ascii=False, indent=2))

with (OUT / 'TABELA_COMPLEXIDADE.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(['passos', 'entradas_min', 'entradas_max', 'operacoes_min', 'operacoes_max', 'monitor_status_n', 'monitor_status_total', 'monitor_dl_n', 'monitor_dl_total'])
    for steps in [2, 5, 10, 20]:
        c = complexity['monitor'][str(steps)]
        z = outputs['v25_monitor']['by_steps'][str(steps)]
        writer.writerow([steps, c['n_dados_entrada']['min'], c['n_dados_entrada']['max'], c['n_operacoes']['min'], c['n_operacoes']['max'], z['audit_status_correct']['n'], 12, z['detection_and_localization']['n'], 4])
report = {
    'status': 'REPRODUCAO_CONFIRMADA',
    'fontes_verificadas': len(source_manifest['files']),
    'correcoes_salvas_recalculadas_e_iguais': verified_count,
    'respostas_v23_recalculadas': 60,
    'igual_a_referencia_da_oficina': True,
    'torch_carregado': 'torch' in sys.modules,
    'treino_executado': False,
    'inferencia_executada': False,
    'bibliotecas_externas_necessarias': [],
}
save('VALIDACAO_REPRODUCAO.json', report)
print('REPRODUCAO_CONFIRMADA: fontes e resultados conferem com a oficina e o paper.')
print('Arquivos gerados em: ' + str(OUT))
