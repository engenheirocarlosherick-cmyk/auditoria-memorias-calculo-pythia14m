"""Baseline determinístico da Oficina 3: sempre indeterminado.

Não carrega pesos, não executa inferência e não treina modelo.
A geração recebe somente a pergunta. A unidade vem da instrução explícita
do próprio enunciado. O gabarito é consultado apenas depois, na correção.

Uso no diretório do projeto:
    python reproduzir_resultados.py

Sem argumentos, procura a pasta de dados nos ancestrais deste script.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

SCORER_SHA256 = '6bdde5435d2bc7241d211d6cc045d9aa78c83a95dddffa910f439f72cf3cc624'


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in rows), encoding='utf-8')


def predict(question):
    """Não usa classe, valor, passo ou qualquer outro campo do gabarito."""
    match = re.search(r'Informe valor_corrigido na unidade final (.+?) e use essa unidade no campo unidade\.', question['prompt'])
    if match is None:
        raise ValueError('Unidade final não declarada no enunciado: ' + question['id'])
    result = {
        'status': 'indeterminado',
        'primeiro_passo_inconsistente': None,
        'tipo_erro': 'dados_ausentes',
        'valor_corrigido': None,
        'unidade': match.group(1),
    }
    return json.dumps(result, ensure_ascii=False, separators=(',', ':'))


def find_project_root():
    for candidate in Path(__file__).resolve().parents:
        if (candidate / 'fontes/dados').is_dir():
            return candidate / 'fontes'
    raise FileNotFoundError('Não foi encontrada a pasta fontes/dados deste pacote.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path)
    parser.add_argument('--saida', type=Path, default=Path(__file__).resolve().parent / 'resultados_reproduzidos/baseline_constante')
    args = parser.parse_args(argv)
    root = args.project_root or find_project_root()
    data = root / 'dados'
    scorer_path = root / 'corretor/avaliacao.py'
    if hashlib.sha256(scorer_path.read_bytes()).hexdigest() != SCORER_SHA256:
        raise ValueError('O corretor difere da versão congelada usada na V24/V25.')
    spec = importlib.util.spec_from_file_location('avaliacao_congelada', scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    args.saida.mkdir(parents=True, exist_ok=True)
    summary = {
        'algorithm': 'regra_constante_indeterminado',
        'scope': 'Referência simples retrospectiva, nos mesmos conjuntos e com o mesmo corretor da V24/V25.',
        'not_majority_class': 'As três classes têm 16 casos cada; a regra é constante e não é uma classe majoritária.',
        'prediction_inputs': ['prompt'],
        'prediction_uses_gold': False,
        'training_executed': False,
        'model_inference_executed': False,
        'scorer_sha256': SCORER_SHA256,
        'splits': {},
        'source_sha256': {},
    }
    for label, questions_name, gold_name in [
        ('PRATICADAS', 'treino_perguntas.jsonl', 'treino_gabaritos.jsonl'),
        ('TRANSFERENCIA', 'transferencia_perguntas.jsonl', 'transferencia_gabaritos.jsonl'),
    ]:
        questions = [q for q in read_jsonl(data / questions_name) if q['bloco'] == 'auditoria']
        answers = [{'id': q['id'], 'group_id': q['group_id'], 'prompt': q['prompt'], 'generated': predict(q), 'algorithm': 'regra_constante_indeterminado'} for q in questions]
        # A geração acima termina antes da leitura dos gabaritos.
        golds = {g['id']: g for g in read_jsonl(data / gold_name)}
        scores = [scorer.score(q, a['generated'], golds[q['id']]) for q, a in zip(questions, answers)]
        metrics = scorer.aggregate(scores)
        write_jsonl(args.saida / f'{label}_RESPOSTAS_REGRA.jsonl', answers)
        write_jsonl(args.saida / f'{label}_CORRECAO.jsonl', scores)
        (args.saida / f'{label}_METRICAS.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        summary['splits'][label] = metrics['auditoria']
        for filename in [questions_name, gold_name]:
            summary['source_sha256'][filename] = hashlib.sha256((data / filename).read_bytes()).hexdigest()
    (args.saida / 'RESUMO_BASELINE.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: {'n': v['n'], 'complete': v['acerto_completo_estrito'], 'status': v['status_estrito'], 'detection_localization': v['detecao_e_localizacao_estrita']} for k, v in summary['splits'].items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
