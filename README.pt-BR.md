# Auditoria de memórias de cálculo com Pythia-14M

🇬🇧 English version: [`README.md`](README.md)

**Um auditor de bolso para memórias de cálculo de pontes e passarelas.**

Repositório do short paper *Auditoria de memórias de cálculo com Pythia-14M em estruturas de transporte*, de Carlos Herick Oliveira da Costa Silva (Instituto Militar de Engenharia, Mestrado em Engenharia de Transportes, disciplina ET 261400 — Inteligência Artificial Aplicada aos Transportes, 2026).

📄 **Artigo:** [`paper/SHORT_PAPER_PYTHIA_14M.pdf`](paper/SHORT_PAPER_PYTHIA_14M.pdf)
🧠 **Pesos do modelo V25:** página de [Releases](../../releases/tag/v25)

> **English summary.** A 14-million-parameter language model (Pythia-14M) was fine-tuned to audit synthetic calculation reports for transportation structures (support reactions, axial stress, elongation, axial stiffness; 2 to 20 steps). It answers in five JSON fields: status, first wrong step, error type, corrected final value and unit. On the 60 training questions it went from 1/60 to 60/60 fully correct answers, sustained over three consecutive rounds. On 48 unseen monitoring audits it classified 75% of the reports correctly (constant baseline: 33.3%), located the first error in 4 of 16 inconsistent cases and returned no correct numerical value in 32 determined cases. This repository contains the data, grader, recorded answers, trained weights and scripts to reproduce every number in the paper.

## Por que isso importa

Uma memória de cálculo pode chegar ao resultado final correto mesmo com erros no meio do caminho, quando dois erros se compensam. Conferir só o número final não basta. Este trabalho testa se um modelo de linguagem muito pequeno, treinável em uma GPU de uso pessoal e executável localmente, aprende a dizer **se** a memória tem erro, **onde** ele está e **qual** é o valor correto.

## Resultados principais

| Conjunto | Classificação | Erro localizado | Resposta completa | Valor numérico |
| --- | ---: | ---: | ---: | ---: |
| Treinamento — V25 | 48/48 | 16/16 | 48/48 | 32/32 |
| Acompanhamento — V25 | 36/48 | 4/16 | 16/48 | 0/32 |
| Acompanhamento — regra constante | 16/48 | 0/16 | 16/48 | 0/32 |

- **Hipótese de trabalho (técnico-operacional, de viabilidade):** confirmada no conjunto ensinado — 60/60 respostas completas corretas em três rodadas consecutivas, sem alterar arquitetura nem tamanho.
- **Questão exploratória (transferência):** parcial — o modelo reconhece a situação da memória, mas ainda não refaz o cálculo em casos novos.
- **Custo:** cerca de 44 minutos de treino (V24 + V25) em uma RTX 4070 Ti; as 108 respostas da rodada final são regeneradas em cerca de 5 segundos.

## Estrutura

Cada pasta tem um `README.md` em inglês; os arquivos `00_LEIA_PRIMEIRO.md` são as notas originais em português. Os termos em português usados nos arquivos estão traduzidos em `docs/GLOSSARY.md`.

| Pasta | Conteúdo |
| --- | --- |
| `paper/` | Artigo em PDF, Word e LaTeX, bibliografia e as quatro figuras (PNG/SVG) com seus dados. |
| `model/` | `audit.py` (audita uma memória), `verify_answers.py` (regenera as 108 respostas registradas) e o runtime do Pythia-14M (configuração, tokenizador e implementação em PyTorch). |
| `docs/` | Formato dos dados (`DATA_FORMAT.md`) e glossário português–inglês (`GLOSSARY.md`). |
| `reproducibility/` | Dados sintéticos, gabaritos, respostas registradas das campanhas V23/V24/V25, corretor, regra de referência e o script que recalcula todas as métricas. |

## Como usar

### 1. Reproduzir todas as métricas do artigo (sem GPU, sem dependências)

```bash
python reproducibility/reproduzir_resultados.py
```

No Windows também é possível usar `reproducibility/00_REPRODUZIR_RESULTADOS.ps1`. O script confere os hashes das fontes, executa a regra de referência e recalcula as métricas a partir das respostas registradas. Detalhes em [`reproducibility/00_LEIA_PRIMEIRO.md`](reproducibility/00_LEIA_PRIMEIRO.md).

### 2. Rodar o modelo treinado

1. Baixe `rodada_0003_cb0ada6fda.safetensors` (56 MB) na página de [Releases](../../releases/tag/v25) e coloque-o em `model/`.
2. Instale as dependências: `pip install -r model/requirements.txt`.
3. Audite uma memória do conjunto de dados ou um arquivo de texto seu:

```bash
python model/audit.py --id ATE-A011
python model/audit.py --file model/examples/tirante_ATE-A014.txt --device cpu
```

Saída para a ponte ATE-A011 (erro no passo 5 compensado no resultado final):

```json
{
  "status": "inconsistente",
  "primeiro_passo_inconsistente": 5,
  "tipo_erro": "aritmetica",
  "valor_corrigido": "197.75",
  "unidade": "kN"
}
```

O modelo foi treinado com o formato dos enunciados desta bateria. Textos com outra estrutura tendem a produzir respostas pouco confiáveis — essa é justamente a limitação de transferência discutida no artigo.

### 3. Conferir que os pesos publicados reproduzem as respostas registradas

```bash
python model/verify_answers.py
```

Resultado obtido em 27/11/2026: `108/108` respostas idênticas às registradas na rodada final da V25, tanto na GPU (cerca de 5 s) quanto em CPU (cerca de 100 s).

## Integridade

| Item | SHA-256 |
| --- | --- |
| Pesos V25 (`rodada_0003_cb0ada6fda.safetensors`) | `e0e2dcb72d778c44cecdd5bb440b3b67865195c86a4e276a374530a1743c2623` |
| Corretor (`reproducibility/fontes/corretor/avaliacao.py`) | `6bdde5435d2bc7241d211d6cc045d9aa78c83a95dddffa910f439f72cf3cc624` |

## Limitações

Os exemplos são sintéticos; o conjunto de acompanhamento foi observado durante o desenvolvimento e não substitui um teste final reservado; as 60 perguntas de treino ficaram fixas; houve uma única trajetória de treinamento. O modelo não deve ser usado para aprovar memórias de cálculo reais.

## Como citar

```text
Silva, C. H. O. da C. (2026). Auditoria de memórias de cálculo com Pythia-14M em estruturas de transporte
[Short paper]. Instituto Militar de Engenharia. https://github.com/engenheirocarlosherick-cmyk/auditoria-memorias-calculo-pythia14m
```

Metadados de citação em [`CITATION.cff`](CITATION.cff).

## Licenças

- Código: [MIT](LICENSE).
- Dados, figuras e texto do artigo: [CC BY 4.0](LICENSE-DATA.md).
- Pesos: derivados do [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m) da EleutherAI (Apache 2.0); configuração e tokenizador em `model/runtime/` mantêm a licença Apache 2.0 original.

## Uso de IA

ChatGPT (OpenAI) e Claude (Anthropic) apoiaram a organização dos dados, a programação, a análise, a revisão do texto e a preparação deste repositório. Os treinamentos foram executados pelo autor em sua GPU. A responsabilidade pelo conteúdo é do autor.
