# Reprodução das métricas da Oficina 3 e do short paper

Este pacote recalcula as métricas a partir das perguntas, gabaritos e respostas já registradas das campanhas V23, V24 e V25. Também executa a regra constante usada como baseline. O resultado pode ser reproduzido com a biblioteca padrão do Python, sem dependências adicionais.

## Um comando no PowerShell

Na raiz do repositório, execute:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\reproducibility\00_REPRODUZIR_RESULTADOS.ps1
```

O lançador usa `py -3` ou o `python` disponível no sistema. O parâmetro opcional `-Python` permite indicar outro executável. O parâmetro `-Saida` define outra pasta para os resultados.

O pacote pode ser movido ou copiado: os caminhos das fontes são relativos à localização dos scripts. Para execução direta em qualquer sistema com Python 3:

```text
python reproduzir_resultados.py
```

## O que o comando faz

1. Confere tamanho e SHA-256 das 56 fontes congeladas no manifesto.
2. Gera as saídas da regra constante para as 48 auditorias praticadas e as 48 do monitor. A unidade vem da instrução explícita do enunciado; os gabaritos são lidos somente depois da geração, para correção.
3. Recalcula as 60 respostas do checkpoint V23, as 108 respostas finais da V24 e as 228 respostas da V25 incluídas neste pacote: 60 praticadas em cada uma das três rodadas, mais 48 do monitor final.
4. Compara 336 correções salvas da V24/V25 com as correções recalculadas e confere as métricas agregadas disponíveis.
5. Verifica a proveniência das três rodadas perfeitas da V25 e a identidade dos dados e do código registrados na campanha.
6. Grava métricas, tabelas e uma validação, comparando os resultados calculados com a referência numérica utilizada nos slides e no artigo.

A reprodução faz operações sobre textos e números já salvos. Ela **não treina**, **não carrega pesos**, **não consulta uma GPU** e **não executa novas respostas do modelo**. O código histórico da V25 está incluído somente para conferir seus hashes; não é executado por este comando. Os scripts não instalam pacotes nem acessam a internet.

## Organização

| Item | Finalidade |
| --- | --- |
| `reproduzir_resultados.py` | Orquestra a verificação e a recomputação das métricas. |
| `baseline_regra_constante.py` | Implementa a regra de referência, usando somente o prompt para gerar cada saída. |
| `fontes/dados/` | Perguntas, gabaritos e manifesto da bateria sintética. |
| `fontes/corretor/avaliacao.py` | Versão congelada do corretor usado nas campanhas. |
| `fontes/v23/` | Respostas e metadados do checkpoint anterior ao treino corretivo da bateria. |
| `fontes/v24/` | Respostas finais, correções, seleção, resumo e configuração da V24. |
| `fontes/v25/` | Seleção, resumo, configuração e registros das rodadas 1, 2 e 3. |
| `fontes/codigo_v25/` | Fontes históricas da V25 para comparação de hashes. |
| `MANIFESTO_FONTES.json` | Relação de fontes, origem no projeto, tamanho e SHA-256. |
| `FONTES_PUBLICAS.json` | IDs, links normais do Drive e hashes dos registros V25. Não inclui URLs assinadas. |
| `REFERENCIA_NUMERICA.json` | Valores usados na oficina e no paper, para comparação após o recálculo. |
| `resultados_reproduzidos/` | Saídas recalculadas; os arquivos são substituídos ao executar novamente. |

## Principais arquivos gerados

- `VALIDACAO_REPRODUCAO.json`: confirmação da execução, equivalência dos resultados e ausência de treino/inferência.
- `METRICAS_VERIFICADAS_V25.json`: contagens por conjunto, classe, família, número de passos e grupo, além dos custos registrados e da proveniência.
- `TABELA_COMPARACAO.csv`: comparação entre regra constante, V23, V24 e V25 onde existem registros comparáveis.
- `TABELA_COMPLEXIDADE.csv`: quantidades de entradas e operações e desempenho do monitor por número de passos.
- `baseline_constante/`: respostas geradas pela regra, correções e métricas dos dois conjuntos.

## Resultados de referência

| Conjunto e sistema | Acerto completo de auditoria | Detecção e localização | Valor numérico correto |
| --- | ---: | ---: | ---: |
| Praticadas — V23 | 0/48 | 0/16 | 0/32 |
| Praticadas — V24 | 47/48 | 15/16 | 32/32 |
| Praticadas — V25 | 48/48 | 16/16 | 32/32 |
| Monitor — V24 | 16/48 | 4/16 | 0/32 |
| Monitor — V25 | 16/48 | 4/16 | 0/32 |
| Regra constante — cada conjunto | 16/48 | 0/16 | 0/32 |

A V25 atingiu 60/60 perguntas praticadas, incluindo as 12 conceituais, em três rodadas após novas atualizações. O status final foi `META_ATINGIDA`. No monitor, a acurácia de status foi 36/48. Os 16 acertos completos desse conjunto são todos indeterminados; o denominador numérico de 32 exclui esses casos.

Os 60 itens praticados integram o treinamento. As 48 variações do monitor são observação de desenvolvimento nas mesmas famílias e gramática, fora do gradiente, da seleção e da parada. O teste final reservado não faz parte deste pacote. As três variantes de cada situação compartilham um grupo; não são observações independentes.

## Integridade e limites da reprodução

O corretor congelado tem SHA-256 `6bdde5435d2bc7241d211d6cc045d9aa78c83a95dddffa910f439f72cf3cc624`. O checkpoint final V25 registrado pelas fontes é `e0e2dcb72d778c44cecdd5bb440b3b67865195c86a4e276a374530a1743c2623`, e seu checkpoint de origem V24 é `3d1f66685a551abdbd08a2c015ac036f73c465dcdd5f1e96f1df48047950698b`.

Os hashes dos pesos são registros de proveniência. Esta reprodução confirma os cálculos das métricas sobre as respostas salvas e a identidade das fontes incluídas. Para gerar respostas novamente com a rede neural, use `model/audit.py` com os pesos V25 publicados na página de Releases do repositório.

O script Python deste pacote foi executado com sucesso durante a preparação. A execução confirmou as 56 fontes, as 336 correções V24/V25, as 60 respostas V23 e a equivalência com a referência da oficina. O lançador PowerShell também foi executado com sucesso no Windows em 27/11/2026.
