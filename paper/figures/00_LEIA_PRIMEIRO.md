# Figuras e perguntas ilustradas

As quatro figuras estão disponíveis em PNG de 300 dpi e SVG vetorial, com largura prevista de 16 cm. A tipografia é Times New Roman. Os arquivos de fonte não integram o pacote.

| Figura | Arquivo | Conteúdo |
| --- | --- | --- |
| 1 | `EVOLUCAO_V24_V25` | 44 avaliações registradas; acertos completos nas 60 perguntas praticadas e nas 48 auditorias de acompanhamento. |
| 2 | `FIGURA_2_COMPLEXIDADE` | Classificação e detecção com localização por número de etapas, com numeradores e denominadores explícitos. |
| 3 | `FIGURA_3_AUDITORIA_PONTE` | ATE-A011 e V24-T011: recortes das memórias, respostas reais da V25 e conferência externa. |
| 4 | `FIGURA_4_AUDITORIA_PASSARELA` | ATE-A035: erro de unidade no passo 15 e comparação das respostas reais V24/V25. |

## Dados associados

- `DADOS_FIGURA.json`: valores dos gráficos 1 e 2 e identificação de suas fontes.
- `CASOS_ILUSTRADOS.json`: perguntas completas, respostas, gabaritos, verificações aritméticas e identificação das fontes dos três casos.
- `FONTES_DAS_AUDITORIAS.json`: legendas, descrições e etapas mostradas nas figuras 3 e 4.

Na figura 1, a faixa sombreada corresponde à V25. As três últimas avaliações tiveram 60/60 acertos nas perguntas praticadas. Os 16 acertos completos do acompanhamento são os casos indeterminados; os 32 valores numéricos determinados não foram acertados.

As expressões dos recortes e os campos das respostas mantêm a escrita dos registros, inclusive ponto decimal e os valores `null` e `aritmetica`. Os cabeçalhos foram adaptados para facilitar a leitura. As contas da área “Conferência externa a partir dos dados” são verificações editoriais, não respostas geradas pelo modelo. O campo de valor corrigido corresponde ao resultado final; na passarela, não deve ser confundido com o alongamento da etapa 15.

As figuras foram produzidas diretamente a partir dos registros, sem gerar imagens artificiais de uma interface ou de resultados inexistentes.
