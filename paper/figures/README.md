# Figures

All figures are provided as PNG (300 dpi, 16 cm wide) and vector SVG. The original Portuguese notes are in `00_LEIA_PRIMEIRO.md`.

| Figure | Files | Content |
| --- | --- | --- |
| 1 | `EVOLUCAO_V24_V25.*` | Fully correct answers over training (60 training questions and 48 monitoring audits); the shaded band is V25. |
| 2 | `FIGURA_2_COMPLEXIDADE.*` | Status accuracy and first-error localisation by number of steps (2, 5, 10, 20). |
| 3 | `FIGURA_3_AUDITORIA_PONTE.*` | Bridge girder: training case ATE-A011 (error at step 5 compensated in the final value) vs. monitoring case V24-T011. |
| 4 | `FIGURA_4_AUDITORIA_PASSARELA.*` | Footbridge link bar ATE-A035: unit error at step 15, V24 vs. V25 answers. |

## Data behind the figures

| File | Content |
| --- | --- |
| `DADOS_FIGURA.json` | Values plotted in Figures 1 and 2 and their sources. |
| `CASOS_ILUSTRADOS.json` | Full prompts, model answers, answer keys and arithmetic checks of the illustrated cases. |
| `FONTES_DAS_AUDITORIAS.json` | Captions, descriptions and the steps shown in Figures 3 and 4. |

The "external check" (*conferência externa*) boxes in Figures 3 and 4 are editorial verifications computed from the data; they are **not** model output.
