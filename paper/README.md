# Paper

Short paper *Auditoria de memórias de cálculo com Pythia-14M em estruturas de transporte* (Auditing calculation reports with Pythia-14M in transportation structures). Written in Portuguese, with abstract and keywords in English.

| File | Content |
| --- | --- |
| `SHORT_PAPER_PYTHIA_14M.pdf` | Final paper (10 pages), produced from the Word file. **Start here.** |
| `SHORT_PAPER_PYTHIA_14M.docx` | Editable Word version. |
| `SHORT_PAPER_PYTHIA_14M.tex` | Same text in LaTeX (11 pt, Times, 1.15 spacing, 2.5 cm margins, APA via `biblatex`). |
| `references.bib` | The ten references cited, in BibTeX. |
| [`figures/`](figures/) | Figures 1–4 in PNG (300 dpi) and SVG, plus the data behind them. |

## Compiling the LaTeX version

Run from this folder (requires `newtx`, `biblatex` with the `apa` style, `biber` and `babel` with Brazilian Portuguese):

```bash
pdflatex SHORT_PAPER_PYTHIA_14M.tex
biber SHORT_PAPER_PYTHIA_14M
pdflatex SHORT_PAPER_PYTHIA_14M.tex
pdflatex SHORT_PAPER_PYTHIA_14M.tex
```

Tested with MiKTeX on 27 November 2026 (no errors).

## Structure of the paper

1. **Introduction:** motivation, related work, research question, working hypothesis and its type, contributions.
2. **Data and methods:** synthetic battery, model, V24/V25 training campaigns, baseline and metrics.
3. **Results:** training curve (Fig. 1), results table (Table 1), performance by report length (Fig. 2), bridge and footbridge case studies (Figs. 3–4).
4. **Conclusions:** answer to the research question, limitations and next steps.
