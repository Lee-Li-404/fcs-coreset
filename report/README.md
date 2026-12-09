# Final report

`report.pdf` is the compiled final report (NeurIPS 2025 style, course format: Abstract, Introduction,
Related work, Problem formulation, Proposed method, Experiments, Conclusion, Contributions; appendix after
the references).

Build from source (needs a LaTeX engine; [tectonic](https://tectonic-typesetting.github.io) works out of the box):

```bash
cd report && tectonic report.tex
```

- `report.tex`: main text; `appendix.tex`: appendices A–H; `references.tex`: bibliography
- `figures/`: vector figures (budget sweep, selection analysis, loss-trajectory scores)
