# Figures

| Manuscript figure | Script | Data | Environment |
|---|---|---|---|
| Figure 1: surface and gain schedule (analytic) | `code/run_fig_surface.py` with `code/make_figures_FIG1_UNIT.py` | none (analytic) | matplotlib 3.10.8 with matplotlib's own defaults |
| Figure 2: controller architecture | LaTeX diagram in the manuscript source | none | — |
| Figure 3: mechanism trace | `code/make_fig3_mechanism_exact.py` | `data/trace_exact_PSEC_published_e0.3_phase7pi8.npz` | matplotlib 3.11.2 |
| Figures 4 and 5: holdout trade-off and peak against upset | `code/make_figures_handoff.py` | `../data/exports/*.csv` | matplotlib 3.11.2 |

## Figure 1

Run Figure 1 from `src/sim`, with matplotlib's own defaults:

```
MATPLOTLIBRC=figures/code/matplotlibrc_empty python figures/code/run_fig_surface.py \
    figures/code/make_figures_FIG1_UNIT.py src/sim <out_dir>
```

`matplotlibrc_empty` is an empty style file. It stops a system style file from changing the font.

## Notes

- `manuscript_pdfs/` holds the four figure PDFs used in the revised manuscript.
- `reference_png/` holds reference images for byte comparison. `scripts/reproduce.sh` makes this comparison.
- **Figure 3.** `make_figures_handoff.py` also draws Figure 3, with the earlier axis label c_eff (rad/s). The manuscript uses `make_fig3_mechanism_exact.py`, which is identical except that the label reads s⁻¹.
- **Check.** Regenerated from this release, Figures 1, 3, 4 and 5 render with 0 differing pixels from the manuscript PDFs (see `../VERIFICATION.md`).
