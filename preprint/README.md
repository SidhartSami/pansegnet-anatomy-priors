# Final preprint manuscript

[Read the manuscript PDF](manuscript.pdf). The manuscript focuses on few-shot adaptation at labelled target centres. It uses single-column versions of the study overview, ensemble-size plot and few-shot qualitative comparison. The artwork in the study overview is schematic.

The original manuscript was available as a compiled PDF. The final PDF contains the revised writing and figures. The original manuscript source is separate from this repository. The replacement figures are supplied separately in [figures](figures/) for placement in the original manuscript source.

## Regenerate the figures

From the repository root, run the following with Matplotlib and NumPy installed. The command builds the study overview and ensemble-size plot from the repository's saved results. The [few-shot comparison notes](../docs/experiments/fewshot_qualitative.md) document the separately rendered third figure.

```bash
python scripts/make_project_figures.py . figure-build report/figures/source/schematic-mri.png --sprite report/figures/source/anatomy-illustrations.png
```

| Manuscript figure | PDF asset |
| --- | --- |
| 1. Study overview | [Single-column overview](figures/01a-study-overview-column.pdf) |
| 2. Ensemble size | [Single-column ensemble-size plot](figures/08b-ensemble-size-column.pdf) |
| 3. Qualitative segmentation results | [Single-column few-shot comparison](figures/fewshot-qualitative-column.pdf) |
