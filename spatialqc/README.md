# xenoqc

Modular, Python-first QC + spatial analysis toolkit for xenotranscriptomics.

## Install (editable)

```bash
pip install -e .
```

## CLI examples

```bash
xenoqc prep species-counts --h5ad sample.h5ad --out-h5ad sample_counts.h5ad
xenoqc qc entropy --h5ad sample_counts.h5ad --out-h5ad sample_entropy.h5ad
xenoqc stats spatialde --h5ad spatial.h5ad --outdir out/spatialde
xenoqc qc wordmap --h5ad sample.h5ad --outdir out/
```
