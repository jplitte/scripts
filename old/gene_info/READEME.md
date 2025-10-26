
Geneinfo:

It builds on Scanpy, Squidpy, and AnnData, and provides reproducible pipelines for species deconvolution, ortholog mapping, and cell-type classification.

Overview

The workflow integrates AnnData .h5ad objects or equivalent Parquet exports:

File	Description
obs.parquet	Cell-level metadata (cell_id, spatial coords, Leiden cluster, etc.)
var.parquet	Gene-level metadata (gene_id, gene_symbol, etc.)
X_long.parquet	Expression matrix in tall format (rows = cell × gene)

Workflow Summary
        .h5ad / Parquet
               ↓
    ┌──────── X_long.parquet ───────┐
    │                               │
var.parquet                   obs.parquet
    │                               │
    ▼                               ▼
gene_info.Resolver   obs cell clusters
(Ensembl + HPA)                       │
    ▼                                 │
  var_annot.parquet                   │
    ▼                                 │
  Join → per-cell species counts      │
    ▼                                 │
  Aggregate / classify species        │
    ▼                                 │
  Assign cell types (HPA/markers)     │
    ▼                                 │
 Differential Expression / Plots

Stage 1: Input Data

Start from either:

a unified .h5ad file containing layers and metadata, or

Parquet exports (obs.parquet, var.parquet, X_long.parquet).

These files can be produced using the mtx_to_tall_parquet.py converter.

Stage 2: Gene-Level Annotation

Annotate genes via gene_info.resolver:

Adds columns for:

species (human / pig)

ortholog_group

homology_type (1:1, 1:many)

percent_identity

cell_type_specificity (from HPA)

Saves as var_annot.parquet.

This enrichment is performed using local or fetched data from Ensembl, HPA, and ortholog CSVs created by the builder scripts.

Stage 3: Merge Expression and Gene Info

Join the tall expression matrix with annotated gene data:

X_long_annot = X_long.merge(var_annot, on='gene_id', how='left')


Each row now carries:

cell_id | gene_id | count | species | ortholog_group | category

Stage 4: Per-Cell Summaries

Aggregate gene-level counts by species:

cell_sums = (
  X_long_annot.groupby(['cell_id', 'species'])
              .agg(total_counts=('count','sum'))
              .reset_index()
)


Pivot to wide form:

cell_metrics = cell_sums.pivot(
    index='cell_id', columns='species', values='total_counts'
).fillna(0)

cell_metrics['human_frac'] = (
    cell_metrics['human'] / (cell_metrics['human'] + cell_metrics['pig'] + 1e-6)
)
cell_metrics['pig_frac'] = 1 - cell_metrics['human_frac']


Outputs:

Total reads per cell (human/pig)

Fraction and log-ratio metrics

Number of expressed genes and ortholog diversity

Stage 5: Species Classification

Each cell is classified using customizable thresholds:

def classify_species(row, min_frac=0.9):
    if row['human_frac'] >= min_frac:
        return 'human'
    elif row['pig_frac'] >= min_frac:
        return 'pig'
    else:
        return 'dual'


Results in:

human-dominant

pig-dominant

dual-expressing (chimeric)

Saved as cell_species.parquet.

Stage 6: Cell Type Annotation

Two complementary strategies are supported:

(A) Cluster-Based (Unsupervised)

Uses obs['leiden'] or other clustering labels

Identify marker genes per cluster with scanpy.tl.rank_genes_groups()

Match marker lists against public marker databases:

CellMarker, PanglaoDB, Human Protein Atlas, or local curated markers

Implemented via xeno_partition_tools.classify_online.OnlineClassifier

(B) Reference-Based (Supervised)

Optionally map to reference atlases (Azimuth, CellTypist)

Compute correlation of each cell’s expression profile against known reference cell-type signatures

Each cell (or cluster) gets:

obs.cell_type
obs.species_mix

Stage 7: Visualization and Downstream Analysis

Species Composition

Scatter: human_frac vs total counts

Histogram: human/pig ratios per cell type

Spatial maps using Squidpy

Differential Expression (DEG)

Dual vs Single species cells

Compare per cell type:
dual_endothelial vs human_endothelial

Run via scanpy.tl.rank_genes_groups() or statsmodels

Ortholog Concordance

Within dual cells, compare human/pig ortholog pairs

Compute per-gene ratio and variance

Identify asymmetric ortholog expression patterns

Stage 8: Outputs and Caching
File	Description
var_annot.parquet	Annotated gene table with species & orthology
cell_species.parquet	Per-cell species classification
obs_annot.parquet	Cell-level metadata with cell types & species mix
de_results.parquet	Differential expression outputs
plots/*.png	Optional scatter, UMAP, and spatial maps

All intermediate outputs are Parquet for speed, reproducibility, and reusability.

CLI Integration

Each stage can be run independently via CLI or composed into a full pipeline:

xpt-build-gene-species --var out/var.parquet
xpt-aggregate-species --expr out/X_long.parquet --var out/var_annot.parquet
xpt-classify-species --metrics out/cell_metrics.parquet
xpt-annotate-celltypes --obs out/obs.parquet --markers out/resources/unified_markers.parquet
xpt-run-de --obs out/obs_annot.parquet --species dual --ref human

Core Dependencies

Python 3.11+

scanpy, squidpy, pandas, numpy, pyarrow, dask

biopython, pyfaidx (for FASTA operations)

requests, beautifulsoup4 (for online marker fetching)

Optional: bedtools, mafft, EMBOSS cons

Citation and Provenance

Orthology: Ensembl Compara

Cell Markers: CellMarker 2.0

PanglaoDB: https://panglaodb.se/

Human Protein Atlas: https://www.proteinatlas.org/

Reference Atlases: Azimuth
, CellTypist

Summary
Stage	Input	Output	Purpose
1	.h5ad / Parquet	Parquet tables	Efficient I/O
2	var.parquet	var_annot.parquet	Gene orthology & species annotation
3	X_long + var_annot	Annotated expression	Join expression with species info
4	Annotated matrix	cell_metrics.parquet	Aggregate per-cell species totals
5	Metrics	cell_species.parquet	Classify human / pig / dual cells
6	Annotated obs	obs_annot.parquet	Cell type assignment
7	Combined	de_results.parquet	Differential & ratio analyses
