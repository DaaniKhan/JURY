# JURY

**A Comprehensive Training-Free to Fully-Supervised Framework for Evaluating Chemical Language Models**

JURY evaluates chemical language models from frozen embeddings. Ten pretrained models (masked encoders, causal decoders, encoder–decoders) and an ECFP fingerprint baseline are read by four probes of increasing supervision:

| Probe | Supervision |
|---|---|
| Neighbourhood | training-free |
| Cluster | training-free |
| Linear | trained |
| Nonlinear | trained |

They are evaluated on the 73 ADMET tasks of DeepPK (49 classification, 24 regression). Scores are skill-normalised against a RANDOM chance floor, ranked within each probe, and compared across probes.

Paper: **Preprint** [JURY](https://www.researchsquare.com/article/rs-10420771/v1)

<p align="center">
  <img src="methodology_figure.png" alt="Overview of the JURY evaluation framework" width="100%">
</p>

*Overview of the JURY evaluation framework. Frozen embeddings from ten chemical language models and the ECFP baseline are read by four probes (a–d), the first two training-free and the last two trained, shown on an example classification task (class 0, class 1) and a regression task. Scores are converted to skill scores, ranked within each probe, and compared across probes.*

## Repository layout

All code is in `main/`. Run every command from inside `main/`.

```
.
├── README.md
└── main/
    │  # Main pipeline, in run order
    ├── data.py                  download the 73 DeepPK datasets into data/
    ├── extract_embeddings.py    cache embeddings of the 10 models
    ├── ecfp_embeddings.py       cache ECFP fingerprints
    ├── run_probes.py            run the four probes, write predictions/
    ├── metrics.py               metrics + bootstrap CIs + RANDOM floors; --merge_mlpfull
    ├── aggregate.py             skill-score normalisation and ranking
    ├── stats.py                 Friedman/Nemenyi, Kendall tau-b and W
    │
    │  # Shared modules (not run directly, except probe_engine for a single cell)
    ├── config.py                all experiment settings and paths
    ├── embedding_utils.py       dataset loader, model loaders, embedding extraction
    ├── probe_engine.py          the four probes
    │
    │  # Control and scaffold analyses
    ├── make_scaffold_split.py   Bemis-Murcko scaffold re-split
    ├── similarity_strata.py     performance by train-test similarity
    ├── constant_baseline.py     constant-predictor baseline for regression
    ├── control_features.py      cache descriptor and Morgan-count control features
    ├── extract_random_init.py   embeddings from randomly initialised models
    ├── make_control_tasks.py    Hewitt-Liang control tasks
    ├── control_analysis.py      selectivity and control comparisons
    │
    │  # Supplementary and robustness analyses
    ├── curves_extended.py       extended k / shot curves
    ├── robustness_tanimoto.py   cosine vs Tanimoto kNN for ECFP
    └── robustness_lambda.py     ridge lambda sensitivity
```

## Environment Setup

Tested with Python 3.10.19 on Linux (x86_64).

```bash
conda create -n jury python=3.10
conda activate jury

# PyTorch (CUDA 11.8 build used here)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118

pip install numpy==1.26.4 pandas==2.3.3 scipy==1.15.3 scikit-learn==1.7.2 \
            pyarrow==24.0.0 rdkit==2026.3.3 transformers==4.48.0 \
            tqdm==4.67.1 requests==2.32.5
```

## Data

The 73 ADMET datasets (49 classification, 24 regression) come from DeepPK (Myung et al., 2024). Download and arrange them with:

```bash
python data.py
```

It downloads `https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/<dataset>.zip` for each dataset and writes:

```
data/
└── <dataset>/          # 73 folders, e.g. ames, bbb_cns, caco2_reg
    ├── train.csv
    ├── test.csv
    └── val.csv         # if provided; not used by the pipeline
```

The pipeline reads only `train.csv` and `test.csv`. Each needs the columns `smiles_standarized` and `label`.

## Main pipeline

Run everything from `main/`. The flow is: embeddings → probe predictions → metrics → ranking → statistics.
`--workers` and `--cpus` set the parallelism (default: 1 worker).

Every option of each script below can be listed with `python <script> --help` (or `-h`).

### Step 1. Extract embeddings
Caches the embeddings of the 10 models, then the ECFP baseline, in `embeddings_cache/`.
```bash
python extract_embeddings.py --data_dir data --device cuda
python ecfp_embeddings.py
```

### Step 2. Run the probes
Runs the Neighbourhood, Cluster, Linear and Nonlinear probes, with the Nonlinear Probe at its few-shot budgets. Writes `predictions/`.
```bash
python run_probes.py
```

### Step 3. Compute metrics
Test-set metrics, bootstrap confidence intervals and the RANDOM chance floor. Writes `metrics_long.parquet`.
```bash
python metrics.py
```

### Step 4. Nonlinear Probe at full supervision
Trains the Nonlinear Probe on the entire training set, the paper's full-supervision point.
```bash
python run_probes.py --mlp_full             # -> predictions_mlpfull/

mkdir -p metrics_mlpfull
python metrics.py --predictions_dir predictions_mlpfull --out metrics_mlpfull/metrics_long.parquet

python metrics.py --merge_mlpfull metrics_long.parquet metrics_mlpfull/metrics_long.parquet metrics_long_combined.parquet
```
The last command adds the full-train MLP rows to `metrics_long.parquet` and writes `metrics_long_combined.parquet`.

### Step 5. Normalise and rank
Skill-score normalisation against the RANDOM floor, then per-dataset and average ranks.
```bash
python aggregate.py --metrics metrics_long_combined.parquet
```
Writes `aggregated.parquet`, `aggregated_per_dataset.parquet` and `aggregate_qa.json`.

### Step 6. Statistics
Friedman and Nemenyi tests, plus Kendall τ-b and W between probes. Writes `stats/`.
```bash
python stats.py
```

## Further analyses

Run from `main/`.
The scaffold and control runs use headline operating points only. 

## A. Controls and scaffold

**A1. Scaffold split.** Needs: Step 1.
```bash
python make_scaffold_split.py
python run_probes.py --probes knn ridge kmeans --data_dir data_scaffold --cache_dir embeddings_cache_scaffold --out_dir predictions_scaffold 
python run_probes.py --mlp_full --data_dir data_scaffold --cache_dir embeddings_cache_scaffold --out_dir predictions_scaffold 
mkdir -p metrics_scaffold
python metrics.py --predictions_dir predictions_scaffold --data_dir data_scaffold --out metrics_scaffold/metrics_long.parquet
```

**A2. Similarity strata.** Needs: Steps 1, 2, 4 and A1.
```bash
python similarity_strata.py sim --name random   --data_dir data          --cache_dir embeddings_cache
python similarity_strata.py sim --name scaffold --data_dir data_scaffold --cache_dir embeddings_cache_scaffold
python similarity_strata.py strata \
    --split random   predictions          predictions_mlpfull   similarity_out/maxsim_random.parquet \
    --split scaffold predictions_scaffold predictions_scaffold  similarity_out/maxsim_scaffold.parquet
```

**A3. Constant-predictor baseline.** Needs: Step 4.
```bash
python constant_baseline.py \
    --split random   data          metrics_long_combined.parquet
```

**A4. Descriptor and Morgan-count controls.** Needs: Step 1.
```bash
python control_features.py
CTRL="DESC6 RDKITDESC MORGANC_R1 MORGANC_R2 MORGANC_R3"
python run_probes.py --probes knn ridge kmeans --cache_dir embeddings_cache_controls --out_dir predictions_controls --sources $CTRL
python run_probes.py --mlp_full --cache_dir embeddings_cache_controls --out_dir predictions_controls --sources $CTRL
mkdir -p metrics_controls
python metrics.py --predictions_dir predictions_controls --out metrics_controls/metrics_long.parquet
```

**A5. Randomly initialised encoders.** Needs: Step 1.
```bash
python extract_random_init.py
RI=$(echo RANDINIT__{fabikru__MolEncoder,jonghyunlee__MolGPT_pretrained_by_ZINC15,sagawa__ZINC_t5_v2}__s{0,1,2})
python run_probes.py --probes knn ridge kmeans --cache_dir embeddings_cache_randinit --out_dir predictions_randinit --sources $RI
python run_probes.py --mlp_full --cache_dir embeddings_cache_randinit --out_dir predictions_randinit --sources $RI
mkdir -p metrics_randinit
python metrics.py --predictions_dir predictions_randinit --out metrics_randinit/metrics_long.parquet
```

**A6. Hewitt–Liang control tasks.** Needs: Step 1.
```bash
python make_control_tasks.py
for d in 0 1 2; do
  python run_probes.py --probes knn ridge kmeans --data_dir data_control/draw$d --out_dir predictions_hl$d
  python run_probes.py --mlp_full --data_dir data_control/draw$d --out_dir predictions_hl$d 
  mkdir -p metrics_hl$d
  python metrics.py --predictions_dir predictions_hl$d --data_dir data_control/draw$d --out metrics_hl$d/metrics_long.parquet
done
```

**A7. Control analysis.** Needs: Steps 4 and 5 (`metrics_long_combined.parquet`, `aggregate_qa.json`) and A4, A5, A6.
```bash
python control_analysis.py \
    --real     metrics_long_combined.parquet \
    --features metrics_controls/metrics_long.parquet \
    --randinit metrics_randinit/metrics_long.parquet \
    --hl draw0=metrics_hl0/metrics_long.parquet draw1=metrics_hl1/metrics_long.parquet draw2=metrics_hl2/metrics_long.parquet \
    --real_qa aggregate_qa.json --out_dir controls_analysis
```

## B. Supplementary (optional)

**B1. Extended curves.** Needs: Step 1.
```bash
python run_probes.py --extended
python curves_extended.py
```

**B2. ECFP: cosine vs Tanimoto k-NN.** Needs: Steps 1 and 2.
```bash
python run_probes.py --knn_tanimoto
python robustness_tanimoto.py
```

**B3. Ridge λ sensitivity.** Needs: Step 2.
```bash
python run_probes.py --ridge_lambda 0.1 10 
python robustness_lambda.py
```

## Citation

```bibtex
@misc{khan2026jury,
  title        = {JURY: A Comprehensive Training-Free to Fully-Supervised Framework for Evaluating Chemical Language Models},
  author       = {Khan, Daanish Uddin and Aamer, Naafey and Sajjad, Muhammad and Vollmer, Sebastian and Dengel, Andreas and Asim, Muhammad Nabeel},
  year         = {2026},
  month        = aug,
  howpublished = {Research Square preprint (Version 1)},
  doi          = {10.21203/rs.3.rs-10420771/v1},
  url          = {https://doi.org/10.21203/rs.3.rs-10420771/v1}
}
```
