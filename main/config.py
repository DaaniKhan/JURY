"""
config.py — Frozen configuration for the frozen-representation probing benchmark.

Single source of truth. Every downstream script (probe engine, orchestrators,
metrics, aggregation, statistics, plotting) imports from here. Nothing about the
experiment is implicit or duplicated across files.

Design commitments encoded here (see manuscript Methods):
  * 12 evaluation SOURCES = 10 frozen molecular LMs + ECFP fingerprint baseline
    + a RANDOM chance-floor (eval-time only, not an embedding source).
  * 4 PROBES along a supervision gradient, each applied identically to
    classification and regression, each with ONE declared metric and a declared
    standardization rule.
  * Sweeps are DATA-DRIVEN where they must be (shots) and a FIXED design choice
    where derivation would smuggle in an arbitrary constant (k). Values below were
    produced against the actual DeepPK train splits.
  * Variance via test-set BOOTSTRAP (uniform across all probes); stochastic probes
    additionally averaged over SEEDS before bootstrapping.
  * Primary metrics AUROC (clf) / MAE (reg); secondary AUPRC / Spearman in
    supplementary; RMSE / R2 / Pearson computed but never featured.
"""

from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# SOURCES  (10 models + ECFP + RANDOM)
# ──────────────────────────────────────────────────────────────────────────────

# Canonical HuggingFace identifiers for the 10 frozen molecular language models.
# Order is fixed for reproducible iteration.
MODELS = [
    "ibm-research/MoLFormer-XL-both-10pct",
    "DeepChem/ChemBERTa-77M-MLM",
    "ibm-research/GP-MoLFormer-Uniq",
    "jonghyunlee/MolGPT_pretrained-by-ZINC15",
    "sagawa/ZINC-t5-v2",
    "UdS-LSV/smole-bart",
    "unikei/bert-base-smiles",
    "jonghyunlee/ChemBERT_ChEMBL_pretrained",
    "ChemFM/ChemFM-3B",
    "fabikru/MolEncoder",
]

# Non-neural baseline sources. ECFP is a real cached "embedding" (computed by
# ecfp_embeddings.py). RANDOM is an eval-time chance-floor predictor (no embedding):
# AUROC 0.5 / label-shuffle MAE, used only to anchor the bottom of per-dataset
# normalization so "near the floor" is literal, not relative.
ECFP_SOURCE = "ECFP"
RANDOM_SOURCE = "RANDOM"

# Sources that carry cached embeddings and pass through the four probes unchanged.
EMBEDDING_SOURCES = MODELS + [ECFP_SOURCE]

# Full source set for aggregation/statistics (RANDOM appended at metric time).
ALL_SOURCES = MODELS + [ECFP_SOURCE, RANDOM_SOURCE]


def model_to_filename(name: str) -> str:
    """Filesystem-safe key used in cache/prediction paths. Matches existing caches."""
    return name.replace("/", "__").replace("-", "_")


# Filename-safe keys (precomputed for convenience).
MODEL_KEYS = [model_to_filename(m) for m in MODELS]
ECFP_KEY = ECFP_SOURCE          # no slashes/dashes; stays as-is
RANDOM_KEY = RANDOM_SOURCE

# Reviewer point 3 control sources. Graded, NEVER ranked: deliberately NOT part of
# EMBEDDING_SOURCES / ALL_SOURCES / MODELS, so the 11-source ranking, Friedman/Nemenyi and
# tau-b are unchanged. Cache / prediction directory keys:
#   fixed feature sources -> CONTROL_FEATURE_KEYS
#   random-init models    -> f"{RANDINIT_PREFIX}__{model key}__s{init seed}"
CONTROL_FEATURE_KEYS = ["DESC6", "RDKITDESC", "MORGANC_R1", "MORGANC_R2", "MORGANC_R3"]
RANDINIT_PREFIX = "RANDINIT"

# Display names for figures/tables. Keyed by BOTH the filename-safe form and the
# bare suffix variants seen in older result files, so every loader resolves.
MODEL_RENAME = {
    "ibm_research__MoLFormer_XL_both_10pct":    "MoLFormer-XL",
    "DeepChem__ChemBERTa_77M_MLM":              "ChemBERTa-77M",
    "ibm_research__GP_MoLFormer_Uniq":          "GP-MoLFormer",
    "jonghyunlee__MolGPT_pretrained_by_ZINC15": "MolGPT",
    "sagawa__ZINC_t5_v2":                       "ZINC-T5",
    "UdS_LSV__smole_bart":                      "smole-bart",        # official HF name (lowercase)
    "unikei__bert_base_smiles":                 "bert-base-smiles",  # official HF name (lowercase)
    "jonghyunlee__ChemBERT_ChEMBL_pretrained":  "ChemBERT-ChEMBL",   # ChemBERT (NOT ChemBERTa) — distinct model
    "ChemFM__ChemFM_3B":                        "ChemFM-3B",
    "fabikru__MolEncoder":                      "MolEncoder",
    "ECFP":                                     "ECFP",
    "RANDOM":                                   "Random",
}

# ──────────────────────────────────────────────────────────────────────────────
# PROBES  (4 along a supervision gradient)
# ──────────────────────────────────────────────────────────────────────────────

PROBES = ["knn", "ridge", "kmeans", "mlp"]

# Per-probe declared metric space + standardization + which tasks it runs.
# 'metric' here is the GEOMETRY metric the probe is defined on (not the scoring
# metric); it is part of the probe's identity and stated in Methods.
PROBE_SPEC = {
    "knn": {
        "geometry_metric": "cosine",
        "standardize": False,          # cosine is scale-invariant by construction
        "tasks": ("classification", "regression"),
        "trained": False,
        "swept": None,
        "property": "local label continuity",
    },
    "ridge": {
        "geometry_metric": "euclidean_linear",
        "standardize": True,           # per-dim z-score, train-fit, applied to test
        "tasks": ("classification", "regression"),
        "trained": False,              # closed-form solve, no iterative optimization
        "swept": None,
        "property": "global linear decodability",
    },
    "kmeans": {
        "geometry_metric": "euclidean",
        "standardize": True,           # unstandardized Euclidean clustering tracks scale, not structure
        "tasks": ("classification", "regression"),
        "trained": False,              # labels used only for cluster readout
        "swept": "k",
        "property": "label-free geometric salience",
    },
    "mlp": {
        "geometry_metric": "learned",
        "standardize": True,           # input z-score, train-fit
        "tasks": ("classification", "regression"),
        "trained": True,
        "swept": "shots",
        "property": "nonlinear supervision-dependent decodability",
    },
}

# ──────────────────────────────────────────────────────────────────────────────
# RIDGE PROBE
# ──────────────────────────────────────────────────────────────────────────────

# Single fixed L2 penalty, NEVER tuned per model/dataset. With per-dimension
# standardization (PROBE_SPEC['ridge']['standardize']=True) every feature is unit
# variance, so this penalty is scale-comparable across all sources despite differing
# embedding dimensionality and norm. Guarantees (X^T X_std + λI) is positive-definite,
# so the closed-form solve is stable even when D > n. Reported λ-sensitivity
# {0.1, 1, 10} in supplementary confirms rankings are invariant to this choice.
RIDGE_LAMBDA = 1.0
RIDGE_LAMBDA_SENSITIVITY = [0.1, 1.0, 10.0]   # supplementary robustness only

# ──────────────────────────────────────────────────────────────────────────────
# K-MEANS PROBE
# ──────────────────────────────────────────────────────────────────────────────

KMEANS_N_INIT = 10
# NOTE on randomness: do NOT pin a single global k-means random_state. Each outer
# SEED (below) is passed into KMeans(random_state=seed) so the 5 seeded runs are
# genuinely distinct and seed-averaging produces real variance. n_init=10 still runs
# 10 best-of inits *within* each seeded run. (Pinning a fixed state would make all 5
# seed runs identical, making seed-averaging a no-op for k-means.)
# Cluster degeneracy is DISCLOSED, not gated: at each k the probe records the
# fraction of empty clusters and clusters below this size. These are diagnostics
# only — they never cap k or alter scoring.
KMEANS_UNDERFILLED_THRESHOLD = 5

# ──────────────────────────────────────────────────────────────────────────────
# MLP PROBE
# ──────────────────────────────────────────────────────────────────────────────

MLP_HIDDEN_DIM = 128
MLP_N_EPOCHS = 500
MLP_LR = 1e-3
MLP_WEIGHT_DECAY = 1e-4

# ──────────────────────────────────────────────────────────────────────────────
# SWEEPS  (produced by audit_sweeps.py against actual DeepPK train splits)
# ──────────────────────────────────────────────────────────────────────────────

MIN_TRAIN_SIZE = 122                      # smallest train split (bbb_cns, regression)

# Regression few-shot ceiling = train size of smallest regression set.
#   binding dataset = bbb_cns (n_train=122) -> largest pow2 <= 122 = 64
SHOT_SWEEP_REGRESSION = [2, 4, 8, 16, 32, 64]

# Classification few-shot ceiling = 2 x smallest minority-class count (stratified draw).
#   binding dataset = bee_tox (minority=73, 2x=146) -> largest pow2 <= 146 = 128
SHOT_SWEEP_CLASSIFICATION = [2, 4, 8, 16, 32, 64, 128]

# Unified shot sweep = intersection. Use ONLY for cross-task statements at a shared
# shot count.  ceiling = min(reg=122, clf=146) = 122 -> 64
SHOT_SWEEP_PRIMARY = [2, 4, 8, 16, 32, 64]

# K sweep: FIXED design choice (NOT data-derived). Swept well past the 2-class signal
# to test whether finer sub-structure aligns with labels. The k-means probe is
# task-agnostic (positive-rate readout for classification, within-cluster mean for
# regression), so it runs on ALL datasets — the binding set is the smallest dataset
# overall, bbb_cns (n_train ~122). Bounded at 32 so every dataset stays non-degenerate:
# at k=32 that is ~3.8 points/cluster. The per-k empty/under-filled cluster diagnostic
# justifies this ceiling empirically rather than by assertion. Higher k (64..512) lives
# only in the extended large-subset panel.
K_SWEEP_PRIMARY = [2, 4, 8, 16, 32]

# Extended sweep for the large-dataset-subset SUPPLEMENTARY panels only (shots and k),
# always reported with n_datasets annotated per sweep point.
SWEEP_EXTENDED = [2, 4, 8, 16, 32, 64, 128, 256, 512]


def shot_sweep_for(task_type: str) -> list:
    """Within-task shot sweep at that task's own honest ceiling."""
    if task_type == "classification":
        return list(SHOT_SWEEP_CLASSIFICATION)
    if task_type == "regression":
        return list(SHOT_SWEEP_REGRESSION)
    raise ValueError(f"unknown task_type: {task_type}")


# ──────────────────────────────────────────────────────────────────────────────
# VARIANCE  (seeds + bootstrap)
# ──────────────────────────────────────────────────────────────────────────────

# Seeds: averaged (before bootstrapping) for the two stochastic probes only
# (kmeans init, mlp init+sampling). Training-free deterministic probes ignore these.
SEEDS = [0, 1, 2, 3, 4]

# Bootstrap: test-set resampling at metric time — the single uniform variance source
# across ALL probes (the deterministic ones have no seed variance, so resampling is
# the only way to attach comparable CIs). Cheap: recomputes metrics on cached
# per-sample predictions, no probe re-fits.
BOOTSTRAP_B = 1000
BOOTSTRAP_CI = 0.95
BOOTSTRAP_SEED = 12345                    # for reproducible resample draws

# ──────────────────────────────────────────────────────────────────────────────
# METRICS
# ──────────────────────────────────────────────────────────────────────────────

# Primary: featured in main figures; carries all aggregation + significance tests.
PRIMARY_METRIC = {"classification": "auroc", "regression": "mae"}
# Secondary: supplementary robustness only (same predictions, no re-runs) —
# confirms the instability conclusion is metric-independent.
SECONDARY_METRIC = {"classification": "auprc", "regression": "spearman"}
# Computed and stored, but never promoted to main text (redundant / unstable on
# small sets).
TERTIARY_METRICS = {"classification": [], "regression": ["rmse", "r2", "pearson"]}

# Direction registry: True = higher is better. Used by normalization + ranking.
METRIC_HIGHER_IS_BETTER = {
    "auroc": True, "auprc": True, "spearman": True, "pearson": True, "r2": True,
    "mae": False, "rmse": False, "mse": False,
}

# ──────────────────────────────────────────────────────────────────────────────
# AGGREGATION
# ──────────────────────────────────────────────────────────────────────────────

# Per-dataset min-max normalization is anchored with the RANDOM floor at 0 so a
# model "near the floor" is literal. Average rank is reported ALONGSIDE a
# magnitude-preserving score-gap aggregate so statistically tied models are not
# presented as reordering.
NORMALIZE_FLOOR_ANCHOR = RANDOM_SOURCE
AGGREGATIONS = ["average_rank", "normalized_gap"]

# ──────────────────────────────────────────────────────────────────────────────
# STATISTICS
# ──────────────────────────────────────────────────────────────────────────────

# Per-probe omnibus across sources, then post-hoc, then critical-difference diagram.
FRIEDMAN_ALPHA = 0.05
NEMENYI_ALPHA = 0.05
# Headline instability statistic: cross-probe Kendall tau between model orderings,
# with bootstrap CIs — turns "rankings reorder across probes" into a tested number.
RANK_CORRELATION = "kendall"

# ──────────────────────────────────────────────────────────────────────────────
# ECFP BASELINE
# ──────────────────────────────────────────────────────────────────────────────

ECFP_RADIUS = 2          # Morgan radius 2  (ECFP4-equivalent)
ECFP_N_BITS = 2048       # standard fixed-length bit vector

# METRIC TREATMENT: ECFP passes through each probe under that probe's declared
# UNIFORM metric (kNN=cosine, ridge/kmeans=Euclidean on z-scored bits), exactly like
# every neural source — NOT under Tanimoto/Butina, the conventional fingerprint
# similarity. This is deliberate: the probes are fixed instruments applied identically
# to all sources, so per-source metric switching would break the comparison. The
# departure from fingerprint convention is disclosed in Methods, and the one
# supplementary robustness check below confirms it does not change ECFP's ranking.
ECFP_KNN_TANIMOTO_CHECK = True   # supplementary only: re-run ECFP-kNN under Tanimoto to confirm ranking invariance

# ──────────────────────────────────────────────────────────────────────────────
# ADMET CATEGORY MAP  (per-dataset, sourced from the official DeepPK data page)
# ──────────────────────────────────────────────────────────────────────────────
#
# Keyed by dataset dir/zip stem (matches data.py and the embeddings_cache layout).
# Category names follow the paper's taxonomy; DeepPK's "General Properties" is
# rendered as "Physicochemical". Counts verified against the manuscript's Figure 1 /
# Section 2.1: 8 Absorption, 5 Distribution, 13 Metabolism, 3 Excretion, 35 Toxicity,
# 9 Physicochemical = 73 datasets. Used only at aggregation/visualization time
# (Phases 5 & 7) to produce ADMET-category breakdowns of the results; carried onto
# every metrics row so per-category views are a simple groupby.

DATASET_CATEGORY = {
    # Absorption (8)
    "caco2_reg": "Absorption", "f20": "Absorption", "hia": "Absorption",
    "mdck": "Absorption", "ob": "Absorption", "pgp_inhibitor": "Absorption",
    "pgp_substrate": "Absorption", "skin_permeability": "Absorption",
    # Distribution (5)
    "bbb_cns": "Distribution", "bbb_logbb": "Distribution", "fu": "Distribution",
    "ppb": "Distribution", "vd": "Distribution",
    # Metabolism (13)
    "bcrp": "Metabolism", "cyp1a2_inhibitor": "Metabolism", "cyp1a2_substrate": "Metabolism",
    "cyp2c19_inhibitor": "Metabolism", "cyp2c19_substrate": "Metabolism",
    "cyp2c9_inhibitor": "Metabolism", "cyp2c9_substrate": "Metabolism",
    "cyp2d6_inhibitor": "Metabolism", "cyp2d6_substrate": "Metabolism",
    "cyp3a4_inhibitor": "Metabolism", "cyp3a4_substrate": "Metabolism",
    "oatp1b1": "Metabolism", "oatp1b3": "Metabolism",
    # Excretion (3)
    "cl": "Excretion", "oct2": "Excretion", "t0.5": "Excretion",
    # Toxicity (35)
    "ames": "Toxicity", "avian_tox": "Toxicity", "bee_tox": "Toxicity",
    "bioconcF": "Toxicity", "biodegradation": "Toxicity", "carcinogenicity": "Toxicity",
    "crustacean": "Toxicity", "dili": "Toxicity", "eye_corrosion": "Toxicity",
    "eye_irritation": "Toxicity", "fdamdd_reg": "Toxicity", "h_ht": "Toxicity",
    "herg": "Toxicity", "fm_reg": "Toxicity", "lc50dm": "Toxicity",
    "micronucleus_tox": "Toxicity", "nr_ahr": "Toxicity", "nr_ar": "Toxicity",
    "nr_ar_lbd": "Toxicity", "nr_aromatase": "Toxicity", "nr_er": "Toxicity",
    "nr_er_lbd": "Toxicity", "nr_gr": "Toxicity", "nr_ppar_gamma": "Toxicity",
    "nr_tr": "Toxicity", "pyriformis_reg": "Toxicity", "rat_acute_reg": "Toxicity",
    "rat_chronic": "Toxicity", "respiratory_tox": "Toxicity", "skin_sens": "Toxicity",
    "sr_are": "Toxicity", "sr_atad5": "Toxicity", "sr_hse": "Toxicity",
    "sr_mmp": "Toxicity", "sr_p53": "Toxicity",
    # Physicochemical (9)  — DeepPK "General Properties"
    "bp": "Physicochemical", "hydrationE": "Physicochemical", "logd": "Physicochemical",
    "logp": "Physicochemical", "logs": "Physicochemical", "logvp": "Physicochemical",
    "mp": "Physicochemical", "pka": "Physicochemical", "pkb": "Physicochemical",
}

# Canonical category order for figures/tables.
ADMET_CATEGORY_ORDER = [
    "Absorption", "Distribution", "Metabolism", "Excretion", "Toxicity", "Physicochemical",
]


def category_for(dataset_name: str) -> str:
    """ADMET category for a dataset stem; 'Unknown' if unmapped (flag in QA)."""
    return DATASET_CATEGORY.get(dataset_name, "Unknown")


# ──────────────────────────────────────────────────────────────────────────────
# PATHS  (every script imports these — nothing hardcoded elsewhere)
# ──────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path("data")
EMBEDDINGS_CACHE_DIR = Path("embeddings_cache")
PREDICTIONS_DIR = Path("predictions")          # predictions/{probe}/{dataset}/{source}__{sweep}__{seed}.npz
METRICS_LONG_PATH = Path("metrics_long.parquet")
AGGREGATED_PATH = Path("aggregated.parquet")
STATS_DIR = Path("stats")
FIGURES_DIR = Path("figures")

# Columns the pipeline expects in every train/test CSV.
SMILES_COL = "smiles_standarized"
LABEL_COL = "label"


def detect_task_type(unique_label_values) -> str:
    """Pipeline-wide task-type detection: labels subset of {0,1} => classification."""
    return "classification" if set(unique_label_values).issubset({0, 1}) else "regression"