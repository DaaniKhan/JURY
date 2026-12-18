"""
probe_engine.py — Phase 2 probing engine for the frozen-representation benchmark.

Single, config-driven engine
that evaluates the four probes on FROZEN, CACHED
embeddings. No backbone, tokenizer, or embedding extraction is ever invoked here —
this module reads the .pt caches produced earlier (neural caches already exist;
ECFP cache produced by ecfp_embeddings.py) and nothing else.

Scope (deliberate, see handover):
  * ONE invocation == ONE cell = (probe, dataset, source, sweep-point, seed).
    Loops over sources / datasets / sweep points / seeds are the Phase-3
    orchestrators' job, NOT this engine's.
  * Every experiment constant comes from config.py. Nothing is hardcoded here.
  * Probes are pure functions of (Xtr, ytr, Xte, task_type, params). They hold no
    global state and read no config directly — all parameters are passed in.
  * Deterministic probes (knn, ridge) take no seed. Stochastic probes (kmeans, mlp)
    are seeded from the cell's `seed` so the 5-seed averaging in Phase 4 sees REAL,
    REPRODUCIBLE variance.
  * Output: per-test-sample (score, label, raw-row index) persisted to
    predictions/{probe}/{dataset}/{source}__{sweep}__{seed}.npz  (NaN-free).

NO metric computation, aggregation, bootstrap, or RANDOM injection happens here —
those are Phase 4+. RANDOM is rejected as a source by construction (it carries no
embeddings).

Run one cell, e.g.:
    python probe_engine.py --probe ridge --dataset bbb_cns --source ECFP \
        --data_dir ./data --cache_dir ./embeddings_cache --out_dir ./predictions
    python probe_engine.py --probe kmeans --dataset ames --source ECFP \
        --sweep_value 8 --seed 3 --data_dir ./data
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

import config

# torch is imported LAZILY (inside load_split, which reads .pt caches, and inside
# probe_mlp, which builds/trains the net). This keeps the module and the three
# deterministic probes (knn/ridge/kmeans) importable and unit-testable on numpy
# arrays in environments without the torch stack; only cache loading and the MLP
# path require torch.


# ──────────────────────────────────────────────────────────────────────────────
# SOURCE NAME NORMALIZATION
# ──────────────────────────────────────────────────────────────────────────────

# Canonical on-disk source keys (filesystem-safe), matching the cache layout
# embeddings_cache/{dataset}/{source_key}/{split}.pt and the prediction filenames.
VALID_SOURCE_KEYS = set(config.MODEL_KEYS) | {config.ECFP_KEY}

# Reviewer point 3 control sources (graded, never ranked). They are accepted by
# normalize_source but are NOT in VALID_SOURCE_KEYS, so nothing that iterates the 11 ranked
# sources changes. Keys: config.CONTROL_FEATURE_KEYS, or
# "{config.RANDINIT_PREFIX}__{model key}__s{init seed}" with a digits-only init seed.
CONTROL_FEATURE_KEYS = frozenset(config.CONTROL_FEATURE_KEYS)


def is_control_source_key(key: str) -> bool:
    if key in CONTROL_FEATURE_KEYS:
        return True
    prefix = config.RANDINIT_PREFIX + "__"
    if not key.startswith(prefix):
        return False
    model, sep, seed = key[len(prefix):].rpartition("__s")
    return bool(sep) and seed.isdigit() and model in set(config.MODEL_KEYS)


def normalize_source(source: str) -> str:
    """Map a user-supplied source (HF name OR filesystem-safe key) to the canonical
    on-disk key. RANDOM is rejected here: it has no embeddings and is injected only
    at metric time (Phase 4)."""
    if source == config.RANDOM_SOURCE or source == config.RANDOM_KEY:
        raise ValueError(
            "RANDOM is not an embedding source and cannot be probed. It is an "
            "eval-time chance-floor injected in Phase 4. Pass a model key or ECFP."
        )
    key = config.model_to_filename(source) if "/" in source else source
    if key not in VALID_SOURCE_KEYS and not is_control_source_key(key):
        raise ValueError(
            f"Unknown source '{source}' (resolved to key '{key}'). "
            f"Valid sources: {sorted(VALID_SOURCE_KEYS)}; control sources: "
            f"{sorted(CONTROL_FEATURE_KEYS)} or {config.RANDINIT_PREFIX}__<model key>__s<seed>"
        )
    return key


# ──────────────────────────────────────────────────────────────────────────────
# CACHE LOADING + LABEL ALIGNMENT
# ──────────────────────────────────────────────────────────────────────────────
#
# Cache schema (identical for neural and ECFP sources — see ecfp_embeddings.py):
#   {'embeddings': torch.Tensor (N_valid, D) float32,
#    'valid_indices': list[int]  (ascending raw-CSV row indices kept),
#    'n_total': int              (rows in the split CSV, pre-drop)}
#
# Labels live ONLY in the CSV. valid_indices index raw CSV rows, so labels for the
# cached embedding rows are df[LABEL_COL].values[valid_indices] — positional
# alignment, exactly the contract of the neural extractor and the ECFP writer. Each
# source aligns to ITS OWN valid_indices; drop sets need not match across sources.


def _cache_path(cache_dir: Path, dataset: str, source_key: str, split: str) -> Path:
    return Path(cache_dir) / dataset / source_key / f"{split}.pt"


def _csv_path(data_dir: Path, dataset: str, split: str) -> Path:
    return Path(data_dir) / dataset / f"{split}.csv"


def load_split(data_dir: Path, cache_dir: Path, dataset: str, source_key: str,
               split: str) -> dict:
    """Load one split's cached embeddings and align labels to the cached rows.

    Returns dict with:
        X            : np.ndarray (N_valid, D) float64   (embeddings, valid rows only)
        y            : np.ndarray (N_valid,)   float64   (labels for those rows)
        indices      : np.ndarray (N_valid,)   int64     (raw-CSV row indices kept)
        n_total      : int                                (rows in CSV pre-drop)
        n_dropped    : int                                (rows the source dropped)

    Hard-fails (no silent fallback) if the cache or CSV is missing, or if the cache
    schema / label coordinates are inconsistent — re-extraction is off the table.
    """
    cpath = _cache_path(cache_dir, dataset, source_key, split)
    if not cpath.exists():
        raise FileNotFoundError(
            f"Embedding cache not found: {cpath}\n"
            f"Caches are required (no re-extraction). Run ecfp_embeddings.py for "
            f"ECFP, or ensure the neural cache exists."
        )
    import torch  # lazy: needed only to read .pt caches
    cached = torch.load(cpath, map_location="cpu", weights_only=True)
    if set(cached.keys()) != {"embeddings", "valid_indices", "n_total"}:
        raise ValueError(f"Cache schema drift at {cpath}: keys={sorted(cached.keys())}")

    X = cached["embeddings"].to(torch.float64).numpy()      # (N_valid, D)
    valid_indices = list(cached["valid_indices"])
    n_total = int(cached["n_total"])

    if X.shape[0] != len(valid_indices):
        raise ValueError(
            f"Cache row/index mismatch at {cpath}: {X.shape[0]} rows vs "
            f"{len(valid_indices)} valid_indices."
        )

    cpath_csv = _csv_path(data_dir, dataset, split)
    if not cpath_csv.exists():
        raise FileNotFoundError(f"Label CSV not found: {cpath_csv}")
    df = pd.read_csv(cpath_csv)
    if config.LABEL_COL not in df.columns:
        raise ValueError(f"'{config.LABEL_COL}' missing from {cpath_csv}")

    if len(df) != n_total:
        raise ValueError(
            f"n_total mismatch for {dataset}/{source_key}/{split}: cache n_total="
            f"{n_total} but CSV has {len(df)} rows. Cache/label coordinate drift."
        )
    if valid_indices and (min(valid_indices) < 0 or max(valid_indices) >= n_total):
        raise ValueError(f"valid_indices out of [0,{n_total}) at {cpath}.")

    idx = np.asarray(valid_indices, dtype=np.int64)
    y = df[config.LABEL_COL].to_numpy()[idx].astype(np.float64)

    return {
        "X": np.ascontiguousarray(X),
        "y": y,
        "indices": idx,
        "n_total": n_total,
        "n_dropped": n_total - len(valid_indices),
    }


def infer_task_type(y_train: np.ndarray) -> str:
    """Pipeline-wide task detection (config.detect_task_type), on training labels."""
    return config.detect_task_type(set(np.unique(y_train).tolist()))


# ──────────────────────────────────────────────────────────────────────────────
# STANDARDIZATION  (train-fit z-score; zero-variance dims guarded to unit scale)
# ──────────────────────────────────────────────────────────────────────────────

def zscore_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma = np.where(sigma < 1e-12, 1.0, sigma)   # constant dims -> centered to 0
    return mu, sigma


def zscore_apply(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (X - mu) / sigma


# ──────────────────────────────────────────────────────────────────────────────
# PROBE 1 — kNN  (cosine, no standardization, deterministic, k = ALL train points)
# ──────────────────────────────────────────────────────────────────────────────

def _l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)   # zero vectors -> stay zero (no pull)
    return X / norms


def probe_knn(Xtr, ytr, Xte, task_type, **_) -> tuple[np.ndarray, dict]:
    """Local label continuity. Similarity-weighted over ALL training points
    (Nadaraya–Watson limit; no tunable k by design). Cosine similarity, negative
    similarities clipped to 0 (a similarity kernel is non-negative). If a test
    point has zero total weight, fall back to the training base rate (clf) / mean
    (reg). Identical mechanism for both tasks; only y differs (binary vs continuous)."""
    Xtr_n = _l2_normalize(Xtr)
    Xte_n = _l2_normalize(Xte)
    sims = Xte_n @ Xtr_n.T                 # (n_te, n_tr) cosine
    np.clip(sims, 0.0, None, out=sims)     # non-negative kernel
    wsum = sims.sum(axis=1)                # (n_te,)
    num = sims @ ytr                       # (n_te,)
    fallback = float(ytr.mean())
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = np.where(wsum > 0, num / wsum, fallback)
    diagnostics = {"n_zero_weight_test": int((wsum <= 0).sum())}
    return scores.astype(np.float64), diagnostics


def probe_knn_tanimoto(Xtr, ytr, Xte, task_type, **_) -> tuple[np.ndarray, dict]:
    """Phase-8 SUPPLEMENTARY variant of kNN for the ECFP source only: identical
    Nadaraya–Watson readout and zero-weight fallback as probe_knn, but the similarity
    kernel is Tanimoto (Jaccard) on the binary fingerprint bits instead of cosine.
    This is the fingerprint-native similarity; the check confirms ECFP's ranking is
    invariant to the cosine-vs-Tanimoto choice (config.ECFP_KNN_TANIMOTO_CHECK).

    For binary vectors a,b: T = c / (|a| + |b| - c), c = #shared 1-bits = a·b,
    |a| = popcount(a). Vectorized over all test×train pairs. Tanimoto is already in
    [0,1] and non-negative, so (unlike cosine) no negative-similarity clipping is
    needed. An all-zero/all-zero pair has empty union -> similarity 0 (no pull)."""
    if not (np.isin(Xtr, (0.0, 1.0)).all() and np.isin(Xte, (0.0, 1.0)).all()):
        raise ValueError(
            "Tanimoto kNN requires binary {0,1} fingerprints; got non-binary input. "
            "This variant is defined for the ECFP bit source only."
        )
    inter = Xte @ Xtr.T                          # (n_te, n_tr) shared 1-bits
    pop_te = Xte.sum(axis=1, keepdims=True)      # (n_te, 1) popcounts
    pop_tr = Xtr.sum(axis=1, keepdims=True)      # (n_tr, 1) popcounts
    denom = pop_te + pop_tr.T - inter            # (n_te, n_tr) union sizes
    with np.errstate(invalid="ignore", divide="ignore"):
        sims = np.where(denom > 0, inter / denom, 0.0)
    wsum = sims.sum(axis=1)                       # (n_te,)
    num = sims @ ytr                              # (n_te,)
    fallback = float(ytr.mean())
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = np.where(wsum > 0, num / wsum, fallback)
    diagnostics = {
        "n_zero_weight_test": int((wsum <= 0).sum()),
        "n_allzero_fp_test": int((pop_te.ravel() == 0).sum()),
        "n_allzero_fp_train": int((pop_tr.ravel() == 0).sum()),
        "similarity": "tanimoto",
    }
    return scores.astype(np.float64), diagnostics


# ──────────────────────────────────────────────────────────────────────────────
# PROBE 2 — Ridge  (closed-form L2, lambda fixed, train-fit z-score, deterministic)
# ──────────────────────────────────────────────────────────────────────────────

def probe_ridge(Xtr, ytr, Xte, task_type, lam: float, **_) -> tuple[np.ndarray, dict]:
    """Global linear decodability. One closed-form ridge solve (no SGD) on z-scored
    features. Classification targets are encoded {-1,+1}; the signed decision value
    (continuous, unsquashed) is the score. Regression predicts directly. The intercept
    is the (unpenalized) label mean fit on centered targets — irrelevant to ranking
    metrics, correct for MAE. Primal solve (D×D); +lambda*I makes it positive-definite
    and stable even when D > n."""
    mu, sigma = zscore_fit(Xtr)
    Xtr_s = zscore_apply(Xtr, mu, sigma)
    Xte_s = zscore_apply(Xte, mu, sigma)

    if task_type == "classification":
        y = np.where(ytr > 0.5, 1.0, -1.0)
    else:
        y = ytr.astype(np.float64)

    y_mean = float(y.mean())
    yc = y - y_mean
    D = Xtr_s.shape[1]
    A = Xtr_s.T @ Xtr_s + lam * np.eye(D, dtype=np.float64)
    b = Xtr_s.T @ yc
    w = np.linalg.solve(A, b)              # A is SPD by construction
    scores = Xte_s @ w + y_mean
    return scores.astype(np.float64), {"lambda": float(lam), "n_features": int(D)}


# ──────────────────────────────────────────────────────────────────────────────
# PROBE 3 — k-means  (Euclidean, train-fit z-score, k-swept, seeded)
# ──────────────────────────────────────────────────────────────────────────────

def probe_kmeans(Xtr, ytr, Xte, task_type, k: int, seed: int,
                 underfilled_threshold: int, n_init: int, **_) -> tuple[np.ndarray, dict]:
    """Label-free geometric salience. Fit k-means on z-scored training embeddings
    WITHOUT labels; labels enter only as readout. Each cluster's readout is its
    training positive-rate (clf) / training mean (reg). Test points are hard-assigned
    to the nearest centroid (Euclidean — what k-means optimizes). A cluster with zero
    training members cannot be read out, so test points landing there get the global
    training base-rate/mean (recorded as a fallback count). random_state=seed so the
    5-seed averaging produces genuine variance; n_init best-of within each seed.

    Cluster degeneracy (empty fraction, under-filled fraction, fallback hits) is
    RECORDED as a disclosed diagnostic — it never gates or alters k or scoring."""
    if k > Xtr.shape[0]:
        raise ValueError(f"k={k} exceeds n_valid_train={Xtr.shape[0]} for k-means.")

    mu, sigma = zscore_fit(Xtr)
    Xtr_s = zscore_apply(Xtr, mu, sigma)
    Xte_s = zscore_apply(Xte, mu, sigma)

    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    train_assign = km.fit_predict(Xtr_s)
    test_assign = km.predict(Xte_s)

    global_readout = float(ytr.mean())
    readout = np.full(k, np.nan, dtype=np.float64)
    sizes = np.zeros(k, dtype=np.int64)
    for c in range(k):
        members = ytr[train_assign == c]
        sizes[c] = members.size
        readout[c] = members.mean() if members.size > 0 else global_readout

    empty_mask = sizes == 0
    is_fallback = empty_mask[test_assign]
    scores = readout[test_assign]

    diagnostics = {
        "k": int(k),
        "seed": int(seed),
        "cluster_train_sizes": sizes.tolist(),
        "cluster_readouts": readout.tolist(),
        "n_empty_clusters": int(empty_mask.sum()),
        "empty_cluster_fraction": float(empty_mask.mean()),
        "n_underfilled_clusters": int(((sizes > 0) & (sizes < underfilled_threshold)).sum()),
        "underfilled_cluster_fraction": float(((sizes > 0) & (sizes < underfilled_threshold)).mean()),
        "underfilled_threshold": int(underfilled_threshold),
        "n_fallback_test": int(is_fallback.sum()),
        "kmeans_inertia": float(km.inertia_),
        "kmeans_n_iter": int(km.n_iter_),
    }
    return scores.astype(np.float64), diagnostics


# ──────────────────────────────────────────────────────────────────────────────
# PROBE 4 — MLP  (2-layer 128 ReLU, train-fit z-score; few-shot OR full-train, seeded)
# ──────────────────────────────────────────────────────────────────────────────

def _stratified_shot_indices(y: np.ndarray, n_shots: int, rng) -> np.ndarray:
    """Even (floor/ceil) split of n_shots across the two classes; quota capped at
    availability. Mirrors the legacy stratified sampler."""
    classes = np.unique(y)
    base, rem = divmod(n_shots, len(classes))
    chosen = []
    for i, cls in enumerate(classes):
        cls_idx = np.where(y == cls)[0]
        quota = min(base + (1 if i < rem else 0), len(cls_idx))
        chosen.append(rng.choice(cls_idx, size=quota, replace=False))
    return np.concatenate(chosen)


def probe_mlp(Xtr, ytr, Xte, task_type, n_shots: int, seed: int,
              hidden_dim: int, n_epochs: int, lr: float, weight_decay: float,
              device: str = "cpu", full_train: bool = False, **_) -> tuple[np.ndarray, dict]:
    """Nonlinear, supervision-dependent decodability. A fresh 2-layer MLP is trained
    on labelled training examples drawn with the cell's seed; the backbone stays
    frozen. Score = sigmoid probability (clf) / raw output (reg) for this single seed
    — Phase 4 averages the five seeds before bootstrapping.

    Two operating points share this probe, selected by `full_train`:
      * few-shot (full_train=False, the default): train on n_shots examples
        (stratified for clf, random for reg), with standardization fit on the SHOT
        SUBSET only so the supervision budget stays honest — using full-train
        statistics would leak information outside the budget and flatter the low-shot
        regime. This is the one point where MLP standardization differs from
        ridge/k-means, and it is the §3 supervision-budget axis.
      * full-train (full_train=True): train on the ENTIRE training set with
        standardization fit on the full train, putting the MLP on equal footing with
        ridge/k-means (which also use the full train). This is the headline operating
        point; n_shots is ignored."""
    import torch                   # lazy: MLP path only
    import torch.nn as nn
    import torch.optim as optim

    n_train = Xtr.shape[0]
    rng = np.random.default_rng(seed)

    # The full-supervision headline point uses the ENTIRE training set (no shot
    # subsample); few-shot draws a budgeted subset under the availability invariant
    # (expected to hold by construction — fails loudly on data drift rather than
    # silently shrinking).
    if full_train:
        shot_idx = np.arange(n_train)
    elif task_type == "classification":
        classes, counts = np.unique(ytr, return_counts=True)
        if set(classes.tolist()) != {0.0, 1.0}:
            raise ValueError(f"MLP clf expects binary labels; got classes {classes.tolist()}.")
        # Each class's even-split quota must be available; this holds by construction
        # (clf ceiling derived from the smallest minority class), so a failure here
        # signals data drift / a mis-mapped dataset, not a normal condition.
        base, rem = divmod(n_shots, len(classes))
        for i, (c, cnt) in enumerate(zip(classes, counts)):
            quota = base + (1 if i < rem else 0)
            if cnt < quota:
                raise AssertionError(
                    f"Stratified shot invariant violated: class {int(c)} has {cnt} "
                    f"< quota {quota} for n_shots={n_shots}. Data drift?"
                )
        shot_idx = _stratified_shot_indices(ytr, n_shots, rng)
    else:
        if n_shots > n_train:
            raise AssertionError(
                f"Shot invariant violated: n_shots={n_shots} > n_valid_train="
                f"{n_train}. Data drift?"
            )
        shot_idx = rng.choice(n_train, size=n_shots, replace=False)

    X_shot = Xtr[shot_idx]
    y_shot = ytr[shot_idx]

    # z-score fit on the rows actually used for training: the full train when
    # full_train, else the shot subset only (see docstring).
    mu, sigma = zscore_fit(X_shot)
    X_shot_s = zscore_apply(X_shot, mu, sigma)
    X_te_s = zscore_apply(Xte, mu, sigma)

    # Reproducible init for this seed.
    torch.manual_seed(seed)

    Xs = torch.from_numpy(X_shot_s).float().to(device)
    ys = torch.from_numpy(y_shot).float().to(device)
    Xt = torch.from_numpy(X_te_s).float().to(device)

    model = nn.Sequential(
        nn.Linear(X_shot_s.shape[1], hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, 1),
    ).to(device)

    criterion = nn.BCEWithLogitsLoss() if task_type == "classification" else nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for _ in range(n_epochs):
        optimizer.zero_grad()
        out = model(Xs).squeeze(-1)
        loss = criterion(out, ys)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(Xt).squeeze(-1)
        if task_type == "classification":
            scores = torch.sigmoid(logits).cpu().numpy()
        else:
            scores = logits.cpu().numpy()

    n_pos = int((y_shot == 1).sum()) if task_type == "classification" else None
    diagnostics = {
        "n_shots_requested": int(n_train) if full_train else int(n_shots),
        "n_shots_drawn": int(len(shot_idx)),
        "seed": int(seed),
        "n_pos_shots": n_pos,
    }
    return scores.astype(np.float64), diagnostics


# ──────────────────────────────────────────────────────────────────────────────
# SWEEP / SEED TOKENS  (filename components; encode the design contract)
# ──────────────────────────────────────────────────────────────────────────────

def sweep_token(probe: str, sweep_value) -> str:
    """kNN/Ridge consume all data -> 'full'; k-means -> 'k{K}'; MLP -> 'shots{N}'
    (few-shot) or 'full' (the full-train headline point, sweep_value='full')."""
    swept = config.PROBE_SPEC[probe]["swept"]
    if swept is None:
        if sweep_value not in (None, "full"):
            raise ValueError(f"Probe '{probe}' takes no sweep; got {sweep_value!r}.")
        return "full"
    # MLP full-train headline point: the shot-swept probe evaluated on the full
    # training set. Only the shot sweep has such a point; k requires an integer.
    if sweep_value == "full":
        if swept != "shots":
            raise ValueError(f"Probe '{probe}' has no full-train point; got 'full'.")
        return "full"
    if sweep_value is None:
        raise ValueError(f"Probe '{probe}' requires --sweep_value ({swept}).")
    v = int(sweep_value)
    if v < 2:
        raise ValueError(f"Sweep value must be >= 2; got {v}.")
    return f"k{v}" if swept == "k" else f"shots{v}"


def seed_token(probe: str, seed) -> str:
    """Deterministic probes -> 'seedNA'; stochastic probes -> 'seed{S}'."""
    if config.PROBE_SPEC[probe]["trained"] or config.PROBE_SPEC[probe]["swept"] == "k":
        # stochastic == kmeans (seeded init) or mlp (seeded init+sampling)
        if seed is None:
            raise ValueError(f"Probe '{probe}' requires --seed.")
        return f"seed{int(seed)}"
    if seed not in (None,):
        raise ValueError(f"Probe '{probe}' is deterministic; --seed must be omitted.")
    return "seedNA"


# ──────────────────────────────────────────────────────────────────────────────
# PERSISTENCE  (atomic npz write; predictions + per-cell diagnostics together)
# ──────────────────────────────────────────────────────────────────────────────

def prediction_path(out_dir: Path, probe: str, dataset: str, source_key: str,
                    sweep_tok: str, seed_tok: str) -> Path:
    return Path(out_dir) / probe / dataset / f"{source_key}__{sweep_tok}__{seed_tok}.npz"


def _lam_tag(lam) -> str:
    """Filesystem-safe tag for a ridge λ (0.1 -> '0p1', 10.0 -> '10', 1.0 -> '1')."""
    return f"{float(lam):g}".replace(".", "p").replace("-", "neg")


def variant_probe_label(probe: str, *, ridge_lambda=None, knn_tanimoto: bool = False) -> str:
    """On-disk probe identity for a (possibly Phase-8 variant) cell. Returns the BASE
    probe name unless a variant is requested, in which case a distinct, self-describing
    label is used for BOTH the predictions/ directory and meta['probe'] — so the variant
    lands in its own isolated tree and metrics.parse_path + the meta/path drift-guard
    agree. Base-probe behaviour (no variant) is unchanged, byte-for-byte."""
    if knn_tanimoto:
        return "knn_tanimoto"
    if ridge_lambda is not None:
        return f"ridge_lam{_lam_tag(ridge_lambda)}"
    return probe


def _to_npz_value(v):
    """Coerce a metadata value to an npz-storable array WITHOUT object dtype
    (so downstream np.load needs no allow_pickle). None -> NaN; str stays str;
    homogeneous lists -> numeric arrays."""
    if v is None:
        return np.asarray(np.nan)
    if isinstance(v, str):
        return np.asarray(v)
    if isinstance(v, (list, tuple)):
        arr = np.asarray(v)
        if arr.dtype == object:
            raise ValueError(f"Ragged/object metadata not allowed: {v!r}")
        return arr
    return np.asarray(v)


def save_predictions(path: Path, scores, labels, indices, meta: dict) -> None:
    """Write one cell atomically (tmp + os.replace). Stores aligned, NaN-free
    per-sample arrays plus scalar/array metadata (incl. k-means diagnostics) in the
    SAME file so predictions and diagnostics cannot desync. No object arrays are
    written, so the file loads without allow_pickle."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    indices = np.asarray(indices, dtype=np.int64)
    if not (scores.shape == labels.shape == indices.shape):
        raise ValueError("scores/labels/indices length mismatch on save.")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores — refusing to save (engine bug).")

    payload = {"scores": scores, "labels": labels, "test_indices": indices}
    for k, v in meta.items():
        payload[f"meta__{k}"] = _to_npz_value(v)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp.npz")   # ends in .npz -> numpy won't re-suffix
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


# ──────────────────────────────────────────────────────────────────────────────
# DISPATCH  (load -> standardize-by-spec -> probe -> save)  for ONE cell
# ──────────────────────────────────────────────────────────────────────────────

PROBE_FUNCS = {
    "knn": probe_knn,
    "ridge": probe_ridge,
    "kmeans": probe_kmeans,
    "mlp": probe_mlp,
}


def load_dataset_source(data_dir, cache_dir, dataset: str, source: str) -> tuple:
    """Load + validate ONE (dataset, source) pair once, returning everything every
    one of its cells needs: (source_key, train_bundle, test_bundle, task_type).

    This is the load-hoisting entry point for the Phase-3 orchestrator (lever 2):
    the .pt read, float64 cast, label alignment, and the data-only validations
    (task-type agreement, dimensionality match, well-formed classification labels)
    are done ONCE here and reused across all 25 k-means cells / all MLP seeds for
    that pair, instead of being repeated per cell. The numbers are identical; they
    are just computed fewer times."""
    source_key = normalize_source(source)
    train = load_split(Path(data_dir), Path(cache_dir), dataset, source_key, "train")
    test = load_split(Path(data_dir), Path(cache_dir), dataset, source_key, "test")

    task_type = infer_task_type(train["y"])
    if infer_task_type(test["y"]) != task_type:
        raise ValueError(
            f"Task-type mismatch train vs test for {dataset}: "
            f"{task_type} vs {infer_task_type(test['y'])}."
        )
    if train["X"].shape[1] != test["X"].shape[1]:
        raise ValueError("Train/test embedding dimensionality differ — cache drift.")
    if task_type == "classification" and set(np.unique(train["y"]).tolist()) != {0.0, 1.0}:
        raise ValueError("Classification train labels are not exactly {0,1}.")

    return source_key, train, test, task_type


def run_cell_prepared(probe: str, dataset: str, source_key: str, train: dict,
                      test: dict, task_type: str, *, out_dir, sweep_value=None,
                      seed=None, device="cpu", skip_existing=False,
                      ridge_lambda=None, knn_tanimoto: bool = False) -> Path:
    """Standardize → probe → save for ONE cell on PRE-LOADED arrays. This is the
    compute half of run_cell, taking already-loaded/validated bundles from
    load_dataset_source so the orchestrator can loop sweeps/seeds without reloading.
    Outputs are byte-identical to the single-shot run_cell for the same cell.

    Phase-8 supplementary variants (default off; the headline path is unchanged):
      * ridge_lambda=<float>  : re-fit ridge at this L2 penalty instead of
        config.RIDGE_LAMBDA, writing to an isolated 'ridge_lam{tag}' identity.
      * knn_tanimoto=True     : run the Tanimoto-kernel kNN variant (ECFP source only),
        writing to an isolated 'knn_tanimoto' identity.
    Both keep the BASE probe ('ridge'/'knn') for every config/token lookup; only the
    on-disk identity (directory + meta['probe']) and ridge's λ differ.

    The MLP additionally accepts sweep_value='full' for the full-train headline point
    (token 'full', standardization on the full train); integer few-shot values are
    unchanged."""
    if probe not in config.PROBES:
        raise ValueError(f"Unknown probe '{probe}'. Valid: {config.PROBES}")
    if task_type not in config.PROBE_SPEC[probe]["tasks"]:
        raise ValueError(f"Probe '{probe}' does not run task '{task_type}'.")
    if ridge_lambda is not None and probe != "ridge":
        raise ValueError("ridge_lambda override is only valid for the ridge probe.")
    if knn_tanimoto:
        if probe != "knn":
            raise ValueError("knn_tanimoto is only valid for the knn probe.")
        if source_key != config.ECFP_KEY:
            raise ValueError(
                f"Tanimoto kNN is defined for the ECFP bit source only; got '{source_key}'."
            )

    disk_probe = variant_probe_label(probe, ridge_lambda=ridge_lambda, knn_tanimoto=knn_tanimoto)
    sweep_tok = sweep_token(probe, sweep_value)      # base-probe tokens (unchanged)
    seed_tok = seed_token(probe, seed)
    out_path = prediction_path(out_dir, disk_probe, dataset, source_key, sweep_tok, seed_tok)
    if skip_existing and out_path.exists():
        print(f"[skip] exists: {out_path}")
        return out_path

    # Assemble probe parameters from config (probes never read config directly).
    params = {}
    if probe == "ridge":
        params["lam"] = config.RIDGE_LAMBDA if ridge_lambda is None else float(ridge_lambda)
    elif probe == "kmeans":
        params.update(k=int(sweep_value), seed=int(seed),
                      underfilled_threshold=config.KMEANS_UNDERFILLED_THRESHOLD,
                      n_init=config.KMEANS_N_INIT)
    elif probe == "mlp":
        mlp_full = (sweep_value == "full")
        params.update(n_shots=(None if mlp_full else int(sweep_value)),
                      full_train=mlp_full, seed=int(seed),
                      hidden_dim=config.MLP_HIDDEN_DIM, n_epochs=config.MLP_N_EPOCHS,
                      lr=config.MLP_LR, weight_decay=config.MLP_WEIGHT_DECAY,
                      device=device)

    probe_func = probe_knn_tanimoto if knn_tanimoto else PROBE_FUNCS[probe]
    scores, diagnostics = probe_func(
        train["X"], train["y"], test["X"], task_type, **params
    )
    if scores.shape[0] != test["X"].shape[0]:
        raise ValueError("Probe returned wrong number of scores.")

    meta = {
        "probe": disk_probe, "dataset": dataset, "source": source_key,
        "task_type": task_type, "sweep_token": sweep_tok, "seed_token": seed_tok,
        "sweep_value": ("full" if (config.PROBE_SPEC[probe]["swept"] is None
                                   or sweep_value == "full") else int(sweep_value)),
        "seed": "NA" if seed_tok == "seedNA" else int(seed),
        "n_total_test": test["n_total"], "n_dropped_test": test["n_dropped"],
        "n_valid_train": int(train["X"].shape[0]),
        "category": config.category_for(dataset),
    }
    meta.update({f"diag__{k}": v for k, v in diagnostics.items()})

    save_predictions(out_path, scores, test["y"], test["indices"], meta)
    print(f"[ok] {out_path}  (n_test={scores.shape[0]}, dropped={test['n_dropped']})")
    return out_path


def run_cell(probe: str, dataset: str, source: str, *, data_dir, cache_dir, out_dir,
             sweep_value=None, seed=None, device="cpu", skip_existing=False,
             ridge_lambda=None, knn_tanimoto: bool = False) -> Path:
    """Single-cell entry point (CLI + self-test): load THIS (dataset, source) then
    compute one cell. Thin wrapper over load_dataset_source + run_cell_prepared;
    outputs are identical to the pre-refactor monolith. A pre-load skip check avoids
    the .pt read when resuming a single cell. ridge_lambda / knn_tanimoto select the
    Phase-8 supplementary variants (default off → headline behaviour unchanged)."""
    if probe not in config.PROBES:
        raise ValueError(f"Unknown probe '{probe}'. Valid: {config.PROBES}")
    source_key = normalize_source(source)

    if skip_existing:
        disk_probe = variant_probe_label(probe, ridge_lambda=ridge_lambda, knn_tanimoto=knn_tanimoto)
        sweep_tok = sweep_token(probe, sweep_value)
        seed_tok = seed_token(probe, seed)
        out_path = prediction_path(out_dir, disk_probe, dataset, source_key, sweep_tok, seed_tok)
        if out_path.exists():
            print(f"[skip] exists: {out_path}")
            return out_path

    source_key, train, test, task_type = load_dataset_source(
        data_dir, cache_dir, dataset, source
    )
    return run_cell_prepared(
        probe, dataset, source_key, train, test, task_type,
        out_dir=out_dir, sweep_value=sweep_value, seed=seed, device=device,
        skip_existing=skip_existing, ridge_lambda=ridge_lambda, knn_tanimoto=knn_tanimoto,
    )


# ──────────────────────────────────────────────────────────────────────────────
# CLI  (one cell per invocation)
# ──────────────────────────────────────────────────────────────────────────────

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run ONE probing cell (probe, dataset, source, sweep, seed) on "
                    "cached embeddings and persist per-sample predictions."
    )
    p.add_argument("--probe", required=True, choices=config.PROBES)
    p.add_argument("--dataset", required=True, help="Dataset stem (e.g. bbb_cns).")
    p.add_argument("--source", required=True,
                   help="Model key/HF-name or 'ECFP'. RANDOM is not allowed.")
    p.add_argument("--data_dir", default=str(config.DATA_DIR))
    p.add_argument("--cache_dir", default=str(config.EMBEDDINGS_CACHE_DIR))
    p.add_argument("--out_dir", default=str(config.PREDICTIONS_DIR))
    p.add_argument("--sweep_value", type=int, default=None,
                   help="k for k-means, n_shots for MLP; omit for knn/ridge.")
    p.add_argument("--seed", type=int, default=None,
                   help="Required for k-means/MLP; omit for knn/ridge.")
    p.add_argument("--device", default="cpu", help="MLP device (cpu/cuda).")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--ridge_lambda", type=float, default=None,
                   help="Phase-8 supplementary: re-fit ridge at this L2 penalty "
                        "(default: config.RIDGE_LAMBDA). Routes to an isolated "
                        "'ridge_lam{tag}' tree; valid only for --probe ridge.")
    p.add_argument("--knn_tanimoto", action="store_true",
                   help="Phase-8 supplementary: Tanimoto-kernel kNN on ECFP bits. "
                        "Routes to an isolated 'knn_tanimoto' tree; valid only for "
                        "--probe knn --source ECFP.")
    return p


def main():
    args = build_argparser().parse_args()
    run_cell(
        args.probe, args.dataset, args.source,
        data_dir=args.data_dir, cache_dir=args.cache_dir, out_dir=args.out_dir,
        sweep_value=args.sweep_value, seed=args.seed, device=args.device,
        skip_existing=args.skip_existing,
        ridge_lambda=args.ridge_lambda, knn_tanimoto=args.knn_tanimoto,
    )


if __name__ == "__main__":
    main()