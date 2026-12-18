"""
metrics.py — Phase 4: metrics + bootstrap on cached predictions.

Reads the per-cell .npz tree produced by Phase 3 (predictions/{probe}/{dataset}/
{source}__{sweep}__{seed}.npz) and produces:

  metrics_long.parquet         one row per (probe, dataset, source, sweep, metric):
                               point estimate + test-set bootstrap CI. RANDOM
                               chance-floor rows injected per (dataset, metric).
  metrics_per_seed.parquet     supplementary: per-seed point metric for the two
                               stochastic probes (kmeans, mlp) — discloses seed
                               dispersion without altering the locked
                               average-before-bootstrap point.
  kmeans_degeneracy.parquet    tidy scalar degeneracy diagnostics, one row per
                               (dataset, source, k, seed).
  kmeans_clusters.parquet      fully-long per-cluster occupancy + readout, one row
                               per (dataset, source, k, seed, cluster_id).
  metrics_qa.json              counts, incomplete units, NaN metrics, low-validity
                               bootstraps, floor summary.

LOCKED DESIGN (with user sign-off):
  * Score semantics are uniform: for classification every probe emits "higher =>
    more positive" (kNN P, Ridge signed decision value used as ranking score,
    k-means positive-rate, MLP sigmoid prob); for regression scores are direct
    predictions. No per-probe transform.
  * Stochastic probes (kmeans, mlp): the 5 per-seed SCORE vectors are averaged
    element-wise BEFORE bootstrapping; the metric + CI are computed on that single
    averaged vector. Seed variance is folded into the point estimate; the CI
    reflects test-set resampling of the seed-ensemble. (config.SEEDS; handover.)
  * Bootstrap: B test-set resamples (with replacement), percentile CI. ONE resample
    index matrix per unit, shared across that unit's metrics. The per-unit RNG is
    seeded deterministically from BOOTSTRAP_SEED via a hashlib digest of the unit
    identity, so output is independent of processing order / worker count.
  * RANDOM chance-floor: computed ANALYTICALLY as the expectation of each metric
    under uniform random label permutation, on the CANONICAL test.csv labels
    (source-independent; drops differ per source so a single source's post-drop
    labels would make "chance" source-dependent). Stored ONCE per (dataset, metric).
  * Point and bootstrap use the SAME vectorized metric implementations (point =
    identity resample), validated against scikit-learn / scipy to <1e-9 in
    --self_test, so the two can never silently diverge.

Run:
    python metrics.py --predictions_dir ./predictions --data_dir ./data
    python metrics.py --self_test
    python metrics.py --merge_mlpfull metrics_long.parquet metrics_long_mlpfull.parquet metrics_long_combined.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import config

# ──────────────────────────────────────────────────────────────────────────────
# FLOOR DEFINITION
# ──────────────────────────────────────────────────────────────────────────────
# All chance floors are the analytic expectation of the metric under uniform random
# label permutation — ONE coherent reference predictor. R2's permutation expectation
# is exactly -1 (E[SS_res]=2*SS_tot). Flip the line below to 0.0 if you prefer the
# mean-predictor "no-skill" convention for R2 (tertiary metric; not featured).
R2_FLOOR_VALUE = -1.0

LOW_VALID_BOOT_FRAC = 0.5   # QA flag if < this fraction of bootstrap replicates valid


# ──────────────────────────────────────────────────────────────────────────────
# VECTORIZED METRICS  (operate on M resamples at once: S,Y are (M, n); return (M,))
# NaN where a metric is undefined for that resample. Point estimate uses M=1.
# ──────────────────────────────────────────────────────────────────────────────

def _ranks_avg(A: np.ndarray) -> np.ndarray:
    """Average (tie-corrected) ranks along axis=1, 1-based — matches scipy 'average'."""
    from scipy.stats import rankdata
    return rankdata(A, method="average", axis=1)


def m_auroc(S, Y):
    """Tie-corrected AUROC via the Mann–Whitney rank identity (== sklearn)."""
    n = S.shape[1]
    R = _ranks_avg(S)
    n_pos = Y.sum(axis=1)
    n_neg = n - n_pos
    sum_pos = (R * Y).sum(axis=1)
    denom = n_pos * n_neg
    out = np.full(S.shape[0], np.nan)
    ok = denom > 0
    out[ok] = (sum_pos[ok] - n_pos[ok] * (n_pos[ok] + 1) / 2.0) / denom[ok]
    return out


def _bfill_runend_idx(s_sorted):
    """For each position k (row-wise), index of the LAST element of k's equal-value
    run (run end). Used to assign tie-collapsed precision (sklearn convention)."""
    M, n = s_sorted.shape
    ge = np.empty((M, n), dtype=bool)          # group-end: next value differs / last
    ge[:, -1] = True
    ge[:, :-1] = s_sorted[:, 1:] != s_sorted[:, :-1]
    idx = np.where(ge, np.arange(n), n)         # n = +inf sentinel
    runend = np.minimum.accumulate(idx[:, ::-1], axis=1)[:, ::-1]
    return runend


def m_auprc(S, Y):
    """Average precision == sklearn.average_precision_score, incl. tie collapsing.
    AP = (1/n_pos) * sum_k y_sorted[k] * precision_at_runend(k)."""
    order = np.argsort(-S, axis=1, kind="stable")
    s_sorted = np.take_along_axis(S, order, axis=1)
    y_sorted = np.take_along_axis(Y, order, axis=1)
    tp = np.cumsum(y_sorted, axis=1)
    fp = np.cumsum(1.0 - y_sorted, axis=1)
    precision = tp / (tp + fp)                  # tp+fp = position+1 > 0
    runend = _bfill_runend_idx(s_sorted)
    prec_runend = np.take_along_axis(precision, runend, axis=1)
    n_pos = Y.sum(axis=1)
    out = np.full(S.shape[0], np.nan)
    ok = n_pos > 0
    out[ok] = (y_sorted[ok] * prec_runend[ok]).sum(axis=1) / n_pos[ok]
    return out


def m_mae(S, Y):
    return np.abs(S - Y).mean(axis=1)


def m_rmse(S, Y):
    return np.sqrt(((S - Y) ** 2).mean(axis=1))


def m_r2(S, Y):
    ss_res = ((Y - S) ** 2).sum(axis=1)
    mu = Y.mean(axis=1, keepdims=True)
    ss_tot = ((Y - mu) ** 2).sum(axis=1)
    out = np.full(S.shape[0], np.nan)
    ok = ss_tot > 0
    out[ok] = 1.0 - ss_res[ok] / ss_tot[ok]
    return out


def _pearson_rows(A, B):
    Ac = A - A.mean(axis=1, keepdims=True)
    Bc = B - B.mean(axis=1, keepdims=True)
    num = (Ac * Bc).sum(axis=1)
    den = np.sqrt((Ac * Ac).sum(axis=1) * (Bc * Bc).sum(axis=1))
    out = np.full(A.shape[0], np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def m_pearson(S, Y):
    return _pearson_rows(S, Y)


def m_spearman(S, Y):
    return _pearson_rows(_ranks_avg(S), _ranks_avg(Y))


METRIC_FUNCS = {
    "auroc": m_auroc, "auprc": m_auprc, "mae": m_mae, "rmse": m_rmse,
    "r2": m_r2, "pearson": m_pearson, "spearman": m_spearman,
}


def metrics_for_task(task: str) -> list:
    """Ordered primary -> secondary -> tertiary for this task (from config)."""
    out = [config.PRIMARY_METRIC[task], config.SECONDARY_METRIC[task]]
    out += list(config.TERTIARY_METRICS[task])
    return out


def metric_tier(task: str, metric: str) -> str:
    if metric == config.PRIMARY_METRIC[task]:
        return "primary"
    if metric == config.SECONDARY_METRIC[task]:
        return "secondary"
    return "tertiary"


# ──────────────────────────────────────────────────────────────────────────────
# ANALYTIC PERMUTATION FLOORS
# ──────────────────────────────────────────────────────────────────────────────

def _gini_mean_difference(y: np.ndarray) -> float:
    """(1/n^2) * sum_{i,j} |y_i - y_j|  ==  E|Y - Y'|  (label-shuffle MAE)."""
    n = y.size
    ys = np.sort(y)
    k = np.arange(n)
    s = (ys * (2 * k - (n - 1))).sum()          # = sum_{i<j}(y_j - y_i)
    return float(2.0 * s / (n * n))


def floor_value(metric: str, y: np.ndarray) -> float:
    """Expectation of `metric` under uniform random label permutation."""
    n = y.size
    if metric == "auroc":
        return 0.5
    if metric == "auprc":
        return float(y.mean())                  # positive prevalence
    if metric == "mae":
        return _gini_mean_difference(y)
    if metric == "rmse":
        return float(np.sqrt(2.0 * y.var()))    # E[(Y-Y')^2] = 2 Var
    if metric in ("pearson", "spearman"):
        return 0.0 if y.var() > 0 else float("nan")
    if metric == "r2":
        return R2_FLOOR_VALUE if y.var() > 0 else float("nan")
    raise ValueError(f"no floor defined for metric {metric}")


def canonical_test_labels(data_dir: Path, dataset: str) -> np.ndarray:
    """Label column of the dataset's test.csv, missing labels dropped. Source of the
    chance floor (task-level, source-independent)."""
    csv = Path(data_dir) / dataset / "test.csv"
    if not csv.exists():
        raise FileNotFoundError(f"test.csv not found for floor: {csv}")
    col = pd.read_csv(csv, usecols=[config.LABEL_COL])[config.LABEL_COL]
    y = col.dropna().to_numpy().astype(np.float64)
    if y.size == 0:
        raise ValueError(f"no usable labels in {csv}")
    return y


# ──────────────────────────────────────────────────────────────────────────────
# NPZ I/O  +  PATH/UNIT PARSING
# ──────────────────────────────────────────────────────────────────────────────

def _scalar(z, key):
    v = z[f"meta__{key}"]
    if v.dtype.kind in ("U", "S"):
        return str(v)
    return v.item()


def parse_path(p: Path):
    """(probe, dataset, source_key, sweep_token, seed_token) from the cell path.
    source keys contain '__', so split off sweep/seed from the right."""
    probe = p.parent.parent.name
    dataset = p.parent.name
    source, sweep_tok, seed_tok = p.stem.rsplit("__", 2)
    return probe, dataset, source, sweep_tok, seed_tok


def sweep_value_int(sweep_tok: str):
    if sweep_tok == "full" or sweep_tok == "floor":
        return None
    if sweep_tok.startswith("k"):
        return int(sweep_tok[1:])
    if sweep_tok.startswith("shots"):
        return int(sweep_tok[len("shots"):])
    raise ValueError(f"unparseable sweep_token {sweep_tok!r}")


def _base_probe(probe: str) -> str:
    """Resolve a Phase-8 supplementary on-disk probe identity to its BASE probe, so
    seed/stochasticity expectations are inherited from the base's PROBE_SPEC. The
    variants (engine's variant_probe_label) are 'knn_tanimoto' (base knn) and
    'ridge_lam{tag}' (base ridge) — both deterministic re-parameterisations. Base
    probe names pass through unchanged; any other unknown name is NOT remapped and
    still raises in is_stochastic (fail-loud — a stray/corrupt directory is a real bug)."""
    if probe == "knn_tanimoto":
        return "knn"
    if probe.startswith("ridge_lam"):
        return "ridge"
    return probe


def is_stochastic(probe: str) -> bool:
    spec = config.PROBE_SPEC[_base_probe(probe)]   # unknown base still raises (KeyError)
    return bool(spec["trained"]) or spec["swept"] == "k"


def expected_seed_tokens(probe: str) -> set:
    if is_stochastic(probe):
        return {f"seed{s}" for s in config.SEEDS}
    return {"seedNA"}


# ──────────────────────────────────────────────────────────────────────────────
# BOOTSTRAP
# ──────────────────────────────────────────────────────────────────────────────

def _unit_rng(probe, dataset, source, sweep_tok, task):
    key = f"{config.BOOTSTRAP_SEED}|{probe}|{dataset}|{source}|{sweep_tok}|{task}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()[:8]
    return np.random.default_rng(int.from_bytes(digest, "big"))


def point_and_ci(scores, labels, task, probe, dataset, source, sweep_tok, B, metrics):
    """Return {metric: dict(point, ci_lo, ci_hi, boot_se, n_boot_valid)}."""
    n = labels.shape[0]
    lo_q = 100.0 * (1.0 - config.BOOTSTRAP_CI) / 2.0
    hi_q = 100.0 - lo_q

    S1 = scores[None, :]
    Y1 = labels[None, :]
    rng = _unit_rng(probe, dataset, source, sweep_tok, task)
    idx = rng.integers(0, n, size=(B, n))        # shared across this unit's metrics
    Sb = scores[idx]
    Yb = labels[idx]

    out = {}
    for metric in metrics:
        fn = METRIC_FUNCS[metric]
        point = float(fn(S1, Y1)[0])
        vals = fn(Sb, Yb)
        valid = np.isfinite(vals)
        n_valid = int(valid.sum())
        if n_valid >= 2:
            ci_lo, ci_hi = np.nanpercentile(vals, [lo_q, hi_q])
            boot_se = float(np.nanstd(vals, ddof=1))
        else:
            ci_lo = ci_hi = boot_se = float("nan")
        out[metric] = dict(point=point, ci_lo=float(ci_lo), ci_hi=float(ci_hi),
                           boot_se=boot_se, n_boot_valid=n_valid)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# PER-PAIR PROCESSING  (top-level + picklable for the process pool)
# ──────────────────────────────────────────────────────────────────────────────

def process_pair(args: dict) -> dict:
    """Process all units of one (dataset, source) pair. Returns row lists + QA notes.
    Pure w.r.t. inputs; per-unit bootstrap seeds are deterministic, so output is
    independent of which worker runs it."""
    files = [Path(p) for p in args["files"]]
    B = args["B"]
    allow_incomplete = args["allow_incomplete"]

    long_rows, perseed_rows, km_scalar, km_cluster, qa = [], [], [], [], []

    # group this pair's files by unit (probe, sweep_token)
    units = defaultdict(list)
    for f in files:
        probe, dataset, source, sweep_tok, seed_tok = parse_path(f)
        units[(probe, sweep_tok)].append((seed_tok, f))

    for (probe, sweep_tok), seedfiles in units.items():
        seed_tokens = {st for st, _ in seedfiles}
        exp = expected_seed_tokens(probe)
        incomplete = seed_tokens != exp
        if incomplete:
            note = (f"INCOMPLETE_SEEDS {seedfiles[0][1].parent}/{seedfiles[0][1].name} "
                    f"probe={probe} sweep={sweep_tok} have={sorted(seed_tokens)} "
                    f"expected={sorted(exp)}")
            if not allow_incomplete:
                raise RuntimeError(note + "  (use --allow_incomplete only for dry-runs)")
            qa.append(note)

        # load all seeds; validate identical test alignment; collect per-seed scores
        seedfiles.sort(key=lambda x: x[0])
        scores_by_seed, meta0, labels0, idx0 = [], None, None, None
        for seed_tok, f in seedfiles:
            z = np.load(f, allow_pickle=False)
            s = z["scores"].astype(np.float64)
            lab = z["labels"].astype(np.float64)
            tix = z["test_indices"].astype(np.int64)
            probe_m = _scalar(z, "probe"); ds_m = _scalar(z, "dataset")
            src_m = _scalar(z, "source"); task_m = _scalar(z, "task_type")
            swt_m = _scalar(z, "sweep_token")
            # path/meta agreement (catch drift)
            pprobe, pds, psrc, pswt, _ = parse_path(f)
            if (probe_m, ds_m, src_m, swt_m) != (pprobe, pds, psrc, pswt):
                raise RuntimeError(f"meta/path mismatch at {f}: {(probe_m,ds_m,src_m,swt_m)} vs path")
            if meta0 is None:
                meta0 = dict(probe=probe_m, dataset=ds_m, source=src_m, task=task_m,
                             sweep_tok=swt_m, category=_scalar(z, "category"),
                             n_total_test=int(_scalar(z, "n_total_test")),
                             n_dropped_test=int(_scalar(z, "n_dropped_test")),
                             n_valid_train=int(_scalar(z, "n_valid_train")))
                labels0, idx0 = lab, tix
            else:
                if not np.array_equal(tix, idx0):
                    raise RuntimeError(f"test_indices differ across seeds at {f} — cache/engine drift")
                if not np.array_equal(lab, labels0):
                    raise RuntimeError(f"labels differ across seeds at {f} — cache/engine drift")
                if task_m != meta0["task"]:
                    raise RuntimeError(f"task_type differs across seeds at {f}")
            scores_by_seed.append((seed_tok, s))

            # k-means diagnostics (per seed)
            if probe == "kmeans":
                k_val = int(_scalar(z, "diag__k"))
                seed_val = int(_scalar(z, "diag__seed"))
                km_scalar.append(dict(
                    dataset=ds_m, source=src_m, k=k_val, seed=seed_val,
                    n_empty_clusters=int(_scalar(z, "diag__n_empty_clusters")),
                    empty_cluster_fraction=float(_scalar(z, "diag__empty_cluster_fraction")),
                    n_underfilled_clusters=int(_scalar(z, "diag__n_underfilled_clusters")),
                    underfilled_cluster_fraction=float(_scalar(z, "diag__underfilled_cluster_fraction")),
                    underfilled_threshold=int(_scalar(z, "diag__underfilled_threshold")),
                    n_fallback_test=int(_scalar(z, "diag__n_fallback_test")),
                    kmeans_inertia=float(_scalar(z, "diag__kmeans_inertia")),
                    kmeans_n_iter=int(_scalar(z, "diag__kmeans_n_iter")),
                ))
                sizes = z["meta__diag__cluster_train_sizes"]
                readouts = z["meta__diag__cluster_readouts"]
                for cid in range(len(sizes)):
                    km_cluster.append(dict(
                        dataset=ds_m, source=src_m, k=k_val, seed=seed_val,
                        cluster_id=int(cid), train_size=int(sizes[cid]),
                        readout=float(readouts[cid])))

        task = meta0["task"]
        metrics = metrics_for_task(task)

        # ---- per-seed supplementary point metrics (stochastic only) ----
        if is_stochastic(probe):
            for seed_tok, s in scores_by_seed:
                S1, Y1 = s[None, :], labels0[None, :]
                for metric in metrics:
                    perseed_rows.append(dict(
                        probe=probe, dataset=meta0["dataset"], source=meta0["source"],
                        category=meta0["category"], task_type=task,
                        sweep_token=sweep_tok, sweep_value_int=sweep_value_int(sweep_tok),
                        seed=int(seed_tok[len("seed"):]), metric=metric,
                        point=float(METRIC_FUNCS[metric](S1, Y1)[0])))

        # ---- seed-average scores, then point + bootstrap on the averaged vector ----
        avg = np.mean(np.stack([s for _, s in scores_by_seed], axis=0), axis=0)
        n_seeds = len(scores_by_seed)
        res = point_and_ci(avg, labels0, task, probe, meta0["dataset"], meta0["source"],
                           sweep_tok, B, metrics)
        for metric in metrics:
            r = res[metric]
            if not np.isfinite(r["point"]):
                qa.append(f"NAN_POINT {probe}/{meta0['dataset']}/{meta0['source']} "
                          f"sweep={sweep_tok} metric={metric}")
            if r["n_boot_valid"] < LOW_VALID_BOOT_FRAC * B:
                qa.append(f"LOW_BOOT_VALID {probe}/{meta0['dataset']}/{meta0['source']} "
                          f"sweep={sweep_tok} metric={metric} n_valid={r['n_boot_valid']}/{B}")
            long_rows.append(dict(
                probe=probe, dataset=meta0["dataset"], source=meta0["source"],
                category=meta0["category"], task_type=task,
                sweep_token=sweep_tok, sweep_value_int=sweep_value_int(sweep_tok),
                metric=metric, metric_tier=metric_tier(task, metric),
                higher_is_better=bool(config.METRIC_HIGHER_IS_BETTER[metric]),
                n_test=int(labels0.shape[0]), n_dropped_test=meta0["n_dropped_test"],
                n_valid_train=meta0["n_valid_train"], n_seeds=n_seeds,
                point=r["point"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                boot_se=r["boot_se"], n_boot_valid=r["n_boot_valid"],
                bootstrap_B=B, is_floor=False))

    return dict(long=long_rows, perseed=perseed_rows, km_scalar=km_scalar,
                km_cluster=km_cluster, qa=qa)


# ──────────────────────────────────────────────────────────────────────────────
# FLOORS  (per dataset, from canonical test.csv; one row per (dataset, metric))
# ──────────────────────────────────────────────────────────────────────────────

def build_floor_rows(datasets_tasks: dict, data_dir: Path) -> list:
    rows = []
    for dataset, task in sorted(datasets_tasks.items()):
        y = canonical_test_labels(data_dir, dataset)
        det = config.detect_task_type(set(np.unique(y).tolist()))
        if det != task:
            raise RuntimeError(f"floor task mismatch for {dataset}: csv={det} predictions={task}")
        for metric in metrics_for_task(task):
            val = floor_value(metric, y)
            rows.append(dict(
                probe="__floor__", dataset=dataset, source=config.RANDOM_SOURCE,
                category=config.category_for(dataset), task_type=task,
                sweep_token="floor", sweep_value_int=None,
                metric=metric, metric_tier=metric_tier(task, metric),
                higher_is_better=bool(config.METRIC_HIGHER_IS_BETTER[metric]),
                n_test=int(y.size), n_dropped_test=None, n_valid_train=None,
                n_seeds=None, point=float(val), ci_lo=float(val), ci_hi=float(val),
                boot_se=0.0, n_boot_valid=None, bootstrap_B=None, is_floor=True))
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# DRIVER
# ──────────────────────────────────────────────────────────────────────────────

def discover_pairs(predictions_dir: Path):
    """Group all .npz under predictions/ by (dataset, source). Returns
    {(dataset,source): [paths]} and {dataset: task} (task from any cell's meta)."""
    pair_files = defaultdict(list)
    for f in predictions_dir.rglob("*.npz"):
        probe, dataset, source, sweep_tok, seed_tok = parse_path(f)
        pair_files[(dataset, source)].append(str(f))
    return pair_files


def run(predictions_dir, data_dir, out_long, workers, B, allow_incomplete):
    predictions_dir = Path(predictions_dir)
    pair_files = discover_pairs(predictions_dir)
    if not pair_files:
        raise SystemExit(f"no predictions under {predictions_dir}")

    specs = [dict(files=fs, B=B, allow_incomplete=allow_incomplete)
             for fs in pair_files.values()]

    long_rows, perseed_rows, km_scalar, km_cluster, qa_notes = [], [], [], [], []
    if workers == 1:
        for spec in specs:
            r = process_pair(spec)
            long_rows += r["long"]; perseed_rows += r["perseed"]
            km_scalar += r["km_scalar"]; km_cluster += r["km_cluster"]; qa_notes += r["qa"]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(process_pair, s) for s in specs]):
                r = fut.result()
                long_rows += r["long"]; perseed_rows += r["perseed"]
                km_scalar += r["km_scalar"]; km_cluster += r["km_cluster"]; qa_notes += r["qa"]

    # tasks per dataset (authoritative: from the produced rows)
    datasets_tasks = {}
    for row in long_rows:
        datasets_tasks[row["dataset"]] = row["task_type"]

    floor_rows = build_floor_rows(datasets_tasks, Path(data_dir))
    long_rows += floor_rows

    # ---- assemble + write (deterministic sort) ----
    out_long = Path(out_long)
    df_long = pd.DataFrame(long_rows)
    sort_cols = ["dataset", "probe", "source", "sweep_token", "metric"]
    for c in ("sweep_value_int", "n_dropped_test", "n_valid_train", "n_seeds",
              "n_boot_valid", "bootstrap_B"):
        df_long[c] = df_long[c].astype("Int64")   # nullable: floor rows carry <NA>
    df_long = df_long.sort_values(sort_cols, kind="stable").reset_index(drop=True)
    df_long.to_parquet(out_long, index=False)

    if perseed_rows:
        df_ps = pd.DataFrame(perseed_rows)
        df_ps["sweep_value_int"] = df_ps["sweep_value_int"].astype("Int64")
        df_ps = df_ps.sort_values(["dataset", "probe", "source", "sweep_token", "seed", "metric"],
                                  kind="stable").reset_index(drop=True)
        df_ps.to_parquet(out_long.parent / "metrics_per_seed.parquet", index=False)

    if km_scalar:
        pd.DataFrame(km_scalar).sort_values(["dataset", "source", "k", "seed"], kind="stable") \
            .reset_index(drop=True).to_parquet(out_long.parent / "kmeans_degeneracy.parquet", index=False)
    if km_cluster:
        pd.DataFrame(km_cluster).sort_values(["dataset", "source", "k", "seed", "cluster_id"],
                                             kind="stable").reset_index(drop=True) \
            .to_parquet(out_long.parent / "kmeans_clusters.parquet", index=False)

    qa = dict(
        n_pairs=len(pair_files), n_long_rows=len(df_long),
        n_embedding_rows=int((~df_long["is_floor"]).sum()),
        n_floor_rows=int(df_long["is_floor"].sum()),
        n_perseed_rows=len(perseed_rows),
        n_datasets=len(datasets_tasks), bootstrap_B=B, bootstrap_seed=config.BOOTSTRAP_SEED,
        n_nan_points=int((~np.isfinite(df_long["point"].to_numpy(dtype=float))).sum()),
        notes=qa_notes,
    )
    with open(out_long.parent / "metrics_qa.json", "w") as f:
        json.dump(qa, f, indent=2, default=str)

    print(f"[metrics] pairs={len(pair_files)} long_rows={len(df_long)} "
          f"(embedding={qa['n_embedding_rows']} floor={qa['n_floor_rows']}) "
          f"per_seed={len(perseed_rows)} km_deg={len(km_scalar)} km_clusters={len(km_cluster)}")
    print(f"[metrics] wrote {out_long} (+ per_seed / kmeans_* / metrics_qa.json)")
    if qa_notes:
        print(f"[metrics] {len(qa_notes)} QA notes (see metrics_qa.json); first: {qa_notes[0]}")
    return df_long


# ──────────────────────────────────────────────────────────────────────────────
# FULL-TRAIN MLP MERGE  (--merge_mlpfull; pandas only, no predictions are read)
# ──────────────────────────────────────────────────────────────────────────────
# The full-train MLP run (run_probes.py --mlp_full -> predictions_mlpfull/) is scored by a
# SEPARATE pass of this script into its own metrics_long. That pass re-injects the RANDOM
# chance-floor rows, which already exist (identically: analytic expectation on the canonical
# test labels) in the headline metrics_long. The merge is purely additive:
#   * every headline row is kept unchanged (knn/ridge/kmeans, the few-shot MLP grid that
#     feeds the §3 budget axis, and the canonical floors);
#   * ONLY the embedding rows of the mlpfull file (probe='mlp', sweep_token='full') are
#     appended; the mlpfull pass's duplicate floor rows are dropped;
#   * nothing is recomputed; aggregate.py re-derives is_headline for MLP onto the 'full'
#     rows (headline_sweep_token), demoting the few-shot rows without touching them.
# The output is schema-identical to a native metrics_long. Several guards fail loudly on a
# wrong or already-merged input (schema/dtype mismatch; mlpfull rows that are not all
# mlp/full; a pre-existing mlp/full slice in the headline; floors that disagree).

# Analytic floors are computed identically in both metrics passes (same canonical test
# labels), so this tolerance only guards against a label/dataset mismatch between runs.
FLOOR_TOL = 1e-9


def merge_mlpfull_metrics(headline_path, mlpfull_path):
    head = pd.read_parquet(headline_path)
    mlpf = pd.read_parquet(mlpfull_path)

    # 1) schema must match exactly (both are metrics.py outputs) -------------------
    if set(head.columns) != set(mlpf.columns):
        raise SystemExit(
            f"column mismatch: headline-only={sorted(set(head.columns) - set(mlpf.columns))} "
            f"mlpfull-only={sorted(set(mlpf.columns) - set(head.columns))}")
    mlpf = mlpf[list(head.columns)]                       # align order to the headline
    bad = [c for c in head.columns if str(head[c].dtype) != str(mlpf[c].dtype)]
    if bad:
        raise SystemExit("dtype mismatch on columns: "
                         + ", ".join(f"{c} ({head[c].dtype} vs {mlpf[c].dtype})" for c in bad))

    # 2) the mlpfull file must be exactly the full-train MLP run -------------------
    emb = mlpf[~mlpf["is_floor"]]
    off = emb[(emb["probe"] != "mlp") | (emb["sweep_token"] != "full")]
    if not off.empty:
        seen = off[["probe", "sweep_token"]].drop_duplicates().to_dict("records")
        raise SystemExit(f"mlpfull embedding rows are not all (probe=mlp, sweep=full); saw {seen[:5]}")

    # 3) refuse to merge twice (a pre-existing full-train MLP slice in the headline) -
    dup = head[(head["probe"] == "mlp") & (head["sweep_token"] == "full")]
    if not dup.empty:
        raise SystemExit(f"headline already has {len(dup)} (mlp, full) rows — refusing to merge twice.")

    # 4) floor reconciliation: every mlpfull floor must already exist, with the same
    #    value, in the headline floors (we keep the headline's and drop the mlpfull's) -
    hf = (head[head["is_floor"]][["dataset", "metric", "point"]]
          .rename(columns={"point": "point_head"}))
    mf = (mlpf[mlpf["is_floor"]][["dataset", "metric", "point"]]
          .rename(columns={"point": "point_mlpf"}))
    chk = mf.merge(hf, on=["dataset", "metric"], how="left")
    missing = chk[chk["point_head"].isna() & chk["point_mlpf"].notna()]
    if not missing.empty:
        ex = missing[["dataset", "metric"]].head().to_dict("records")
        raise SystemExit(f"{len(missing)} mlpfull floor (dataset, metric) absent from headline floors, e.g. {ex}")
    a = chk["point_head"].to_numpy(dtype=float)
    b = chk["point_mlpf"].to_numpy(dtype=float)
    both_nan = np.isnan(a) & np.isnan(b)               # NaN floors (e.g. Spearman on constant) match
    differ = (~both_nan) & ~np.isclose(a, b, atol=FLOOR_TOL, rtol=0.0)
    if differ.any():
        ex = chk[differ].head().to_dict("records")
        raise SystemExit(f"{int(differ.sum())} floor value(s) differ between the two passes (data mismatch?): {ex}")

    # 5) combine: every headline row + the full-train MLP embedding rows only ------
    combined = pd.concat([head, emb], ignore_index=True)
    sort_cols = ["dataset", "probe", "source", "sweep_token", "metric"]
    combined = combined.sort_values(sort_cols, kind="stable").reset_index(drop=True)

    qa = dict(
        headline_rows=int(len(head)),
        headline_floor_rows=int(head["is_floor"].sum()),
        mlpfull_embedding_rows_added=int(len(emb)),
        mlpfull_floor_rows_dropped=int(mlpf["is_floor"].sum()),
        combined_rows=int(len(combined)),
        combined_floor_rows=int(combined["is_floor"].sum()),
        mlp_full_datasets=int(emb["dataset"].nunique()),
        mlp_full_sources=int(emb["source"].nunique()),
        mlp_full_metrics=sorted(emb["metric"].unique().tolist()),
    )
    return combined, qa


def run_merge_mlpfull(headline_path, mlpfull_path, out_path):
    combined, qa = merge_mlpfull_metrics(headline_path, mlpfull_path)
    out = Path(out_path)
    combined.to_parquet(out, index=False)
    with open(out.parent / "merge_mlpfull_qa.json", "w") as f:
        json.dump(qa, f, indent=2)

    print(f"[merge] headline={qa['headline_rows']} (+{qa['mlpfull_embedding_rows_added']} mlp/full) "
          f"-> combined={qa['combined_rows']} "
          f"(floors {qa['combined_floor_rows']} kept, {qa['mlpfull_floor_rows_dropped']} duplicate mlpfull floors dropped)")
    print(f"[merge] mlp/full: datasets={qa['mlp_full_datasets']} sources={qa['mlp_full_sources']} "
          f"metrics={qa['mlp_full_metrics']}")
    print(f"[merge] wrote {out} + merge_mlpfull_qa.json")
    print(f"[merge] next: python aggregate.py --metrics {out}")


# ──────────────────────────────────────────────────────────────────────────────
# SELF-TEST  (vectorized metrics vs sklearn/scipy; floors vs brute) — no data needed
# ──────────────────────────────────────────────────────────────────────────────

def self_test():
    from sklearn.metrics import roc_auc_score, average_precision_score
    from scipy.stats import spearmanr, pearsonr
    rng = np.random.default_rng(0)
    tol = 1e-9
    fails = []

    def chk(name, a, b, t=tol):
        if not (np.isnan(a) and np.isnan(b)) and abs(a - b) > t:
            fails.append(f"{name}: {a} vs {b}")

    for trial in range(200):
        n = int(rng.integers(8, 60))
        # classification (force both classes); inject ties sometimes
        y = (rng.random(n) < rng.uniform(0.2, 0.8)).astype(float)
        if y.sum() == 0: y[0] = 1
        if y.sum() == n: y[0] = 0
        s = rng.random(n)
        if trial % 3 == 0:                       # heavy ties
            s = np.round(s * 3) / 3
        chk("auroc", m_auroc(s[None], y[None])[0], roc_auc_score(y, s))
        chk("auprc", m_auprc(s[None], y[None])[0], average_precision_score(y, s))
        # regression
        yr = rng.normal(size=n)
        sr = yr * rng.uniform(-1, 1) + rng.normal(size=n) * rng.uniform(0.1, 2)
        if trial % 4 == 0:
            sr = np.round(sr)                    # ties for spearman
        chk("mae", m_mae(sr[None], yr[None])[0], float(np.abs(sr - yr).mean()))
        chk("rmse", m_rmse(sr[None], yr[None])[0], float(np.sqrt(((sr - yr) ** 2).mean())))
        ss_res = ((yr - sr) ** 2).sum(); ss_tot = ((yr - yr.mean()) ** 2).sum()
        chk("r2", m_r2(sr[None], yr[None])[0], 1 - ss_res / ss_tot)
        chk("pearson", m_pearson(sr[None], yr[None])[0], pearsonr(sr, yr)[0])
        chk("spearman", m_spearman(sr[None], yr[None])[0], spearmanr(sr, yr).statistic)
        # gini floor vs brute
        g_brute = float(np.abs(yr[:, None] - yr[None, :]).mean())
        chk("gini", _gini_mean_difference(yr), g_brute, t=1e-9)

    # NaN paths
    if not np.isnan(m_auroc(np.array([[0.1, 0.2]]), np.array([[1.0, 1.0]]))[0]):
        fails.append("auroc single-class should be NaN")
    if not np.isnan(m_spearman(np.array([[1.0, 1.0, 1.0]]), np.array([[1.0, 2.0, 3.0]]))[0]):
        fails.append("spearman constant-score should be NaN")

    # vectorized == per-row loop (resample equivalence)
    n = 40
    y = (rng.random(n) < 0.5).astype(float); y[0], y[1] = 0, 1
    s = rng.random(n)
    idx = rng.integers(0, n, size=(50, n))
    vec = m_auprc(s[idx], y[idx])
    for b in range(50):
        chk("auprc_boot", vec[b], average_precision_score(y[idx[b]], s[idx[b]]))

    if fails:
        print("SELF-TEST FAILED:")
        for f in fails[:20]:
            print("  ", f)
        sys.exit(1)
    print("SELF-TEST PASSED: vectorized metrics match sklearn/scipy to <1e-9 (incl. ties, NaN paths, bootstrap rows).")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Phase 4: metrics + bootstrap on cached predictions.")
    p.add_argument("--predictions_dir", default=str(config.PREDICTIONS_DIR))
    p.add_argument("--data_dir", default=str(config.DATA_DIR),
                   help="Root with {dataset}/test.csv — used ONLY for RANDOM floors.")
    p.add_argument("--out", default=str(config.METRICS_LONG_PATH))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--bootstrap_B", type=int, default=config.BOOTSTRAP_B)
    p.add_argument("--allow_incomplete", action="store_true",
                   help="Downgrade incomplete-seed units from hard-fail to skip+flag "
                        "(dry-runs only; real runs must have all seeds).")
    p.add_argument("--self_test", action="store_true",
                   help="Validate vectorized metrics vs sklearn/scipy and exit.")
    p.add_argument("--merge_mlpfull", nargs=3, default=None,
                   metavar=("HEADLINE", "MLPFULL", "OUT"),
                   help="Phase B merge (no predictions are read): fold the embedding rows of the "
                        "full-train MLP metrics_long (MLPFULL, from a separate metrics.py pass "
                        "over predictions_mlpfull/) into the headline metrics_long (HEADLINE), "
                        "writing OUT (+ merge_mlpfull_qa.json beside it). Then run "
                        "aggregate.py --metrics OUT.")
    args = p.parse_args()

    if args.merge_mlpfull:
        if args.self_test:
            raise SystemExit("--merge_mlpfull and --self_test are mutually exclusive.")
        run_merge_mlpfull(*args.merge_mlpfull)
        return

    if args.self_test:
        self_test()
        return

    run(args.predictions_dir, args.data_dir, args.out, args.workers,
        args.bootstrap_B, args.allow_incomplete)


if __name__ == "__main__":
    main()