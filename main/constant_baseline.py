"""
constant_baseline.py — Reviewer point 1: constant-predictor (train mean / train median)
baseline for the regression MAE skill score.

Post hoc. Runs NO probes and loads NO embeddings (no torch / rdkit). It needs only the
train/test label CSVs and the existing metrics_long parquet (used for reconciliation and
for the probe-vs-constant comparison).

DESIGN (all choices follow metrics.py / aggregate.py so the baseline is on the same scale):
  * Constants: train MEAN and train MEDIAN of the CANONICAL train.csv labels (missing labels
    dropped). Scored on the CANONICAL test.csv labels (missing dropped) — the same label set
    metrics.py uses for the chance floor (source-independent).
  * Metric: MAE only, computed with metrics.m_mae (the same implementation as the probes).
  * Floor: metrics.floor_value("mae", y_test)  (== shuffle-label MAE, Table 2). Reconciled
    against the is_floor rows of metrics_long to 1e-9 (hard fail on mismatch).
  * Skill: (x - floor)/(perfect - floor), perfect = aggregate.perfect_value("mae") = 0.
    Same formula as aggregate.build_substrate; CI is the affine image of the MAE CI
    (floor treated as fixed, as in aggregate.py).
  * Bootstrap: B = config.BOOTSTRAP_B test-set resamples, percentile CI at config.BOOTSTRAP_CI.
    One resample-index matrix per (split, dataset), shared by the mean and median constants,
    seeded deterministically from config.BOOTSTRAP_SEED via a sha256 digest.
  * The constants are "graded, never ranked": nothing here touches rank slices.
  * Summary: median skill across datasets with a percentile bootstrap that resamples
    datasets (manuscript Section 2.4: median + percentile bootstrap).

OUTPUTS (in --out_dir; refuses to overwrite existing files):
  constant_baseline_per_dataset.csv   (split, dataset, constant) rows
  constant_baseline_summary.csv       (split, constant) median skill + dataset-bootstrap CI
  constant_vs_probes.csv              (split, probe, sweep_token, source) at headline points
  constant_baseline_qa.json           reconciliation + mismatch diagnostics

RUN:
  python constant_baseline.py --out_dir constant_baseline_out \\
      --split random   data          <original combined metrics_long.parquet> \\
      --split scaffold data_scaffold metrics_scaffold/metrics_long_combined.parquet
  python constant_baseline.py --self_test

NOTE: constant_vs_probes.csv needs the mlp full-train rows. Pass the COMBINED metrics_long
(the one that already contains mlp full-train) for each split. Headline operating points:
knn=full, ridge=full, kmeans=k{--kmeans_k} (default 32), mlp=full.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config
import metrics as M
from aggregate import perfect_value

TOL = 1e-9
CONSTANTS = ("mean", "median")
REQUIRED_COLS = {"probe", "dataset", "source", "sweep_token", "metric", "point",
                 "is_floor", "task_type", "n_test", "n_valid_train"}


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def _rng(*parts) -> np.random.Generator:
    key = "|".join(str(p) for p in (config.BOOTSTRAP_SEED,) + parts)
    digest = hashlib.sha256(key.encode("utf-8")).digest()[:8]
    return np.random.default_rng(int.from_bytes(digest, "big"))


def _read_labels(csv: Path) -> np.ndarray:
    """Label column, missing dropped, float64 (same cleaning as metrics.canonical_test_labels)."""
    col = pd.read_csv(csv, usecols=[config.LABEL_COL])[config.LABEL_COL]
    y = col.dropna().to_numpy().astype(np.float64)
    if y.size == 0:
        raise ValueError(f"no usable labels in {csv}")
    return y


def skill_map(x, floor: float):
    """(x - floor)/(perfect - floor); NaN if degenerate. Works on scalars or arrays."""
    denom = perfect_value("mae") - floor
    if denom == 0.0:
        return np.nan if np.isscalar(x) else np.full(np.shape(x), np.nan)
    return (np.asarray(x, dtype=float) - floor) / denom if not np.isscalar(x) \
        else (x - floor) / denom


def mae_point_ci(c: float, y: np.ndarray, idx: np.ndarray) -> dict:
    """Constant-predictor MAE: point + percentile bootstrap CI, via metrics.m_mae."""
    fn = M.METRIC_FUNCS["mae"]
    point = float(fn(np.full((1, y.size), c), y[None, :])[0])
    Yb = y[idx]
    vals = fn(np.full(Yb.shape, c), Yb)
    lo_q = 100.0 * (1.0 - config.BOOTSTRAP_CI) / 2.0
    hi_q = 100.0 - lo_q
    ci_lo, ci_hi = np.percentile(vals, [lo_q, hi_q])
    return dict(mae=point, mae_ci_lo=float(ci_lo), mae_ci_hi=float(ci_hi),
                mae_boot_se=float(np.std(vals, ddof=1)))


# ──────────────────────────────────────────────────────────────────────────────
# per-split processing
# ──────────────────────────────────────────────────────────────────────────────

def process_split(name: str, data_dir, ml_path, B: int):
    data_dir = Path(data_dir)
    ml = pd.read_parquet(ml_path)
    missing_cols = REQUIRED_COLS - set(ml.columns)
    if missing_cols:
        raise RuntimeError(f"[{name}] metrics_long missing columns: {sorted(missing_cols)}")
    ml["is_floor"] = ml["is_floor"].astype(bool)

    qa = dict(split=name, data_dir=str(data_dir), metrics_long=str(ml_path))

    # ---- regression datasets from the data files ----
    reg_data, missing_files = [], []
    for ds in sorted(config.DATASET_CATEGORY):
        te, tr = data_dir / ds / "test.csv", data_dir / ds / "train.csv"
        if not te.exists() or not tr.exists():
            missing_files.append(ds)
            continue
        y_te = M.canonical_test_labels(data_dir, ds)
        task = config.detect_task_type(set(np.unique(y_te).tolist()))
        if task == "regression":
            reg_data.append(ds)
    reg_ml = sorted(ml.loc[ml["task_type"] == "regression", "dataset"].unique().tolist())
    qa["n_regression_from_data"] = len(reg_data)
    qa["n_regression_from_metrics_long"] = len(reg_ml)
    qa["n_regression_is_24"] = bool(len(reg_data) == 24 and len(reg_ml) == 24)
    qa["missing_files"] = missing_files
    if sorted(reg_data) != reg_ml:
        raise RuntimeError(
            f"[{name}] regression dataset set differs between data files and metrics_long. "
            f"only_in_data={sorted(set(reg_data) - set(reg_ml))} "
            f"only_in_metrics_long={sorted(set(reg_ml) - set(reg_data))} "
            f"missing_files={missing_files}")

    rows, floor_diffs = [], {}
    n_test_mismatch, n_train_mismatch = [], []
    for ds in reg_data:
        y_tr = _read_labels(data_dir / ds / "train.csv")
        y_te = M.canonical_test_labels(data_dir, ds)
        n = int(y_te.size)

        # floor + reconciliation against metrics_long floor row
        floor_val = float(M.floor_value("mae", y_te))
        fr = ml[ml["is_floor"] & (ml["dataset"] == ds) & (ml["metric"] == "mae")]
        if len(fr) != 1:
            raise RuntimeError(f"[{name}] expected 1 MAE floor row for {ds}, found {len(fr)}")
        diff = abs(float(fr["point"].iloc[0]) - floor_val)
        floor_diffs[ds] = diff
        if diff > TOL:
            raise RuntimeError(f"[{name}] floor reconciliation failed for {ds}: "
                               f"metrics_long={float(fr['point'].iloc[0])!r} recomputed={floor_val!r}")

        # label-set diagnostics vs the per-source rows in metrics_long
        sub = ml[(~ml["is_floor"]) & (ml["dataset"] == ds)]
        nt = sub["n_test"].astype(float)
        nv = sub["n_valid_train"].astype(float)
        if nt.min() != n or nt.max() != n:
            n_test_mismatch.append(dict(dataset=ds, canonical_n_test=n,
                                        metrics_long_n_test_min=int(nt.min()),
                                        metrics_long_n_test_max=int(nt.max())))
        if nv.min() != y_tr.size or nv.max() != y_tr.size:
            n_train_mismatch.append(dict(dataset=ds, canonical_n_train=int(y_tr.size),
                                         metrics_long_n_valid_train_min=int(nv.min()),
                                         metrics_long_n_valid_train_max=int(nv.max())))

        idx = _rng("constant_baseline", name, ds).integers(0, n, size=(B, n))
        consts = {"mean": float(y_tr.mean()), "median": float(np.median(y_tr))}
        for cname in CONSTANTS:
            c = consts[cname]
            r = mae_point_ci(c, y_te, idx)
            a = skill_map(r["mae_ci_lo"], floor_val)
            b = skill_map(r["mae_ci_hi"], floor_val)
            rows.append(dict(
                split=name, dataset=ds, category=config.category_for(ds), constant=cname,
                n_train=int(y_tr.size), n_test=n, constant_value=c,
                mae=r["mae"], mae_ci_lo=r["mae_ci_lo"], mae_ci_hi=r["mae_ci_hi"],
                mae_boot_se=r["mae_boot_se"], floor_mae=floor_val,
                skill=float(skill_map(r["mae"], floor_val)),
                skill_ci_lo=float(np.minimum(a, b)), skill_ci_hi=float(np.maximum(a, b)),
                mae_over_floor=(r["mae"] / floor_val) if floor_val != 0.0 else np.nan,
                bootstrap_B=B))

    qa["floor_reconciliation_max_abs_diff"] = float(max(floor_diffs.values()))
    qa["n_test_mismatch"] = n_test_mismatch
    qa["n_train_mismatch"] = n_train_mismatch
    return pd.DataFrame(rows), qa, ml


def summarize(per_ds: pd.DataFrame, B: int) -> pd.DataFrame:
    out = []
    for (split, cname), g in per_ds.groupby(["split", "constant"], sort=True):
        sk = g["skill"].to_numpy(float)
        sk = sk[np.isfinite(sk)]
        if sk.size == 0:
            out.append(dict(split=split, constant=cname, n_datasets=len(g),
                            n_datasets_finite_skill=0, median_skill=np.nan,
                            median_skill_ci_lo=np.nan, median_skill_ci_hi=np.nan,
                            bootstrap_B=B))
            continue
        rng = _rng("summary", split, cname)
        meds = np.median(sk[rng.integers(0, sk.size, size=(B, sk.size))], axis=1)
        lo_q = 100.0 * (1.0 - config.BOOTSTRAP_CI) / 2.0
        lo, hi = np.percentile(meds, [lo_q, 100.0 - lo_q])
        out.append(dict(split=split, constant=cname, n_datasets=int(len(g)),
                        n_datasets_finite_skill=int(sk.size), median_skill=float(np.median(sk)),
                        median_skill_ci_lo=float(lo), median_skill_ci_hi=float(hi),
                        bootstrap_B=B))
    return pd.DataFrame(out)


def probes_vs_constants(name: str, ml: pd.DataFrame, per_ds: pd.DataFrame, k: int, qa: dict):
    emb = ml[(~ml["is_floor"]) & (ml["metric"] == "mae") & (ml["task_type"] == "regression")]
    fl = ml[ml["is_floor"] & (ml["metric"] == "mae") & (ml["task_type"] == "regression")] \
        .set_index("dataset")["point"].astype(float)
    cm = per_ds[(per_ds["split"] == name) & (per_ds["constant"] == "mean")] \
        .set_index("dataset")["mae"]
    cd = per_ds[(per_ds["split"] == name) & (per_ds["constant"] == "median")] \
        .set_index("dataset")["mae"]

    headline = [("knn", "full"), ("ridge", "full"), ("kmeans", f"k{k}"), ("mlp", "full")]
    rows, absent = [], []
    for probe, tok in headline:
        sel = emb[(emb["probe"] == probe) & (emb["sweep_token"] == tok)].copy()
        if sel.empty:
            absent.append(f"{probe}/{tok}")
            continue
        if sel.duplicated(["dataset", "source"]).any():
            raise RuntimeError(f"[{name}] duplicate (dataset, source) rows for {probe}/{tok}")
        floor = sel["dataset"].map(fl).to_numpy(float)
        if np.isnan(floor).any():
            raise RuntimeError(f"[{name}] missing MAE floor for some datasets in {probe}/{tok}")
        denom = perfect_value("mae") - floor
        with np.errstate(divide="ignore", invalid="ignore"):
            sel["skill"] = np.where(denom == 0.0, np.nan,
                                    (sel["point"].to_numpy(float) - floor) / denom)
        sel["c_mean"] = sel["dataset"].map(cm).to_numpy(float)
        sel["c_median"] = sel["dataset"].map(cd).to_numpy(float)
        for source, g in sel.groupby("source", sort=True):
            pt = g["point"].to_numpy(float)
            fin = np.isfinite(pt)
            sk = g["skill"].to_numpy(float)
            sk = sk[np.isfinite(sk)]
            nd = int(fin.sum())
            nbm = int((pt[fin] < g["c_mean"].to_numpy(float)[fin]).sum())
            nbd = int((pt[fin] < g["c_median"].to_numpy(float)[fin]).sum())
            rows.append(dict(
                split=name, probe=probe, sweep_token=tok, source=source, n_datasets=nd,
                median_skill=float(np.median(sk)) if sk.size else np.nan,
                n_below_const_mean=nbm, n_below_const_median=nbd,
                frac_below_const_mean=(nbm / nd) if nd else np.nan,
                frac_below_const_median=(nbd / nd) if nd else np.nan))
    qa["headline_points_absent_in_metrics_long"] = absent
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# self-test (no data needed)
# ──────────────────────────────────────────────────────────────────────────────

def self_test():
    rng = np.random.default_rng(0)
    # 1. constant-predictor MAE via m_mae equals a direct computation
    y = rng.normal(size=3000)
    for c in (float(y.mean()), float(np.median(y))):
        got = M.METRIC_FUNCS["mae"](np.full((1, y.size), c), y[None, :])[0]
        if abs(got - np.abs(y - c).mean()) > 1e-12:
            raise SystemExit("SELF-TEST FAILED: m_mae vs direct")
    # 2. floor_value('mae') equals the brute-force pairwise mean
    yb = rng.normal(size=1200)
    brute = float(np.abs(yb[:, None] - yb[None, :]).mean())
    if abs(M.floor_value("mae", yb) - brute) > 1e-9:
        raise SystemExit("SELF-TEST FAILED: floor vs brute")
    # 3. population values of the constant-median skill on the shuffle-floor scale
    n = 200000
    exp = {"gaussian": (rng.normal(size=n), 1 - 1 / np.sqrt(2)),   # 0.2929
           "laplace": (rng.laplace(size=n), 1 / 3),
           "uniform": (rng.uniform(size=n), 0.25)}
    for nm, (v, target) in exp.items():
        f = M.floor_value("mae", v)
        s = (f - np.abs(v - np.median(v)).mean()) / f
        if abs(s - target) > 0.01 or not (0.0 <= s <= 0.5):
            raise SystemExit(f"SELF-TEST FAILED: {nm} skill {s:.4f} vs {target:.4f}")
    print("SELF-TEST PASSED: m_mae, floor (brute), and population skill "
          "(Gaussian 0.293, Laplace 0.333, uniform 0.250; all within [0, 0.5]).")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Constant-predictor baseline for regression MAE skill.")
    p.add_argument("--split", nargs=3, action="append",
                   metavar=("NAME", "DATA_DIR", "METRICS_LONG"),
                   help="repeatable: split name, directory with {dataset}/{train,test}.csv, "
                        "combined metrics_long parquet for that split")
    p.add_argument("--out_dir", default="constant_baseline_out")
    p.add_argument("--kmeans_k", type=int, default=32, help="headline k for the Cluster Probe")
    p.add_argument("--bootstrap_B", type=int, default=config.BOOTSTRAP_B)
    p.add_argument("--self_test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.split:
        p.error("at least one --split NAME DATA_DIR METRICS_LONG is required")

    out_dir = Path(args.out_dir)
    targets = {k: out_dir / v for k, v in dict(
        per_dataset="constant_baseline_per_dataset.csv",
        summary="constant_baseline_summary.csv",
        vs_probes="constant_vs_probes.csv",
        qa="constant_baseline_qa.json").items()}
    existing = [str(t) for t in targets.values() if t.exists()]
    if existing:
        sys.exit(f"refusing to overwrite existing files: {existing}")
    names = [s[0] for s in args.split]
    if len(set(names)) != len(names):
        sys.exit("split names must be unique")

    B = args.bootstrap_B
    per_ds_all, vs_all, qa_all = [], [], dict(bootstrap_B=B, kmeans_k=args.kmeans_k, splits={})
    for name, data_dir, ml_path in args.split:
        per_ds, qa, ml = process_split(name, data_dir, ml_path, B)
        per_ds_all.append(per_ds)
        vs_all.append(probes_vs_constants(name, ml, pd.concat(per_ds_all, ignore_index=True),
                                          args.kmeans_k, qa))
        qa_all["splits"][name] = qa
        if not qa["n_regression_is_24"]:
            print(f"[constant_baseline] WARNING [{name}]: regression dataset count is not 24 "
                  f"(data={qa['n_regression_from_data']}, metrics_long={qa['n_regression_from_metrics_long']})")

    per_ds_df = pd.concat(per_ds_all, ignore_index=True) \
        .sort_values(["split", "dataset", "constant"], kind="stable").reset_index(drop=True)
    summary_df = summarize(per_ds_df, B)
    vs_df = pd.concat(vs_all, ignore_index=True) \
        .sort_values(["split", "probe", "source"], kind="stable").reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    per_ds_df.to_csv(targets["per_dataset"], index=False)
    summary_df.to_csv(targets["summary"], index=False)
    vs_df.to_csv(targets["vs_probes"], index=False)
    with open(targets["qa"], "w") as f:
        json.dump(qa_all, f, indent=2, default=str)

    print("[constant_baseline] summary (median MAE skill across datasets, shuffle-floor scale):")
    print(summary_df.to_string(index=False))
    for name, qa in qa_all["splits"].items():
        print(f"[constant_baseline] [{name}] floor reconciliation max|diff|="
              f"{qa['floor_reconciliation_max_abs_diff']:.3g}; "
              f"n_test_mismatch={len(qa['n_test_mismatch'])}; "
              f"n_train_mismatch={len(qa['n_train_mismatch'])}; "
              f"absent headline points={qa['headline_points_absent_in_metrics_long']}")
    print(f"[constant_baseline] wrote 4 files to {out_dir}")


if __name__ == "__main__":
    main()