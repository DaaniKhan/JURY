"""
similarity_strata.py — nearest-training-neighbour similarity stratification of the
headline probe results (reviewer point 2a). Post hoc: reads existing prediction files;
NO probe is re-run and NO embedding is re-extracted. Run once per split (random,
scaffold); both feed one set of output tables.

TWO STAGES
  sim     per-test-molecule max-Tanimoto to the training set  -> maxsim_{name}.parquet
  strata  performance / ranks / cross-probe agreement per similarity bin -> strata_*.parquet
  (two stages so bin edges can be inspected on `sim` occupancy before `strata` is run;
   `strata` is cheap and can be re-run with other edges / thresholds.)

INPUTS (read-only)
  sim:    {data_dir}/{ds}/{train,test}.csv (row counts only), {cache_dir}/{ds}/ECFP/{train,test}.pt
  strata: prediction trees (headline operating points, see D3), maxsim_{name}.parquet,
          optionally metrics_long(_combined).parquet per split for reconciliation (D9)

DECISIONS
  D1  Similarity = max Tanimoto between a test molecule and ALL training molecules OF THE SAME
      SPLIT, on the ECFP cache bits (Morgan r=2, 2048; exactly the vectors the ECFP source
      uses; no fingerprint is recomputed). Reference set = ECFP-valid train rows (unparseable
      SMILES have no vector). Tanimoto is computed in float64 on exact integer counts so that
      ratios such as 2/5 fall on the same side of a bin edge as the decimal literal.
      Caveat (disclose): ECFP similarity is circular for the ECFP source. Optional
      `--alt_fp` (sim stage) adds an atom-pair-fingerprint similarity (RDKit, 2048 bits,
      from SMILES) as a second basis; `strata --basis atompair` then stratifies on it.
  D2  Bins: FIXED absolute edges (default 0, .40, .55, .70, .85, 1.0), right-open, last bin
      closed (sim=1.0 included). Absolute (not per-dataset quantile) edges keep bins comparable
      across datasets and across splits, so the scaffold test sets land in the low bins
      rather than being re-spread. Defaults are provisional: inspect `sim` occupancy first.
      A pooled bin 'all' (bin=-1) is also produced.
  D3  Operating points = aggregate.py headline: knn (full), ridge (full), kmeans at
      --headline_k (default 32; seeds averaged element-wise before scoring), mlp full-train
      (from the mlpfull tree; seeds averaged). Seed-averaging, label and index validation
      follow metrics.py. Sources = config.EMBEDDING_SOURCES (10 models + ECFP); RANDOM is
      not ranked (as in aggregate.py).
  D4  Common molecules: per dataset only test molecules present in ALL 11 sources (and with
      a finite similarity) are used, so within-bin ranks compare sources on identical
      molecules. In the random split ECFP drops 8 test rows in 4 datasets (bbb_logbb 1,
      cyp2d6_substrate 1, logp 5, nr_tr 1; ecfp_extraction_summary.csv); exclusions are
      counted in strata_bins. test_indices/labels must agree across probes and sources
      (hard fail otherwise).
  D5  Bin eligibility (dataset x bin): n >= --min_n (30) and, for classification, minority
      count >= --min_per_class (5); regression labels non-constant. 'all' needs only a
      defined metric. Ineligible cells are listed with reasons in strata_bins, never dropped
      silently. Thresholds are a judgement call: re-run `strata` to test sensitivity.
  D6  Metrics: primary + secondary of each task (AUROC/AUPRC, MAE/Spearman), computed with
      metrics.METRIC_FUNCS. Floor = analytic permutation expectation on THAT BIN's labels
      (metrics.floor_value); skill = (x - floor)/(perfect - floor) (aggregate.py formula).
      Rank = within (dataset, probe, bin, metric) across the 11 sources, 1=best, ties averaged
      (aggregate._rank_slice). The reviewer's regression-floor point is NOT handled here:
      raw `point` is stored so a constant-predictor baseline can be added later.
  D7  Cross-probe agreement per bin: pooled primary-metric ranks (clf AUROC / reg MAE), also
      split by task; complete-case common datasets across the 4 probes x 11 sources;
      per-probe mean-rank vectors; Kendall tau-b for the 6 probe pairs, mean tau, Kendall W
      (stats.py functions). Paired dataset bootstrap (B=config.BOOTSTRAP_B, hashed seed per
      split/basis/bin/scope). `powered` = N >= stats.POWERED_MIN_N.
  D8  Uncertainty = dataset-level bootstrap only (mean skill over datasets; tau/W). No
      molecule-level resampling inside bins.
  D9  Reconciliation (optional --metrics_long NAME PATH): every cell's primary and secondary
      point on its OWN full test set must equal metrics_long to 1e-9 (hard fail), proving
      loading, seed-averaging and alignment match the headline pipeline.
  D10 Not here: figures; constant-predictor baseline; any change to existing results.
  D11 --workers N parallelises over (split, dataset) units (spawn pool, BLAS threads=1 per worker).
      Results are assembled in task order and every bootstrap seed is hashed from its group key,
      so output is identical for any N. Progress lines are flushed; stdout is line-buffered.

USAGE
  python similarity_strata.py sim --name random   --data_dir data          --cache_dir embeddings_cache          --out_dir similarity_out
  python similarity_strata.py sim --name scaffold --data_dir data_scaffold --cache_dir embeddings_cache_scaffold --out_dir similarity_out
  python similarity_strata.py strata --out_dir similarity_out \
      --split random   predictions          predictions_mlpfull          similarity_out/maxsim_random.parquet \
      --split scaffold predictions_scaffold predictions_scaffold_mlpfull similarity_out/maxsim_scaffold.parquet \
      --metrics_long random <combined.parquet> --metrics_long scaffold metrics_scaffold/metrics_long_combined.parquet
  (add --workers N to `strata` to parallelise over datasets)
  python similarity_strata.py --self_test
  Requires: torch (sim only), rdkit (sim --alt_fp only), scipy, pyarrow; imports metrics.py,
  aggregate.py, stats.py from the repo.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import reduce
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

import config
from aggregate import _rank_slice, perfect_value
from metrics import METRIC_FUNCS, _scalar, floor_value, metric_tier, metrics_for_task
from stats import HEADLINE_PROBES, POWERED_MIN_N, _percentile_ci, kendall_tau_b, kendalls_w

DEFAULT_EDGES = [0.0, 0.40, 0.55, 0.70, 0.85, 1.0]
BASES = {"ecfp4": "maxsim_ecfp4", "atompair": "maxsim_atompair"}
SOURCES = [config.model_to_filename(s) for s in config.EMBEDDING_SOURCES]
PROBES = list(HEADLINE_PROBES)
ALL_BIN = -1
TOL = 1e-9


# ──────────────────────────────────────────────────────────────────────────────
# PURE HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def hash_rng(*parts) -> np.random.Generator:
    key = "|".join([str(config.BOOTSTRAP_SEED)] + [str(p) for p in parts])
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))


def check_edges(edges) -> np.ndarray:
    e = np.asarray(edges, dtype=np.float64)
    if e.size < 2 or e[0] != 0.0 or e[-1] != 1.0 or not (np.diff(e) > 0).all():
        raise ValueError(f"edges must be strictly ascending, start at 0 and end at 1; got {edges}")
    return e


def assign_bins(sim: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin i = [e_i, e_{i+1}); the last bin is closed at 1.0."""
    sim = np.asarray(sim, dtype=np.float64)
    if (sim < 0).any() or (sim > 1).any() or not np.isfinite(sim).all():
        raise ValueError("similarity outside [0,1] or non-finite")
    return np.clip(np.searchsorted(edges, sim, side="right") - 1, 0, len(edges) - 2)


def bin_label(i: int, edges: np.ndarray) -> str:
    if i == ALL_BIN:
        return "all"
    close = "]" if i == len(edges) - 2 else ")"
    return f"[{edges[i]:.2f},{edges[i + 1]:.2f}{close}"


def max_tanimoto(Xte: np.ndarray, Xtr: np.ndarray, chunk_elems: float = 1e7) -> np.ndarray:
    """Max Tanimoto of each row of Xte to all rows of Xtr (binary float32 matrices).
    Shared-bit counts are exact integers in float32; the ratio is taken in float64."""
    Xte = np.ascontiguousarray(Xte, dtype=np.float32)
    Xtr = np.ascontiguousarray(Xtr, dtype=np.float32)
    if Xtr.shape[0] == 0:
        raise ValueError("empty reference set")
    pop_tr = Xtr.sum(axis=1).astype(np.float64)
    pop_te = Xte.sum(axis=1).astype(np.float64)
    out = np.empty(Xte.shape[0], dtype=np.float64)
    step = max(1, int(chunk_elems // Xtr.shape[0]))
    for a in range(0, Xte.shape[0], step):
        inter = (Xte[a:a + step] @ Xtr.T).astype(np.float64)
        union = pop_te[a:a + step, None] + pop_tr[None, :] - inter
        with np.errstate(invalid="ignore", divide="ignore"):
            sim = np.where(union > 0, inter / union, 0.0)
        out[a:a + step] = sim.max(axis=1)
    return out


def skill_of(value: float, metric: str, y: np.ndarray) -> tuple:
    floor = floor_value(metric, y)
    perfect = perfect_value(metric)
    denom = perfect - floor
    if not np.isfinite(floor) or denom == 0:
        return floor, perfect, float("nan")
    return floor, perfect, float((value - floor) / denom)


# ──────────────────────────────────────────────────────────────────────────────
# SIM STAGE
# ──────────────────────────────────────────────────────────────────────────────

def _load_ecfp(data_dir: Path, cache_dir: Path, ds: str, split: str):
    import torch
    p = Path(cache_dir) / ds / config.ECFP_KEY / f"{split}.pt"
    c = torch.load(p, map_location="cpu", weights_only=True)
    if set(c.keys()) != {"embeddings", "valid_indices", "n_total"}:
        raise ValueError(f"{p}: schema drift {sorted(c.keys())}")
    X = c["embeddings"].numpy()
    vi = np.asarray([int(v) for v in c["valid_indices"]], dtype=np.int64)
    n_csv = len(pd.read_csv(Path(data_dir) / ds / f"{split}.csv", usecols=[config.LABEL_COL]))
    if int(c["n_total"]) != n_csv or X.ndim != 2 or X.shape[0] != vi.size:
        raise ValueError(f"{p}: n_total/shape inconsistent with CSV ({n_csv} rows)")
    if vi.size and (vi[0] < 0 or vi[-1] >= n_csv or not (np.diff(vi) > 0).all()):
        raise ValueError(f"{p}: valid_indices not strictly ascending within range")
    if not ((X == 0) | (X == 1)).all():
        raise ValueError(f"{p}: ECFP bits are not binary")
    return X.astype(np.float32), vi


def _atompair_maxsim(data_dir: Path, ds: str) -> pd.DataFrame:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)

    def fps(split):
        smi = pd.read_csv(Path(data_dir) / ds / f"{split}.csv", usecols=[config.SMILES_COL],
                          dtype=str, keep_default_na=False)[config.SMILES_COL].tolist()
        rows, vecs = [], []
        for i, s in enumerate(smi):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                rows.append(i); vecs.append(gen.GetFingerprintAsNumPy(m).astype(np.float32))
        return np.asarray(rows, dtype=np.int64), np.vstack(vecs)

    _, Xtr = fps("train")
    rte, Xte = fps("test")
    return pd.DataFrame({"test_row": rte, "maxsim_atompair": max_tanimoto(Xte, Xtr)})


def compute_maxsim_dataset(data_dir, cache_dir, ds: str, alt_fp: bool) -> pd.DataFrame:
    Xtr, _ = _load_ecfp(data_dir, cache_dir, ds, "train")
    Xte, vte = _load_ecfp(data_dir, cache_dir, ds, "test")
    df = pd.DataFrame({"dataset": ds, "test_row": vte, "maxsim_ecfp4": max_tanimoto(Xte, Xtr)})
    df["n_train_ref"] = int(Xtr.shape[0])
    df["zero_fp_test"] = (Xte.sum(axis=1) == 0)
    if alt_fp:
        df = df.merge(_atompair_maxsim(data_dir, ds), on="test_row", how="left")
    return df


def cmd_sim(args) -> int:
    edges = check_edges(args.edges)
    datasets = args.datasets or sorted(config.DATASET_CATEGORY)
    frames, summ = [], []
    for i, ds in enumerate(datasets, 1):
        df = compute_maxsim_dataset(args.data_dir, args.cache_dir, ds, args.alt_fp)
        frames.append(df)
        s = df["maxsim_ecfp4"].to_numpy()
        b = assign_bins(s, edges)
        row = {"dataset": ds, "n_test_with_fp": len(df), "n_train_ref": int(df["n_train_ref"].iloc[0]),
               "mean": s.mean(), "median": float(np.median(s)), "q10": float(np.quantile(s, .1)),
               "q90": float(np.quantile(s, .9)), "n_sim_eq_1": int((s == 1.0).sum()),
               "n_zero_fp_test": int(df["zero_fp_test"].sum())}
        for j in range(len(edges) - 1):
            row[f"n_bin{j}"] = int((b == j).sum())
        summ.append(row)
        print(f"[{i}/{len(datasets)}] {ds}: n={len(df)} median={row['median']:.3f} "
              f"bins={[row[f'n_bin{j}'] for j in range(len(edges) - 1)]}")
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    allsim = pd.concat(frames, ignore_index=True)
    allsim.drop(columns=["n_train_ref", "zero_fp_test"]).to_parquet(out / f"maxsim_{args.name}.parquet", index=False)
    sm = pd.DataFrame(summ)
    sm.to_csv(out / f"maxsim_summary_{args.name}.csv", index=False)
    occ = {bin_label(j, edges): {"n_molecules": int(sm[f"n_bin{j}"].sum()),
                                 "n_datasets_ge_min_n": int((sm[f"n_bin{j}"] >= args.min_n).sum())}
           for j in range(len(edges) - 1)}
    with open(out / f"maxsim_qa_{args.name}.json", "w") as f:
        json.dump({"name": args.name, "edges": edges.tolist(), "min_n": args.min_n, "alt_fp": args.alt_fp,
                   "n_datasets": len(sm), "n_test_molecules": int(sm["n_test_with_fp"].sum()),
                   "occupancy": occ, "n_sim_eq_1": int(sm["n_sim_eq_1"].sum()),
                   "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                "pandas": pd.__version__}}, f, indent=2)
    print(f"[sim] {args.name}: occupancy (molecules / datasets with n>={args.min_n}): {occ}")
    print(f"[sim] wrote {out}/maxsim_{args.name}.parquet, maxsim_summary_{args.name}.csv, maxsim_qa_{args.name}.json")
    return 0


# ──────────────────────────────────────────────────────────────────────────────
# STRATA STAGE — loading
# ──────────────────────────────────────────────────────────────────────────────

def cell_paths(pred_dir, mlp_dir, probe: str, ds: str, source: str, k: int) -> tuple:
    if probe in ("knn", "ridge"):
        return "full", [Path(pred_dir) / probe / ds / f"{source}__full__seedNA.npz"]
    if probe == "kmeans":
        tok = f"k{k}"
        return tok, [Path(pred_dir) / "kmeans" / ds / f"{source}__{tok}__seed{s}.npz" for s in config.SEEDS]
    if probe == "mlp":
        return "full", [Path(mlp_dir) / "mlp" / ds / f"{source}__full__seed{s}.npz" for s in config.SEEDS]
    raise ValueError(probe)


def load_cell(paths, probe, ds, source, sweep_tok) -> dict:
    S, idx0, lab0, task0 = [], None, None, None
    for p in paths:
        if not Path(p).exists():
            raise FileNotFoundError(p)
        z = np.load(p, allow_pickle=False)
        got = (_scalar(z, "probe"), _scalar(z, "dataset"), _scalar(z, "source"), _scalar(z, "sweep_token"))
        if got != (probe, ds, source, sweep_tok):
            raise RuntimeError(f"{p}: meta {got} != expected {(probe, ds, source, sweep_tok)}")
        s = z["scores"].astype(np.float64)
        lab = z["labels"].astype(np.float64)
        tix = z["test_indices"].astype(np.int64)
        task = _scalar(z, "task_type")
        if idx0 is None:
            idx0, lab0, task0 = tix, lab, task
            if tix.size == 0 or not (np.diff(tix) > 0).all():
                raise RuntimeError(f"{p}: test_indices empty or not strictly ascending")
        elif not (np.array_equal(tix, idx0) and np.array_equal(lab, lab0) and task == task0):
            raise RuntimeError(f"{p}: test_indices/labels/task differ across seeds")
        S.append(s)
    return {"scores": np.mean(np.stack(S, axis=0), axis=0), "labels": lab0, "idx": idx0, "task": task0}


def load_mlong(path) -> dict:
    df = pd.read_parquet(path)
    df = df[~df["is_floor"]]
    return {(p, d, s, t, m): float(v) for p, d, s, t, m, v in
            zip(df["probe"], df["dataset"], df["source"], df["sweep_token"], df["metric"], df["point"])}


# ──────────────────────────────────────────────────────────────────────────────
# STRATA STAGE — per dataset
# ──────────────────────────────────────────────────────────────────────────────

def analyse_dataset(ds, split, pred_dir, mlp_dir, sim_ds: pd.DataFrame, basis, edges, cfg, mlong):
    col = BASES[basis]
    if col not in sim_ds.columns:
        raise KeyError(f"{col} not in maxsim table (run sim with --alt_fp for atompair)")
    if sim_ds["test_row"].duplicated().any():
        raise ValueError(f"{ds}: duplicate test_row in maxsim table")

    cells, sweep_of, n_checked, max_diff = {}, {}, 0, 0.0
    for src in SOURCES:
        for probe in PROBES:
            tok, paths = cell_paths(pred_dir, mlp_dir, probe, ds, src, cfg["headline_k"])
            cells[(probe, src)] = load_cell(paths, probe, ds, src, tok)
            sweep_of[probe] = tok
    task = cells[("knn", SOURCES[0])]["task"]
    base_idx = {s: cells[("knn", s)]["idx"] for s in SOURCES}
    for (probe, s), c in cells.items():
        if c["task"] != task or not np.array_equal(c["idx"], base_idx[s]):
            raise RuntimeError(f"{ds}/{probe}/{s}: task or test_indices differ from knn cell")
    metrics = metrics_for_task(task)[:2]

    # D9 reconciliation on each cell's own full test set
    if mlong is not None:
        for (probe, s), c in cells.items():
            for m in metrics:
                v = float(METRIC_FUNCS[m](c["scores"][None, :], c["labels"][None, :])[0])
                key = (probe, ds, s, sweep_of[probe], m)
                if key not in mlong:
                    raise KeyError(f"metrics_long lacks {key}")
                ref = mlong[key]
                if not (np.isnan(v) and np.isnan(ref)) and abs(v - ref) > TOL:
                    raise RuntimeError(f"reconciliation failed {key}: {v} vs metrics_long {ref}")
                n_checked += 1
                max_diff = max(max_diff, 0.0 if np.isnan(v) else abs(v - ref))

    # D4 common molecules with finite similarity
    union = reduce(np.union1d, base_idx.values())
    common = reduce(np.intersect1d, base_idx.values())
    sim_s = sim_ds.set_index("test_row")[col].reindex(common)
    fin = np.isfinite(sim_s.to_numpy(dtype=np.float64))
    common = common[fin]
    sim_c = sim_s.to_numpy(dtype=np.float64)[fin]
    if common.size == 0:
        raise RuntimeError(f"{ds}: no common test molecules with similarity")
    pos = {s: np.searchsorted(base_idx[s], common) for s in SOURCES}
    y = cells[("knn", SOURCES[0])]["labels"][pos[SOURCES[0]]]
    for s in SOURCES:
        if not np.array_equal(cells[("knn", s)]["labels"][pos[s]], y):
            raise RuntimeError(f"{ds}/{s}: labels differ across sources on common molecules")
    S = {(p, s): cells[(p, s)]["scores"][pos[s]] for s in SOURCES for p in PROBES}
    bins = assign_bins(sim_c, edges)

    cell_rows, bin_rows = [], []
    for b in [ALL_BIN] + list(range(len(edges) - 1)):
        mask = np.ones(common.size, bool) if b == ALL_BIN else bins == b
        yb = y[mask]
        n = int(mask.sum())
        n_pos = int((yb == 1).sum()) if task == "classification" else None
        n_neg = int((yb == 0).sum()) if task == "classification" else None
        reason = ""
        if task == "classification":
            if min(n_pos, n_neg) == 0:
                reason = "single_class"
            elif b != ALL_BIN and n < cfg["min_n"]:
                reason = "n<min_n"
            elif b != ALL_BIN and min(n_pos, n_neg) < cfg["min_per_class"]:
                reason = "minority<min_per_class"
        else:
            if n < 2 or float(np.var(yb)) == 0.0:
                reason = "constant_label"
            elif b != ALL_BIN and n < cfg["min_n"]:
                reason = "n<min_n"
        eligible = reason == ""
        bin_rows.append(dict(
            split=split, basis=basis, dataset=ds, category=config.category_for(ds), task_type=task,
            bin=b, bin_label=bin_label(b, edges), n=n, n_pos=n_pos, n_neg=n_neg, eligible=eligible,
            reason=reason, mean_maxsim=float(sim_c[mask].mean()) if n else float("nan"),
            n_common=int(common.size), n_union=int(union.size), n_excluded=int(union.size - common.size)))
        if not eligible:
            continue
        lo = float("nan") if b == ALL_BIN else float(edges[b])
        hi = float("nan") if b == ALL_BIN else float(edges[b + 1])
        for m in metrics:
            hib = bool(config.METRIC_HIGHER_IS_BETTER[m])
            vals = {}
            for p in PROBES:
                pts = np.array([float(METRIC_FUNCS[m](S[(p, s)][mask][None, :], yb[None, :])[0]) for s in SOURCES])
                ranks = _rank_slice(pts, hib)
                for s, v, r in zip(SOURCES, pts, ranks):
                    floor, perfect, sk = skill_of(v, m, yb)
                    cell_rows.append(dict(
                        split=split, basis=basis, dataset=ds, category=config.category_for(ds),
                        task_type=task, bin=b, bin_label=bin_label(b, edges), bin_lo=lo, bin_hi=hi,
                        probe=p, source=s, metric=m, metric_tier=metric_tier(task, m), n=n,
                        point=float(v), floor=float(floor), perfect=float(perfect), skill=sk, rank=float(r)))
    return cell_rows, bin_rows, n_checked, max_diff


# ──────────────────────────────────────────────────────────────────────────────
# STRATA STAGE — aggregation
# ──────────────────────────────────────────────────────────────────────────────

def boot_mean_ci(v: np.ndarray, B: int, *key) -> tuple:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan"), float("nan")
    idx = hash_rng("skill", *key).integers(0, v.size, size=(B, v.size))
    lo, hi, _ = _percentile_ci(v[idx].mean(axis=1))
    return lo, hi


def skill_table(cells: pd.DataFrame, B: int) -> pd.DataFrame:
    rows = []
    for (split, basis, task, metric, probe, b), g in cells.groupby(
            ["split", "basis", "task_type", "metric", "probe", "bin"], sort=True):
        sk = g.pivot(index="dataset", columns="source", values="skill")
        rk = g.pivot(index="dataset", columns="source", values="rank")
        base = dict(split=split, basis=basis, task_type=task, metric=metric, probe=probe,
                    bin=int(b), bin_label=g["bin_label"].iloc[0])
        for src in list(sk.columns) + ["ALL"]:
            v = sk.mean(axis=1, skipna=True).to_numpy() if src == "ALL" else sk[src].to_numpy()
            fin = v[np.isfinite(v)]
            lo, hi = boot_mean_ci(v, B, split, basis, task, metric, probe, b, src)
            rows.append(dict(**base, source=src, n_datasets=int(fin.size),
                             mean_skill=float(fin.mean()) if fin.size else float("nan"),
                             median_skill=float(np.median(fin)) if fin.size else float("nan"),
                             sd_skill=float(fin.std(ddof=1)) if fin.size > 1 else float("nan"),
                             ci_lo=lo, ci_hi=hi,
                             mean_rank=float("nan") if src == "ALL" else float(np.nanmean(rk[src].to_numpy()))))
    return pd.DataFrame(rows)


def tau_tables(cells: pd.DataFrame, B: int) -> tuple:
    prim = cells[cells["metric"] == cells["task_type"].map(config.PRIMARY_METRIC)]
    pair_rows, sum_rows = [], []
    for (split, basis), gsb in prim.groupby(["split", "basis"], sort=True):
        for b in sorted(gsb["bin"].unique()):
            for scope in ("all", "classification", "regression"):
                g = gsb[gsb["bin"] == b]
                if scope != "all":
                    g = g[g["task_type"] == scope]
                mats, common = {}, None
                for p in PROBES:
                    piv = g[g["probe"] == p].pivot(index="dataset", columns="source", values="rank")
                    piv = piv.reindex(columns=SOURCES)
                    comp = piv.index[piv.notna().all(axis=1)] if len(piv) else pd.Index([])
                    mats[p] = piv
                    common = comp if common is None else common.intersection(comp)
                common = common.sort_values()
                N = len(common)
                base = dict(split=split, basis=basis, bin=int(b), bin_label=g["bin_label"].iloc[0] if len(g) else "",
                            task_scope=scope, n_datasets=int(N), powered=bool(N >= POWERED_MIN_N))
                if N < 2:
                    sum_rows.append(dict(**base, mean_tau=float("nan"), mean_tau_ci_lo=float("nan"),
                                         mean_tau_ci_hi=float("nan"), kendall_w=float("nan"),
                                         kendall_w_ci_lo=float("nan"), kendall_w_ci_hi=float("nan")))
                    continue
                M = {p: mats[p].loc[common, SOURCES].to_numpy(dtype=float) for p in PROBES}
                R = {p: M[p].mean(axis=0) for p in PROBES}
                pairs = list(itertools.combinations(PROBES, 2))
                idx = hash_rng("tau", split, basis, b, scope).integers(0, N, size=(B, N))
                bt = np.empty((B, len(pairs))); bmean = np.empty(B); bW = np.empty(B)
                for i in range(B):
                    Rb = {p: M[p][idx[i]].mean(axis=0) for p in PROBES}
                    t = np.array([kendall_tau_b(Rb[a], Rb[c]) for a, c in pairs])
                    bt[i] = t
                    bmean[i] = np.nanmean(t) if np.isfinite(t).any() else np.nan
                    bW[i] = kendalls_w(np.vstack([Rb[p] for p in PROBES]))
                pt = np.array([kendall_tau_b(R[a], R[c]) for a, c in pairs])
                for j, (a, c) in enumerate(pairs):
                    lo, hi, _ = _percentile_ci(bt[:, j])
                    pair_rows.append(dict(**base, probe_i=a, probe_j=c, tau=float(pt[j]), ci_lo=lo, ci_hi=hi,
                                          tau_excludes_one=bool(np.isfinite(hi) and hi < 1.0)))
                mlo, mhi, _ = _percentile_ci(bmean)
                wlo, whi, _ = _percentile_ci(bW)
                sum_rows.append(dict(**base, mean_tau=float(np.nanmean(pt)) if np.isfinite(pt).any() else float("nan"),
                                     mean_tau_ci_lo=mlo, mean_tau_ci_hi=mhi,
                                     kendall_w=float(kendalls_w(np.vstack([R[p] for p in PROBES]))),
                                     kendall_w_ci_lo=wlo, kendall_w_ci_hi=whi))
    return pd.DataFrame(pair_rows), pd.DataFrame(sum_rows)


def _flush_print(msg):
    print(msg, flush=True)


def _analyse_task(task):
    """Top-level (picklable) worker: one (split, dataset) unit."""
    name, pred_dir, mlp_dir, ds, sim_ds, basis, edges, cfg, mlong_ds = task
    return analyse_dataset(ds, name, pred_dir, mlp_dir, sim_ds, basis,
                           np.asarray(edges, dtype=np.float64), cfg, mlong_ds)


def run_strata(splits: list, sim_tables: dict, mlongs: dict, basis, edges, cfg, B, datasets,
               workers: int = 1, log=_flush_print) -> dict:
    tasks = []
    for name, pred_dir, mlp_dir in splits:
        sim = sim_tables[name]
        ml = mlongs.get(name)
        by_ds = None
        if ml is not None:
            by_ds = {}
            for k, v in ml.items():
                by_ds.setdefault(k[1], {})[k] = v
        for ds in datasets:
            sub = sim[sim["dataset"] == ds]
            if sub.empty:
                raise KeyError(f"{name}: no similarity rows for {ds}")
            tasks.append((name, pred_dir, mlp_dir, ds, sub, basis, edges.tolist(), cfg,
                          None if by_ds is None else by_ds.get(ds, {})))

    results = {}

    def note(i, t, r):
        n_el = sum(1 for x in r[1] if x["eligible"] and x["bin"] != ALL_BIN)
        log(f"[{i}/{len(tasks)}] {t[0]} {t[3]}: bins eligible {n_el}/{len(edges) - 1}")

    if workers <= 1:
        for i, t in enumerate(tasks, 1):
            results[i - 1] = _analyse_task(t)
            note(i, t, results[i - 1])
    else:
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[v] = "1"                       # inherited by spawned workers
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
            futs = {ex.submit(_analyse_task, t): j for j, t in enumerate(tasks)}
            try:
                for i, fut in enumerate(as_completed(futs), 1):
                    j = futs[fut]
                    results[j] = fut.result()          # a worker error is raised here (loud)
                    note(i, tasks[j], results[j])
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)
                raise

    cell_all, bin_all, recon = [], [], {}               # assembled in TASK order => workers-invariant
    for j, t in enumerate(tasks):
        c, b, n, d = results[j]
        cell_all += c; bin_all += b
        r = recon.setdefault(t[0], {"cells_checked": 0, "max_abs_diff": 0.0, "checked": t[0] in mlongs})
        r["cells_checked"] += n
        r["max_abs_diff"] = max(r["max_abs_diff"], d)
    cells = pd.DataFrame(cell_all)
    bins = pd.DataFrame(bin_all)
    log("[strata] per-dataset phase done; building skill table (dataset bootstrap)")
    skill = skill_table(cells, B)
    log("[strata] building tau / W tables (dataset bootstrap)")
    tau_pairs, tau_sum = tau_tables(cells, B)
    return dict(cells=cells, bins=bins, skill=skill, tau=tau_pairs, tau_summary=tau_sum, reconciliation=recon)


def cmd_strata(args) -> int:
    edges = check_edges(args.edges)
    cfg = dict(min_n=args.min_n, min_per_class=args.min_per_class, headline_k=args.headline_k)
    splits = [(n, p, m) for n, p, m, _ in args.split]
    sim_tables = {n: pd.read_parquet(s) for n, _, _, s in args.split}
    mlongs = {n: load_mlong(p) for n, p in (args.metrics_long or [])}
    unknown = set(mlongs) - {s[0] for s in splits}
    if unknown:
        raise SystemExit(f"--metrics_long names not in --split: {sorted(unknown)}")
    datasets = args.datasets or sorted(config.DATASET_CATEGORY)
    res = run_strata(splits, sim_tables, mlongs, args.basis, edges, cfg, args.bootstrap_B, datasets,
                     workers=args.workers)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for key in ("cells", "bins", "skill", "tau", "tau_summary"):
        res[key].to_parquet(out / f"strata_{key}.parquet", index=False)
    b = res["bins"]
    qa = dict(edges=edges.tolist(), basis=args.basis, cfg=cfg, bootstrap_B=args.bootstrap_B,
              headline_probes=PROBES, splits=[s[0] for s in splits], n_datasets=len(datasets),
              reconciliation=res["reconciliation"],
              eligible_datasets_per_bin={
                  sp: {lab: int(((b["split"] == sp) & (b["bin_label"] == lab) & b["eligible"]).sum())
                       for lab in b["bin_label"].unique()} for sp in b["split"].unique()},
              ineligible_reasons=b[~b["eligible"]].groupby(["split", "reason"]).size().rename("n").reset_index().to_dict("records"),
              molecules_excluded_by_common_set={sp: int(b[(b["split"] == sp) & (b["bin"] == ALL_BIN)]["n_excluded"].sum())
                                                for sp in b["split"].unique()},
              versions={"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__})
    with open(out / "strata_qa.json", "w") as f:
        json.dump(qa, f, indent=2, default=str)
    print(f"[strata] reconciliation: {res['reconciliation']}")
    print(f"[strata] eligible datasets per bin: {qa['eligible_datasets_per_bin']}")
    ts = res["tau_summary"]
    print(ts[(ts["task_scope"] == "all")][["split", "bin_label", "n_datasets", "mean_tau", "mean_tau_ci_lo",
                                          "mean_tau_ci_hi", "kendall_w"]].round(3).to_string(index=False))
    print(f"[strata] wrote strata_*.parquet + strata_qa.json in {out}")
    return 0


# ──────────────────────────────────────────────────────────────────────────────
# SELF-TEST
# ──────────────────────────────────────────────────────────────────────────────

def _test_pure(fails):
    rng = np.random.default_rng(0)
    Xtr = (rng.random((40, 64)) < 0.3).astype(np.float32); Xtr[5] = 0
    Xte = (rng.random((17, 64)) < 0.3).astype(np.float32); Xte[2] = 0; Xte[3] = Xtr[7]
    got = max_tanimoto(Xte, Xtr, chunk_elems=100)          # forces several chunks
    exp = []
    for a in Xte:
        best = 0.0
        for b in Xtr:
            u = a.sum() + b.sum() - a @ b
            best = max(best, float(a @ b) / float(u) if u > 0 else 0.0)
        exp.append(best)
    if np.abs(got - np.array(exp)).max() > 1e-12: fails.append("max_tanimoto mismatch")
    if got[3] != 1.0: fails.append("identical fingerprint should give 1.0")
    if got[2] != 0.0 and Xtr.sum(axis=1).min() > 0: fails.append("zero fingerprint should give 0")
    e = check_edges(DEFAULT_EDGES)
    b = assign_bins(np.array([0.0, 0.39999, 0.4, 2 / 5, 0.55, 0.849, 0.85, 1.0]), e)
    if b.tolist() != [0, 0, 1, 1, 2, 3, 4, 4]: fails.append(f"assign_bins {b.tolist()}")
    for bad in ([0.1, 1.0], [0.0, 0.5, 0.5, 1.0], [0.0, 0.5]):
        try:
            check_edges(bad); fails.append(f"check_edges accepted {bad}")
        except ValueError:
            pass
    if bin_label(4, e) != "[0.85,1.00]" or bin_label(0, e) != "[0.00,0.40)": fails.append("bin_label")
    a = hash_rng("x", 1).integers(0, 99, 5); c = hash_rng("x", 1).integers(0, 99, 5)
    if not np.array_equal(a, c): fails.append("hash_rng not deterministic")
    fl, pf, sk = skill_of(0.75, "auroc", np.array([0., 1.]))
    if abs(sk - 0.5) > 1e-12: fails.append("skill auroc")
    y = np.array([0., 1., 2., 3.])
    fl, pf, sk = skill_of(0.0, "mae", y)
    if abs(sk - 1.0) > 1e-12: fails.append("skill mae perfect")


def _write_npz(path, probe, ds, src, tok, task, scores, labels, idx):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, scores=scores, labels=labels, test_indices=idx,
             meta__probe=np.asarray(probe), meta__dataset=np.asarray(ds), meta__source=np.asarray(src),
             meta__task_type=np.asarray(task), meta__sweep_token=np.asarray(tok))


def _test_strata(fails, notes):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pred, mlp = tmp / "pred", tmp / "mlp"
        datasets = [f"c{i}" for i in range(4)] + [f"r{i}" for i in range(4)]
        sim_rows, mlong, truth = [], {}, {}
        for ds in datasets:
            task = "classification" if ds.startswith("c") else "regression"
            n = 140
            y = (rng.random(n) < 0.4).astype(float) if task == "classification" else rng.normal(size=n)
            sim = rng.random(n)
            for r in range(n):
                sim_rows.append(dict(dataset=ds, test_row=r, maxsim_ecfp4=float(sim[r])))
            for si, src in enumerate(SOURCES):
                keep = np.arange(n)
                if ds == "c0" and src == config.ECFP_KEY:
                    keep = np.setdiff1d(keep, [3, 7])
                for probe in PROBES:
                    tok = "full" if probe != "kmeans" else "k32"
                    nseed = 1 if probe in ("knn", "ridge") else len(config.SEEDS)
                    seeds = ["NA"] if nseed == 1 else [str(s) for s in config.SEEDS]
                    for sd in seeds:
                        noise = rng.normal(size=n) * (0.5 + 0.1 * si)
                        sc = (y + noise)[keep]
                        d = (pred if probe != "mlp" else mlp) / probe / ds / f"{src}__{tok}__seed{sd}.npz"
                        _write_npz(d, probe, ds, src, tok, task, sc, y[keep], keep.astype(np.int64))
                    # reference metrics_long from independent per-seed average
                    zs = [np.load((pred if probe != 'mlp' else mlp) / probe / ds / f"{src}__{tok}__seed{sd}.npz")
                          for sd in seeds]
                    avg = np.mean(np.stack([z["scores"] for z in zs]), axis=0)
                    for m in metrics_for_task(task)[:2]:
                        mlong[(probe, ds, src, tok, m)] = float(METRIC_FUNCS[m](avg[None], zs[0]["labels"][None])[0])
                    if probe == "knn" and src == SOURCES[1]:
                        truth[ds] = (avg, y[keep], keep)
        sim_df = pd.DataFrame(sim_rows)
        edges = check_edges(DEFAULT_EDGES)
        cfg = dict(min_n=30, min_per_class=5, headline_k=32)
        res = run_strata([("t", pred, mlp)], {"t": sim_df}, {"t": mlong}, "ecfp4", edges, cfg, 200, datasets,
                         log=lambda *_: None)
        cells, bins = res["cells"], res["bins"]
        if res["reconciliation"]["t"]["cells_checked"] != len(datasets) * 11 * 4 * 2: fails.append("recon count")
        b0 = bins[(bins.dataset == "c0") & (bins.bin == ALL_BIN)].iloc[0]
        if b0.n_excluded != 2 or b0.n_common != 138: fails.append("common-set exclusion not applied")
        for ds in datasets:
            bd = bins[bins.dataset == ds]
            if bd[bd.bin != ALL_BIN].n.sum() != bd[bd.bin == ALL_BIN].n.iloc[0]: fails.append(f"{ds}: bin sizes do not sum")
        # AUROC skill of one cell vs sklearn on the same molecules/bin
        ds, src = "c1", SOURCES[1]
        avg, yy, keep = truth[ds]
        s_ = sim_df[sim_df.dataset == ds].set_index("test_row")["maxsim_ecfp4"].reindex(keep).to_numpy()
        bb = assign_bins(s_, edges)
        for b in (ALL_BIN, 0):
            m = np.ones(len(keep), bool) if b == ALL_BIN else bb == b
            exp = (roc_auc_score(yy[m], avg[m]) - 0.5) / 0.5
            got = cells[(cells.dataset == ds) & (cells.bin == b) & (cells.probe == "knn") &
                        (cells.source == src) & (cells.metric == "auroc")]
            if got.empty or abs(got.skill.iloc[0] - exp) > 1e-9: fails.append(f"auroc skill bin {b}")
        # ranks average to (k+1)/2 absent ties
        g = cells[(cells.dataset == "r1") & (cells.bin == ALL_BIN) & (cells.probe == "ridge") & (cells.metric == "mae")]
        if abs(g["rank"].mean() - 6.0) > 1e-9: fails.append("rank mean != 6")
        # eligibility rule: narrow bins (~21 of 140 molecules) must be reported ineligible with a reason
        inel = bins[~bins.eligible & (bins.bin != ALL_BIN)]
        if inel.empty or not (inel.reason != "").all() or not (bins[bins.eligible].reason == "").all():
            fails.append("eligibility rule not exercised / reasons missing")
        if not set(inel.reason) <= {"n<min_n", "minority<min_per_class", "single_class", "constant_label"}:
            fails.append(f"unexpected reasons {set(inel.reason)}")
        if (cells.groupby(["dataset", "bin"]).ngroups) != int(bins.eligible.sum()):
            fails.append("cell table covers ineligible bins")
        # tau tables
        ts = res["tau_summary"]
        row = ts[(ts.bin == ALL_BIN) & (ts.task_scope == "all")].iloc[0]
        if row.n_datasets != len(datasets) or not np.isfinite(row.mean_tau): fails.append("tau summary all-bin")
        res2 = run_strata([("t", pred, mlp)], {"t": sim_df}, {"t": mlong}, "ecfp4", edges, cfg, 200, datasets,
                          log=lambda *_: None)
        if not res2["tau_summary"].equals(ts) or not res2["skill"].equals(res["skill"]): fails.append("not deterministic")
        resw = run_strata([("t", pred, mlp)], {"t": sim_df}, {"t": mlong}, "ecfp4", edges, cfg, 200, datasets,
                          workers=2, log=lambda *_: None)
        for key in ("cells", "bins", "skill", "tau", "tau_summary"):
            if not resw[key].equals(res[key]): fails.append(f"workers=2 differs from serial: {key}")
        if resw["reconciliation"] != res["reconciliation"]: fails.append("workers=2 reconciliation differs")
        # negative: perturbed metrics_long must trip reconciliation
        bad = dict(mlong); k0 = next(iter(bad)); bad[k0] += 1e-6
        try:
            run_strata([("t", pred, mlp)], {"t": sim_df}, {"t": bad}, "ecfp4", edges, cfg, 10, datasets[:1],
                       log=lambda *_: None)
            fails.append("reconciliation did not fail on perturbed metrics_long")
        except RuntimeError:
            pass
        # negative: index mismatch across probes must fail
        z = np.load(pred / "ridge" / "c2" / f"{SOURCES[0]}__full__seedNA.npz")
        _write_npz(pred / "ridge" / "c2" / f"{SOURCES[0]}__full__seedNA.npz", "ridge", "c2", SOURCES[0], "full",
                   "classification", z["scores"][1:], z["labels"][1:], z["test_indices"][1:])
        try:
            run_strata([("t", pred, mlp)], {"t": sim_df}, {}, "ecfp4", edges, cfg, 10, ["c2"], log=lambda *_: None)
            fails.append("test_indices mismatch not detected")
        except RuntimeError:
            pass


def _test_sim(fails, notes):
    try:
        import torch
    except Exception:
        notes.append("SKIPPED sim-stage test (torch not installed)")
        return
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for sp, n in (("train", 30), ("test", 9)):
            X = (rng.random((n, 128)) < 0.2).astype(np.float32)
            vi = [i for i in range(n) if not (sp == "test" and i == 4)]
            p = tmp / "cache" / "dsx" / config.ECFP_KEY / f"{sp}.pt"; p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"embeddings": torch.from_numpy(X[vi]), "valid_indices": vi, "n_total": n}, p)
            q = tmp / "data" / "dsx"; q.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({config.SMILES_COL: ["C"] * n, config.LABEL_COL: [0] * n}).to_csv(q / f"{sp}.csv", index=False)
            if sp == "train": Xtr = X
            else: Xte = X[vi]
        df = compute_maxsim_dataset(tmp / "data", tmp / "cache", "dsx", False)
        if np.abs(df["maxsim_ecfp4"].to_numpy() - max_tanimoto(Xte, Xtr)).max() > 1e-12: fails.append("sim stage values")
        if 4 in set(df["test_row"]) or len(df) != 8: fails.append("sim stage valid_indices handling")


def self_test() -> None:
    fails, notes = [], []
    _test_pure(fails)
    try:
        _test_strata(fails, notes)
    except Exception:
        fails.append("strata synthetic test raised:\n" + traceback.format_exc())
    _test_sim(fails, notes)
    for n in notes:
        print("[self_test]", n)
    if fails:
        print("SELF-TEST FAILED:")
        for f in fails:
            print("  ", f)
        sys.exit(1)
    print("SELF-TEST PASSED" + (" (partial: see notes above)" if any("SKIPPED" in n for n in notes) else ""))


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Similarity stratification of headline probe results.")
    p.add_argument("--self_test", action="store_true")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("sim", help="per-test-molecule max-Tanimoto to the training set")
    s.add_argument("--name", required=True, help="split label, e.g. random / scaffold")
    s.add_argument("--data_dir", required=True)
    s.add_argument("--cache_dir", required=True)
    s.add_argument("--out_dir", default="similarity_out")
    s.add_argument("--datasets", nargs="+", default=None)
    s.add_argument("--alt_fp", action="store_true", help="also compute atom-pair similarity (needs rdkit)")
    s.add_argument("--edges", nargs="+", type=float, default=DEFAULT_EDGES, help="only for occupancy report")
    s.add_argument("--min_n", type=int, default=30, help="only for occupancy report")
    t = sub.add_parser("strata", help="stratified performance, ranks and cross-probe agreement")
    t.add_argument("--split", nargs=4, action="append", required=True,
                   metavar=("NAME", "PRED_DIR", "MLPFULL_DIR", "MAXSIM_PARQUET"))
    t.add_argument("--metrics_long", nargs=2, action="append", metavar=("NAME", "PATH"), default=None)
    t.add_argument("--out_dir", default="similarity_out")
    t.add_argument("--basis", choices=sorted(BASES), default="ecfp4")
    t.add_argument("--edges", nargs="+", type=float, default=DEFAULT_EDGES)
    t.add_argument("--headline_k", type=int, default=32)
    t.add_argument("--min_n", type=int, default=30)
    t.add_argument("--min_per_class", type=int, default=5)
    t.add_argument("--bootstrap_B", type=int, default=config.BOOTSTRAP_B)
    t.add_argument("--datasets", nargs="+", default=None)
    t.add_argument("--workers", type=int, default=1, help="parallel processes over (split, dataset); output is identical for any value")
    return p


def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)   # progress is visible even when redirected
    except Exception:
        pass
    p = build_argparser()
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if args.cmd == "sim":
        sys.exit(cmd_sim(args))
    if args.cmd == "strata":
        sys.exit(cmd_strata(args))
    p.print_help()


if __name__ == "__main__":
    main()