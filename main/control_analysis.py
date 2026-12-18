"""
control_analysis.py — Step 8: control analysis for reviewer point 3.

READ-ONLY on every metrics tree; writes ONLY into a NEW directory (--out_dir must not
exist or must be empty; every file is exclusive-create, never overwritten).

Inputs (all are metrics_long_combined.parquet files produced by metrics.py [+ metrics.py --merge_mlpfull]):
  --real       the 11 original sources on the real tasks (headline tree)
  --features   DESC6, RDKITDESC, MORGANC_R1/R2/R3 on the real tasks      (Step 3)
  --randinit   RANDINIT__{model key}__s{seed} on the real tasks           (Step 5)
  --hl         LABEL=PATH, one per Hewitt-Liang draw; the 11 original sources on the
               control tasks of that draw                                 (Step 7)

Design (follows aggregate.py / stats.py conventions; nothing re-derived):
  * Controls are GRADED, never ranked. aggregate.py / stats.py are not used or imported
    beyond three constants (perfect_value, headline_sweep_token, SMALL_CATEGORY_MIN).
  * Operating points = aggregate.py headline: knn full, ridge full, mlp full-train,
    kmeans k=--headline_k (default 32; cross-checked against the real aggregate_qa.json
    when --real_qa is given).
  * skill = (x - floor) / (perfect - floor), floor = analytic permutation expectation read
    from the SAME tree's floor rows (so control-task floors come from the control test
    labels). perfect==floor -> NaN (flagged). Below-floor values are kept (not clipped).
  * Selectivity (Hewitt & Liang 2019) = skill_real - skill_control, per (source, probe,
    dataset, metric, draw); draw-mean = mean over draws of skill_control and selectivity.
  * Random-init gap = skill(pretrained model, real) - skill(RANDINIT model, seed, real),
    per dataset; "mean" = mean over init seeds. Per-seed rows are kept (init-seed spread).
  * Baseline paired difference = skill(source, real) - skill(feature baseline, real).
  * Aggregates follow the manuscript: the HEADLINE is the MEDIAN across datasets (overall
    + 6 ADMET categories) with a 95% percentile-bootstrap CI of the median (resampling
    datasets; B, CI, seed from config; hashed per-slice seed, same resample for every
    entity/quantity in a slice => paired), because low-skill outliers (skill is unbounded
    below and never clipped) would distort a mean. mean and sd are reported as descriptive
    columns only (no CI). frac_pos = fraction of finite datasets with value > 0.
  * Metric basis: "primary" (clf AUROC / reg MAE) by default; any metric name allowed.

Run:
    python control_analysis.py --real ... --features ... --randinit ... \\
        --hl draw0=... draw1=... draw2=... --out_dir controls_analysis
    python control_analysis.py --self_test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import config
import aggregate as agg_mod

HEADLINE_PROBES = list(config.PROBES)

REQUIRED_COLS = ["probe", "dataset", "source", "category", "task_type", "sweep_token",
                 "metric", "point", "ci_lo", "ci_hi", "n_test", "is_floor"]
KEY = ["source", "probe", "dataset", "metric"]
SK_COLS = ["tree", "source", "probe", "dataset", "category", "task_type", "metric", "n_test",
           "point", "ci_lo", "ci_hi", "floor", "perfect", "skill", "skill_ci_lo",
           "skill_ci_hi", "degenerate", "below_floor"]


# ──────────────────────────────────────────────────────────────────────────────
# small utilities
# ──────────────────────────────────────────────────────────────────────────────

def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_new(path, writer):
    """Exclusive-create: write to a temp file beside `path`, then hard-link it into
    place. os.link fails if `path` exists, so an existing file is never replaced."""
    path = Path(path)
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing file: {path}")
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        writer(tmp)
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise SystemExit(f"refusing to overwrite existing file: {path}")
        except OSError:
            if path.exists():
                raise SystemExit(f"refusing to overwrite existing file: {path}")
            os.replace(tmp, path)
            tmp = None
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)


def prepare_out_dir(out_dir) -> Path:
    out = Path(out_dir)
    if out.exists():
        if not out.is_dir() or any(out.iterdir()):
            raise SystemExit(f"--out_dir exists and is not empty: {out} (never overwritten)")
    else:
        out.mkdir(parents=True)
    return out


def parse_randinit(key: str):
    """(model_key, seed) for RANDINIT__{model key}__s{seed}, else None. Parses from the
    right (model keys contain '__')."""
    prefix = f"{config.RANDINIT_PREFIX}__"
    if not isinstance(key, str) or not key.startswith(prefix):
        return None
    model, sep, s = key[len(prefix):].rpartition("__s")
    if not sep or not s.isdigit() or model not in config.MODEL_KEYS:
        return None
    return model, int(s)


# ──────────────────────────────────────────────────────────────────────────────
# skill
# ──────────────────────────────────────────────────────────────────────────────

def attach_skill(emb: pd.DataFrame, floors: dict, tree: str) -> pd.DataFrame:
    """Add floor / perfect / skill (+ affine-carried CI) to embedding rows. Mirrors
    aggregate.build_substrate exactly (perfect from aggregate.perfect_value)."""
    emb = emb.copy()
    keys = list(zip(emb["dataset"], emb["metric"]))
    missing = sorted({k for k in keys if k not in floors})
    if missing:
        raise SystemExit(f"[{tree}] missing floor for (dataset, metric): {missing[:10]}")
    emb["floor"] = [floors[k] for k in keys]
    emb["perfect"] = emb["metric"].map(agg_mod.perfect_value).astype(float)
    pt = emb["point"].to_numpy(dtype=float)
    fl = emb["floor"].to_numpy(dtype=float)
    denom = emb["perfect"].to_numpy() - fl
    degenerate = denom == 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        skill = np.where(degenerate, np.nan, (pt - fl) / denom)
        a = (emb["ci_lo"].to_numpy(dtype=float) - fl) / denom
        b = (emb["ci_hi"].to_numpy(dtype=float) - fl) / denom
    a = np.where(degenerate, np.nan, a)
    b = np.where(degenerate, np.nan, b)
    emb["skill"] = skill
    emb["skill_ci_lo"] = np.minimum(a, b)
    emb["skill_ci_hi"] = np.maximum(a, b)
    emb["degenerate"] = degenerate
    emb["below_floor"] = (~degenerate) & (skill < 0.0)
    emb["tree"] = tree
    emb["n_test"] = emb["n_test"].astype(int)
    return emb[SK_COLS].reset_index(drop=True)


def basis_rows(sk: pd.DataFrame, basis: str) -> pd.DataFrame:
    if basis == "primary":
        prim = sk["task_type"].map(config.PRIMARY_METRIC)
        g = sk[sk["metric"].to_numpy() == prim.to_numpy()]
    else:
        g = sk[sk["metric"] == basis]
    return g.assign(basis=basis)


def with_bases(sk: pd.DataFrame, bases) -> pd.DataFrame:
    return pd.concat([basis_rows(sk, b) for b in bases], ignore_index=True)


# ──────────────────────────────────────────────────────────────────────────────
# tree loading + integrity
# ──────────────────────────────────────────────────────────────────────────────

def load_tree(path, label, expected_sources, headline_k, bases, allow_incomplete):
    """Read one combined metrics parquet, validate it, select the headline operating
    points and compute skill. Returns dict(skill, floors, qa)."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"[{label}] file not found: {path}")
    df = pd.read_parquet(path)
    miss_cols = sorted(set(REQUIRED_COLS) - set(df.columns))
    if miss_cols:
        raise SystemExit(f"[{label}] missing columns {miss_cols} in {path}")
    qa = dict(path=str(path), sha256=file_sha256(path), n_rows=int(len(df)))

    fl = df[df["is_floor"].astype(bool)]
    emb = df[~df["is_floor"].astype(bool)].copy()
    if fl.duplicated(["dataset", "metric"]).any():
        raise SystemExit(f"[{label}] duplicate floor rows for (dataset, metric)")
    floors = {(d, m): float(p) for d, m, p in zip(fl["dataset"], fl["metric"], fl["point"])}
    dup = emb.duplicated(["source", "probe", "sweep_token", "dataset", "metric"])
    if dup.any():
        raise SystemExit(f"[{label}] {int(dup.sum())} duplicate embedding rows")

    want = np.array([agg_mod.headline_sweep_token(p, t, headline_k)
                     for p, t in zip(emb["probe"], emb["task_type"])], dtype=object)
    emb = emb[(emb["sweep_token"].to_numpy(dtype=object) == want)
              & emb["probe"].isin(HEADLINE_PROBES)].copy()
    sk = attach_skill(emb, floors, label)

    issues = []
    sources = sorted(sk["source"].unique().tolist())
    if expected_sources is not None and set(sources) != set(expected_sources):
        issues.append(f"source set {sources} != expected {sorted(expected_sources)}")
    expected_ds = set(config.DATASET_CATEGORY)
    if set(sk["dataset"].unique()) != expected_ds:
        issues.append(f"dataset set differs from config.DATASET_CATEGORY "
                      f"(missing={sorted(expected_ds - set(sk['dataset']))[:5]}, "
                      f"extra={sorted(set(sk['dataset']) - expected_ds)[:5]})")
    bad_cat = sk[sk["category"] != sk["dataset"].map(config.category_for)]
    if len(bad_cat):
        issues.append(f"{len(bad_cat)} rows whose category != config.category_for(dataset)")
    if (sk.groupby("dataset")["task_type"].nunique() > 1).any():
        issues.append("task_type differs across sources within a dataset")
    for b in bases:
        g = basis_rows(sk, b)
        cnt = g.groupby(["source", "probe"])["dataset"].nunique()
        n_exp_pairs = len(sources) * len(HEADLINE_PROBES)
        if len(cnt) != n_exp_pairs or (cnt != cnt.max()).any():
            issues.append(f"basis={b}: incomplete (source, probe) coverage "
                          f"({len(cnt)}/{n_exp_pairs} pairs; datasets per pair "
                          f"min={int(cnt.min()) if len(cnt) else 0} max={int(cnt.max()) if len(cnt) else 0})")
    qa.update(n_headline_rows=int(len(sk)), sources=sources,
              n_datasets=int(sk["dataset"].nunique()),
              n_nan_skill=int(sk["skill"].isna().sum()),
              n_below_floor=int(sk["below_floor"].sum()),
              n_degenerate=int(sk["degenerate"].sum()), issues=issues)
    if issues and not allow_incomplete:
        raise SystemExit(f"[{label}] integrity issues (use --allow_incomplete to downgrade):\n  "
                         + "\n  ".join(issues))
    return dict(skill=sk, floors=floors, qa=qa)


def floors_agree(fa: dict, fb: dict) -> list:
    bad = []
    for k in sorted(set(fa) | set(fb)):
        a, b = fa.get(k), fb.get(k)
        if a is None or b is None:
            bad.append((k, a, b))
        elif not (np.isnan(a) and np.isnan(b)) and not np.isclose(a, b, atol=1e-9, rtol=0.0):
            bad.append((k, a, b))
    return bad


# ──────────────────────────────────────────────────────────────────────────────
# derived per-dataset frames
# ──────────────────────────────────────────────────────────────────────────────

def compute_selectivity(real_sk: pd.DataFrame, ctrl_sk: pd.DataFrame, draw: str,
                        allow_incomplete: bool):
    """Per (source, probe, dataset, metric): selectivity = skill_real - skill_ctrl.
    Hard-fails on row-set or task-type mismatch; n_test differences are counted."""
    r = real_sk[KEY + ["category", "task_type", "n_test", "skill"]].rename(
        columns={"task_type": "task_type_real", "n_test": "n_test_real", "skill": "skill_real"})
    c = ctrl_sk[KEY + ["task_type", "n_test", "skill"]].rename(
        columns={"task_type": "task_type_ctrl", "n_test": "n_test_ctrl", "skill": "skill_ctrl"})
    m = r.merge(c, on=KEY, how="outer", indicator=True, validate="one_to_one")
    n_unmatched = int((m["_merge"] != "both").sum())
    if n_unmatched and not allow_incomplete:
        raise SystemExit(f"[{draw}] {n_unmatched} rows not present in both real and control trees")
    m = m[m["_merge"] == "both"].drop(columns="_merge")
    if (m["task_type_real"] != m["task_type_ctrl"]).any():
        raise SystemExit(f"[{draw}] task_type differs between real and control tasks")
    n_ntest = int((m["n_test_real"] != m["n_test_ctrl"]).sum())
    m = m.assign(task_type=m["task_type_real"], n_test=m["n_test_real"],
                 selectivity=m["skill_real"] - m["skill_ctrl"], draw=draw)
    out = m[KEY + ["category", "task_type", "n_test", "draw", "skill_real", "skill_ctrl",
                   "selectivity"]].reset_index(drop=True)
    return out, dict(n_rows=int(len(out)), n_unmatched=n_unmatched, n_ntest_differs=n_ntest)


def draw_mean(sel: pd.DataFrame) -> pd.DataFrame:
    """Mean over draws (NaN-skipping) of skill_ctrl / selectivity per KEY."""
    g = sel.groupby(KEY + ["category", "task_type", "n_test"], sort=True)
    out = g.agg(skill_real=("skill_real", "first"), skill_ctrl=("skill_ctrl", "mean"),
                selectivity=("selectivity", "mean"),
                n_draws_finite=("selectivity", lambda s: int(np.isfinite(s).sum())),
                n_draws=("draw", "nunique")).reset_index()
    out["draw"] = "mean"
    return out


def randinit_gaps(real_sk: pd.DataFrame, ri_sk: pd.DataFrame):
    ri = ri_sk.copy()
    parsed = ri["source"].map(parse_randinit)
    if parsed.isna().any():
        raise SystemExit(f"unparseable RANDINIT source keys: {sorted(ri.loc[parsed.isna(), 'source'].unique())}")
    ri["model"] = [p[0] for p in parsed]
    ri["init_seed"] = ["s%d" % p[1] for p in parsed]
    pre = real_sk[["source", "probe", "dataset", "metric", "skill", "n_test"]].rename(
        columns={"source": "model", "skill": "skill_pre", "n_test": "n_test_pre"})
    m = ri.rename(columns={"skill": "skill_randinit", "n_test": "n_test_randinit"}).merge(
        pre, on=["model", "probe", "dataset", "metric"], how="left", indicator=True,
        validate="many_to_one")
    n_nopre = int((m["_merge"] != "both").sum())
    if n_nopre:
        raise SystemExit(f"{n_nopre} RANDINIT rows have no pretrained counterpart in the real tree")
    m["gap"] = m["skill_pre"] - m["skill_randinit"]
    cols = ["model", "init_seed", "probe", "dataset", "metric", "category", "task_type",
            "n_test_pre", "n_test_randinit", "skill_pre", "skill_randinit", "gap"]
    per_seed = m[cols]
    g = per_seed.groupby(["model", "probe", "dataset", "metric", "category", "task_type"], sort=True)
    mean = g.agg(n_test_pre=("n_test_pre", "first"), n_test_randinit=("n_test_randinit", "first"),
                 skill_pre=("skill_pre", "first"), skill_randinit=("skill_randinit", "mean"),
                 gap=("gap", "mean"), n_seeds=("init_seed", "nunique")).reset_index()
    mean["init_seed"] = "mean"
    allrows = pd.concat([per_seed, mean[cols]], ignore_index=True)
    n_ntest = int((per_seed["n_test_pre"] != per_seed["n_test_randinit"]).sum())
    return allrows, dict(n_rows=int(len(allrows)), n_ntest_differs=n_ntest)


def baseline_pairs(real_sk: pd.DataFrame, feat_sk: pd.DataFrame):
    a = real_sk[["source", "probe", "dataset", "metric", "category", "task_type", "n_test", "skill"]
                ].rename(columns={"skill": "skill_source", "n_test": "n_test_source"})
    b = feat_sk[["source", "probe", "dataset", "metric", "n_test", "skill"]].rename(
        columns={"source": "baseline", "skill": "skill_baseline", "n_test": "n_test_baseline"})
    m = a.merge(b, on=["probe", "dataset", "metric"], how="inner")
    m["diff"] = m["skill_source"] - m["skill_baseline"]
    m["ntest_differs"] = m["n_test_source"] != m["n_test_baseline"]
    return m


# ──────────────────────────────────────────────────────────────────────────────
# dataset-bootstrap summaries
# ──────────────────────────────────────────────────────────────────────────────

def _rng(tag: str, key: str):
    h = hashlib.sha256(f"{config.BOOTSTRAP_SEED}|{tag}|{key}".encode("utf-8")).digest()[:8]
    return np.random.default_rng(int.from_bytes(h, "big"))


def _boot_medians(M: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """M (n, c); idx (B, n) -> (B, c) NaN-skipping column medians of resampled rows."""
    vals = np.where(np.isfinite(M[idx]), M[idx], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN column -> NaN
        return np.nanmedian(vals, axis=1)


def _pct_ci(col: np.ndarray):
    v = col[np.isfinite(col)]
    if v.size < 2:
        return float("nan"), float("nan")
    lo_q = 100.0 * (1.0 - config.BOOTSTRAP_CI) / 2.0
    lo, hi = np.percentile(v, [lo_q, 100.0 - lo_q])
    return float(lo), float(hi)


def iter_scopes(g: pd.DataFrame):
    yield "overall", "ALL", g
    for c in config.ADMET_CATEGORY_ORDER:
        gc = g[g["category"] == c]
        if len(gc):
            yield "category", c, gc


def summarize(frame: pd.DataFrame, entity_cols, slice_cols, values, tag: str, B: int):
    """Per slice x scope: dataset-level median (headline), a dataset-bootstrap percentile CI
    of the median, and descriptive mean/sd for every entity and every value column. One resample matrix per slice/scope is
    shared across entities and quantities (paired)."""
    rows = []
    for skey, g in frame.groupby(slice_cols, sort=True):
        skey = skey if isinstance(skey, tuple) else (skey,)
        for scope, cat, gs in iter_scopes(g):
            nds = int(gs["dataset"].nunique())
            idx = None
            for value in values:
                piv = gs.set_index(["dataset"] + list(entity_cols))[value].unstack(list(entity_cols))
                M = piv.to_numpy(dtype=float)
                if idx is None:
                    rng = _rng(tag, f"{skey}|{scope}|{cat}")
                    idx = rng.integers(0, M.shape[0], size=(B, M.shape[0]))
                boot = _boot_medians(M, idx)
                for j, ent in enumerate(piv.columns):
                    ent = ent if isinstance(ent, tuple) else (ent,)
                    x = M[:, j]
                    fin = np.isfinite(x)
                    n = int(fin.sum())
                    lo, hi = _pct_ci(boot[:, j])
                    rows.append(dict(
                        **dict(zip(slice_cols, skey)), **dict(zip(entity_cols, ent)),
                        quantity=value, scope=scope, category=cat,
                        n_datasets=n, n_datasets_in_scope=nds,
                        median=float(np.median(x[fin])) if n else np.nan,
                        ci_lo=lo, ci_hi=hi,
                        mean=float(x[fin].mean()) if n else np.nan,
                        sd=float(x[fin].std(ddof=1)) if n > 1 else np.nan,
                        frac_pos=float((x[fin] > 0).mean()) if n else np.nan,
                        small_category=bool(scope == "category" and nds < agg_mod.SMALL_CATEGORY_MIN)))
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# driver
# ──────────────────────────────────────────────────────────────────────────────

def parse_hl(items):
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--hl expects LABEL=PATH, got {it!r}")
        lab, p = it.split("=", 1)
        if not lab or lab in out or lab == "mean":
            raise SystemExit(f"--hl label empty, repeated or reserved ('mean'): {lab!r}")
        out[lab] = p
    return out


def run(args):
    t0 = datetime.now(timezone.utc)
    bases = list(args.metric_basis)
    B = args.bootstrap_B
    hl_paths = parse_hl(args.hl)
    out = prepare_out_dir(args.out_dir)

    qa = dict(started_utc=t0.isoformat(), headline_k=args.headline_k, metric_bases=bases,
              bootstrap_B=B, bootstrap_seed=config.BOOTSTRAP_SEED, bootstrap_ci=config.BOOTSTRAP_CI,
              script_sha256=file_sha256(__file__), allow_incomplete=bool(args.allow_incomplete),
              trees={}, checks={})
    if args.real_qa:
        rq = json.load(open(args.real_qa))
        qa["checks"]["real_qa_headline_k"] = rq.get("headline_k")
        if rq.get("headline_k") != args.headline_k:
            raise SystemExit(f"--headline_k {args.headline_k} != real aggregate_qa headline_k {rq.get('headline_k')}")

    real_expected = list(config.MODEL_KEYS) + [config.ECFP_KEY]
    real = load_tree(args.real, "real", real_expected, args.headline_k, bases, args.allow_incomplete)
    feat = load_tree(args.features, "feature_control", list(config.CONTROL_FEATURE_KEYS),
                     args.headline_k, bases, args.allow_incomplete)
    ri = load_tree(args.randinit, "randinit_control", None, args.headline_k, bases, args.allow_incomplete)
    hl = {lab: load_tree(p, f"hl_{lab}", real_expected, args.headline_k, bases, args.allow_incomplete)
          for lab, p in hl_paths.items()}
    for name, t in [("real", real), ("feature_control", feat), ("randinit_control", ri)] + \
                   [(f"hl_{k}", v) for k, v in hl.items()]:
        qa["trees"][name] = t["qa"]

    # floors of the feature / random-init trees are computed on the REAL test labels ->
    # must equal the real tree's floors exactly (data consistency check).
    for name, t in [("feature_control", feat), ("randinit_control", ri)]:
        bad = floors_agree(real["floors"], t["floors"])
        qa["checks"][f"floors_real_vs_{name}_n_disagree"] = len(bad)
        if bad:
            raise SystemExit(f"[{name}] {len(bad)} floors disagree with the real tree, e.g. {bad[:3]}")

    # random-init source structure
    parsed = [parse_randinit(s) for s in ri["qa"]["sources"]]
    if any(p is None for p in parsed):
        raise SystemExit(f"unparseable RANDINIT sources: {ri['qa']['sources']}")
    seeds_by_model = {}
    for m_, s_ in parsed:
        seeds_by_model.setdefault(m_, set()).add(s_)
    qa["checks"]["randinit_seeds_by_model"] = {k: sorted(v) for k, v in seeds_by_model.items()}
    if len({frozenset(v) for v in seeds_by_model.values()}) != 1:
        raise SystemExit(f"RANDINIT seed sets differ across models: {qa['checks']['randinit_seeds_by_model']}")

    # ---- per-dataset frames ----
    sk_all = pd.concat([real["skill"], feat["skill"], ri["skill"]] +
                       [t["skill"] for t in hl.values()], ignore_index=True)

    sel_parts, sel_qa = [], {}
    for lab, t in hl.items():
        s, q = compute_selectivity(real["skill"], t["skill"], lab, args.allow_incomplete)
        sel_parts.append(s)
        sel_qa[lab] = q
    sel_draws = pd.concat(sel_parts, ignore_index=True)
    sel_mean = draw_mean(sel_draws)
    qa["checks"]["selectivity_merge"] = sel_qa
    qa["checks"]["draw_mean_rows_with_nonfinite_draw"] = int((sel_mean["n_draws_finite"] < sel_mean["n_draws"]).sum())
    sel_all = pd.concat([sel_draws, sel_mean[sel_draws.columns]], ignore_index=True)

    gaps, gap_qa = randinit_gaps(real["skill"], ri["skill"])
    qa["checks"]["randinit_gap_merge"] = gap_qa
    realonly = real["skill"]
    base_pairs = baseline_pairs(realonly, feat["skill"])
    qa["checks"]["baseline_pairs_rows"] = int(len(base_pairs))
    qa["checks"]["baseline_pairs_ntest_differs"] = int(base_pairs["ntest_differs"].sum())

    # ---- summaries (metric-basis restricted) ----
    sk_b = with_bases(pd.concat([real["skill"], feat["skill"], ri["skill"]], ignore_index=True), bases)
    skill_summary = summarize(sk_b, ["source"], ["tree", "basis", "probe"], ["skill"], "skill", B)

    sel_b = with_bases(sel_all, bases)
    selectivity_summary = summarize(sel_b, ["source"], ["draw", "basis", "probe"],
                                    ["selectivity", "skill_real", "skill_ctrl"], "selectivity", B)

    gap_b = with_bases(gaps, bases)
    randinit_summary = summarize(gap_b, ["model", "init_seed"], ["basis", "probe"],
                                 ["gap", "skill_pre", "skill_randinit"], "randinit_gap", B)

    bp_b = with_bases(base_pairs, bases)
    baseline_summary = summarize(bp_b, ["source", "baseline"], ["basis", "probe"],
                                 ["diff"], "baseline_paired", B)
    nt = (bp_b.groupby(["basis", "probe", "source", "baseline"])["ntest_differs"].sum()
          .rename("n_datasets_ntest_differs").reset_index())
    baseline_summary = baseline_summary.merge(nt, on=["basis", "probe", "source", "baseline"], how="left")

    # ---- write (exclusive-create) ----
    written = {}

    def put(df, name, csv):
        p = out / f"{name}.parquet"
        write_new(p, lambda t: df.to_parquet(t, index=False))
        written[p.name] = int(len(df))
        if csv:
            pc = out / f"{name}.csv"
            write_new(pc, lambda t: df.to_csv(t, index=False))
            written[pc.name] = int(len(df))

    put(sk_all, "skill_per_dataset", False)
    put(sel_all, "selectivity_per_dataset", False)
    put(gaps, "randinit_gap_per_dataset", False)
    put(skill_summary, "skill_summary", True)
    put(selectivity_summary, "selectivity_summary", True)
    put(randinit_summary, "randinit_gap_summary", True)
    put(baseline_summary, "baseline_paired_summary", True)

    qa.update(finished_utc=datetime.now(timezone.utc).isoformat(), files_written=written)
    write_new(out / "control_analysis_qa.json",
              lambda t: json.dump(qa, open(t, "w"), indent=2, default=str))

    print(f"[control_analysis] out_dir={out} headline_k={args.headline_k} bases={bases} B={B}")
    for name, t in qa["trees"].items():
        print(f"  {name}: rows={t['n_headline_rows']} sources={len(t['sources'])} "
              f"datasets={t['n_datasets']} nan_skill={t['n_nan_skill']} "
              f"below_floor={t['n_below_floor']} issues={len(t['issues'])}")
    print(f"  selectivity merge: {sel_qa}")
    print(f"  wrote: {written}")


# ──────────────────────────────────────────────────────────────────────────────
# self-test (data-free)
# ──────────────────────────────────────────────────────────────────────────────

def self_test():
    fails = []

    def chk(name, a, b, t=1e-12):
        if not (np.isnan(a) and np.isnan(b)) and abs(a - b) > t:
            fails.append(f"{name}: {a} vs {b}")

    # skill: higher-is-better and lower-is-better, below-floor, degenerate
    rows = pd.DataFrame(dict(
        probe="knn", dataset=["d1", "d1", "d2", "d3"], source="S", category="Absorption",
        task_type=["classification", "regression", "regression", "classification"],
        metric=["auroc", "mae", "mae", "auroc"], n_test=10,
        point=[0.75, 1.0, 3.0, 0.4], ci_lo=[0.7, 0.5, 2.5, 0.3], ci_hi=[0.8, 1.5, 3.5, 0.5]))
    floors = {("d1", "auroc"): 0.5, ("d1", "mae"): 2.0, ("d2", "mae"): 2.0, ("d3", "auroc"): 0.5}
    s = attach_skill(rows, floors, "t")
    chk("skill_auroc", s["skill"].iloc[0], 0.5)
    chk("skill_mae", s["skill"].iloc[1], 0.5)           # (1-2)/(0-2)
    chk("skill_mae_below", s["skill"].iloc[2], -0.5)    # (3-2)/(0-2)
    chk("skill_auroc_below", s["skill"].iloc[3], -0.2)
    if not (s["below_floor"].iloc[2] and not s["below_floor"].iloc[0]):
        fails.append("below_floor flag wrong")
    chk("ci_lo_lower_better", s["skill_ci_lo"].iloc[1], 0.25)   # ci_hi=1.5 -> 0.25
    chk("ci_hi_lower_better", s["skill_ci_hi"].iloc[1], 0.75)   # ci_lo=0.5 -> 0.75
    d = attach_skill(rows.iloc[[0]].assign(metric="auroc", point=0.5), {("d1", "auroc"): 1.0}, "t")
    if not (d["degenerate"].iloc[0] and np.isnan(d["skill"].iloc[0])):
        fails.append("degenerate (perfect==floor) must give NaN")

    # source-key parsing (keys contain '__')
    if parse_randinit(f"{config.RANDINIT_PREFIX}__{config.MODEL_KEYS[3]}__s2") != (config.MODEL_KEYS[3], 2):
        fails.append("parse_randinit failed on a valid key")
    if parse_randinit(f"{config.RANDINIT_PREFIX}__{config.MODEL_KEYS[5]}__s0") != (config.MODEL_KEYS[5], 0):
        fails.append("parse_randinit failed on a key whose model contains '__s'")
    for bad in ["ECFP", config.MODEL_KEYS[0], f"{config.RANDINIT_PREFIX}__nomodel__s0",
                f"{config.RANDINIT_PREFIX}__{config.MODEL_KEYS[0]}__sX", f"{config.RANDINIT_PREFIX}__{config.MODEL_KEYS[0]}"]:
        if parse_randinit(bad) is not None:
            fails.append(f"parse_randinit accepted {bad!r}")

    # selectivity + draw mean
    def mk(tree, vals):
        r = pd.DataFrame(dict(source="S", probe="knn", dataset=["d1", "d2"], metric="auroc",
                              category="Absorption", task_type="classification", n_test=10, skill=vals))
        return r
    real_sk = mk("real", [0.6, 0.4])
    c0 = mk("c0", [0.1, 0.0]); c1 = mk("c1", [0.3, np.nan])
    s0, q0 = compute_selectivity(real_sk, c0, "draw:a", False)
    s1, _ = compute_selectivity(real_sk, c1, "draw:b", False)
    chk("selectivity_d1", s0["selectivity"].iloc[0], 0.5)
    chk("selectivity_d2", s0["selectivity"].iloc[1], 0.4)
    dm = draw_mean(pd.concat([s0, s1], ignore_index=True))
    chk("drawmean_d1", dm["selectivity"].iloc[0], (0.5 + 0.3) / 2)
    chk("drawmean_d2_nan_skipped", dm["selectivity"].iloc[1], 0.4)
    if list(dm["n_draws_finite"]) != [2, 1]:
        fails.append(f"n_draws_finite wrong: {list(dm['n_draws_finite'])}")
    try:
        compute_selectivity(real_sk, c0.iloc[:1], "draw:x", False)
        fails.append("row-set mismatch must fail")
    except SystemExit:
        pass
    try:
        compute_selectivity(real_sk, c0.assign(task_type="regression"), "draw:x", False)
        fails.append("task_type mismatch must fail")
    except SystemExit:
        pass

    # summarize: values, NaN handling, determinism, CI sanity, small-category flag
    fr = pd.DataFrame(dict(
        dataset=["a", "b", "c", "d"] * 2, category=["Absorption", "Absorption", "Absorption", "Excretion"] * 2,
        probe="knn", basis="primary", source=["X"] * 4 + ["Y"] * 4,
        v=[0.1, 0.2, 0.3, 0.4, 1.0, np.nan, 3.0, 5.0]))
    r1 = summarize(fr, ["source"], ["probe", "basis"], ["v"], "t", 200)
    r2 = summarize(fr, ["source"], ["probe", "basis"], ["v"], "t", 200)
    if not r1.equals(r2):
        fails.append("summarize not deterministic")
    ox = r1[(r1.scope == "overall") & (r1.source == "X")].iloc[0]
    oy = r1[(r1.scope == "overall") & (r1.source == "Y")].iloc[0]
    chk("median_X", ox["median"], 0.25)
    chk("median_Y_nan_skipped", oy["median"], 3.0)
    chk("mean_X_descriptive", ox["mean"], 0.25)
    if oy["n_datasets"] != 3 or ox["n_datasets"] != 4:
        fails.append("n_datasets (finite count) wrong")
    if not (ox["ci_lo"] <= ox["median"] <= ox["ci_hi"]):
        fails.append("CI does not bracket the median")
    chk("frac_pos", ox["frac_pos"], 1.0)
    ex = r1[(r1.scope == "category") & (r1.category == "Excretion") & (r1.source == "X")].iloc[0]
    if not ex["small_category"]:
        fails.append("single-dataset category must be flagged small")

    # outlier robustness: one extreme value must not move the median / its CI
    fo = pd.DataFrame(dict(dataset=list("abcdefghij"), category="Absorption", probe="knn",
                           basis="primary", source="X",
                           v=[0.1, 0.2, 0.3, 0.4, 0.5, 0.3, 0.2, 0.4, 0.3, -67.0]))
    ro = summarize(fo, ["source"], ["probe", "basis"], ["v"], "t", 300)
    oo = ro[(ro.scope == "overall")].iloc[0]
    chk("median_outlier", oo["median"], 0.3)
    if not (oo["mean"] < -5.0 and oo["ci_lo"] > -1.0 and oo["ci_hi"] < 1.0):
        fails.append(f"median CI not robust to an outlier: {oo['ci_lo']}, {oo['ci_hi']}, mean={oo['mean']}")

    # exclusive-create writer
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "f.txt"
        write_new(p, lambda t: open(t, "w").write("one"))
        try:
            write_new(p, lambda t: open(t, "w").write("two"))
            fails.append("write_new overwrote an existing file")
        except SystemExit:
            pass
        if p.read_text() != "one":
            fails.append("existing file content changed")
        if [x.name for x in Path(td).iterdir()] != ["f.txt"]:
            fails.append("temp files left behind")
        try:
            prepare_out_dir(td)
            fails.append("prepare_out_dir accepted a non-empty directory")
        except SystemExit:
            pass

    if fails:
        print("SELF-TEST FAILED:")
        for f in fails[:30]:
            print("  ", f)
        sys.exit(1)
    print("SELF-TEST PASSED: skill (both directions, degenerate, CI carry), RANDINIT key parsing, "
          "selectivity + draw mean + mismatch guards, summarize (median headline, NaN handling, "
          "determinism, CI, outlier robustness, small-category), exclusive-create writer.")


def main():
    p = argparse.ArgumentParser(description="Step 8: control analysis (read-only inputs, new output dir).")
    p.add_argument("--real", help="real-task combined metrics parquet (11 original sources)")
    p.add_argument("--features", help="feature controls (DESC6, RDKITDESC, MORGANC_R1/R2/R3) combined parquet")
    p.add_argument("--randinit", help="random-init controls combined parquet")
    p.add_argument("--hl", nargs="+", default=[], metavar="LABEL=PATH",
                   help="Hewitt-Liang control-task combined parquets, one per draw")
    p.add_argument("--out_dir", help="NEW output directory (must not exist or be empty)")
    p.add_argument("--headline_k", type=int, default=32)
    p.add_argument("--real_qa", default=None,
                   help="real aggregate_qa.json; headline_k must match when given")
    p.add_argument("--metric_basis", nargs="+", default=["primary"],
                   help="'primary' (clf AUROC / reg MAE) and/or metric names")
    p.add_argument("--bootstrap_B", type=int, default=config.BOOTSTRAP_B)
    p.add_argument("--allow_incomplete", action="store_true",
                   help="downgrade integrity failures to QA flags (partial runs only)")
    p.add_argument("--self_test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    for a in ("real", "features", "randinit", "out_dir"):
        if not getattr(args, a):
            p.error(f"--{a} is required")
    if not args.hl:
        p.error("--hl is required (at least one draw)")
    run(args)


if __name__ == "__main__":
    main()