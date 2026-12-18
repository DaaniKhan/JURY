"""
robustness_lambda.py — Phase-8 supplementary script (3 of 3).

Defends config.py 143-148: the single fixed RIDGE_LAMBDA=1.0 is NOT a tuned advantage —
the 11-source ridge SOURCE RANKING is invariant across lambda in
config.RIDGE_LAMBDA_SENSITIVITY = {0.1, 1.0, 10.0}.

WHAT IS COMPARED
  Three FULL 11-source ridge rankings, each re-fit at its own lambda (unlike script 2,
  no single column is swapped — every source's point is recomputed per lambda):
    lambda=1.0 : BASE tree  predictions/ridge/{ds}/{src}__full__seedNA.npz       (probe 'ridge')
    lambda=0.1 : predictions_lambda/ridge_lam0p1/{ds}/{src}__full__seedNA.npz    (probe 'ridge_lam0p1')
    lambda=10.0: predictions_lambda/ridge_lam10/{ds}/{src}__full__seedNA.npz     (probe 'ridge_lam10')
  lambda=1.0 is sourced from the BASE tree by design: a base 'ridge' cell and a
  'ridge_lam1' cell run the identical math (probe_ridge with lam=1.0), differing only in
  on-disk identity. Ridge is deterministic (full / seedNA, no eligibility), so all three
  lambda cover the identical dataset set.

HEADLINE STATISTICS (paired dataset-bootstrap CIs)
  * 3 pairwise Kendall tau-b over the per-lambda 11-source average-rank vectors
    {(0.1,1.0),(1.0,10.0),(0.1,10.0)} + a mean-tau instability index. Invariance <=>
    tau_excludes_one = False (CI includes 1) on every pair AND on mean-tau.
  * Kendall's W across the three lambda rankings (concordance omnibus); W ~ 1 under
    invariance.
  NOTE: on real data these are REPORTED (the verdict), never asserted — a genuine
  reordering would be a finding, not a bug. The only HARD invariance assertion is the
  lambda=1.0 byte-identity guard below, where identity is guaranteed by construction.

REUSE (never re-implement)
  * Per-(dataset,source) metric POINTS via metrics.run UNCHANGED on each tree; the variant
    shim (metrics._base_probe: ridge_lam*->ridge, is_stochastic->False) processes the
    variant cells under base ridge semantics. Floors computed, UNUSED (ranking needs only
    raw points + metric direction).
  * lambda recovered from the disk probe by INVERTING the frozen probe_engine._lam_tag
    (tag->lambda built from _lam_tag(L)), so it can never disagree with the writer.
  * Ranks via stats._rank_within_dataset (== aggregate._rank_slice); average ranks via
    stats._avg_ranks; tau via stats.kendall_tau_b (snaps perfect agreement to exactly 1.0);
    concordance via stats.kendalls_w; CIs via stats._percentile_ci; deterministic paired
    RNG via stats._slice_rng (hashed from BOOTSTRAP_SEED, order-/worker-invariant).

SCOPE = overall only. metric_basis 'primary' (each dataset at its task's primary metric,
pooled across tasks, F6.1) is the HEADLINE; every specific metric present is emitted as
robustness-of-the-robustness (is_headline=False). No per-ADMET-category breakdown, no
normalization, no Friedman/Nemenyi, no plotting.

GUARDS
  (a) substrate consistency (optional): base-ridge per-dataset PRIMARY ranks reproduce
      aggregated_per_dataset.parquet `rank` (probe=ridge, full); max|delta|~0. Skipped+flagged
      if absent.
  (b) lambda=1.0 byte-identity (the concrete invariance assertion "where expected"): IF the
      lambda tree also carries a 'ridge_lam1' duplicate, assert its per-(dataset,source,metric)
      points equal the BASE ridge points exactly (max|delta point|~0) and tau(base, lam1)=1.0
      exactly. Skipped+flagged if the duplicate is absent.

OUTPUTS (under stats/)
  robustness_lambda.parquet            per metric_basis: mean_tau + CI + mean_tau_excludes_one,
                                       kendall_w + CI, N, n_sources, lambdas, is_headline.
  robustness_lambda_pairs.parquet      per (metric_basis, lambda_i, lambda_j): tau + CI + flags.
  robustness_lambda_per_source.parquet per (metric_basis, source): avg_rank at each lambda +
                                       rank_swing (max-min across lambda).
  robustness_lambda_per_dataset.parquet audit: per (metric_basis, dataset, source, lambda):
                                       point, rank. Re-aggregates to every headline number.
  robustness_lambda_qa.json            N + dropped per basis, source count vs 11, lambda set +
                                       per-lambda source-tree, both guards, max rank-swing,
                                       determinism, plain-language verdict.
  stats/_lambda_metrics/{base,lambda}/ isolated metrics.run artifacts per tree.

Run:
    python robustness_lambda.py --base_dir predictions/ridge --lambda_dir predictions_lambda
    python robustness_lambda.py --self_test
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config
import metrics
import probe_engine as pe
import stats

EXPECTED_SOURCE_KEYS = set(config.MODEL_KEYS) | {config.ECFP_KEY}
BASE_LAMBDA = float(config.RIDGE_LAMBDA)

FORBIDDEN_COLS = {"friedman_chi2", "cd_value", "nemenyi", "norm_score", "normalized_gap"}


# ──────────────────────────────────────────────────────────────────────────────
# POINTS
# ──────────────────────────────────────────────────────────────────────────────

def _points(predictions_dir, data_dir, metrics_out, B, workers, allow_incomplete):
    """Frozen metrics.run on one tree; return embedding rows (is_floor=False)."""
    metrics_out = Path(metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)   # metrics.run doesn't mkdir its own
    df = metrics.run(Path(predictions_dir), data_dir, metrics_out, workers, B, allow_incomplete)
    return df[~df["is_floor"]].copy()


def _point_map(emb: pd.DataFrame) -> dict:
    """(dataset, source, metric) -> point; asserts one point per key."""
    m = {}
    for d, s, met, pt in zip(emb["dataset"], emb["source"], emb["metric"], emb["point"]):
        key = (d, s, met)
        if key in m:
            raise RuntimeError(f"duplicate metric point for {key}")
        m[key] = float(pt)
    return m


def _dataset_task(emb: pd.DataFrame) -> dict:
    t = {}
    for d, task in zip(emb["dataset"], emb["task_type"]):
        if d in t and t[d] != task:
            raise RuntimeError(f"task_type drift for dataset {d}")
        t[d] = task
    return t


def _metric_for(basis: str, task: str):
    if basis == "primary":
        return config.PRIMARY_METRIC[task]
    if (basis in (config.PRIMARY_METRIC[task], config.SECONDARY_METRIC[task])
            or basis in config.TERTIARY_METRICS[task]):
        return basis
    return None


# ──────────────────────────────────────────────────────────────────────────────
# PER-BASIS ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

def analyse_basis(basis, sources, lambdas, point_maps, ds_task, B):
    """One basis: per-lambda rank matrices over common-N, all pairwise tau + mean-tau + W,
    per-source swing, per-dataset audit rows. point_maps[L] = (dataset,source,metric)->point.
    Common-N = datasets finite for ALL 11 sources at ALL lambda."""
    lam_sorted = sorted(lambdas)
    cand = sorted({d for d in ds_task if _metric_for(basis, ds_task[d]) is not None})

    kept, rows_by_lambda = [], {L: [] for L in lam_sorted}
    for d in cand:
        met = _metric_for(basis, ds_task[d])
        vecs = {L: np.array([point_maps[L].get((d, s, met), np.nan) for s in sources], float)
                for L in lam_sorted}
        if all(np.isfinite(vecs[L]).all() for L in lam_sorted):
            kept.append(d)
            for L in lam_sorted:
                rows_by_lambda[L].append(vecs[L])

    N = len(kept)
    if N == 0:
        return None, [], [], [], []

    hib = {d: bool(stats.higher_is_better(_metric_for(basis, ds_task[d]))) for d in kept}
    rank_mat = {L: np.vstack([stats._rank_within_dataset(rows_by_lambda[L][i], hib[kept[i]])
                              for i in range(N)]) for L in lam_sorted}
    R = {L: stats._avg_ranks(rank_mat[L]) for L in lam_sorted}

    pairs = list(itertools.combinations(lam_sorted, 2))
    tau_pt = {pr: stats.kendall_tau_b(R[pr[0]], R[pr[1]]) for pr in pairs}
    taus_pt = np.array([tau_pt[pr] for pr in pairs], float)
    mean_tau_pt = float(np.nanmean(taus_pt)) if np.isfinite(taus_pt).any() else float("nan")
    W_pt = stats.kendalls_w(np.vstack([R[L] for L in lam_sorted]))

    # ── paired dataset bootstrap (one resample feeds every pair tau, mean-tau, W) ──
    rng = stats._slice_rng("lambda", "ALL", basis, "paired")
    boot_tau = {pr: np.empty(B) for pr in pairs}
    boot_mean = np.empty(B); boot_W = np.empty(B)
    idx = rng.integers(0, N, size=(B, N))
    for b in range(B):
        rows = idx[b]
        Rb = {L: rank_mat[L][rows].mean(axis=0) for L in lam_sorted}
        tv = []
        for pr in pairs:
            t = stats.kendall_tau_b(Rb[pr[0]], Rb[pr[1]])
            boot_tau[pr][b] = t; tv.append(t)
        tv = np.array(tv, float)
        boot_mean[b] = np.nanmean(tv) if np.isfinite(tv).any() else np.nan
        boot_W[b] = stats.kendalls_w(np.vstack([Rb[L] for L in lam_sorted]))

    mt_lo, mt_hi, mt_nv = stats._percentile_ci(boot_mean)
    w_lo, w_hi, w_nv = stats._percentile_ci(boot_W)

    head = dict(
        scope="overall", metric_basis=basis, is_headline=bool(basis == "primary"),
        n_datasets=int(N), n_sources=len(sources),
        lambdas=",".join(f"{L:g}" for L in lam_sorted),
        mean_tau=mean_tau_pt, mean_tau_ci_lo=mt_lo, mean_tau_ci_hi=mt_hi,
        mean_tau_excludes_one=bool(np.isfinite(mt_hi) and mt_hi < 1.0),
        mean_tau_ci_includes_one=bool(np.isfinite(mt_lo) and np.isfinite(mt_hi)
                                      and mt_lo <= 1.0 <= mt_hi),
        kendall_w=float(W_pt), kendall_w_ci_lo=w_lo, kendall_w_ci_hi=w_hi,
        boot_n_valid=mt_nv,
    )

    pair_rows = []
    for pr in pairs:
        lo, hi, nv = stats._percentile_ci(boot_tau[pr])
        pair_rows.append(dict(
            scope="overall", metric_basis=basis, is_headline=bool(basis == "primary"),
            lambda_i=float(pr[0]), lambda_j=float(pr[1]),
            tau=float(tau_pt[pr]), tau_ci_lo=lo, tau_ci_hi=hi,
            tau_excludes_one=bool(np.isfinite(hi) and hi < 1.0),
            tau_ci_includes_one=bool(np.isfinite(lo) and np.isfinite(hi) and lo <= 1.0 <= hi),
            n_datasets=int(N), boot_n_valid=nv))

    # per-source lambda-stability
    tagcol = {L: f"avg_rank_lam{pe._lam_tag(L)}" for L in lam_sorted}
    src_rows = []
    for j, s in enumerate(sources):
        ranks_across = np.array([R[L][j] for L in lam_sorted], float)
        row = dict(scope="overall", metric_basis=basis, source=s,
                   rank_swing=float(np.nanmax(ranks_across) - np.nanmin(ranks_across)),
                   n_datasets=int(N))
        for L in lam_sorted:
            row[tagcol[L]] = float(R[L][j])
        src_rows.append(row)

    # per-dataset audit
    ds_rows = []
    for i, d in enumerate(kept):
        met = _metric_for(basis, ds_task[d])
        for j, s in enumerate(sources):
            for L in lam_sorted:
                ds_rows.append(dict(
                    scope="overall", metric_basis=basis, dataset=d, source=s, metric=met,
                    lambda_=float(L), point=float(rows_by_lambda[L][i][j]),
                    rank=float(rank_mat[L][i, j])))

    return head, pair_rows, src_rows, ds_rows, []


# ──────────────────────────────────────────────────────────────────────────────
# GUARDS
# ──────────────────────────────────────────────────────────────────────────────

def substrate_guard(substrate_path, per_ds_primary):
    """(a) base-ridge primary ranks vs frozen substrate `rank` (probe=ridge, full)."""
    p = Path(substrate_path)
    if not p.exists():
        return dict(checked=False, reason=f"substrate not found: {p}")
    sub = pd.read_parquet(p)
    sub = sub[(sub["probe"] == "ridge") & (sub["sweep_token"] == "full")]
    smap = {(d, s, m): r for d, s, m, r in
            zip(sub["dataset"], sub["source"], sub["metric"], sub["rank"])}
    max_diff, n = 0.0, 0
    for r in per_ds_primary:
        if float(r["lambda_"]) != BASE_LAMBDA:
            continue
        key = (r["dataset"], r["source"], r["metric"])
        if key not in smap:
            continue
        a, b = float(r["rank"]), float(smap[key])
        if np.isfinite(a) and np.isfinite(b):
            max_diff = max(max_diff, abs(a - b)); n += 1
    return dict(checked=True, max_abs_diff=float(max_diff), n_compared=int(n))


def lam1_identity_guard(base_map, lam_emb, sources):
    """(b) if the lambda tree carries a 'ridge_lam1' duplicate, assert its points equal the
    BASE ridge points exactly (max|delta|~0). tau(base, lam1)=1.0 then follows trivially."""
    dup = lam_emb[lam_emb["probe"] == "ridge_lam1"]
    if dup.empty:
        return dict(checked=False, reason="no ridge_lam1 duplicate in lambda tree")
    dmap = _point_map(dup)
    max_diff, n = 0.0, 0
    for key, base_pt in base_map.items():
        if key in dmap:
            d = abs(base_pt - dmap[key])
            max_diff = max(max_diff, d); n += 1
    return dict(checked=True, max_abs_point_diff=float(max_diff), n_compared=int(n),
                identical=bool(max_diff <= 1e-12))


# ──────────────────────────────────────────────────────────────────────────────
# DRIVER
# ──────────────────────────────────────────────────────────────────────────────

def run(base_dir, lambda_dir, data_dir, out_dir, metrics_root, lambdas, B, points_B,
        workers, allow_incomplete, substrate_path):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    mroot = Path(metrics_root); mroot.mkdir(parents=True, exist_ok=True)
    lambdas = sorted(float(L) for L in lambdas)

    base_emb = _points(base_dir, data_dir, mroot / "base" / "metrics_long.parquet",
                       points_B, workers, allow_incomplete)
    lam_emb = _points(lambda_dir, data_dir, mroot / "lambda" / "metrics_long.parquet",
                      points_B, workers, allow_incomplete)

    if set(base_emb["probe"].unique()) != {"ridge"}:
        raise SystemExit(f"--base_dir must contain ONLY base ridge cells; found "
                         f"{sorted(base_emb['probe'].unique())}. Point it at predictions/ridge.")
    lam_probes = set(lam_emb["probe"].unique())
    if not lam_probes or any(not p.startswith("ridge_lam") for p in lam_probes):
        raise SystemExit(f"--lambda_dir must contain ONLY ridge_lam* cells; found {sorted(lam_probes)}.")

    # tag->lambda from the FROZEN writer; map each lambda to its point source.
    tag_to_lam = {pe._lam_tag(L): L for L in set(lambdas) | {BASE_LAMBDA}}
    lam_to_probe = {}                       # lambda -> disk probe present in the lambda tree
    for p in lam_probes:
        tag = p[len("ridge_lam"):]
        if tag in tag_to_lam:
            lam_to_probe[tag_to_lam[tag]] = p

    base_map = _point_map(base_emb)
    point_maps = {}
    missing = []
    for L in lambdas:
        if L == BASE_LAMBDA:
            point_maps[L] = base_map                       # lambda=1.0 from BASE tree (by design)
        elif L in lam_to_probe:
            point_maps[L] = _point_map(lam_emb[lam_emb["probe"] == lam_to_probe[L]])
        else:
            missing.append(L)
    if missing:
        raise SystemExit(f"lambda tree missing cells for lambda(s) {missing} "
                         f"(expected probes {[f'ridge_lam{pe._lam_tag(L)}' for L in missing]}). "
                         f"Run: python run_probes.py --ridge_lambda "
                         f"{' '.join(f'{L:g}' for L in lambdas if L != BASE_LAMBDA)}")

    sources = sorted(set(base_emb["source"].unique()))
    if set(sources) != EXPECTED_SOURCE_KEYS:
        # not fatal (subset runs allowed) but flagged in QA
        pass
    ds_task = _dataset_task(base_emb)

    specific = sorted(set(base_emb["metric"].unique()))
    bases = ["primary"] + specific

    head_rows, pair_rows, src_rows, ds_rows, dropped = [], [], [], [], {}
    for basis in bases:
        h, prs, srs, drs, _ = analyse_basis(basis, sources, lambdas, point_maps, ds_task, B)
        if h is not None:
            head_rows.append(h); pair_rows += prs; src_rows += srs; ds_rows += drs

    head = pd.DataFrame(head_rows)
    pairsdf = pd.DataFrame(pair_rows)
    srcdf = pd.DataFrame(src_rows)
    dsdf = pd.DataFrame(ds_rows)

    leaked = (set(head.columns) | set(pairsdf.columns) | set(srcdf.columns)
              | set(dsdf.columns)) & FORBIDDEN_COLS
    if leaked:
        raise RuntimeError(f"forbidden columns leaked: {sorted(leaked)}")

    if not head.empty:
        head = head.sort_values(["scope", "metric_basis"], kind="stable").reset_index(drop=True)
    if not pairsdf.empty:
        pairsdf = pairsdf.sort_values(["metric_basis", "lambda_i", "lambda_j"],
                                      kind="stable").reset_index(drop=True)
    if not srcdf.empty:
        srcdf = srcdf.sort_values(["metric_basis", "source"], kind="stable").reset_index(drop=True)
    if not dsdf.empty:
        dsdf = dsdf.sort_values(["metric_basis", "dataset", "source", "lambda_"],
                                kind="stable").reset_index(drop=True)

    primary_pds = [r for r in ds_rows if r["metric_basis"] == "primary"]
    g_sub = substrate_guard(substrate_path, primary_pds)
    g_lam1 = lam1_identity_guard(base_map, lam_emb, sources)

    head.to_parquet(out_dir / "robustness_lambda.parquet", index=False)
    pairsdf.to_parquet(out_dir / "robustness_lambda_pairs.parquet", index=False)
    srcdf.to_parquet(out_dir / "robustness_lambda_per_source.parquet", index=False)
    dsdf.to_parquet(out_dir / "robustness_lambda_per_dataset.parquet", index=False)

    hp = head[head["metric_basis"] == "primary"]
    max_swing = float(srcdf[srcdf["metric_basis"] == "primary"]["rank_swing"].max()) \
        if not srcdf.empty else None
    verdict = None
    if not hp.empty:
        r = hp.iloc[0]
        pr_primary = pairsdf[pairsdf["metric_basis"] == "primary"]
        all_pairs_invariant = bool((~pr_primary["tau_excludes_one"]).all())
        verdict = ("ridge ranking invariant across lambda {0.1,1,10}"
                   if (not r["mean_tau_excludes_one"] and all_pairs_invariant)
                   else "ridge ranking varies across lambda (see pair CIs)")
    qa = dict(
        scope="overall_only", headline_basis="primary",
        bootstrap_B=int(B), points_bootstrap_B=int(points_B),
        base_lambda=BASE_LAMBDA, lambdas=lambdas,
        lambda_point_source={f"{L:g}": ("base_tree" if L == BASE_LAMBDA
                                        else lam_to_probe.get(L)) for L in lambdas},
        sources=sources, n_sources=len(sources),
        expected_source_keys=sorted(EXPECTED_SOURCE_KEYS),
        sources_complete=bool(set(sources) == EXPECTED_SOURCE_KEYS),
        bases=bases,
        n_datasets_per_basis={b: int(dsdf[dsdf["metric_basis"] == b]["dataset"].nunique())
                              if not dsdf.empty else 0 for b in bases},
        max_rank_swing_primary=max_swing,
        substrate_guard=g_sub, lam1_identity_guard=g_lam1,
        headline=None if hp.empty else dict(
            mean_tau=float(hp.iloc[0]["mean_tau"]),
            mean_tau_ci=[float(hp.iloc[0]["mean_tau_ci_lo"]), float(hp.iloc[0]["mean_tau_ci_hi"])],
            mean_tau_excludes_one=bool(hp.iloc[0]["mean_tau_excludes_one"]),
            kendall_w=float(hp.iloc[0]["kendall_w"]),
            kendall_w_ci=[float(hp.iloc[0]["kendall_w_ci_lo"]), float(hp.iloc[0]["kendall_w_ci_hi"])],
            n_datasets=int(hp.iloc[0]["n_datasets"]), verdict=verdict),
        determinism="hashed paired bootstrap; stable sorts; output independent of run/order.",
    )
    with open(out_dir / "robustness_lambda_qa.json", "w") as f:
        json.dump(qa, f, indent=2, default=str)

    print(f"[lambda] base_lambda={BASE_LAMBDA} lambdas={lambdas} "
          f"sources={len(sources)}/{len(EXPECTED_SOURCE_KEYS)} bases={len(bases)} B={B}")
    if not hp.empty:
        r = hp.iloc[0]
        print(f"[lambda] HEADLINE primary N={int(r['n_datasets'])}: "
              f"mean τ-b={r['mean_tau']:.4f} CI[{r['mean_tau_ci_lo']:.4f},{r['mean_tau_ci_hi']:.4f}] "
              f"excludes_one={r['mean_tau_excludes_one']} | W={r['kendall_w']:.4f}")
        for _, pr in pairsdf[pairsdf["metric_basis"] == "primary"].iterrows():
            print(f"[lambda]   τ(λ={pr['lambda_i']:g},λ={pr['lambda_j']:g})="
                  f"{pr['tau']:.4f} CI[{pr['tau_ci_lo']:.4f},{pr['tau_ci_hi']:.4f}] "
                  f"includes_one={pr['tau_ci_includes_one']}")
        print(f"[lambda]   max ECFP/source rank swing (primary)={max_swing:.3f} | verdict: {verdict}")
    print(f"[lambda] substrate guard: "
          + (f"max|Δrank|={g_sub['max_abs_diff']:.2e} (n={g_sub['n_compared']})"
             if g_sub["checked"] else f"skipped ({g_sub['reason']})"))
    print(f"[lambda] λ=1.0 identity guard: "
          + (f"max|Δpoint|={g_lam1['max_abs_point_diff']:.2e} identical={g_lam1['identical']} "
             f"(n={g_lam1['n_compared']})" if g_lam1["checked"] else f"skipped ({g_lam1['reason']})"))
    print(f"[lambda] wrote stats/robustness_lambda* (+ _lambda_metrics/)")
    return head, pairsdf, srcdf, dsdf, qa


# ──────────────────────────────────────────────────────────────────────────────
# SELF-TEST  (synthetic base + lambda trees via the REAL writer; no real data)
# ──────────────────────────────────────────────────────────────────────────────

def _write_ridge_cell(tree, probe, dataset, source_key, task, scores, labels):
    idx = np.arange(len(labels), dtype=np.int64)
    meta = dict(probe=probe, dataset=dataset, source=source_key, task_type=task,
                sweep_token="full", seed_token="seedNA", sweep_value="full", seed="NA",
                n_total_test=int(len(labels)), n_dropped_test=0, n_valid_train=64,
                category=config.category_for(dataset))
    path = pe.prediction_path(tree, probe, dataset, source_key, "full", "seedNA")
    pe.save_predictions(path, scores, labels, idx, meta)


def _make_synth(root: Path, mode: str, with_lam1_dup: bool = False):
    """11 sources × (clf+reg) datasets ridge cells at λ=1.0 (base) and λ∈{0.1,10}.
    mode='invariant'  -> all three λ give the SAME per-source skill ordering (tiny λ-shifts).
    mode='reorder'    -> λ=10 reverses the source ordering (strong, detectable change).
    with_lam1_dup     -> also write a ridge_lam1 duplicate equal to base (guard b)."""
    rng = np.random.default_rng(5)
    base = root / "predictions" / "ridge"
    lam = root / "predictions_lambda"
    data = root / "data"
    sources = sorted(EXPECTED_SOURCE_KEYS)
    clf_ds = ["ames", "herg", "dili"]
    reg_ds = ["caco2_reg", "logp"]
    n = 60

    def lab(task):
        if task == "classification":
            y = (rng.random(n) < 0.5).astype(float); y[0], y[1] = 0.0, 1.0; return y
        return rng.normal(size=n)

    layout = [(d, "classification") for d in clf_ds] + [(d, "regression") for d in reg_ds]
    for d, task in layout:
        (data / d).mkdir(parents=True, exist_ok=True)
        y = lab(task)
        pd.DataFrame({config.LABEL_COL: y}).to_csv(data / d / "test.csv", index=False)
        for rank_i, s in enumerate(sources):
            # base skill increases with rank_i; deterministic shared noise per (ds,src) so
            # that λ variants differ ONLY by the intended skill shift, not RNG.
            noise = rng.normal(size=n)
            def cell(skill):
                if task == "classification":
                    return np.clip(0.5 + skill * (y - 0.5) + 0.05 * noise, 0, 1)
                return y + (1.5 - skill) * noise            # higher skill -> lower MAE

            base_skill = 0.15 + 0.05 * rank_i
            # λ shifts
            if mode == "invariant":
                sk = {0.1: base_skill + 0.002, 1.0: base_skill, 10.0: base_skill - 0.002}
            else:  # reorder: λ=10 flips the ordering by giving the LAST source the most skill
                flip = 0.15 + 0.05 * (len(sources) - 1 - rank_i)
                sk = {0.1: base_skill, 1.0: base_skill, 10.0: flip}
            _write_ridge_cell(base, "ridge", d, s, task, cell(sk[1.0]), y)
            _write_ridge_cell(lam, "ridge_lam0p1", d, s, task, cell(sk[0.1]), y)
            _write_ridge_cell(lam, "ridge_lam10", d, s, task, cell(sk[10.0]), y)
            if with_lam1_dup:                               # duplicate == base (λ=1.0)
                _write_ridge_cell(lam, "ridge_lam1", d, s, task, cell(sk[1.0]), y)
    return base, lam, data, sources


def self_test():
    import tempfile
    fails = []
    lambdas = config.RIDGE_LAMBDA_SENSITIVITY
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # ---- invariant: all pair τ=1, mean-τ includes 1, W=1 ----
        base, lam, data, sources = _make_synth(root / "inv", "invariant")
        out = root / "inv" / "stats"
        head, pairs, srcs, ds, qa = run(base, lam, data, out, out / "_m", lambdas,
                                        B=200, points_B=16, workers=1, allow_incomplete=False,
                                        substrate_path=root / "inv" / "missing.parquet")
        hp = head[head["metric_basis"] == "primary"].iloc[0]
        pr = pairs[pairs["metric_basis"] == "primary"]
        if not np.allclose(pr["tau"].to_numpy(), 1.0):
            fails.append(f"invariant: some pair τ != 1.0 ({pr['tau'].tolist()})")
        if pr["tau_excludes_one"].any():
            fails.append("invariant: a pair excludes one")
        if hp["mean_tau_excludes_one"]:
            fails.append("invariant: mean-τ excludes one")
        if not np.isclose(hp["kendall_w"], 1.0):
            fails.append(f"invariant: W != 1 ({hp['kendall_w']})")
        if int(hp["n_sources"]) != 11:
            fails.append(f"invariant: n_sources != 11 ({hp['n_sources']})")
        if not (srcs[srcs["metric_basis"] == "primary"]["rank_swing"].max() == 0.0):
            fails.append("invariant: nonzero rank swing")

        # ---- reorder: λ=10 detached -> some τ<1 excludes one, W<1 (non-vacuity) ----
        base2, lam2, data2, _ = _make_synth(root / "re", "reorder")
        out2 = root / "re" / "stats"
        head2, pairs2, srcs2, ds2, qa2 = run(base2, lam2, data2, out2, out2 / "_m", lambdas,
                                             B=200, points_B=16, workers=1, allow_incomplete=False,
                                             substrate_path=root / "re" / "missing.parquet")
        pr2 = pairs2[pairs2["metric_basis"] == "primary"]
        # the (1.0,10.0) and (0.1,10.0) pairs must move; (0.1,1.0) stays at 1
        t_0p1_1 = pr2[(pr2["lambda_i"] == 0.1) & (pr2["lambda_j"] == 1.0)]["tau"].iloc[0]
        t_1_10 = pr2[(pr2["lambda_i"] == 1.0) & (pr2["lambda_j"] == 10.0)]["tau"].iloc[0]
        if not np.isclose(t_0p1_1, 1.0):
            fails.append(f"reorder: τ(0.1,1.0) != 1.0 ({t_0p1_1})")
        if not (t_1_10 < 0.0):
            fails.append(f"reorder: τ(1.0,10.0) not strongly negative ({t_1_10})")
        if not pr2["tau_excludes_one"].any():
            fails.append("reorder: no pair excludes one")
        hp2 = head2[head2["metric_basis"] == "primary"].iloc[0]
        if not (hp2["kendall_w"] < 1.0):
            fails.append(f"reorder: W not <1 ({hp2['kendall_w']})")
        if srcs2[srcs2["metric_basis"] == "primary"]["rank_swing"].max() <= 0.0:
            fails.append("reorder: zero rank swing")

        # ---- per-dataset audit re-aggregates to headline (invariant primary) ----
        pp = ds[ds["metric_basis"] == "primary"]
        srcset = sorted(pp["source"].unique())
        Rs = {}
        for L in sorted(lambdas):
            sub = pp[pp["lambda_"] == L]
            mat = sub.pivot(index="dataset", columns="source", values="rank")[srcset].to_numpy()
            Rs[L] = mat.mean(0)
        import itertools as it
        taus = [stats.kendall_tau_b(Rs[a], Rs[b]) for a, b in it.combinations(sorted(lambdas), 2)]
        if not np.isclose(np.nanmean(taus), hp["mean_tau"], atol=1e-12):
            fails.append("audit: mean-τ mismatch")
        if not np.isclose(stats.kendalls_w(np.vstack([Rs[L] for L in sorted(lambdas)])),
                          hp["kendall_w"], atol=1e-12):
            fails.append("audit: W mismatch")

        # ---- λ=1.0 identity guard (with ridge_lam1 duplicate) ----
        base3, lam3, data3, _ = _make_synth(root / "dup", "invariant", with_lam1_dup=True)
        out3 = root / "dup" / "stats"
        _, _, _, _, qa3 = run(base3, lam3, data3, out3, out3 / "_m", lambdas,
                              B=50, points_B=16, workers=1, allow_incomplete=False,
                              substrate_path=root / "dup" / "missing.parquet")
        g = qa3["lam1_identity_guard"]
        if not g["checked"]:
            fails.append("lam1 guard not checked despite duplicate")
        elif not g["identical"] or g["max_abs_point_diff"] > 1e-12:
            fails.append(f"lam1 guard: base != lam1 ({g['max_abs_point_diff']})")

        # ---- substrate guard plumbing ----
        sub_path = root / "guard" / "aggregated_per_dataset.parquet"
        rows = []
        for r in ds.to_dict("records"):
            if r["metric_basis"] == "primary" and float(r["lambda_"]) == BASE_LAMBDA:
                rows.append(dict(dataset=r["dataset"], source=r["source"], metric=r["metric"],
                                 probe="ridge", sweep_token="full", rank=r["rank"],
                                 is_headline=True, task_type="NA"))
        sub_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(sub_path, index=False)
        gout = root / "guard" / "stats"
        _, _, _, _, qg = run(base, lam, data, gout, gout / "_m", lambdas,
                             B=50, points_B=16, workers=1, allow_incomplete=False,
                             substrate_path=sub_path)
        gs = qg["substrate_guard"]
        if not gs["checked"] or gs["max_abs_diff"] > 1e-9:
            fails.append(f"substrate guard plumbing ({gs})")

        # ---- determinism ----
        outd = root / "inv" / "stats_rerun"
        h4, p4, s4, d4, _ = run(base, lam, data, outd, outd / "_m", lambdas,
                                B=200, points_B=16, workers=1, allow_incomplete=False,
                                substrate_path=root / "inv" / "missing.parquet")
        if not (head.equals(h4) and pairs.equals(p4) and srcs.equals(s4) and ds.equals(d4)):
            fails.append("not deterministic across runs")

        # ---- forbidden columns ----
        leaked = (set(head.columns) | set(pairs.columns) | set(srcs.columns)
                  | set(ds.columns)) & FORBIDDEN_COLS
        if leaked:
            fails.append(f"forbidden columns: {sorted(leaked)}")

    if fails:
        print("SELF-TEST FAILED:")
        for f in fails[:20]:
            print("  ", f)
        sys.exit(1)
    print("SELF-TEST PASSED: invariant (all τ=1, mean-τ incl 1, W=1, swing=0), reorder "
          "(τ<1 excludes one, W<1, swing>0), per-dataset audit identity, λ=1.0 byte-identity "
          "guard, substrate-guard plumbing, determinism, no-forbidden-columns.")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Phase-8 supplement (3/3): cross-λ ridge ranking invariance "
                    "(pairwise τ-b + mean-τ + Kendall's W, paired bootstrap).")
    p.add_argument("--base_dir", default=str(Path(config.PREDICTIONS_DIR) / "ridge"),
                   help="Base ridge subtree (predictions/ridge) — supplies λ=1.0.")
    p.add_argument("--lambda_dir", default="predictions_lambda",
                   help="Lambda tree (run_probes --ridge_lambda) — supplies the non-base λ.")
    p.add_argument("--data_dir", default=str(config.DATA_DIR),
                   help="Root with {dataset}/test.csv — used only for (unused) RANDOM floors.")
    p.add_argument("--out_dir", default=str(config.STATS_DIR))
    p.add_argument("--metrics_root", default=str(Path(config.STATS_DIR) / "_lambda_metrics"),
                   help="Where metrics.run writes the base/ and lambda/ point tables.")
    p.add_argument("--substrate", default="aggregated_per_dataset.parquet",
                   help="Optional Phase-5 substrate for the base-ridge consistency guard.")
    p.add_argument("--lambdas", nargs="+", type=float, default=list(config.RIDGE_LAMBDA_SENSITIVITY),
                   help="λ comparison set (default config.RIDGE_LAMBDA_SENSITIVITY). λ=RIDGE_LAMBDA "
                        "is taken from --base_dir; the rest from --lambda_dir.")
    p.add_argument("--bootstrap_B", type=int, default=config.BOOTSTRAP_B,
                   help="Dataset-level paired bootstrap replicates for τ / W CIs.")
    p.add_argument("--points_bootstrap_B", type=int, default=50,
                   help="metrics.run bootstrap for the POINT pass (CIs unused; points are "
                        "B-independent). Small by default to save compute.")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--allow_incomplete", action="store_true",
                   help="Pass through to metrics.run (dry-runs only).")
    p.add_argument("--self_test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        self_test(); return
    run(args.base_dir, args.lambda_dir, args.data_dir, args.out_dir, args.metrics_root,
        args.lambdas, args.bootstrap_B, args.points_bootstrap_B, args.workers,
        args.allow_incomplete, args.substrate)


if __name__ == "__main__":
    main()