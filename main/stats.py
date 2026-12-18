"""
stats.py — Phase 6 significance + instability statistics for the frozen-representation
benchmark. Turns "source rankings reorder across probes" into tested numbers.
Numbers only. Deterministic; runs in seconds.

Reads (Phase 5 outputs):
  aggregated_per_dataset.parquet   the dataset x source rank substrate (authoritative
                                   input: carries the precomputed within-dataset `rank`
                                   and the is_headline flag). All ranks/τ are built from
                                   THIS file's ranks so Phase 6 can never disagree with
                                   the Phase 5 ranking heatmap / Phase 7.
  aggregated.parquet               aggregate grain — used ONLY for a cross-check guard
                                   (my point average ranks must reproduce its average_rank).
  kmeans_degeneracy.parquet        carried through for QA context (chosen headline_k lives
                                   in aggregate_qa.json; not recomputed here).

Writes (stats/):
  friedman.parquet        per (scope, category, metric_basis, probe[, kmeans_k_selection]):
                          average-rank omnibus across the SOURCES — Friedman χ² (Demšar
                          form) + Iman–Davenport F + Nemenyi critical difference, with
                          power flags.
  average_ranks.parquet   per source: point average rank + paired-bootstrap CI.
  nemenyi_pairs.parquet   per source pair: rank gap + Nemenyi p + significance.
  kendall_tau.parquet     HEADLINE: per probe pair, cross-probe Kendall τ-b between the
                          two probes' per-source average-rank vectors, + bootstrap CI;
                          tau_excludes_one is the locked instability claim.
  tau_summary.parquet     per slice: mean τ-b (instability index) + CI, and Kendall's W
                          (concordance across all probes) + CI.
  stats_qa.json           per-slice N / dropped datasets, power + suppression flags,
                          studentized-range↔scikit-posthocs agreement (self-test),
                          aggregate consistency guard (max |Δ average_rank|), determinism.

LOCKED DESIGN (F6.1–F6.6 + §4, user sign-off):
  * Headline = pooled-all-datasets, each dataset ranked by its task's PRIMARY metric
    (clf AUROC / reg MAE). Ranks are ordinal so pooling clf+reg is valid (F6.1).
    Per-task / per-metric bases are supplementary.
  * ONE unified paired dataset-bootstrap per slice feeds BOTH the average-rank CIs and
    the cross-probe τ / W CIs (F6.2). Same resampled datasets across every probe within
    a replicate; per-slice RNG seeded from BOOTSTRAP_SEED via a hashlib digest of the
    slice identity → order-/worker-invariant.
  * τ over per-probe average-rank vectors of the sources; the 6 probe pairs + a mean-τ
    instability index; significance = τ CI excludes 1 (F6.3). Kendall τ-b (tie-corrected)
    because averaged ranks tie. Kendall's W reported as a supplementary omnibus.
  * Power policy (F6.4): Friedman χ²/p computed whenever k_sources≥3 and N≥MIN_N_FRIEDMAN.
    CD value computed whenever k≥3; flagged `cd_interpretable` (N>k) and `friedman_powered`
    (N≥POWERED_MIN_N). Phase 7 draws cliques only where cd_interpretable. Nothing hidden;
    everything flagged.
  * Nemenyi critical values from scipy.stats.studentized_range (no new runtime dep);
    validated against scikit-posthocs in --self_test only (F6.5).
  * k-means represented at the fixed headline k; a SECOND robustness pass swaps in the
    per-dataset oracle-best-k (reconstructed from the substrate with aggregate.py's exact
    rule and cross-checked against aggregated.parquet) to answer "does instability survive
    oracle-k?" (F6.6). Tagged kmeans_k_selection∈{headline, oracle_best}.
  * §4 dataset set: ONE common-N intersection per slice (datasets complete across ALL
    analysed probes × ALL sources) used for points, CIs, Friedman, Nemenyi, τ and W — so
    every statistic in a slice rests on the SAME datasets. n_datasets recorded on every
    row; underpowered slices flagged, never silently dropped.

Run:
    python stats.py --substrate aggregated_per_dataset.parquet --aggregate aggregated.parquet
    python stats.py --self_test
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import studentized_range, kendalltau, rankdata

import config

# ──────────────────────────────────────────────────────────────────────────────
# POWER / GATING CONSTANTS  (documented; the only non-config knobs)
# ──────────────────────────────────────────────────────────────────────────────
# Friedman χ²/p is computed only with at least this many datasets (below it the χ²
# approximation is meaningless even though the formula is defined).
MIN_N_FRIEDMAN = 3
# "Powered" heuristic for the χ²-from-ranks approximation at k≈11 sources (Demšar): the
# omnibus is treated as reliable only at N≥this. Headline inference draws on powered
# slices; underpowered ones are reported descriptively (ranks + τ) with the flag set.
POWERED_MIN_N = 10
# Friedman needs at least 3 sources to be defined.
MIN_K_SOURCES = 3

# The four headline probes, fixed order.
HEADLINE_PROBES = ["knn", "ridge", "kmeans", "mlp"]

SPECIFIC_METRICS = ["auroc", "auprc", "mae", "spearman", "rmse", "r2", "pearson"]


# ──────────────────────────────────────────────────────────────────────────────
# ORIENTATION  (substrate does NOT carry higher_is_better — single source = config)
# ──────────────────────────────────────────────────────────────────────────────

def higher_is_better(metric: str) -> bool:
    return bool(config.METRIC_HIGHER_IS_BETTER[metric])


def source_kind(source: str) -> str:
    return "ecfp" if source == config.ECFP_KEY else "neural"


# ──────────────────────────────────────────────────────────────────────────────
# RANK PRIMITIVES
# ──────────────────────────────────────────────────────────────────────────────

def _rank_within_dataset(points: np.ndarray, hib: bool) -> np.ndarray:
    """1=best, average ties, over FINITE points only; NaN points → NaN rank (never
    poison the slice). Mirrors aggregate._rank_slice EXACTLY (used only for the oracle
    reconstruction; headline/per-metric ranks are reused from the substrate)."""
    points = np.asarray(points, dtype=float)
    out = np.full(points.shape, np.nan)
    fin = np.isfinite(points)
    if fin.any():
        oriented = points[fin] if hib else -points[fin]
        out[fin] = rankdata(-oriented, method="average")
    return out


def _avg_ranks(matrix: np.ndarray) -> np.ndarray:
    """Column means (per-source average rank) of a complete N×k rank block."""
    return matrix.mean(axis=0)


# ──────────────────────────────────────────────────────────────────────────────
# FRIEDMAN / IMAN–DAVENPORT / NEMENYI
# ──────────────────────────────────────────────────────────────────────────────

def _tie_correction_factor(matrix: np.ndarray) -> float:
    """Sheskin tie factor c = 1 − Σ(t³−t)/(N(k³−k)); c=1 with no ties, <1 with ties."""
    N, k = matrix.shape
    if k ** 3 - k == 0:
        return 1.0
    T = 0.0
    for row in matrix:
        _, cnt = np.unique(row, return_counts=True)
        T += np.sum(cnt.astype(float) ** 3 - cnt)
    denom = N * (k ** 3 - k)
    return 1.0 if denom == 0 else float(1.0 - T / denom)


def friedman_from_rankmatrix(matrix: np.ndarray):
    """Demšar form from a complete N×k within-dataset rank block (ties already
    averaged). The PRIMARY reported statistic is the UN-corrected Demšar χ² — this is
    the form the CD-diagram / benchmark-comparison literature uses and the one that pairs
    consistently with the Nemenyi CD and scikit-posthocs (validated in --self_test). It is
    conservative under ties. The tie-corrected variant (χ²/c, == scipy.friedmanchisquare)
    is returned alongside for transparency so a reviewer can confirm tie-robustness; in
    real 11-source ADMET data exact ties across sources are rare (c≈1).

    Returns (chi2, dof, p, F_id, p_F, R, c, chi2_tc, p_tc)."""
    from scipy.stats import chi2 as chi2_dist, f as f_dist
    N, k = matrix.shape
    R = _avg_ranks(matrix)                       # mean rank per source
    chi2 = (12.0 * N / (k * (k + 1))) * (np.sum(R ** 2) - k * (k + 1) ** 2 / 4.0)
    dof = k - 1
    p = float(chi2_dist.sf(chi2, dof))
    # Iman–Davenport F (Demšar-recommended, less conservative); from the un-corrected χ².
    denom = N * (k - 1) - chi2
    if denom > 0:
        F_id = (N - 1) * chi2 / denom
        p_F = float(f_dist.sf(F_id, k - 1, (k - 1) * (N - 1)))
    else:
        F_id, p_F = float("inf"), 0.0
    # tie-corrected transparency variant
    c = _tie_correction_factor(matrix)
    chi2_tc = chi2 / c if c > 0 else float("inf")
    p_tc = float(chi2_dist.sf(chi2_tc, dof))
    return float(chi2), int(dof), p, float(F_id), float(p_F), R, float(c), float(chi2_tc), p_tc


def nemenyi_cd(k: int, N: int, alpha: float) -> float:
    """Critical difference CD = q_α · sqrt(k(k+1)/(6N)), q_α = studentized range / √2."""
    q = float(studentized_range.ppf(1.0 - alpha, k, np.inf)) / np.sqrt(2.0)
    return q * np.sqrt(k * (k + 1) / (6.0 * N))


def nemenyi_pvalue(rank_diff: float, k: int, N: int) -> float:
    """Two-sided Nemenyi p for an average-rank difference (studentized-range null)."""
    se = np.sqrt(k * (k + 1) / (6.0 * N))
    z = abs(rank_diff) / se
    return float(studentized_range.sf(z * np.sqrt(2.0), k, np.inf))


# ──────────────────────────────────────────────────────────────────────────────
# KENDALL τ-b  +  KENDALL'S W
# ──────────────────────────────────────────────────────────────────────────────

def kendall_tau_b(a: np.ndarray, b: np.ndarray) -> float:
    """τ-b between two average-rank vectors. NaN if either is constant (τ undefined).
    Clipped to [-1,1] and SNAPPED at ±1 within 1e-12: scipy returns 0.999…9 for perfect
    concordance, which would otherwise make a perfectly-agreeing pair spuriously satisfy
    `ci_hi < 1` (a false instability signal). Snapping makes the headline claim exact."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.size < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    t = float(kendalltau(a, b, variant="b").statistic)
    if not np.isfinite(t):
        return float("nan")
    t = float(np.clip(t, -1.0, 1.0))
    if abs(t - 1.0) < 1e-12:
        t = 1.0
    elif abs(t + 1.0) < 1e-12:
        t = -1.0
    return t


def kendalls_w(rank_vectors: np.ndarray) -> float:
    """Kendall's W (coefficient of concordance) across m judges (rows) ranking n items
    (cols). Each row is one probe's per-source AVERAGE-RANK vector; re-ranked to ordinal
    within the row, with tie correction. W∈[0,1]; NaN if degenerate."""
    M = np.asarray(rank_vectors, float)
    m, n = M.shape
    if m < 2 or n < 2:
        return float("nan")
    # ordinal re-rank each judge's vector (ties averaged)
    R = np.vstack([rankdata(M[i], method="average") for i in range(m)])
    Rsum = R.sum(axis=0)                                   # per-item rank sums
    S = np.sum((Rsum - Rsum.mean()) ** 2)
    # tie-correction term T = Σ_judges Σ_tiegroups (t³ − t)
    T = 0.0
    for i in range(m):
        _, counts = np.unique(M[i], return_counts=True)
        T += np.sum(counts.astype(float) ** 3 - counts)
    denom = m ** 2 * (n ** 3 - n) - m * T
    if denom <= 0:
        return float("nan")
    return float(np.clip(12.0 * S / denom, 0.0, 1.0))


# ──────────────────────────────────────────────────────────────────────────────
# SLICE EXTRACTION  (build the per-probe complete-case rank pivots + common-N set)
# ──────────────────────────────────────────────────────────────────────────────

def _slice_filter(sub: pd.DataFrame, scope: str, category: str, metric_basis: str) -> pd.DataFrame:
    """Headline rows for one (scope, category, metric_basis). For metric_basis='primary'
    each dataset is taken at its task's primary metric; otherwise the named metric."""
    g = sub[sub["is_headline"]]
    if scope == "category":
        g = g[g["category"] == category]
    if metric_basis == "primary":
        prim = g["task_type"].map(config.PRIMARY_METRIC)
        g = g[g["metric"].to_numpy() == prim.to_numpy()]
    else:
        g = g[g["metric"] == metric_basis]
    return g


def _probe_pivot(slice_long: pd.DataFrame, probe: str, sources: list):
    """dataset×source rank pivot for one probe; complete-case datasets only (every
    source finite). Returns (pivot_df, complete_index) or (None, empty) if absent."""
    gp = slice_long[slice_long["probe"] == probe]
    if gp.empty:
        return None, pd.Index([])
    piv = gp.pivot_table(index="dataset", columns="source", values="rank", aggfunc="first")
    piv = piv.reindex(columns=sources)
    complete = piv.index[piv.notna().all(axis=1)]
    return piv, complete


def build_oracle_kmeans(sub: pd.DataFrame, scope: str, category: str, metric_basis: str,
                        sources: list) -> pd.DataFrame:
    """Reconstruct the per-dataset oracle-best-k k-means rank rows from the substrate's
    k-sweep rows, mirroring aggregate.oracle_rows EXACTLY: best oriented finite point per
    (dataset, source) over k, then re-rank across sources within each dataset. Returns a
    long frame [dataset, source, rank, probe='kmeans'] for this slice."""
    g = sub[(sub["probe"] == "kmeans") & sub["sweep_token"].str.startswith("k")]
    if scope == "category":
        g = g[g["category"] == category]
    if metric_basis == "primary":
        prim = g["task_type"].map(config.PRIMARY_METRIC)
        g = g[g["metric"].to_numpy() == prim.to_numpy()]
    else:
        g = g[g["metric"] == metric_basis]
    if g.empty:
        return g.assign(rank=[]).loc[:, ["dataset", "source", "rank", "probe"]]
    hib = g["metric"].map(higher_is_better).to_numpy()
    oriented = np.where(hib, g["point"].to_numpy(), -g["point"].to_numpy())
    oriented = np.where(np.isfinite(oriented), oriented, -np.inf)
    g = g.assign(_o=oriented)
    idx = g.groupby(["dataset", "source"], sort=False)["_o"].idxmax()
    best = g.loc[idx].copy()
    rows = []
    for ds, gg in best.groupby("dataset", sort=False):
        hib_ds = bool(higher_is_better(gg["metric"].iloc[0]))
        rk = _rank_within_dataset(gg["point"].to_numpy(), hib_ds)
        for src, r in zip(gg["source"].to_numpy(), rk):
            rows.append(dict(dataset=ds, source=src, rank=float(r), probe="kmeans"))
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# BOOTSTRAP  (one shared dataset resample per slice/variant; paired across probes)
# ──────────────────────────────────────────────────────────────────────────────

def _slice_rng(scope, category, metric_basis, kmeans_sel):
    key = f"{config.BOOTSTRAP_SEED}|{scope}|{category}|{metric_basis}|{kmeans_sel}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()[:8]
    return np.random.default_rng(int.from_bytes(digest, "big"))


def _percentile_ci(vals: np.ndarray):
    """Percentile CI at config.BOOTSTRAP_CI over finite replicates (≥2 needed)."""
    v = vals[np.isfinite(vals)]
    if v.size < 2:
        return float("nan"), float("nan"), int(v.size)
    lo_q = 100.0 * (1.0 - config.BOOTSTRAP_CI) / 2.0
    hi_q = 100.0 - lo_q
    lo, hi = np.percentile(v, [lo_q, hi_q])
    return float(lo), float(hi), int(v.size)


# ──────────────────────────────────────────────────────────────────────────────
# PER-SLICE ANALYSIS  (one (scope, category, metric_basis, kmeans_k_selection))
# ──────────────────────────────────────────────────────────────────────────────

def analyse_slice(sub, scope, category, metric_basis, kmeans_sel, sources, B):
    """Returns dict of row-lists: friedman, average_ranks, nemenyi, kendall, summary.
    Empty lists if the slice carries no usable data."""
    k = len(sources)
    slice_long = _slice_filter(sub, scope, category, metric_basis)

    # per-probe complete-case pivots (k-means uses fixed-k headline OR reconstructed oracle)
    pivots, complete_sets = {}, {}
    for probe in HEADLINE_PROBES:
        if probe == "kmeans" and kmeans_sel == "oracle_best":
            ora = build_oracle_kmeans(sub, scope, category, metric_basis, sources)
            if ora.empty:
                piv, comp = None, pd.Index([])
            else:
                piv = ora.pivot_table(index="dataset", columns="source", values="rank", aggfunc="first")
                piv = piv.reindex(columns=sources)
                comp = piv.index[piv.notna().all(axis=1)]
        else:
            piv, comp = _probe_pivot(slice_long, probe, sources)
        pivots[probe] = piv
        complete_sets[probe] = comp

    present_probes = [p for p in HEADLINE_PROBES if pivots[p] is not None and len(complete_sets[p]) > 0]
    if not present_probes:
        return dict(friedman=[], average_ranks=[], nemenyi=[], kendall=[], summary=[])

    # §4 common-N intersection across ALL present probes (one set for everything)
    common = None
    for p in present_probes:
        common = complete_sets[p] if common is None else common.intersection(complete_sets[p])
    common = common.sort_values()
    N = len(common)

    # aligned N×k rank matrices on the common datasets
    mats = {p: pivots[p].loc[common, sources].to_numpy(dtype=float) for p in present_probes}

    tier = ("primary" if metric_basis == "primary"
            else _metric_tier_for_basis(metric_basis))
    base = dict(scope=scope, category=category, metric_basis=metric_basis,
                metric_tier=tier, kmeans_k_selection=kmeans_sel,
                k_sources=k, n_datasets=int(N))

    friedman_rows, avgrank_rows, nemenyi_rows = [], [], []
    point_R = {}                                  # per-probe point average ranks

    can_friedman = (N >= MIN_N_FRIEDMAN and k >= MIN_K_SOURCES)
    cd_interpretable = N > k
    powered = N >= POWERED_MIN_N

    for p in present_probes:
        M = mats[p]
        R = _avg_ranks(M)
        point_R[p] = R
        if can_friedman:
            chi2, dof, pval, F_id, p_F, _, c_tie, chi2_tc, p_tc = friedman_from_rankmatrix(M)
            cd = nemenyi_cd(k, N, config.NEMENYI_ALPHA)
            reject = bool(pval < config.FRIEDMAN_ALPHA)
        else:
            chi2 = dof = pval = F_id = p_F = cd = chi2_tc = p_tc = float("nan")
            c_tie = float("nan")
            reject = False
        friedman_rows.append(dict(**base, probe=p, friedman_chi2=chi2, dof=dof,
                                  p_value=pval, iman_davenport_F=F_id, p_value_F=p_F,
                                  reject=reject, cd_value=cd,
                                  tie_correction_factor=c_tie,
                                  friedman_chi2_tiecorrected=chi2_tc,
                                  p_value_tiecorrected=p_tc,
                                  friedman_powered=bool(powered and can_friedman),
                                  cd_interpretable=bool(cd_interpretable and can_friedman),
                                  friedman_computed=bool(can_friedman)))
        # Nemenyi pairwise (only meaningful when Friedman computed)
        if can_friedman:
            for i, j in itertools.combinations(range(k), 2):
                diff = abs(R[i] - R[j])
                pv = nemenyi_pvalue(diff, k, N)
                nemenyi_rows.append(dict(**base, probe=p,
                                         source_i=sources[i], source_j=sources[j],
                                         rank_diff=float(diff), p_value=float(pv),
                                         significant=bool(pv < config.NEMENYI_ALPHA)))

    # ── unified paired bootstrap: rank-CIs + τ-CIs + W-CIs from ONE resample ──
    rng = _slice_rng(scope, category, metric_basis, kmeans_sel)
    boot_R = {p: np.empty((B, k)) for p in present_probes}
    pairs = list(itertools.combinations(present_probes, 2))
    boot_tau = {pair: np.empty(B) for pair in pairs}
    boot_meantau = np.empty(B)
    boot_W = np.empty(B)

    if N >= 1:
        idx = rng.integers(0, N, size=(B, N))
        for b in range(B):
            rows = idx[b]
            Rb = {}
            for p in present_probes:
                Rb[p] = mats[p][rows].mean(axis=0)
                boot_R[p][b] = Rb[p]
            taus = []
            for pair in pairs:
                t = kendall_tau_b(Rb[pair[0]], Rb[pair[1]])
                boot_tau[pair][b] = t
                taus.append(t)
            taus = np.array(taus, float)
            boot_meantau[b] = np.nanmean(taus) if np.isfinite(taus).any() else np.nan
            boot_W[b] = kendalls_w(np.vstack([Rb[p] for p in present_probes]))
    else:
        for p in present_probes:
            boot_R[p][:] = np.nan
        for pair in pairs:
            boot_tau[pair][:] = np.nan
        boot_meantau[:] = np.nan
        boot_W[:] = np.nan

    for p in present_probes:
        for j, src in enumerate(sources):
            lo, hi, nv = _percentile_ci(boot_R[p][:, j])
            avgrank_rows.append(dict(**base, probe=p, source=src,
                                     source_kind=source_kind(src),
                                     average_rank=float(point_R[p][j]),
                                     ci_lo=lo, ci_hi=hi, boot_n_valid=nv))

    # point τ / W on the unresampled average-rank vectors
    kendall_rows = []
    point_taus = []
    for pair in pairs:
        tau_pt = kendall_tau_b(point_R[pair[0]], point_R[pair[1]])
        lo, hi, nv = _percentile_ci(boot_tau[pair])
        point_taus.append(tau_pt)
        kendall_rows.append(dict(**base, probe_i=pair[0], probe_j=pair[1],
                                 tau=float(tau_pt), ci_lo=lo, ci_hi=hi,
                                 tau_excludes_one=bool(np.isfinite(hi) and hi < 1.0),
                                 boot_n_valid=nv))
    point_taus = np.array(point_taus, float)
    mean_tau_pt = float(np.nanmean(point_taus)) if np.isfinite(point_taus).any() else float("nan")
    mt_lo, mt_hi, mt_nv = _percentile_ci(boot_meantau)
    W_pt = kendalls_w(np.vstack([point_R[p] for p in present_probes]))
    w_lo, w_hi, w_nv = _percentile_ci(boot_W)
    summary_rows = [dict(**base, n_probes=len(present_probes), n_pairs=len(pairs),
                         mean_tau=mean_tau_pt, mean_tau_ci_lo=mt_lo, mean_tau_ci_hi=mt_hi,
                         mean_tau_excludes_one=bool(np.isfinite(mt_hi) and mt_hi < 1.0),
                         kendall_w=float(W_pt), kendall_w_ci_lo=w_lo, kendall_w_ci_hi=w_hi,
                         boot_n_valid=mt_nv)]

    return dict(friedman=friedman_rows, average_ranks=avgrank_rows,
                nemenyi=nemenyi_rows, kendall=kendall_rows, summary=summary_rows)


def _metric_tier_for_basis(metric: str) -> str:
    for task in ("classification", "regression"):
        if metric == config.PRIMARY_METRIC[task]:
            return "primary"
        if metric == config.SECONDARY_METRIC[task]:
            return "secondary"
    return "tertiary"


# ──────────────────────────────────────────────────────────────────────────────
# CONSISTENCY GUARD  (my point average ranks must reproduce aggregated.parquet)
# ──────────────────────────────────────────────────────────────────────────────

def consistency_guard(sub: pd.DataFrame, agg: pd.DataFrame, sources: list) -> dict:
    """Independent of the paired analysis: recompute each headline (and oracle-best-k)
    (metric_basis, probe, scope, category, source) average rank as a plain nanmean over
    ALL scope datasets (aggregate.py's own definition) and assert it matches
    aggregated.parquet. The headline pass validates that the substrate `rank` column is
    read correctly; the oracle pass validates that build_oracle_kmeans reproduces
    aggregate.oracle_rows exactly (F6.6)."""
    if agg is None:
        return dict(checked=False, headline_max_abs_diff=None, headline_n=0,
                    oracle_max_abs_diff=None, oracle_n=0)

    # ── headline (fixed-k) ──
    a = agg[agg["sweep_selector"] == "headline"]
    h_diff, h_n = 0.0, 0
    for _, row in a.iterrows():
        mb, probe, scope, cat, src = (row["metric_basis"], row["probe"], row["scope"],
                                      row["category"], row["source"])
        sl = _slice_filter(sub, scope, cat if scope == "category" else "ALL", mb)
        sl = sl[(sl["probe"] == probe) & (sl["source"] == src)]
        if sl.empty:
            continue
        mine = float(np.nanmean(sl["rank"].to_numpy(dtype=float)))
        theirs = float(row["average_rank"])
        if np.isfinite(mine) and np.isfinite(theirs):
            h_diff = max(h_diff, abs(mine - theirs)); h_n += 1

    # ── oracle-best-k (reconstructed) ──
    o = agg[agg["sweep_selector"] == "oracle_best_k"]
    o_diff, o_n = 0.0, 0
    cache = {}
    for _, row in o.iterrows():
        mb, scope, cat, src = (row["metric_basis"], row["scope"], row["category"], row["source"])
        ckey = (scope, cat if scope == "category" else "ALL", mb)
        if ckey not in cache:
            ora = build_oracle_kmeans(sub, scope, cat if scope == "category" else "ALL", mb, sources)
            cache[ckey] = (ora.groupby("source")["rank"].mean() if not ora.empty
                           else pd.Series(dtype=float))
        ser = cache[ckey]
        if src not in ser.index:
            continue
        mine = float(ser.loc[src]); theirs = float(row["average_rank"])
        if np.isfinite(mine) and np.isfinite(theirs):
            o_diff = max(o_diff, abs(mine - theirs)); o_n += 1

    return dict(checked=True, headline_max_abs_diff=h_diff, headline_n=h_n,
                oracle_max_abs_diff=o_diff, oracle_n=o_n)


# ──────────────────────────────────────────────────────────────────────────────
# DRIVER
# ──────────────────────────────────────────────────────────────────────────────

def discover_sources(sub: pd.DataFrame) -> list:
    """The source set for ranking (sorted, deterministic). RANDOM never present."""
    srcs = sorted(sub["source"].unique().tolist())
    if config.RANDOM_SOURCE in srcs or config.RANDOM_KEY in srcs:
        raise RuntimeError("RANDOM must not appear in the rank substrate.")
    return srcs


def enumerate_slices(sub: pd.DataFrame):
    """(scope, category, metric_basis) to analyse. Overall + each present category;
    primary + each specific metric that exists in the substrate."""
    cats = [c for c in config.ADMET_CATEGORY_ORDER
            if (sub["category"] == c).any()]
    metrics_present = set(sub["metric"].unique())
    bases = ["primary"] + [m for m in SPECIFIC_METRICS if m in metrics_present]
    for mb in bases:
        yield ("overall", "ALL", mb)
        for c in cats:
            yield ("category", c, mb)


def run(substrate_path, aggregate_path, out_dir, B):
    sub = pd.read_parquet(substrate_path)
    agg = pd.read_parquet(aggregate_path) if Path(aggregate_path).exists() else None
    sources = discover_sources(sub)

    friedman, avgranks, nemenyi, kendall, summary = [], [], [], [], []
    for scope, cat, mb in enumerate_slices(sub):
        for kmeans_sel in ("headline", "oracle_best"):
            r = analyse_slice(sub, scope, cat, mb, kmeans_sel, sources, B)
            friedman += r["friedman"]; avgranks += r["average_ranks"]
            nemenyi += r["nemenyi"]; kendall += r["kendall"]; summary += r["summary"]

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    def _w(rows, name, sort_cols):
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values(sort_cols, kind="stable").reset_index(drop=True)
        df.to_parquet(out_dir / name, index=False)
        return df

    base_sort = ["scope", "category", "metric_basis", "kmeans_k_selection"]
    df_fr = _w(friedman, "friedman.parquet", base_sort + ["probe"])
    df_ar = _w(avgranks, "average_ranks.parquet", base_sort + ["probe", "source"])
    df_ne = _w(nemenyi, "nemenyi_pairs.parquet", base_sort + ["probe", "source_i", "source_j"])
    df_kt = _w(kendall, "kendall_tau.parquet", base_sort + ["probe_i", "probe_j"])
    df_su = _w(summary, "tau_summary.parquet", base_sort)

    guard = consistency_guard(sub, agg, sources)

    qa = dict(
        n_sources=len(sources), sources=sources,
        bootstrap_B=B, bootstrap_seed=config.BOOTSTRAP_SEED, bootstrap_ci=config.BOOTSTRAP_CI,
        friedman_alpha=config.FRIEDMAN_ALPHA, nemenyi_alpha=config.NEMENYI_ALPHA,
        min_n_friedman=MIN_N_FRIEDMAN, powered_min_n=POWERED_MIN_N,
        n_slices=int(df_su.shape[0]),
        n_friedman_rows=int(df_fr.shape[0]), n_avgrank_rows=int(df_ar.shape[0]),
        n_nemenyi_rows=int(df_ne.shape[0]), n_kendall_rows=int(df_kt.shape[0]),
        slices=[dict(scope=r.scope, category=r.category, metric_basis=r.metric_basis,
                     kmeans_k_selection=r.kmeans_k_selection, n_datasets=int(r.n_datasets),
                     powered=bool(r.n_datasets >= POWERED_MIN_N),
                     cd_interpretable=bool(r.n_datasets > r.k_sources))
                for r in df_fr.drop_duplicates(base_sort).itertuples()],
        headline_instability=_headline_instability(df_su),
        aggregate_consistency_guard=guard,
        determinism="hashed per-slice seeds; stable sorts; output independent of run/order.",
    )
    with open(out_dir / "stats_qa.json", "w") as f:
        json.dump(qa, f, indent=2, default=str)

    hi = qa["headline_instability"]
    print(f"[stats] slices={qa['n_slices']} sources={len(sources)} B={B}")
    print(f"[stats] friedman={len(df_fr)} avg_ranks={len(df_ar)} nemenyi={len(df_ne)} "
          f"kendall={len(df_kt)} summary={len(df_su)}")
    if hi:
        print(f"[stats] HEADLINE overall/primary: mean τ-b={hi['mean_tau']:.3f} "
              f"CI[{hi['mean_tau_ci_lo']:.3f},{hi['mean_tau_ci_hi']:.3f}] "
              f"excludes_one={hi['mean_tau_excludes_one']} W={hi['kendall_w']:.3f} N={hi['n_datasets']}")
    if guard["checked"]:
        print(f"[stats] consistency guard: headline max|Δ avg_rank|={guard['headline_max_abs_diff']:.2e} "
              f"(n={guard['headline_n']}) | oracle max|Δ|={guard['oracle_max_abs_diff']:.2e} "
              f"(n={guard['oracle_n']})")
    print(f"[stats] wrote stats/ (5 parquet + stats_qa.json)")
    return df_fr, df_ar, df_ne, df_kt, df_su


def _headline_instability(df_su: pd.DataFrame):
    if df_su.empty:
        return None
    h = df_su[(df_su["scope"] == "overall") & (df_su["metric_basis"] == "primary")
              & (df_su["kmeans_k_selection"] == "headline")]
    if h.empty:
        return None
    r = h.iloc[0]
    return dict(mean_tau=float(r["mean_tau"]), mean_tau_ci_lo=float(r["mean_tau_ci_lo"]),
                mean_tau_ci_hi=float(r["mean_tau_ci_hi"]),
                mean_tau_excludes_one=bool(r["mean_tau_excludes_one"]),
                kendall_w=float(r["kendall_w"]), n_datasets=int(r["n_datasets"]))


# ──────────────────────────────────────────────────────────────────────────────
# SELF-TEST  (numbers vs scipy / scikit-posthocs; identities; determinism) — no data
# ──────────────────────────────────────────────────────────────────────────────

def self_test():
    from scipy.stats import friedmanchisquare, spearmanr
    rng = np.random.default_rng(0)
    fails = []

    def chk(name, a, b, t=1e-9):
        if not (np.isnan(a) and np.isnan(b)) and abs(a - b) > t:
            fails.append(f"{name}: {a} vs {b}")

    # Friedman χ² vs scipy.friedmanchisquare on random complete blocks.
    # Tie-free data: un-corrected Demšar χ² == scipy (c=1). Tied data: scipy applies the
    # tie correction, so my un-corrected χ²·(1/c) must equal scipy, and my reported
    # tie-corrected variant must equal scipy exactly.
    for _ in range(50):
        N = int(rng.integers(5, 40)); k = int(rng.integers(3, 8))
        data = rng.normal(size=(N, k))
        ranks = np.vstack([rankdata(row, method="average") for row in data])  # rank within dataset
        chi2, dof, p, F, pF, R, c, chi2_tc, p_tc = friedman_from_rankmatrix(ranks)
        sp_chi2, sp_p = friedmanchisquare(*[data[:, j] for j in range(k)])
        chk("friedman_chi2_notie", chi2, float(sp_chi2), t=1e-7)   # continuous → no ties
        chk("friedman_p_notie", p, float(sp_p), t=1e-7)
        chk("tie_factor_notie", c, 1.0)
    for _ in range(50):                                            # tied data
        N = int(rng.integers(8, 40)); k = int(rng.integers(3, 8))
        data = rng.integers(0, 3, size=(N, k)).astype(float)       # coarse → heavy ties
        ranks = np.vstack([rankdata(row, method="average") for row in data])
        chi2, dof, p, F, pF, R, c, chi2_tc, p_tc = friedman_from_rankmatrix(ranks)
        sp_chi2, sp_p = friedmanchisquare(*[data[:, j] for j in range(k)])
        chk("friedman_tiecorrected_vs_scipy", chi2_tc, float(sp_chi2), t=1e-6)
        chk("friedman_uncorrected_relation", chi2 / c, float(sp_chi2), t=1e-6)

    # Nemenyi p-matrix vs scikit-posthocs (if available)
    try:
        import scikit_posthocs as sph
        N, k = 25, 6
        data = rng.normal(size=(N, k))
        ranks = np.vstack([rankdata(row, method="average") for row in data])
        R = _avg_ranks(ranks)
        sp = sph.posthoc_nemenyi_friedman(data).to_numpy()
        worst = 0.0
        for i, j in itertools.combinations(range(k), 2):
            mine = nemenyi_pvalue(abs(R[i] - R[j]), k, N)
            worst = max(worst, abs(mine - sp[i, j]))
        if worst > 1e-6:
            fails.append(f"nemenyi vs posthocs max|Δp|={worst}")
        posthocs_ok = True
    except Exception as e:
        posthocs_ok = f"unavailable: {e}"

    # CD formula spot value (k=11, N=73, α=0.05): q_0.05(11,∞)/√2 · √(11·12/(6·73))
    q = float(studentized_range.ppf(0.95, 11, np.inf)) / np.sqrt(2.0)
    cd_manual = q * np.sqrt(11 * 12 / (6.0 * 73))
    chk("cd_value", nemenyi_cd(11, 73, 0.05), cd_manual)

    # τ-b vs scipy kendalltau
    a = rng.normal(size=9); b = rng.normal(size=9)
    chk("kendall_tau_b", kendall_tau_b(a, b), float(kendalltau(a, b, variant="b").statistic))
    # perfect concordance must snap to EXACTLY 1.0 (else `ci_hi < 1` falsely fires)
    v = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    if kendall_tau_b(v, v) != 1.0:
        fails.append(f"perfect τ not exactly 1.0: {kendall_tau_b(v, v)!r}")
    mono = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    if kendall_tau_b(mono, mono[::-1]) != -1.0:
        fails.append(f"perfect discordance not exactly -1.0: {kendall_tau_b(mono, mono[::-1])!r}")

    # Kendall's W identity: W = ((m-1)·mean_pairwise_spearman + 1)/m  (Kendall's relation)
    m, n = 5, 7
    V = rng.normal(size=(m, n))
    W = kendalls_w(V)
    sps = [spearmanr(V[i], V[j]).statistic for i, j in itertools.combinations(range(m), 2)]
    W_ident = ((m - 1) * float(np.mean(sps)) + 1) / m
    chk("kendall_w_identity", W, W_ident, t=1e-9)
    # perfect agreement → W = 1
    P = np.tile(np.arange(n, dtype=float), (m, 1))
    chk("kendall_w_perfect", kendalls_w(P), 1.0)

    # determinism: two identical slice bootstraps match
    rng1 = _slice_rng("overall", "ALL", "primary", "headline")
    rng2 = _slice_rng("overall", "ALL", "primary", "headline")
    if not np.array_equal(rng1.integers(0, 100, 50), rng2.integers(0, 100, 50)):
        fails.append("slice RNG not deterministic")

    if fails:
        print("SELF-TEST FAILED:")
        for f in fails[:20]:
            print("  ", f)
        sys.exit(1)
    print(f"SELF-TEST PASSED: Friedman vs scipy, Nemenyi vs posthocs ({posthocs_ok}), "
          f"CD formula, τ-b vs scipy, Kendall-W identity + perfect, RNG determinism.")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Phase 6: Friedman/Nemenyi/CD + paired-bootstrap Kendall-τ instability.")
    p.add_argument("--substrate", default="aggregated_per_dataset.parquet",
                   help="Phase-5 dataset×source rank substrate (authoritative input).")
    p.add_argument("--aggregate", default=str(config.AGGREGATED_PATH),
                   help="Phase-5 aggregate (cross-check guard only).")
    p.add_argument("--out_dir", default=str(config.STATS_DIR))
    p.add_argument("--bootstrap_B", type=int, default=config.BOOTSTRAP_B)
    p.add_argument("--self_test", action="store_true",
                   help="Validate stats vs scipy/scikit-posthocs + identities and exit.")
    args = p.parse_args()

    if args.self_test:
        self_test(); return
    run(args.substrate, args.aggregate, args.out_dir, args.bootstrap_B)


if __name__ == "__main__":
    main()