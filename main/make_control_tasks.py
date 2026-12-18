#!/usr/bin/env python3
"""
make_control_tasks.py - reviewer point 3, Step 6: Hewitt-Liang control tasks (random labels per scaffold).

For every dataset it builds CONTROL-TASK copies of train.csv / test.csv in which the label of each
molecule is replaced by a random label that depends ONLY on the molecule's Bemis-Murcko scaffold
(Hewitt & Liang 2019: a label drawn at random per word type, from the empirical label distribution).
A probe can score above chance on a control task only by memorising scaffold -> label (capacity /
memorisation), not by reading chemistry, so  selectivity = real-task skill - control-task skill.
No embedding is extracted or recomputed: the existing caches are reused with
    run_probes.py --data_dir data_control/draw{k} --cache_dir embeddings_cache ...
because only the `label` column changes (row order, row count and every other column are identical).

INPUTS (read-only)   {data_dir}/{ds}/train.csv, test.csv   (config.SMILES_COL, config.LABEL_COL, ...)
OUTPUTS (new tree)
    {out_dir}/draw{seed}/{ds}/train.csv, test.csv      same columns and rows as the originals; ONLY `label` replaced
    {out_dir}/_manifest/control_tasks_{UTC}_qa.csv      one row per draw x dataset (incremental, fsynced)
    {out_dir}/_manifest/control_tasks_{UTC}_manifest.json

DESIGN (decisions of 2026-11-10)
    C1  Draws. --draw_seeds (default 0 1 2): 3 independent complete relabelings of all 73 datasets.
        Draw k is written to draw{k}. RNG per (draw seed, dataset) = sha256(f"{seed}|{dataset}|hewitt_liang_control"),
        so the result is independent of dataset processing order and of the --datasets subset.
    C2  Scaffold = EXACTLY make_scaffold_split's definition (its compute_scaffolds is imported, not
        re-implemented): RDKit MurckoScaffold.MurckoScaffoldSmiles, includeChirality=False, atom types kept
        (non-generic). The scaffold map is built on the POOLED original train + test molecules.
    C3  Label of a scaffold = the label of one original TRAIN row chosen uniformly at random (with
        replacement), i.e. a draw from the empirical train label distribution, independently per scaffold.
        The label is copied as the ORIGINAL TEXT of that row (so a classification label stays "0"/"1" in
        whatever format the file uses). The pool is the train labels sorted by value (stable), so the
        per-scaffold draws do not depend on the row order of the file.
    C4  Acyclic molecules (scaffold '') form ONE scaffold group => they share ONE draw (as in the real
        scaffold split). Molecules RDKit cannot parse, or cannot scaffold, get INDEPENDENT draws, made in
        pooled row order (train rows then test rows).
    C5  The original train/test partition is kept. Test molecules whose scaffold also occurs in train get the
        same control label as their train neighbours (that is what makes the task memorisable).
    C6  Usability guard (my addition; disclosed): a draw is REJECTED and redrawn from the same RNG stream if the
        control labels make train or test unusable - classification: either part lacks a class; regression:
        either part is constant. Attempts are counted in the QA (n_attempts). After --max_attempts (default
        1000) the dataset errors. Class presence is checked on ALL rows, not per source (a source's dropped
        rows are not visible here); metrics_qa.json will show any resulting NaN later.
    C7  Everything is read and written as text (dtype=str), so SMILES and other columns are byte-preserved.
    C8  No SMILES-length baseline, no other control.

CHECKS (hard assertions per draw x dataset, before writing)
    columns, row count and order unchanged; every non-label column identical to the original; every control
    label is one of the original train label strings; rows with the same scaffold share one label (incl. all
    acyclic rows); the detected task type of control train and test equals the original; written files are
    read back and compared.

NEVER OVERWRITES ANYTHING
    * Writes only inside --out_dir; refuses to run if it equals, contains, or is inside --data_dir,
      config.DATA_DIR or data_scaffold/.
    * An existing output file is never touched: if it is IDENTICAL to what this run would write it is reported
      'exists_identical' (resume is therefore safe); if it DIFFERS the draw x dataset is reported as an error and
      nothing is replaced.
    * New files: unique temp file -> read back and compared -> os.link (fails if the destination exists).
      QA / manifest files carry a UTC microsecond timestamp and are created in exclusive mode.

USAGE
    python make_control_tasks.py --self_test
    python make_control_tasks.py --dry_run                  # computes everything, prints QA, writes nothing
    python make_control_tasks.py                            # full build (3 draws x 73 datasets)
    python make_control_tasks.py --draw_seeds 0 --datasets ames bbb_cns
    Downstream (Step 7): python run_probes.py --data_dir data_control/draw0 --cache_dir embeddings_cache ...

EXIT CODE  0 = every draw x dataset ok; 1 = any error or missing input.
REQUIRES   rdkit, pandas, numpy; make_scaffold_split.py and config.py importable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import config
import make_scaffold_split as mss        # scaffold definition, verbatim CSV reading, pooled loading

SPLITS = ("train", "test")
DEFAULT_OUT = "data_control"
DEFAULT_DRAW_SEEDS = [0, 1, 2]
DEFAULT_MAX_ATTEMPTS = 1000
RNG_SALT = "hewitt_liang_control"

QA_FIELDS = ["draw_seed", "dataset", "category", "task_type", "n_train", "n_test", "n_scaffolds",
             "n_acyclic", "n_unparseable_or_error", "n_attempts", "test_rows_with_scaffold",
             "test_scaffold_seen_in_train_frac", "orig_pos_rate_train", "ctrl_pos_rate_train",
             "orig_pos_rate_test", "ctrl_pos_rate_test", "orig_mean_train", "ctrl_mean_train",
             "orig_std_train", "ctrl_std_train", "status_train", "status_test", "seconds", "error"]


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# SAFETY HELPERS (no overwrite)
# ----------------------------------------------------------------------------

def _is_rel(a: Path, b: Path) -> bool:
    try:
        a.relative_to(b)
        return True
    except ValueError:
        return False


def check_output_tree(out_dir: Path, data_dir: Path) -> None:
    o = Path(out_dir).resolve()
    others = {"--data_dir": Path(data_dir).resolve(),
              "config.DATA_DIR": Path(config.DATA_DIR).resolve(),
              "data_scaffold": Path("data_scaffold").resolve()}
    for name, p in others.items():
        if o == p or _is_rel(o, p) or _is_rel(p, o):
            raise SystemExit(f"output dir {o} equals/contains/is inside {name} ({p}); "
                             f"refusing to run (existing data must never be touched)")


def assert_under(path: Path, root: Path) -> None:
    if not _is_rel(Path(path).resolve(), Path(root).resolve()):
        raise AssertionError(f"write path {path} is outside the output tree {root}")


def publish_csv(df: pd.DataFrame, final: Path, out_root: Path) -> str:
    """Write df to `final` without ever replacing an existing file.
    Returns 'written' | 'exists_identical' | 'exists_DIFFERENT' (nothing touched in the last two)."""
    final = Path(final)
    assert_under(final, out_root)
    if final.exists():
        cur = mss.read_verbatim(final)
        return "exists_identical" if cur.equals(df) else "exists_DIFFERENT"
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.parent / f"{final.name}.tmp{os.getpid()}_{uuid.uuid4().hex[:8]}"
    try:
        df.to_csv(tmp, index=False)
        if not mss.read_verbatim(tmp).equals(df):
            raise AssertionError(f"{final}: temp CSV read-back differs")
        try:
            os.link(tmp, final)                 # fails if `final` exists: never overwrites
        except FileExistsError:
            raise FileExistsError(f"refusing to overwrite existing file: {final}")
        except OSError:                         # hard links unsupported on this filesystem
            if final.exists():
                raise FileExistsError(f"refusing to overwrite existing file: {final}")
            os.rename(tmp, final)
    finally:
        if tmp.exists():
            os.unlink(tmp)
    if not mss.read_verbatim(final).equals(df):
        raise AssertionError(f"{final}: published CSV read-back differs")
    return "written"


class IncrementalCsv:
    """Exclusive-create CSV, flush + fsync after every row."""

    def __init__(self, path: Path, fields: list):
        self.f = open(path, "x", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore", restval="")
        self.w.writeheader()
        self._sync()

    def _sync(self) -> None:
        self.f.flush()
        try:
            os.fsync(self.f.fileno())
        except OSError:
            pass

    def add(self, row: dict) -> None:
        self.w.writerow(row)
        self._sync()

    def close(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------
# PURE LOGIC (numpy only; unit-tested in --self_test)
# ----------------------------------------------------------------------------

def draw_rng(seed: int, dataset: str) -> np.random.Generator:
    d = hashlib.sha256(f"{seed}|{dataset}|{RNG_SALT}".encode("utf-8")).digest()[:8]
    return np.random.default_rng(int.from_bytes(d, "big"))


def draw_once(scaf: list, pool_text: np.ndarray, rng) -> tuple:
    """One draw. scaf[i] = scaffold string ('' allowed) or None (unparseable / scaffold error).
    Each distinct scaffold (sorted order) gets ONE pick from pool_text; each None row gets its own pick
    (pooled row order). Returns (label text array, n_scaffold_groups, n_none)."""
    n, m = len(scaf), int(pool_text.size)
    keys = sorted({s for s in scaf if s is not None})
    key_pick = {k: int(p) for k, p in zip(keys, rng.integers(0, m, size=len(keys)))}
    none_idx = [i for i, s in enumerate(scaf) if s is None]
    none_pick = rng.integers(0, m, size=len(none_idx))
    picks = np.empty(n, dtype=np.int64)
    for i, s in enumerate(scaf):
        if s is not None:
            picks[i] = key_pick[s]
    for j, i in enumerate(none_idx):
        picks[i] = int(none_pick[j])
    return pool_text[picks], len(keys), len(none_idx)


def draw_is_usable(y_new: np.ndarray, n_tr: int, task: str) -> bool:
    parts = (y_new[:n_tr], y_new[n_tr:])
    if task == "classification":
        return all(bool((p == 0).any()) and bool((p == 1).any()) for p in parts)
    return all(float(np.ptp(p)) > 0 for p in parts)


def generate_control(scaf: list, train_text: np.ndarray, y_train: np.ndarray, n_tr: int,
                     task: str, rng, max_attempts: int) -> tuple:
    """Returns (label text array, y_new float array, n_attempts, n_scaffold_groups, n_none)."""
    order = np.argsort(y_train, kind="stable")
    pool_text = train_text[order]
    for attempt in range(1, max_attempts + 1):
        text, n_groups, n_none = draw_once(scaf, pool_text, rng)
        y_new = np.array([float(t) for t in text], dtype=np.float64)
        if draw_is_usable(y_new, n_tr, task):
            return text, y_new, attempt, n_groups, n_none
    raise ValueError(f"no usable control draw in {max_attempts} attempts "
                     f"({task}; scaffold groups={len({s for s in scaf if s is not None})})")


def check_control(pooled: pd.DataFrame, out_df: pd.DataFrame, scaf: list, y_new: np.ndarray,
                  train_text: np.ndarray, n_tr: int, task: str) -> None:
    lab = config.LABEL_COL
    if list(out_df.columns) != list(pooled.columns) or len(out_df) != len(pooled):
        raise AssertionError("control frame: columns / row count changed")
    if not out_df.drop(columns=[lab]).equals(pooled.drop(columns=[lab])):
        raise AssertionError("control frame: a non-label column changed")
    allowed = set(train_text.tolist())
    bad = set(out_df[lab].tolist()) - allowed
    if bad:
        raise AssertionError(f"control labels not drawn from the train label strings: {sorted(bad)[:5]}")
    seen = {}
    for s, t in zip(scaf, out_df[lab].tolist()):
        if s is None:
            continue
        if seen.setdefault(s, t) != t:
            raise AssertionError(f"scaffold {s!r} received more than one label")
    for name, part in (("train", y_new[:n_tr]), ("test", y_new[n_tr:])):
        det = config.detect_task_type(set(np.unique(part).tolist()))
        if det != task:
            raise AssertionError(f"control {name} task type {det} != original {task}")


# ----------------------------------------------------------------------------
# PER-DATASET
# ----------------------------------------------------------------------------

def _pos(y):
    return float((y == 1).mean()) if len(y) else float("nan")


def process_dataset(ds: str, args, draw_seeds: list, scaffold_fn=None) -> list:
    """All draws for one dataset. Returns a list of QA rows (one per draw seed)."""
    scaffold_fn = scaffold_fn or mss.compute_scaffolds
    data_dir, out_root = Path(args.data_dir), Path(args.out_dir)
    pooled, y, n_tr, n_te, task = mss.load_pooled(data_dir, ds)
    n = len(pooled)
    scaf, _status = scaffold_fn(pooled[config.SMILES_COL].tolist())
    train_text = pooled[config.LABEL_COL].to_numpy(dtype=object)[:n_tr].astype(str)
    y_train = y[:n_tr]
    is_clf = task == "classification"

    sc_train = {scaf[i] for i in range(n_tr) if scaf[i] is not None}
    test_sc = [scaf[i] for i in range(n_tr, n) if scaf[i] is not None]
    seen_frac = (sum(1 for s in test_sc if s in sc_train) / len(test_sc)) if test_sc else float("nan")
    n_groups_total = len({s for s in scaf if s is not None})
    n_acyclic = sum(1 for s in scaf if s == "")
    n_none_total = sum(1 for s in scaf if s is None)

    rows = []
    for seed in draw_seeds:
        t0 = time.perf_counter()
        row = dict(draw_seed=seed, dataset=ds, category=config.DATASET_CATEGORY.get(ds, ""),
                   task_type=task, n_train=n_tr, n_test=n_te, n_scaffolds=n_groups_total,
                   n_acyclic=n_acyclic, n_unparseable_or_error=n_none_total,
                   test_rows_with_scaffold=len(test_sc), test_scaffold_seen_in_train_frac=round(seen_frac, 4),
                   error="")
        try:
            text, y_new, attempts, _g, _nn = generate_control(
                scaf, train_text, y_train, n_tr, task, draw_rng(seed, ds), args.max_attempts)
            out_df = pooled.copy()
            out_df[config.LABEL_COL] = pd.Series([str(t) for t in text], index=out_df.index,
                                                 dtype=pooled[config.LABEL_COL].dtype)
            check_control(pooled, out_df, scaf, y_new, train_text, n_tr, task)
            row["n_attempts"] = attempts
            if is_clf:
                row.update(orig_pos_rate_train=round(_pos(y[:n_tr]), 4), ctrl_pos_rate_train=round(_pos(y_new[:n_tr]), 4),
                           orig_pos_rate_test=round(_pos(y[n_tr:]), 4), ctrl_pos_rate_test=round(_pos(y_new[n_tr:]), 4))
            else:
                row.update(orig_mean_train=float(np.mean(y[:n_tr])), ctrl_mean_train=float(np.mean(y_new[:n_tr])),
                           orig_std_train=float(np.std(y[:n_tr])), ctrl_std_train=float(np.std(y_new[:n_tr])))
            if args.dry_run:
                row["status_train"] = row["status_test"] = "dry_run"
            else:
                parts = {"train": out_df.iloc[:n_tr].reset_index(drop=True),
                         "test": out_df.iloc[n_tr:].reset_index(drop=True)}
                for sp in SPLITS:
                    final = out_root / f"draw{seed}" / ds / f"{sp}.csv"
                    row[f"status_{sp}"] = publish_csv(parts[sp], final, out_root)
                diff = [sp for sp in SPLITS if row[f"status_{sp}"] == "exists_DIFFERENT"]
                if diff:
                    row["error"] = f"existing file(s) differ from this run's output (left untouched): {diff}"
        except Exception:
            row["error"] = traceback.format_exc().strip().splitlines()[-1]
        row["seconds"] = round(time.perf_counter() - t0, 2)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# DRIVER
# ----------------------------------------------------------------------------

def run(args) -> int:
    datasets = list(args.datasets) if args.datasets else sorted(config.DATASET_CATEGORY)
    unknown = [d for d in datasets if d not in config.DATASET_CATEGORY]
    if unknown:
        raise SystemExit(f"Datasets not in config.DATASET_CATEGORY: {unknown}")
    seeds = list(args.draw_seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise SystemExit("--draw_seeds must be unique non-negative integers")
    if args.max_attempts < 1:
        raise SystemExit("--max_attempts must be >= 1")
    data_dir, out_root = Path(args.data_dir), Path(args.out_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"data_dir not found: {data_dir}")
    check_output_tree(out_root, data_dir)
    try:
        import rdkit
    except Exception as e:
        raise SystemExit(f"rdkit is required ({type(e).__name__}: {e})")
    missing = [str(mss.csv_path(data_dir, d, sp)) for d in datasets for sp in SPLITS
               if not mss.csv_path(data_dir, d, sp).exists()]
    if missing:
        print(f"[preflight] {len(missing)} missing input file(s); nothing written. First 20:")
        for m in missing[:20]:
            print("   MISSING", m)
        return 1
    print("=" * 78, flush=True)
    print(f"RDKit {rdkit.__version__} | data={data_dir} out={out_root} | datasets={len(datasets)} "
          f"draw_seeds={seeds} dry_run={args.dry_run}", flush=True)
    print("=" * 78, flush=True)

    stamp = utc_stamp()
    mdir = out_root / "_manifest"
    writer = None
    if not args.dry_run:
        assert_under(mdir, out_root)
        mdir.mkdir(parents=True, exist_ok=True)
        writer = IncrementalCsv(mdir / f"control_tasks_{stamp}_qa.csv", QA_FIELDS)

    t0 = time.perf_counter()
    all_rows, aborted = [], None
    try:
        for i, ds in enumerate(datasets, 1):
            try:
                rows = process_dataset(ds, args, seeds)
            except Exception:
                rows = [dict(draw_seed="", dataset=ds, error=traceback.format_exc().strip().splitlines()[-1])]
            for r in rows:
                all_rows.append(r)
                if writer:
                    writer.add(r)
            errs = [r for r in rows if r.get("error")]
            r0 = rows[0]
            print(f"[{i}/{len(datasets)}] {ds}: n_train={r0.get('n_train', '?')} n_test={r0.get('n_test', '?')} "
                  f"scaffolds={r0.get('n_scaffolds', '?')} acyclic={r0.get('n_acyclic', '?')} "
                  f"none={r0.get('n_unparseable_or_error', '?')} attempts={[r.get('n_attempts', '') for r in rows]} "
                  f"test_scaffold_seen={r0.get('test_scaffold_seen_in_train_frac', '?')} "
                  f"status={[(r.get('status_train', ''), r.get('status_test', '')) for r in rows]}"
                  + (f" ERROR: {errs[0]['error']}" if errs else ""), flush=True)
    except BaseException as e:
        aborted = f"{type(e).__name__}: {e}"
        raise
    finally:
        if writer:
            writer.close()
            try:
                man = dict(argv=sys.argv[1:], data_dir=str(data_dir), out_dir=str(out_root), datasets=datasets,
                           draw_seeds=seeds, max_attempts=args.max_attempts, aborted=aborted,
                           n_rows=len(all_rows), n_errors=sum(1 for r in all_rows if r.get("error")),
                           wall_seconds=round(time.perf_counter() - t0, 1),
                           sha256=dict(make_control_tasks=sha256_file(__file__),
                                       make_scaffold_split=sha256_file(mss.__file__)),
                           versions=dict(rdkit=rdkit.__version__, python=platform.python_version(),
                                         pandas=pd.__version__, numpy=np.__version__))
                with open(mdir / f"control_tasks_{stamp}_manifest.json", "x") as f:
                    json.dump(man, f, indent=2, default=str)
            except Exception as e:                           # never mask the real error
                print(f"[warning] could not write the manifest: {e}", flush=True)

    n_err = sum(1 for r in all_rows if r.get("error"))
    stat = {}
    for r in all_rows:
        for k in ("status_train", "status_test"):
            if r.get(k):
                stat[r[k]] = stat.get(r[k], 0) + 1
    print("=" * 78, flush=True)
    print(f"rows={len(all_rows)} errors={n_err} file statuses={stat}", flush=True)
    if not args.dry_run:
        print(f"QA + manifest in {mdir}", flush=True)
    return 1 if n_err else 0


# ----------------------------------------------------------------------------
# SELF-TEST (temp dirs only)
# ----------------------------------------------------------------------------

def _fake_scaffolds(smiles: list) -> tuple:
    """Stand-in used only when rdkit is unavailable: scaffold = the SMILES with digits removed;
    'BAD' -> None (unparseable); strings without letters 'c'/'C' ring marks -> ''."""
    scaf, status = [], []
    for s in smiles:
        if s == "BAD":
            scaf.append(None); status.append("unparseable")
        elif "1" not in s:
            scaf.append(""); status.append("ok")
        else:
            scaf.append("".join(ch for ch in s if not ch.isdigit())); status.append("ok")
    return scaf, status


def self_test() -> int:
    fails, notes = [], []

    def check(cond, msg):
        if not cond:
            fails.append(msg)

    # ---- pure logic ----
    a, b, c = draw_rng(0, "x"), draw_rng(0, "x"), draw_rng(1, "x")
    check(a.integers(0, 10**9) == b.integers(0, 10**9), "draw_rng not deterministic")
    check(draw_rng(0, "x").integers(0, 10**9) != draw_rng(0, "y").integers(0, 10**9), "draw_rng ignores dataset")
    check(draw_rng(0, "x").integers(0, 10**9) != c.integers(0, 10**9), "draw_rng ignores seed")

    rng = np.random.default_rng(5)
    scaf = [f"S{rng.integers(0, 12)}" for _ in range(120)] + [""] * 15 + [None] * 40
    n_tr = 100
    y_all = rng.integers(0, 2, len(scaf)).astype(float)
    text_all = np.array([str(int(v)) for v in y_all])
    t1, y1, att, ng, nn = generate_control(scaf, text_all[:n_tr], y_all[:n_tr], n_tr, "classification",
                                           draw_rng(0, "d"), 50)
    t2, *_ = generate_control(scaf, text_all[:n_tr], y_all[:n_tr], n_tr, "classification", draw_rng(0, "d"), 50)
    t3, *_ = generate_control(scaf, text_all[:n_tr], y_all[:n_tr], n_tr, "classification", draw_rng(1, "d"), 50)
    check(np.array_equal(t1, t2), "generate_control not deterministic")
    check(not np.array_equal(t1, t3), "different draw seeds give identical labels")
    by = {}
    for s, t in zip(scaf, t1):
        if s is not None:
            check(by.setdefault(s, t) == t, f"scaffold {s!r} has two labels")
    check(nn == 40 and ng == len({s for s in scaf if s is not None}), f"group counts {ng},{nn}")
    none_labels = {t for s, t in zip(scaf, t1) if s is None}
    check(len(none_labels) == 2, "None rows do not look independent (expected both classes among 40 draws)")
    check(set(t1.tolist()) <= {"0", "1"}, "labels outside the train label strings")

    # row-order invariance of the per-scaffold draws (no None rows)
    scaf2 = [s for s in scaf if s is not None]
    y2 = y_all[:len(scaf2)]
    tx2 = np.array([str(int(v)) for v in y2])
    p1, *_ = generate_control(scaf2, tx2[:90], y2[:90], 90, "classification", draw_rng(0, "d"), 50)
    # same train label multiset in a different row order -> same pool after the stable sort by value
    perm_tr = np.random.default_rng(3).permutation(90)
    p2, *_ = generate_control(scaf2, np.concatenate([tx2[:90][perm_tr], tx2[90:]]),
                              np.concatenate([y2[:90][perm_tr], y2[90:]])[:90], 90, "classification",
                              draw_rng(0, "d"), 50)
    check({s: t for s, t in zip(scaf2, p1)} == {s: t for s, t in zip(scaf2, p2)},
          "per-scaffold labels depend on the train row order")

    # regression: values come from the train values; constant guard
    yr = np.round(np.random.default_rng(2).normal(size=130), 3)
    txr = np.array([f"{v}" for v in yr])
    sc_r = [f"R{i % 9}" for i in range(130)]
    tr_, yr_, *_ = generate_control(sc_r, txr[:100], yr[:100], 100, "regression", draw_rng(0, "r"), 50)
    check(set(tr_.tolist()) <= set(txr[:100].tolist()), "regression labels not from train values")
    try:
        generate_control(["ONLY"] * 130, txr[:100], yr[:100], 100, "regression", draw_rng(0, "r"), 5)
        check(False, "single-scaffold regression should be rejected as constant")
    except ValueError:
        pass
    try:
        generate_control(["ONLY"] * 120, text_all[:n_tr], y_all[:n_tr], 100, "classification", draw_rng(0, "r"), 5)
        check(False, "single-scaffold classification should be rejected (one class)")
    except ValueError:
        pass

    # ---- end-to-end on toy CSVs ----
    try:
        import rdkit  # noqa: F401
        scaffold_fn = mss.compute_scaffolds
        pool = ["c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "c1ccncc1", "Cc1ccncc1", "c1ccc2ccccc2c1",
                "CCO", "CCN", "CC(=O)O", "CCCC", "c1ccsc1", "Cc1ccsc1", "C1CCCCC1", "CC1CCCCC1", "BAD"]
    except Exception:
        scaffold_fn = _fake_scaffolds
        notes.append("rdkit not installed: end-to-end test used a stub scaffold function (NOT the real one)")
        pool = ["c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "c1ccncc1", "Cc1ccncc1", "c1ccc2ccccc2c1",
                "CCO", "CCN", "CC(=O)O", "CCCC", "c1ccsc1", "Cc1ccsc1", "C1CCCCC1", "CC1CCCCC1", "BAD"]
    # toy dataset names must satisfy config.DATASET_CATEGORY lookups only via .get(); run() is not used here
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        din, dout = tmp / "data", tmp / "out"
        r = np.random.default_rng(0)
        for ds, kind in (("toy_clf", "clf"), ("toy_reg", "reg")):
            for sp, n in (("train", 90), ("test", 14)):
                smi = [pool[i] for i in r.integers(0, len(pool), n)]
                if kind == "clf":
                    lab = [("1.0" if v else "0.0") for v in r.integers(0, 2, n)]      # float-style class labels
                else:
                    lab = [f"{v:.4f}" for v in r.normal(size=n)]
                (din / ds).mkdir(parents=True, exist_ok=True)
                pd.DataFrame({config.SMILES_COL: smi, config.LABEL_COL: lab,
                              "extra": [f"e{i}" for i in range(n)]}).to_csv(din / ds / f"{sp}.csv", index=False)
        snap = {str(p.relative_to(din)): sha256_file(p) for p in sorted(din.rglob("*.csv"))}
        ns = argparse.Namespace(data_dir=str(din), out_dir=str(dout), max_attempts=200, dry_run=False)

        # dry run writes nothing
        ns_dry = argparse.Namespace(**{**vars(ns), "dry_run": True})
        rows = process_dataset("toy_clf", ns_dry, [0, 1], scaffold_fn)
        check(not dout.exists() and all(not x["error"] for x in rows), f"dry run wrote/failed: {rows}")

        results = {}
        for ds in ("toy_clf", "toy_reg"):
            rows = process_dataset(ds, ns, [0, 1], scaffold_fn)
            check(all(not x["error"] for x in rows), f"{ds}: {[x['error'] for x in rows]}")
            check(all(x["status_train"] == "written" and x["status_test"] == "written" for x in rows),
                  f"{ds}: statuses {[(x['status_train'], x['status_test']) for x in rows]}")
            for seed in (0, 1):
                o = {sp: mss.read_verbatim(dout / f"draw{seed}" / ds / f"{sp}.csv") for sp in SPLITS}
                orig = {sp: mss.read_verbatim(din / ds / f"{sp}.csv") for sp in SPLITS}
                for sp in SPLITS:
                    check(list(o[sp].columns) == list(orig[sp].columns), f"{ds}/{sp}: columns changed")
                    check(o[sp].drop(columns=[config.LABEL_COL]).equals(orig[sp].drop(columns=[config.LABEL_COL])),
                          f"{ds}/{sp}: a non-label column changed")
                    check(set(o[sp][config.LABEL_COL]) <= set(orig["train"][config.LABEL_COL]),
                          f"{ds}/{sp}: label text not from the train label strings")
                results[(ds, seed)] = pd.concat([o["train"], o["test"]])[config.LABEL_COL].tolist()
                sc, _ = scaffold_fn(pd.concat([orig["train"], orig["test"]])[config.SMILES_COL].tolist())
                labs = pd.concat([o["train"], o["test"]])[config.LABEL_COL].tolist()
                seen = {}
                for s, t in zip(sc, labs):
                    if s is not None:
                        check(seen.setdefault(s, t) == t, f"{ds}: scaffold {s!r} has two labels")
            check(results[(ds, 0)] != results[(ds, 1)], f"{ds}: draws 0 and 1 are identical")
        check({str(p.relative_to(din)): sha256_file(p) for p in sorted(din.rglob("*.csv"))} == snap,
              "original data changed")

        # resume: identical -> exists_identical; tamper -> exists_DIFFERENT, file untouched
        rows = process_dataset("toy_clf", ns, [0, 1], scaffold_fn)
        check(all(x["status_train"] == "exists_identical" and x["status_test"] == "exists_identical" for x in rows),
              f"re-run statuses {[(x['status_train'], x['status_test']) for x in rows]}")
        victim = dout / "draw0" / "toy_clf" / "test.csv"
        txt = victim.read_text()
        victim.write_text(txt.replace("0.0", "9.9", 1) if "0.0" in txt else txt.replace("1.0", "9.9", 1))
        tampered = victim.read_bytes()
        rows = process_dataset("toy_clf", ns, [0], scaffold_fn)
        check(rows[0]["error"] and rows[0]["status_test"] == "exists_DIFFERENT", f"tamper not detected: {rows[0]}")
        check(victim.read_bytes() == tampered, "a differing existing file was modified")
        check(not list(dout.rglob("*.tmp*")), "temp file left behind")

        # writes outside the tree and tree guard
        try:
            publish_csv(pd.DataFrame({"a": ["1"]}), tmp / "elsewhere" / "x.csv", dout)
            check(False, "publish_csv accepted a path outside the output tree")
        except AssertionError:
            pass
        for bad in (din / "x", din, tmp):
            try:
                check_output_tree(bad, din)
                check(False, f"check_output_tree accepted {bad}")
            except SystemExit:
                pass
        w = IncrementalCsv(tmp / "q.csv", QA_FIELDS)
        w.add({"dataset": "d"})
        w.close()
        try:
            IncrementalCsv(tmp / "q.csv", QA_FIELDS)
            check(False, "IncrementalCsv overwrote an existing file")
        except FileExistsError:
            pass

    for nt in notes:
        print("[self_test]", nt)
    if fails:
        print("SELF-TEST FAILED:")
        for f in fails:
            print("  ", f)
        return 1
    print("SELF-TEST PASSED (determinism, scaffold-consistent labels, acyclic shared, None independent, "
          "row-order invariance, usability guard, text-preserving labels, no-overwrite + resume + tamper, "
          "tree guard)" + (" [partial: stub scaffolds]" if notes else "") + ".")
    return 0


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Reviewer point 3, Step 6: Hewitt-Liang control tasks.")
    ap.add_argument("--data_dir", default=str(config.DATA_DIR), help="read-only")
    ap.add_argument("--out_dir", default=DEFAULT_OUT, help="NEW tree; existing files are never overwritten")
    ap.add_argument("--draw_seeds", nargs="+", type=int, default=list(DEFAULT_DRAW_SEEDS))
    ap.add_argument("--datasets", nargs="+", default=None, help="subset (default: all in config)")
    ap.add_argument("--max_attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    ap.add_argument("--dry_run", action="store_true", help="compute + print QA; writes nothing")
    ap.add_argument("--self_test", action="store_true", help="temp dirs only")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(self_test())
    sys.exit(run(args))


if __name__ == "__main__":
    main()