"""
make_scaffold_split.py — Bemis–Murcko scaffold re-split of the 73 DeepPK endpoints
(reviewer point 2). Builds a NEW data tree + NEW embedding-cache tree; nothing existing
is read-modified. No embedding is re-extracted: existing per-molecule caches are SLICED.

PURPOSE
  Random 8:1:1 splits put close analogues in train and test. This script re-partitions
  the same molecules so train and test share NO Bemis–Murcko scaffold. The four probes
  are then re-run unchanged on the new trees (run_probes.py --data_dir/--cache_dir/--out_dir).

INPUTS (read-only)
  {data_dir}/{ds}/train.csv, test.csv        cols: config.SMILES_COL, config.LABEL_COL (+ any others)
  {cache_dir}/{ds}/{source_key}/{train,test}.pt   schema: {embeddings (N_valid,D) float32,
                                                  valid_indices list[int] ascending, n_total int}
OUTPUTS
  {out_data_dir}/{ds}/{train,test}.csv       original columns, VERBATIM text, + src_split, src_row
  {out_cache_dir}/{ds}/{source_key}/{train,test}.pt   same schema; n_total = new CSV length
  {out_data_dir}/_manifest/split_qa.csv      one row per dataset (counts, flags)
  {out_data_dir}/_manifest/cache_qa.csv      one row per dataset x source
  {out_data_dir}/_manifest/split_manifest.json   args, versions, totals, errors

DECISIONS
  D1  Scope. All datasets in config.DATASET_CATEGORY (73) x all sources in
      config.EMBEDDING_SOURCES (10 models + ECFP). Missing CSV/cache -> hard fail before
      any write (restrict with --datasets/--sources). RANDOM is not a source (no embeddings).
  D2  Pool = released train + test only. valid.csv is not used (no pipeline stage reads it:
      probe_engine, run_probes, metrics use train/test only).
  D3  Scaffold = RDKit MurckoScaffold.MurckoScaffoldSmiles, includeChirality=False,
      atom types kept (non-generic). Acyclic molecules give '' and form one scaffold group.
      Scaffolds are computed from config.SMILES_COL (the column the probes' caches embed).
  D4  Assignment (balanced scaffold split, Chemprop convention): scaffold groups larger than
      test_target/2 go to train; remaining groups, in an order shuffled by a seeded RNG, are
      added to test while len(test)+len(group) <= test_target; everything else goes to train.
      Whole groups only => zero scaffold overlap by construction (asserted).
  D5  test_target = size of the ORIGINAL test.csv of that dataset (keeps test size, hence
      bootstrap precision, comparable to the random split). Achieved size can fall below the
      target when groups are large; reported as test_fill = n_test_new / test_target.
  D6  Determinism. Seed --seed (default 0). Per-dataset RNG = sha256(f"{seed}|{dataset}"),
      scaffold keys sorted before shuffling => result independent of row order, dataset
      processing order, and --datasets subset. Scaffold strings depend on the RDKit version
      (recorded in the manifest). One seed = one split realisation (no split-seed variance).
  D7  Molecules RDKit cannot parse ('unparseable') or parse but cannot scaffold
      ('scaffold_error') are put in train (never test), counted separately per dataset.
      Unparseable rows are expected to equal ECFP's dropped rows (scaffold_error rows are
      not dropped by ECFP); checked, flagged.
  D8  CSVs are read and written as text (dtype=str, no NA inference), so SMILES and label
      strings are byte-preserved; labels are separately parsed numerically for QA only.
      Missing/non-numeric labels or empty SMILES -> hard fail (not silently dropped).
      Columns src_split ('train'|'test') and src_row (raw row index in the ORIGINAL file)
      are appended for traceability; a pre-existing column of that name -> hard fail.
      Rows keep their original relative order (original train rows, then original test rows).
  D9  Caches are sliced, not recomputed. Each source keeps its own valid_indices (per-source
      drops preserved): a row is kept for a source iff it was valid for that source before.
      New valid_indices are plain ascending ints into the NEW CSV. Embeddings are verified
      bit-identical to the originals after saving (reload + independent index lookup).
  D10 QA is flag-only; nothing is dropped or relaxed. Flags (dataset level, over all sources):
        UNPARSEABLE_PRESENT   some SMILES unparseable (assigned to train)
        ECFP_DROP_MISMATCH    ECFP-dropped rows != unparseable rows
        TEST_FILL_LT_0.9      n_test_new < 0.9 * test_target
        CLASS_MISSING_TRAIN / CLASS_MISSING_TEST   a class absent in valid rows of some source
        SHOT_INELIGIBLE       clf: min valid-train class count < ceil(max(SHOT_SWEEP_CLASSIFICATION)/2);
                              reg: valid-train rows < max(SHOT_SWEEP_REGRESSION). run_probes would
                              raise on those few-shot cells (engine invariant) -> disclose.
        K_INELIGIBLE          valid-train rows < max(K_SWEEP_PRIMARY)
  D11 Existing outputs are never overwritten unless --overwrite. A dataset that fails midway
      is reported and the run continues; exit code is 1 if any dataset failed or
      preflight found missing inputs.
  D12 Out of scope here: similarity (max-Tanimoto) stratification -> similarity_strata.py.

USAGE
  python make_scaffold_split.py --dry_run          # preflight + splits + QA print; writes nothing
  python make_scaffold_split.py                    # full build
  python make_scaffold_split.py --self_test        # synthetic end-to-end test (needs rdkit, torch)
  Downstream: python run_probes.py --data_dir data_scaffold --cache_dir embeddings_cache_scaffold \
                  --out_dir predictions_scaffold
  Requires: rdkit (all modes except pure-logic self-test parts), torch (non-dry-run slicing).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import config

DEFAULT_OUT_DATA = "data_scaffold"
DEFAULT_OUT_CACHE = "embeddings_cache_scaffold"
COL_SRC_SPLIT = "src_split"
COL_SRC_ROW = "src_row"
TEST_FILL_FLAG_THRESHOLD = 0.9
SPLITS = ("train", "test")


# ──────────────────────────────────────────────────────────────────────────────
# PATHS (same layout as probe_engine._cache_path / _csv_path)
# ──────────────────────────────────────────────────────────────────────────────

def source_keys_default() -> list:
    return [config.model_to_filename(s) for s in config.EMBEDDING_SOURCES]


def normalize_source_key(s: str) -> str:
    key = config.model_to_filename(s) if "/" in s else s
    if key not in source_keys_default():
        raise SystemExit(f"Unknown source '{s}' -> '{key}'. Valid: {source_keys_default()}")
    return key


def csv_path(root: Path, ds: str, split: str) -> Path:
    return Path(root) / ds / f"{split}.csv"


def cache_path(root: Path, ds: str, key: str, split: str) -> Path:
    return Path(root) / ds / key / f"{split}.pt"


# ──────────────────────────────────────────────────────────────────────────────
# PURE LOGIC (numpy only; unit-tested in --self_test)
# ──────────────────────────────────────────────────────────────────────────────

def dataset_rng(seed: int, dataset: str) -> np.random.Generator:
    d = hashlib.sha256(f"{seed}|{dataset}".encode("utf-8")).digest()[:8]
    return np.random.default_rng(int.from_bytes(d, "big"))


def scaffold_split(scaffolds: list, test_target: int, rng) -> tuple:
    """scaffolds[i] = scaffold string ('' allowed) or None (unparseable).
    Returns (is_test bool array, info dict). See D4."""
    n = len(scaffolds)
    groups: dict = {}
    for i, s in enumerate(scaffolds):
        if s is not None:
            groups.setdefault(s, []).append(i)
    keys = sorted(groups)                                   # deterministic order (D6)
    half = test_target / 2.0
    big = [k for k in keys if len(groups[k]) > half]
    small = [k for k in keys if len(groups[k]) <= half]
    is_test = np.zeros(n, dtype=bool)
    n_t = 0
    for j in rng.permutation(len(small)):
        g = groups[small[j]]
        if n_t + len(g) <= test_target:
            is_test[g] = True
            n_t += len(g)
    info = {
        "n_groups": len(keys),
        "n_big_groups": len(big),
        "n_big_rows": int(sum(len(groups[k]) for k in big)),
        "largest_group": int(max((len(groups[k]) for k in keys), default=0)),
    }
    return is_test, info


def build_row_map(valid_train: list, valid_test: list, n_train_orig: int,
                  part_rows: np.ndarray) -> tuple:
    """Pooled index p: p < n_train_orig -> original train row p; else original test row
    p - n_train_orig. part_rows = ascending pooled indices of the NEW partition's rows.
    Returns (gather, new_valid): gather[m] = position in cat([emb_train, emb_test]) of the
    m-th kept row; new_valid[m] = row index in the NEW partition (ascending, plain ints)."""
    pooled_valid = list(valid_train) + [n_train_orig + int(v) for v in valid_test]
    pos_of = {int(p): i for i, p in enumerate(pooled_valid)}
    gather, new_valid = [], []
    for j, p in enumerate(part_rows.tolist()):
        i = pos_of.get(int(p))
        if i is not None:
            gather.append(i)
            new_valid.append(j)
    return gather, new_valid


# ──────────────────────────────────────────────────────────────────────────────
# RDKIT
# ──────────────────────────────────────────────────────────────────────────────

def compute_scaffolds(smiles: list) -> tuple:
    """Returns (scaffolds list[str|None], status list['ok'|'unparseable'|'scaffold_error'])."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    scaf, status = [], []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            scaf.append(None); status.append("unparseable"); continue
        try:
            scaf.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False))
            status.append("ok")
        except Exception:
            scaf.append(None); status.append("scaffold_error")
    return scaf, status


# ──────────────────────────────────────────────────────────────────────────────
# CSV
# ──────────────────────────────────────────────────────────────────────────────

def read_verbatim(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_pooled(data_dir: Path, ds: str) -> tuple:
    """Returns (pooled df [text], y float array, n_train_orig, n_test_orig, task_type)."""
    dfs = {}
    for sp in SPLITS:
        df = read_verbatim(csv_path(data_dir, ds, sp))
        for c in (config.SMILES_COL, config.LABEL_COL):
            if c not in df.columns:
                raise ValueError(f"{ds}/{sp}.csv: missing column '{c}'")
        for c in (COL_SRC_SPLIT, COL_SRC_ROW):
            if c in df.columns:
                raise ValueError(f"{ds}/{sp}.csv already has column '{c}'")
        if len(df) == 0:
            raise ValueError(f"{ds}/{sp}.csv is empty")
        dfs[sp] = df
    if list(dfs["train"].columns) != list(dfs["test"].columns):
        raise ValueError(f"{ds}: train/test column sets or order differ")
    pooled = pd.concat([dfs["train"], dfs["test"]], ignore_index=True)
    if (pooled[config.SMILES_COL].str.strip() == "").any():
        raise ValueError(f"{ds}: empty SMILES present")
    y = pd.to_numeric(pooled[config.LABEL_COL], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(y).all():
        raise ValueError(f"{ds}: missing/non-finite labels present")
    n_tr, n_te = len(dfs["train"]), len(dfs["test"])
    tasks = {config.detect_task_type(set(np.unique(y[sl]).tolist()))
             for sl in (slice(0, n_tr), slice(n_tr, None))}
    if len(tasks) != 1:
        raise ValueError(f"{ds}: task type differs between original train and test")
    return pooled, y, n_tr, n_te, tasks.pop()


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


# ──────────────────────────────────────────────────────────────────────────────
# CACHE SLICING
# ──────────────────────────────────────────────────────────────────────────────

def load_cache_checked(path: Path, n_csv: int):
    import torch
    c = torch.load(path, map_location="cpu", weights_only=True)
    if set(c.keys()) != {"embeddings", "valid_indices", "n_total"}:
        raise ValueError(f"cache schema drift at {path}: {sorted(c.keys())}")
    emb = c["embeddings"]
    vi = [int(v) for v in c["valid_indices"]]
    if emb.dtype != torch.float32 or emb.ndim != 2:
        raise ValueError(f"{path}: embeddings must be 2-D float32; got {emb.dtype} {tuple(emb.shape)}")
    if emb.shape[0] != len(vi):
        raise ValueError(f"{path}: {emb.shape[0]} rows vs {len(vi)} valid_indices")
    if int(c["n_total"]) != n_csv:
        raise ValueError(f"{path}: n_total={int(c['n_total'])} != CSV rows {n_csv}")
    if vi and (vi[0] < 0 or vi[-1] >= n_csv or any(b <= a for a, b in zip(vi, vi[1:]))):
        raise ValueError(f"{path}: valid_indices not strictly ascending within [0,{n_csv})")
    return emb, vi


def slice_source(ds: str, key: str, cache_dir: Path, out_cache: Path, n_tr: int, n_te: int,
                 parts: dict, y: np.ndarray, overwrite: bool) -> dict:
    """Slice one source's train/test caches into the new partitions, save, verify.
    parts = {'train': ascending pooled idx array, 'test': ...}. Returns cache_qa dict
    (incl. 'pooled_valid' set for dataset-level checks, removed before writing CSV)."""
    import torch
    etr, vtr = load_cache_checked(cache_path(cache_dir, ds, key, "train"), n_tr)
    ete, vte = load_cache_checked(cache_path(cache_dir, ds, key, "test"), n_te)
    if etr.shape[1] != ete.shape[1]:
        raise ValueError(f"{ds}/{key}: train/test embedding dim differ")
    pooled_emb = torch.cat([etr, ete], dim=0)
    pooled_valid = np.asarray(list(vtr) + [n_tr + v for v in vte], dtype=np.int64)
    row = {"dataset": ds, "source": key, "dim": int(pooled_emb.shape[1])}

    for sp in SPLITS:
        rows = parts[sp]
        gather, new_valid = build_row_map(vtr, vte, n_tr, rows)
        if not gather:
            raise ValueError(f"{ds}/{key}/{sp}: no valid rows after slicing")
        new_emb = pooled_emb[torch.as_tensor(gather, dtype=torch.long)].contiguous()
        out = cache_path(out_cache, ds, key, sp)
        if out.exists() and not overwrite:
            raise FileExistsError(f"{out} exists (use --overwrite)")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.parent / (out.name + ".tmp")
        torch.save({"embeddings": new_emb, "valid_indices": [int(v) for v in new_valid],
                    "n_total": int(len(rows))}, tmp)
        os.replace(tmp, out)

        # ---- independent verification: reload; searchsorted lookup (not the dict path) ----
        c = torch.load(out, map_location="cpu", weights_only=True)
        if set(c.keys()) != {"embeddings", "valid_indices", "n_total"}:
            raise AssertionError(f"{out}: schema")
        nv = np.asarray(c["valid_indices"], dtype=np.int64)
        if int(c["n_total"]) != len(rows) or c["embeddings"].dtype != torch.float32 \
                or c["embeddings"].shape[0] != nv.size or any(type(v) is not int for v in c["valid_indices"]):
            raise AssertionError(f"{out}: header/dtype/type check failed")
        raw = rows[nv]
        pos = np.searchsorted(pooled_valid, raw)
        if not (pos < pooled_valid.size).all() or not (pooled_valid[pos] == raw).all():
            raise AssertionError(f"{out}: kept row not valid in source")
        if not np.array_equal(np.intersect1d(pooled_valid, rows), raw):
            raise AssertionError(f"{out}: kept rows != valid rows of partition")
        if not torch.equal(c["embeddings"], pooled_emb[torch.as_tensor(pos, dtype=torch.long)]):
            raise AssertionError(f"{out}: embeddings differ from originals")

        yv = y[raw]
        row[f"n_total_{sp}"] = int(len(rows))
        row[f"n_valid_{sp}"] = int(nv.size)
        row[f"pos_valid_{sp}"] = int((yv == 1).sum())
        row[f"neg_valid_{sp}"] = int((yv == 0).sum())
        row["verified"] = True
    row["_pooled_valid"] = pooled_valid
    return row


# ──────────────────────────────────────────────────────────────────────────────
# PER-DATASET
# ──────────────────────────────────────────────────────────────────────────────

def process_dataset(ds: str, sources: list, args, scaffold_fn=compute_scaffolds) -> tuple:
    data_dir, cache_dir = Path(args.data_dir), Path(args.cache_dir)
    out_data, out_cache = Path(args.out_data_dir), Path(args.out_cache_dir)
    pooled, y, n_tr, n_te, task = load_pooled(data_dir, ds)
    n = len(pooled)

    scaf, status = scaffold_fn(pooled[config.SMILES_COL].tolist())
    n_unparse = status.count("unparseable")
    n_scaf_err = status.count("scaffold_error")
    unparse_set = {i for i, s in enumerate(status) if s == "unparseable"}   # ECFP-drop check (D7)
    is_test, info = scaffold_split(scaf, n_te, dataset_rng(args.seed, ds))
    test_rows = np.flatnonzero(is_test).astype(np.int64)
    train_rows = np.flatnonzero(~is_test).astype(np.int64)
    if test_rows.size == 0 or train_rows.size == 0:
        raise ValueError(f"{ds}: empty partition (train={train_rows.size}, test={test_rows.size})")

    # ---- invariants ----
    sc_tr = {scaf[i] for i in train_rows if scaf[i] is not None}
    sc_te = {scaf[i] for i in test_rows if scaf[i] is not None}
    overlap = len(sc_tr & sc_te)
    if overlap != 0:
        raise AssertionError(f"{ds}: scaffold overlap {overlap}")
    if any(scaf[i] is None for i in test_rows):
        raise AssertionError(f"{ds}: unparseable row in test")
    if train_rows.size + test_rows.size != n or np.intersect1d(train_rows, test_rows).size:
        raise AssertionError(f"{ds}: partition is not an exact cover")

    is_clf = task == "classification"
    orig_te_y = y[n_tr:]
    srow = {
        "dataset": ds, "category": config.category_for(ds), "task_type": task,
        "n_pooled": n, "n_train_orig": n_tr, "n_test_orig": n_te,
        "n_train_new": int(train_rows.size), "n_test_new": int(test_rows.size),
        "test_target": n_te, "test_fill": round(test_rows.size / n_te, 4),
        "n_scaffolds": info["n_groups"], "n_scaffolds_train": len(sc_tr),
        "n_scaffolds_test": len(sc_te), "scaffold_overlap": overlap,
        "n_big_groups": info["n_big_groups"], "n_big_rows": info["n_big_rows"],
        "largest_group": info["largest_group"],
        "n_acyclic": sum(1 for s in scaf if s == ""),
        "n_unparseable": n_unparse, "n_scaffold_error": n_scaf_err,
        "pos_rate_test_orig": float((orig_te_y == 1).mean()) if is_clf else float("nan"),
        "pos_rate_test_new": float((y[test_rows] == 1).mean()) if is_clf else float("nan"),
        "pos_rate_train_new": float((y[train_rows] == 1).mean()) if is_clf else float("nan"),
    }
    flags = []
    if n_unparse + n_scaf_err:
        flags.append("UNPARSEABLE_PRESENT")
    if srow["test_fill"] < TEST_FILL_FLAG_THRESHOLD:
        flags.append("TEST_FILL_LT_0.9")

    if args.dry_run:
        srow["flags"] = ";".join(flags)
        return srow, []

    # ---- write CSVs ----
    for sp in SPLITS:
        for p in (csv_path(out_data, ds, sp),):
            if p.exists() and not args.overwrite:
                raise FileExistsError(f"{p} exists (use --overwrite)")
    src_split = np.where(np.arange(n) < n_tr, "train", "test")
    src_row = np.where(np.arange(n) < n_tr, np.arange(n), np.arange(n) - n_tr)
    full = pooled.copy()
    full[COL_SRC_SPLIT] = src_split
    full[COL_SRC_ROW] = src_row.astype(str)
    parts = {"train": train_rows, "test": test_rows}
    for sp in SPLITS:
        out = csv_path(out_data, ds, sp)
        write_csv_atomic(full.iloc[parts[sp]], out)
        back = read_verbatim(out)
        if not back.equals(full.iloc[parts[sp]].reset_index(drop=True)):
            raise AssertionError(f"{out}: CSV read-back differs")

    # ---- slice caches ----
    cache_rows = []
    for key in sources:
        cr = slice_source(ds, key, cache_dir, out_cache, n_tr, n_te, parts, y, args.overwrite)
        pv = cr.pop("_pooled_valid")
        if key == config.ECFP_KEY:
            ecfp_dropped = set(range(n)) - set(pv.tolist())
            cr["ecfp_dropped_equals_unparseable"] = (ecfp_dropped == unparse_set)
            if not cr["ecfp_dropped_equals_unparseable"]:
                flags.append("ECFP_DROP_MISMATCH")
        cache_rows.append(cr)

    # ---- dataset-level eligibility flags (min over sources, engine's own conditions) ----
    min_tr = min(r["n_valid_train"] for r in cache_rows)
    srow["min_valid_train"] = min_tr
    srow["min_valid_test"] = min(r["n_valid_test"] for r in cache_rows)
    if min_tr < max(config.K_SWEEP_PRIMARY):
        flags.append("K_INELIGIBLE")
    if is_clf:
        min_cls_tr = min(min(r["pos_valid_train"], r["neg_valid_train"]) for r in cache_rows)
        min_cls_te = min(min(r["pos_valid_test"], r["neg_valid_test"]) for r in cache_rows)
        srow["min_class_valid_train"], srow["min_class_valid_test"] = min_cls_tr, min_cls_te
        if min_cls_tr == 0:
            flags.append("CLASS_MISSING_TRAIN")
        if min_cls_te == 0:
            flags.append("CLASS_MISSING_TEST")
        if min_cls_tr < math.ceil(max(config.SHOT_SWEEP_CLASSIFICATION) / 2):
            flags.append("SHOT_INELIGIBLE")
    else:
        srow["min_class_valid_train"] = srow["min_class_valid_test"] = float("nan")
        if min_tr < max(config.SHOT_SWEEP_REGRESSION):
            flags.append("SHOT_INELIGIBLE")
    srow["flags"] = ";".join(flags)
    return srow, cache_rows


# ──────────────────────────────────────────────────────────────────────────────
# DRIVER
# ──────────────────────────────────────────────────────────────────────────────

def preflight(datasets, sources, args) -> list:
    missing = []
    for d in datasets:
        for sp in SPLITS:
            p = csv_path(args.data_dir, d, sp)
            if not p.exists():
                missing.append(str(p))
        if args.dry_run:
            continue
        for k in sources:
            for sp in SPLITS:
                p = cache_path(args.cache_dir, d, k, sp)
                if not p.exists():
                    missing.append(str(p))
    return missing


def run(args) -> int:
    datasets = list(args.datasets) if args.datasets else sorted(config.DATASET_CATEGORY)
    unknown = [d for d in datasets if d not in config.DATASET_CATEGORY]
    if unknown:
        raise SystemExit(f"Datasets not in config.DATASET_CATEGORY: {unknown}")
    sources = [normalize_source_key(s) for s in args.sources] if args.sources else source_keys_default()

    for a, b in ((args.data_dir, args.out_data_dir), (args.cache_dir, args.out_cache_dir)):
        if Path(a).resolve() == Path(b).resolve():
            raise SystemExit(f"output dir equals input dir: {a}")

    missing = preflight(datasets, sources, args)
    if missing:
        print(f"[preflight] {len(missing)} missing input file(s); nothing written. First 20:")
        for m in missing[:20]:
            print("   MISSING", m)
        return 1
    print(f"[plan] datasets={len(datasets)} sources={len(sources)} seed={args.seed} "
          f"dry_run={args.dry_run} out={args.out_data_dir}, {args.out_cache_dir}")

    split_rows, cache_rows, errors = [], [], []
    for i, d in enumerate(datasets, 1):
        try:
            s, c = process_dataset(d, sources, args)
            split_rows.append(s); cache_rows += c
            print(f"[{i}/{len(datasets)}] {d}: train={s['n_train_new']} test={s['n_test_new']} "
                  f"fill={s['test_fill']} unparseable={s['n_unparseable']} "
                  f"scaffold_error={s['n_scaffold_error']} flags={s['flags'] or '-'}")
        except Exception:
            errors.append({"dataset": d, "error": traceback.format_exc()})
            print(f"[{i}/{len(datasets)}] {d}: FAILED\n{errors[-1]['error']}")

    if not args.dry_run:
        mdir = Path(args.out_data_dir) / "_manifest"
        mdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(split_rows).to_csv(mdir / "split_qa.csv", index=False)
        pd.DataFrame(cache_rows).to_csv(mdir / "cache_qa.csv", index=False)
        try:
            import rdkit, torch
            vers = {"rdkit": rdkit.__version__, "torch": torch.__version__}
        except Exception:
            vers = {}
        vers.update(python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__)
        with open(mdir / "split_manifest.json", "w") as f:
            json.dump({"args": vars(args), "versions": vers, "datasets": datasets,
                       "sources": sources, "n_ok": len(split_rows), "n_failed": len(errors),
                       "flagged": {r["dataset"]: r["flags"] for r in split_rows if r["flags"]},
                       "errors": errors}, f, indent=2, default=str)
        print(f"[done] QA + manifest in {mdir}")
    n_flag = sum(1 for r in split_rows if r["flags"])
    print(f"[summary] ok={len(split_rows)} failed={len(errors)} flagged={n_flag}")
    return 0 if not errors else 1


# ──────────────────────────────────────────────────────────────────────────────
# SELF-TEST
# ──────────────────────────────────────────────────────────────────────────────

def _test_pure(fails: list) -> None:
    # scaffold_split invariants
    rng = np.random.default_rng(1)
    scaf = [f"S{rng.integers(0, 40)}" for _ in range(300)] + [None] * 5 + [""] * 12
    scaf += ["BIG"] * 80
    target = 60
    t1, i1 = scaffold_split(scaf, target, dataset_rng(0, "x"))
    t2, _ = scaffold_split(scaf, target, dataset_rng(0, "x"))
    t3, _ = scaffold_split(scaf, target, dataset_rng(1, "x"))
    if not np.array_equal(t1, t2): fails.append("split not deterministic")
    if np.array_equal(t1, t3): fails.append("seed has no effect")
    if t1.sum() > target: fails.append("test exceeds target")
    tr_s = {scaf[i] for i in np.flatnonzero(~t1) if scaf[i] is not None}
    te_s = {scaf[i] for i in np.flatnonzero(t1) if scaf[i] is not None}
    if tr_s & te_s: fails.append("scaffold overlap")
    if "BIG" in te_s: fails.append("big group in test")
    if any(t1[i] for i, s in enumerate(scaf) if s is None): fails.append("unparseable in test")
    if i1["n_big_groups"] < 1: fails.append("big group not detected")
    # permutation invariance of the split w.r.t. row order
    perm = rng.permutation(len(scaf))
    tp, _ = scaffold_split([scaf[p] for p in perm], target, dataset_rng(0, "x"))
    if {scaf[p] for p, f in zip(perm, tp) if f} != te_s: fails.append("split depends on row order")
    # singleton scaffolds: test fills exactly to target
    ts, _ = scaffold_split([f"u{i}" for i in range(100)], 11, dataset_rng(0, "y"))
    if ts.sum() != 11: fails.append("singleton fill != target")

    # build_row_map vs brute force
    n_tr = 20
    vtr = sorted(rng.choice(n_tr, 17, replace=False).tolist())
    vte = sorted(rng.choice(10, 8, replace=False).tolist())
    rows = np.sort(rng.choice(30, 12, replace=False)).astype(np.int64)
    g, nv = build_row_map(vtr, vte, n_tr, rows)
    pooled_valid = vtr + [n_tr + v for v in vte]
    exp = [(pooled_valid.index(p), j) for j, p in enumerate(rows.tolist()) if p in pooled_valid]
    if [(a, b) for a, b in zip(g, nv)] != exp: fails.append("build_row_map mismatch")
    if nv != sorted(nv) or any(type(v) is not int for v in nv): fails.append("new_valid not ascending ints")


def _test_rdkit(fails: list, notes: list) -> bool:
    try:
        import rdkit  # noqa: F401
    except Exception:
        notes.append("SKIPPED rdkit tests (rdkit not installed)")
        return False
    sc, st = compute_scaffolds(["c1ccccc1", "Cc1ccccc1", "CCO", "CC(=O)Oc1ccccc1C(=O)O",
                                "not_a_smiles", "c1ccccc1CCc1ccncc1"])
    if sc[:4] != ["c1ccccc1", "c1ccccc1", "", "c1ccccc1"]: fails.append(f"scaffold values {sc[:4]}")
    if sc[4] is not None or st[4] != "unparseable": fails.append("unparseable not detected")
    if sc[5] != "c1ccc(CCc2ccncc2)cc1": fails.append(f"linked scaffold {sc[5]}")
    return True


def _test_e2e(fails: list, notes: list) -> None:
    try:
        import rdkit, torch  # noqa: F401
    except Exception:
        notes.append("SKIPPED end-to-end test (rdkit and/or torch not installed)")
        return
    import torch
    rng = np.random.default_rng(0)
    pool = ["c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "c1ccncc1", "Cc1ccncc1", "c1ccc2ccccc2c1",
            "Cc1ccc2ccccc2c1", "C1CCCCC1", "CC1CCCCC1", "c1ccsc1", "Cc1ccsc1", "c1ccoc1",
            "CCO", "CCN", "CC(=O)O", "CCCC", "c1ccc(-c2ccccc2)cc1", "c1ccc(Cc2ccccc2)cc1",
            "C1CCNCC1", "CC1CCNCC1", "c1cnccn1", "Cc1cnccn1", "C1COCCO1", "CC1COCCO1"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        din, cin = tmp / "data", tmp / "cache"
        srcs = [config.ECFP_KEY, source_keys_default()[0]]
        specs = {"toy_clf": "clf", "toy_reg": "reg"}
        for ds, kind in specs.items():
            smi = {}
            for sp, n in (("train", 70), ("test", 10)):
                s = [pool[i] for i in rng.integers(0, len(pool), n)]
                if sp == "train": s[3] = "not_a_smiles"
                lab = (rng.integers(0, 2, n).astype(str) if kind == "clf"
                       else np.round(rng.normal(size=n), 4).astype(str))
                smi[sp] = pd.DataFrame({config.SMILES_COL: s, config.LABEL_COL: lab,
                                        "extra": [f"e{i}" for i in range(n)]})
                (din / ds).mkdir(parents=True, exist_ok=True)
                smi[sp].to_csv(csv_path(din, ds, sp), index=False)
            n_pool_tr = 70
            for k in srcs:
                for sp, n in (("train", 70), ("test", 10)):
                    off = 0 if sp == "train" else n_pool_tr
                    drop = {3} if (sp == "train" and k == config.ECFP_KEY) else set()
                    if k != config.ECFP_KEY and sp == "test":
                        drop = {5}                                    # a neural-only drop
                    valid = [i for i in range(n) if i not in drop]
                    # embedding col0 encodes the pooled row id -> traceable
                    emb = torch.zeros(len(valid), 4)
                    emb[:, 0] = torch.tensor([off + i for i in valid], dtype=torch.float32)
                    emb[:, 1:] = torch.randn(len(valid), 3)
                    p = cache_path(cin, ds, k, sp); p.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"embeddings": emb, "valid_indices": valid, "n_total": n}, p)
        ns = argparse.Namespace(data_dir=str(din), cache_dir=str(cin), out_data_dir=str(tmp / "od"),
                                out_cache_dir=str(tmp / "oc"), seed=0, overwrite=False, dry_run=False)
        for ds in specs:
            try:
                srow, crows = process_dataset(ds, srcs, ns)
            except Exception:
                fails.append(f"e2e {ds} raised:\n{traceback.format_exc()}"); continue
            if srow["scaffold_overlap"] != 0: fails.append(f"{ds}: overlap")
            if srow["n_unparseable"] != 1: fails.append(f"{ds}: unparseable count {srow['n_unparseable']}")
            if "ECFP_DROP_MISMATCH" in srow["flags"]: fails.append(f"{ds}: ECFP drop check")
            # traceability: embedding id == pooled id derived from src columns
            for sp in SPLITS:
                df = pd.read_csv(csv_path(ns.out_data_dir, ds, sp), dtype=str, keep_default_na=False)
                if "extra" not in df.columns or COL_SRC_ROW not in df.columns: fails.append("columns lost")
                pooled_id = np.where(df[COL_SRC_SPLIT] == "train", df[COL_SRC_ROW].astype(int),
                                     70 + df[COL_SRC_ROW].astype(int))
                for k in srcs:
                    c = torch.load(cache_path(ns.out_cache_dir, ds, k, sp), weights_only=True)
                    got = c["embeddings"][:, 0].long().numpy()
                    exp = pooled_id[np.asarray(c["valid_indices"])]
                    if not np.array_equal(got, exp): fails.append(f"{ds}/{k}/{sp}: id trace mismatch")
            # per-source drop preserved: neural source keeps the unparseable row, ECFP does not
            by = {r["source"]: r for r in crows}
            if by[source_keys_default()[0]]["n_valid_train"] + by[source_keys_default()[0]]["n_valid_test"] \
                    != 80 - 1:
                fails.append(f"{ds}: neural valid total != 79")
            if by[config.ECFP_KEY]["n_valid_train"] + by[config.ECFP_KEY]["n_valid_test"] != 79:
                fails.append(f"{ds}: ECFP valid total != 79")
        try:
            process_dataset("toy_clf", srcs, ns)
            fails.append("overwrite protection did not fire")
        except FileExistsError:
            pass


def self_test() -> None:
    fails, notes = [], []
    _test_pure(fails)
    _test_rdkit(fails, notes)
    _test_e2e(fails, notes)
    for n in notes:
        print("[self_test]", n)
    if fails:
        print("SELF-TEST FAILED:")
        for f in fails:
            print("  ", f)
        sys.exit(1)
    print("SELF-TEST PASSED" + (" (partial: see SKIPPED notes above)" if notes else ""))


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bemis–Murcko scaffold re-split (new data + cache trees).")
    p.add_argument("--data_dir", default=str(config.DATA_DIR))
    p.add_argument("--cache_dir", default=str(config.EMBEDDINGS_CACHE_DIR))
    p.add_argument("--out_data_dir", default=DEFAULT_OUT_DATA)
    p.add_argument("--out_cache_dir", default=DEFAULT_OUT_CACHE)
    p.add_argument("--datasets", nargs="+", default=None, help="Subset (default: all 73 in config).")
    p.add_argument("--sources", nargs="+", default=None, help="Subset (default: 10 models + ECFP).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry_run", action="store_true",
                   help="Preflight CSVs + compute splits + print QA; writes nothing, needs no torch.")
    p.add_argument("--self_test", action="store_true")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    if args.self_test:
        self_test()
        return
    sys.exit(run(args))


if __name__ == "__main__":
    main()