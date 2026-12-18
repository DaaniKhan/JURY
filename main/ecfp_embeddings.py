"""
ecfp_embeddings.py — Phase 1: ECFP fingerprint as a cached embedding source.

Writes RDKit Morgan (ECFP) fingerprints for every train+test molecule of every
dataset into the *exact* neural-cache schema, so the ECFP source flows through all
four probes unchanged as the 12th source (10 LMs + ECFP + RANDOM).

Cache schema (byte-for-byte identical to the neural extractor; see
extract_embeddings.py, extract_and_cache_split):

    embeddings_cache/{dataset}/ECFP/{split}.pt
        {
          'embeddings':   torch.Tensor (N_valid, ECFP_N_BITS) float32,
          'valid_indices': list[int]   # ascending raw-CSV row indices kept
          'n_total':       int          # total rows in the split CSV (pre-drop)
        }

Coordinate-system contract (verified against the consumer, probe_engine.load_split):
  * Row order and n_total come from MolecularDataset — the *same* loader the neural
    extractor used — so ECFP indexes the identical raw rows of the identical
    'smiles_standarized' column. We reuse MolecularDataset rather than re-reading the
    CSV so there is a single source of truth for row order.
  * 'valid_indices' index into that raw row order; downstream (probe_engine.load_split)
    selects each source's labels at those row indices (positional alignment).
  * ECFP validity = RDKit can parse the SMILES and build a fingerprint. The splits
    perform NO RDKit sanitization, so ECFP's dropped rows need not (and generally
    will not) match any neural model's dropped rows — each source carries its own
    valid_indices and is realigned independently. This is correct by design.

Critical runtime invariants (each empirically verified before shipping):
  * AsNumPy fingerprints are uint8 {0,1}; we cast to float32 (matches neural dtype,
    feeds z-score / cosine identically).
  * 'valid_indices' / 'n_total' MUST be plain Python int. numpy ints make
    torch.load(weights_only=True) raise UnpicklingError, which would break every
    downstream cache load. The writer int()-casts and a post-save reload asserts it.
  * Where a sibling neural cache already exists for the same {dataset}/{split}, its
    n_total MUST equal ECFP's n_total — a live guard against column/row-order drift.

RANDOM is NOT produced here: it is an eval-time chance-floor injected in Phase 4.

Usage (run once over all 73 datasets; CPU-only, fast):
    python ecfp_embeddings.py --data_dir ./data
    python ecfp_embeddings.py --data_dir ./data --skip_existing
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import rdFingerprintGenerator

import config

# Reuse the exact dataset loader the neural extractor used — single source of truth
# for row order, the 'smiles_standarized' column, and n_total. No import-time side
# effects (no downloads / no GPU); MODEL_LOADERS is only a class-reference table.
from embedding_utils import MolecularDataset

# RDKit prints parse errors to stderr per bad SMILES; across ~146 splits that would
# bury the QA output. We silence RDKit's own logger and instead record every drop
# (with its reason) ourselves in the summary artifact below.
RDLogger.DisableLog("rdApp.*")

SPLITS = ["train", "test"]  # train+test only — val carries no probe (locked decision)
SUMMARY_PATH = Path("ecfp_extraction_summary.csv")


# ──────────────────────────────────────────────────────────────────────────────
# Fingerprint backend
# ──────────────────────────────────────────────────────────────────────────────

def _build_fingerprint_fn():
    """
    Return fp(mol)->np.ndarray(ECFP_N_BITS,) float32 using the non-deprecated Morgan
    generator. Falls back to the legacy bit-vect call on older RDKit; the two were
    verified to produce bit-identical fingerprints for the same (radius, nBits).
    """
    radius = config.ECFP_RADIUS
    n_bits = config.ECFP_N_BITS

    if hasattr(rdFingerprintGenerator, "GetMorganGenerator"):
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)

        def fp(mol):
            return gen.GetFingerprintAsNumPy(mol).astype(np.float32, copy=False)

        return fp, "rdFingerprintGenerator.GetMorganGenerator"

    # Legacy fallback (RDKit < 2022.09): bit-identical to the generator.
    from rdkit.Chem import AllChem
    from rdkit import DataStructs

    def fp(mol):
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(bv, arr)
        return arr

    return fp, "AllChem.GetMorganFingerprintAsBitVect (legacy)"


# ──────────────────────────────────────────────────────────────────────────────
# Core: SMILES list -> (embeddings, valid_indices, drops)
# ──────────────────────────────────────────────────────────────────────────────

def compute_fingerprints(sequences, fp_fn):
    """
    Iterate sequences in raw row order. For each parseable SMILES append its
    fingerprint and 0-based row index (kept parallel and ascending). A row is dropped
    only if the SMILES is not a non-empty string, fails to parse (MolFromSmiles is
    None), or fingerprint construction raises.

    Returns
        emb           : np.ndarray (N_valid, ECFP_N_BITS) float32
        valid_indices : list[int]  (ascending, parallel to emb rows)
        drops         : list[(row_index:int, smiles:str, reason:str)]
    """
    n_bits = config.ECFP_N_BITS
    rows = []
    valid_indices = []
    drops = []

    for i, smi in enumerate(sequences):
        if not isinstance(smi, str) or smi.strip() == "":
            drops.append((i, "" if smi is None else str(smi), "empty_or_nonstring"))
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
        except Exception as e:  # defensive: MolFromSmiles is robust but never trust input
            drops.append((i, smi, f"parse_exception:{type(e).__name__}"))
            continue
        if mol is None:
            drops.append((i, smi, "unparseable"))
            continue
        try:
            vec = fp_fn(mol)
        except Exception as e:
            drops.append((i, smi, f"fp_exception:{type(e).__name__}"))
            continue
        rows.append(vec)
        valid_indices.append(int(i))  # plain python int — weights_only requirement

    if rows:
        emb = np.ascontiguousarray(np.vstack(rows), dtype=np.float32)
    else:
        emb = np.zeros((0, n_bits), dtype=np.float32)
    return emb, valid_indices, drops


# ──────────────────────────────────────────────────────────────────────────────
# QA assertions
# ──────────────────────────────────────────────────────────────────────────────

def _assert_cell_valid(emb, valid_indices, n_total):
    """Structural invariants before writing — fail loud rather than cache garbage."""
    n_bits = config.ECFP_N_BITS
    assert emb.dtype == np.float32, f"dtype {emb.dtype} != float32"
    assert emb.ndim == 2 and emb.shape[1] == n_bits, f"shape {emb.shape} != (*, {n_bits})"
    assert emb.shape[0] == len(valid_indices), "rows != len(valid_indices)"
    if emb.size:
        assert np.isin(emb, (0.0, 1.0)).all(), "fingerprint contains non-{0,1} values"
    # strictly ascending & unique, all within [0, n_total)
    assert all(b > a for a, b in zip(valid_indices, valid_indices[1:])), "valid_indices not strictly ascending"
    if valid_indices:
        assert valid_indices[0] >= 0 and valid_indices[-1] < n_total, "valid_indices out of [0, n_total)"


def _find_sibling_neural_n_total(cache_dir, dataset, split):
    """
    If any non-ECFP source already has a cache for this {dataset}/{split}, return
    (source_key, n_total) for the first found, to cross-check n_total. Returns None
    if no sibling cache exists. Loads with weights_only=True (same path downstream uses).
    """
    ds_dir = cache_dir / dataset
    if not ds_dir.is_dir():
        return None
    for src_dir in sorted(ds_dir.iterdir()):
        if not src_dir.is_dir() or src_dir.name == config.ECFP_KEY:
            continue
        cache_file = src_dir / f"{split}.pt"
        if cache_file.exists():
            cached = torch.load(cache_file, map_location="cpu", weights_only=True)
            return src_dir.name, int(cached["n_total"])
    return None


def _post_save_verify(cache_path, emb, valid_indices, n_total):
    """
    Reload exactly as the downstream consumer will (weights_only=True) and assert the
    artifact matches. This is the real guarantee — it catches the numpy-int pitfall and
    any serialization drift at runtime, not after a multi-hour pipeline.
    """
    cached = torch.load(cache_path, map_location="cpu", weights_only=True)
    assert set(cached.keys()) == {"embeddings", "valid_indices", "n_total"}, "key set drift"
    assert isinstance(cached["n_total"], int), "n_total is not a python int"
    assert all(isinstance(i, int) for i in cached["valid_indices"]), "valid_indices not python ints"
    assert cached["n_total"] == n_total
    assert cached["valid_indices"] == valid_indices
    assert cached["embeddings"].dtype == torch.float32
    assert tuple(cached["embeddings"].shape) == (len(valid_indices), config.ECFP_N_BITS)
    # exact value round-trip
    assert torch.equal(cached["embeddings"], torch.from_numpy(emb)), "embeddings round-trip mismatch"


# ──────────────────────────────────────────────────────────────────────────────
# Per-split driver
# ──────────────────────────────────────────────────────────────────────────────

def process_split(dataset, split, data_dir, cache_dir, fp_fn, skip_existing):
    """
    Build + cache one {dataset}/{split} ECFP source. Returns a summary dict.
    Status is one of: skip | ok | error.
    """
    cache_path = cache_dir / dataset / config.ECFP_KEY / f"{split}.pt"

    if skip_existing and cache_path.exists():
        return {"dataset": dataset, "split": split, "status": "skip",
                "n_total": "", "n_valid": "", "n_dropped": "",
                "neural_check": "", "dropped_indices": ""}

    # Load via the exact same loader the neural extractor used.
    ds = MolecularDataset(str(data_dir / dataset), split=split)
    sequences = ds.get_sequences()
    n_total = int(len(sequences))  # == len(df); python int

    emb, valid_indices, drops = compute_fingerprints(sequences, fp_fn)

    # Mirror the neural extractor: do not write a 0-valid cache; flag as error.
    if emb.shape[0] == 0:
        return {"dataset": dataset, "split": split, "status": "error",
                "n_total": n_total, "n_valid": 0, "n_dropped": len(drops),
                "neural_check": "", "dropped_indices": ";".join(str(d[0]) for d in drops)}

    _assert_cell_valid(emb, valid_indices, n_total)

    # Live cross-source consistency: n_total must match any existing neural cache.
    sibling = _find_sibling_neural_n_total(cache_dir, dataset, split)
    if sibling is not None:
        src_key, neural_n = sibling
        if neural_n != n_total:
            raise AssertionError(
                f"n_total drift {dataset}/{split}: ECFP={n_total} vs {src_key}={neural_n}. "
                f"Row order / column mismatch — refusing to write."
            )
        neural_check = f"{src_key}:{neural_n}"
    else:
        neural_check = "none_present"

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embeddings": torch.from_numpy(emb),       # (N_valid, n_bits) float32
            "valid_indices": valid_indices,            # list[python int]
            "n_total": n_total,                        # python int
        },
        cache_path,
    )
    _post_save_verify(cache_path, emb, valid_indices, n_total)

    return {"dataset": dataset, "split": split, "status": "ok",
            "n_total": n_total, "n_valid": int(emb.shape[0]), "n_dropped": len(drops),
            "neural_check": neural_check,
            "dropped_indices": ";".join(str(d[0]) for d in drops)}


# ──────────────────────────────────────────────────────────────────────────────
# Discovery + main
# ──────────────────────────────────────────────────────────────────────────────

def discover_datasets(data_dir):
    """Dataset subdirs that have BOTH train.csv and test.csv (matches the neural extractor)."""
    out = []
    for entry in sorted(data_dir.iterdir()):
        if entry.is_dir() and (entry / "train.csv").exists() and (entry / "test.csv").exists():
            out.append(entry.name)
    return out


def main():
    ap = argparse.ArgumentParser(description="Phase 1: cache ECFP fingerprints as the 12th source.")
    ap.add_argument("--data_dir", default=str(config.DATA_DIR), help="Root dir of dataset subfolders.")
    ap.add_argument("--cache_dir", default=str(config.EMBEDDINGS_CACHE_DIR), help="embeddings_cache root.")
    ap.add_argument("--skip_existing", action="store_true", help="Skip a cell if its .pt already exists.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")

    fp_fn, backend = _build_fingerprint_fn()
    datasets = discover_datasets(data_dir)

    print("=" * 80)
    print(f"ECFP source | radius={config.ECFP_RADIUS} nBits={config.ECFP_N_BITS} | backend={backend}")
    print(f"{len(datasets)} datasets × {len(SPLITS)} splits -> {cache_dir}/{{dataset}}/{config.ECFP_KEY}/")
    print("=" * 80)

    summary = []
    counts = {"ok": 0, "skip": 0, "error": 0}

    for dataset in tqdm(datasets, desc="datasets"):
        for split in SPLITS:
            try:
                row = process_split(dataset, split, data_dir, cache_dir, fp_fn, args.skip_existing)
            except FileNotFoundError:
                # split CSV absent for this dataset — skip silently (matches neural extractor)
                continue
            summary.append(row)
            counts[row["status"]] += 1
            if row["status"] == "ok":
                tqdm.write(f"  [OK]   {dataset}/{split}: {row['n_valid']}/{row['n_total']} "
                           f"valid ({row['n_dropped']} dropped) | n_total check: {row['neural_check']}")
            elif row["status"] == "error":
                tqdm.write(f"  [ERR]  {dataset}/{split}: 0 valid fingerprints — cache NOT written")

    # Reproducibility / QA artifact (drops disclosed for Methods).
    with open(SUMMARY_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "split", "status", "n_total",
                                          "n_valid", "n_dropped", "neural_check", "dropped_indices"])
        w.writeheader()
        w.writerows(summary)

    print("\n" + "=" * 80)
    print(f"DONE | ok={counts['ok']} skipped={counts['skip']} error={counts['error']}")
    print(f"Summary written: {SUMMARY_PATH.resolve()}")
    if counts["error"]:
        print("WARNING: some cells had 0 valid fingerprints (see summary).")
        sys.exit(1)


if __name__ == "__main__":
    main()