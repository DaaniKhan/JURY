"""
Pre-extract and cache all embeddings for molecular datasets.

This script extracts embeddings for all datasets × all models × all splits (train, test)
and saves them to disk. Run this ONCE before running kmeans/fewshot experiments to avoid
race conditions and enable fast parallel execution.

Saves to:
  embeddings_cache/{dataset_name}/{model_safe}/train.pt
  embeddings_cache/{dataset_name}/{model_safe}/test.pt

Usage:
  python extract_embeddings.py --data_dir ./data --device cuda

  python extract_embeddings.py --data_dir ./data --device cuda --skip_existing
"""

import argparse
import sys
from pathlib import Path
from tqdm import tqdm

try:
    from embedding_utils import (
        load_model_and_tokenizer,
        extract_embedding,
        MolecularDataset,
    )
    import torch
except ImportError as e:
    print(f"Error: Could not import from embedding_utils.py. Make sure it's in the same directory.")
    print(f"Import error: {e}")
    sys.exit(1)

# ========================
# Configuration
# ========================
MODELS = [
    "ibm-research/MoLFormer-XL-both-10pct",
    "DeepChem/ChemBERTa-77M-MLM",
    "ibm-research/GP-MoLFormer-Uniq",
    "jonghyunlee/MolGPT_pretrained-by-ZINC15",
    "sagawa/ZINC-t5-v2",
    "UdS-LSV/smole-bart",
    "unikei/bert-base-smiles",
    "jonghyunlee/ChemBERT_ChEMBL_pretrained",
    "ChemFM/ChemFM-3B",
    "fabikru/MolEncoder",
]

SPLITS = ["train", "test"]  # Add "val" if you have validation splits


def model_to_filename(model_name: str) -> str:
    """Convert model name to filesystem-safe string"""
    return model_name.replace("/", "__").replace("-", "_")


def discover_datasets(data_dir: Path) -> list:
    """Return list of dataset names (subdirectories with train.csv and test.csv)"""
    datasets = []
    for entry in sorted(data_dir.iterdir()):
        if not entry.is_dir():
            continue
        if (entry / "train.csv").exists() and (entry / "test.csv").exists():
            datasets.append(entry.name)
    return datasets


def extract_and_cache_split(
    model,
    tokenizer,
    model_type,
    dataset_dir: Path,
    split: str,
    cache_path: Path,
    device: str,
    skip_existing: bool,
) -> bool:
    """
    Extract embeddings for one split and save to cache_path.
    Returns True if successful, False otherwise.
    """
    if skip_existing and cache_path.exists():
        print(f"    [SKIP] {split} cache already exists")
        return True

    try:
        # Load dataset
        dataset = MolecularDataset(str(dataset_dir), split=split)
        sequences = dataset.get_sequences()

        print(f"    Extracting {len(sequences)} {split} embeddings...")

        # Extract embeddings
        embeddings = []
        valid_indices = []

        for i, seq in enumerate(tqdm(sequences, desc=f"  {split}", leave=False)):
            try:
                emb = extract_embedding(model, tokenizer, seq, device, model_type)
                embeddings.append(emb)
                valid_indices.append(i)
            except Exception as e:
                print(f"\n    Warning: Failed for {seq[:50]}... Error: {e}")

        if len(embeddings) == 0:
            print(f"    [ERROR] No valid embeddings extracted for {split}")
            return False

        # Save to cache
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'embeddings': torch.stack(embeddings),  # (N_valid, D) CPU tensor
            'valid_indices': valid_indices,
            'n_total': len(sequences),
        }, cache_path)

        print(f"    [OK] {split}: {len(embeddings)} / {len(sequences)} → {cache_path}")
        return True

    except FileNotFoundError:
        # Split doesn't exist (e.g., no val.csv) — skip silently
        return True
    except Exception as e:
        print(f"    [ERROR] {split} extraction failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Pre-extract and cache all embeddings for molecular datasets"
    )
    parser.add_argument("--data_dir", required=True, help="Root directory containing dataset subdirectories")
    parser.add_argument("--device", default="cuda", help="Device to use (default: cuda)")
    parser.add_argument("--cache_dir", default="embeddings_cache", help="Directory to save cached embeddings")
    parser.add_argument("--skip_existing", action="store_true", help="Skip extraction if cache file already exists")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")

    # Discover datasets
    print("="*80)
    print("Discovering datasets...")
    print("="*80)
    datasets = discover_datasets(data_dir)
    print(f"Found {len(datasets)} datasets: {datasets}\n")

    # Extraction loop
    total_extractions = len(datasets) * len(MODELS) * len(SPLITS)
    done = 0
    failed = 0
    skipped = 0

    print("="*80)
    print(f"EXTRACTING EMBEDDINGS  ({total_extractions} total)")
    print("="*80)

    for dataset_name in datasets:
        dataset_dir = data_dir / dataset_name

        for model_name in MODELS:
            done_splits = 0
            model_safe = model_to_filename(model_name)

            print(f"\n[{done + 1}-{done + len(SPLITS)}/{total_extractions}] "
                  f"dataset={dataset_name} | model={model_name}")

            # Load model once for all splits
            try:
                model, tokenizer, model_type = load_model_and_tokenizer(
                    model_name, args.device, method=None
                )
            except Exception as e:
                print(f"  [ERROR] Failed to load model: {e}")
                failed += len(SPLITS)
                done += len(SPLITS)
                continue

            # Extract each split
            for split in SPLITS:
                done += 1
                cache_path = cache_dir / dataset_name / model_safe / f"{split}.pt"

                success = extract_and_cache_split(
                    model, tokenizer, model_type, dataset_dir, split,
                    cache_path, args.device, args.skip_existing
                )

                if success:
                    if args.skip_existing and cache_path.exists():
                        skipped += 1
                    done_splits += 1
                else:
                    failed += 1

            # Clean up model to free GPU memory before next one
            del model, tokenizer
            if args.device == "cuda":
                torch.cuda.empty_cache()

            print(f"  Completed {done_splits}/{len(SPLITS)} splits for {model_name}")

    print("\n" + "="*80)
    print("EMBEDDING EXTRACTION COMPLETE")
    print("="*80)
    print(f"Total: {total_extractions} extractions")
    print(f"Successful: {total_extractions - failed}")
    print(f"Failed: {failed}")
    print(f"Skipped (already cached): {skipped}")
    print(f"\nCache directory: {cache_dir}")


if __name__ == "__main__":
    main()