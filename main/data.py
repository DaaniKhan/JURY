"""
Download and organize molecular property datasets.

Downloads 73 datasets from biosig.lab.uq.edu.au, unzips them,
and organizes into data/{dataset_name}/train.csv, test.csv, val.csv
"""

import os
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm

# List of all dataset URLs
DATASET_URLS = [
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/vd.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/pyriformis_reg.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/sr_p53.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/sr_mmp.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/sr_hse.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/sr_atad5.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/sr_are.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/skin_sens.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/skin_permeability.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/respiratory_tox.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/oct2.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/rat_chronic.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/rat_acute_reg.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/ppb.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/pkb.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/pka.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/ob.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/f20.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/nr_tr.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/nr_ppar_gamma.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/nr_gr.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/nr_er_lbd.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/nr_er.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/nr_aromatase.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/nr_ar_lbd.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/nr_ar.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/nr_ahr.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/mp.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/fdamdd_reg.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/fm_reg.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/lc50dm.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/crustacean.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/logvp.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/logs.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/logp.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/logd.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/dili.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/h_ht.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/mdck.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/hia.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/hydrationE.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/oatp1b3.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/oatp1b1.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/herg.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/t0.5.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/micronucleus_tox.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/fu.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/eye_irritation.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/eye_corrosion.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/cyp3a4_substrate.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/cyp3a4_inhibitor.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/cyp2d6_substrate.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/cyp2d6_inhibitor.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/cyp2c9_substrate.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/cyp2c9_inhibitor.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/cyp2c19_substrate.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/cyp2c19_inhibitor.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/cyp1a2_substrate.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/cyp1a2_inhibitor.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/pgp_substrate.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/pgp_inhibitor.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/cl.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/carcinogenicity.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/bcrp.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/bp.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/biodegradation.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/bioconcF.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/bee_tox.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/bbb_logbb.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/bbb_cns.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/avian_tox.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/ames.zip",
    "https://biosig.lab.uq.edu.au/deeppk/static/datasets/smiles_endpoints/caco2_reg.zip",
]


def download_file(url, output_path):
    """Download file from URL with progress bar."""
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    
    with open(output_path, 'wb') as f, tqdm(
        desc=output_path.name,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))


def process_dataset(url, data_dir):
    """
    Download, unzip, and organize a single dataset.
    
    Args:
        url: URL to download from
        data_dir: Root data directory (e.g., 'data')
    """
    # Extract dataset name from URL (e.g., 'vd' from 'vd.zip')
    dataset_name = url.split('/')[-1].replace('.zip', '')
    
    print(f"\n{'='*80}")
    print(f"Processing: {dataset_name}")
    print(f"{'='*80}")
    
    # Create temporary download directory
    temp_dir = Path(data_dir) / '__temp__'
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    # Download zip file
    zip_path = temp_dir / f"{dataset_name}.zip"
    print(f"Downloading from: {url}")
    download_file(url, zip_path)
    
    # Create dataset directory
    dataset_dir = Path(data_dir) / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    # Unzip
    print(f"Unzipping to: {dataset_dir}")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(temp_dir / dataset_name)
    
    # Find and rename CSV files
    extracted_dir = temp_dir / dataset_name
    csv_files = list(extracted_dir.rglob('*.csv'))
    
    print(f"Found {len(csv_files)} CSV files")
    
    # Map files to train/test/val
    file_mapping = {}
    for csv_file in csv_files:
        filename = csv_file.name.lower()
        
        if 'train' in filename:
            file_mapping['train.csv'] = csv_file
        elif 'test' in filename:
            file_mapping['test.csv'] = csv_file
        elif 'val' in filename or 'valid' in filename:
            file_mapping['val.csv'] = csv_file
    
    # Copy and rename files
    for target_name, source_path in file_mapping.items():
        target_path = dataset_dir / target_name
        
        # Read and write to handle any encoding issues
        with open(source_path, 'r', encoding='utf-8') as src:
            content = src.read()
        with open(target_path, 'w', encoding='utf-8') as dst:
            dst.write(content)
        
        print(f"  ✓ {source_path.name} → {target_name}")
    
    # Clean up
    zip_path.unlink()
    import shutil
    shutil.rmtree(extracted_dir)
    
    print(f"✓ Completed: {dataset_name}")
    
    return len(file_mapping)


def main():
    """Download and organize all datasets."""
    data_dir = Path('data')
    data_dir.mkdir(exist_ok=True)
    
    print(f"{'='*80}")
    print(f"DOWNLOADING AND ORGANIZING {len(DATASET_URLS)} DATASETS")
    print(f"{'='*80}")
    print(f"Output directory: {data_dir.absolute()}")
    print()
    
    successful = 0
    failed = []
    
    for i, url in enumerate(DATASET_URLS, 1):
        try:
            print(f"\n[{i}/{len(DATASET_URLS)}]", end=' ')
            num_files = process_dataset(url, data_dir)
            successful += 1
        except Exception as e:
            dataset_name = url.split('/')[-1].replace('.zip', '')
            print(f"\n✗ FAILED: {dataset_name}")
            print(f"  Error: {e}")
            failed.append((dataset_name, str(e)))
    
    # Clean up temp directory
    temp_dir = data_dir / '__temp__'
    if temp_dir.exists():
        import shutil
        shutil.rmtree(temp_dir)
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Total datasets: {len(DATASET_URLS)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed)}")
    
    if failed:
        print("\nFailed datasets:")
        for name, error in failed:
            print(f"  - {name}: {error}")
    
    print(f"\nAll datasets saved to: {data_dir.absolute()}")


if __name__ == "__main__":
    main()