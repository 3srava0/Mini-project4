import kagglehub
import shutil
import os
from pathlib import Path

def download_dataset():
    """
    Downloads the 6-class Garbage Classification dataset using kagglehub.
    Dataset: asdasdasasdas/garbage-classification
    """
    dataset_name = "asdasdasasdas/garbage-classification"
    target_dir = Path("data/raw/garbage_classification")
    
    print(f"Downloading {dataset_name}...")
    
    try:
        # Download latest version
        path = kagglehub.dataset_download(dataset_name)
        print(f"Dataset downloaded to cache at: {path}")
        
        # The dataset structure from kagglehub might vary. 
        # Typically it downloads to a cache dir. We want to move/copy it to our project data dir.
        
        # Check if target directory exists and is not empty, if so, maybe clear it or warn
        if target_dir.exists() and any(target_dir.iterdir()):
             print(f"Target directory {target_dir} already exists and is not empty. Skipping move.")
             return

        target_dir.mkdir(parents=True, exist_ok=True)
        
        # The downloaded path usually contains the dataset files directly or a subdir
        # Based on previous exploration, it seems to have 'Garbage classification' subdir or files directly.
        # Let's copy the contents.
        
        print(f"Copying files from {path} to {target_dir}...")
        # specific logic for this dataset structure observed earlier
        source_path = Path(path)
        
        # Check if there's a nested folder which is common
        nested_dir = source_path / "Garbage classification"
        if nested_dir.exists():
            source_path = nested_dir

        shutil.copytree(source_path, target_dir, dirs_exist_ok=True)
        print("Dataset setup complete.")
            
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    download_dataset()
