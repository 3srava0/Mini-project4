import kagglehub
import shutil
import os
from pathlib import Path

def download_and_map_12_class():
    """
    Downloads the 12-class Garbage Classification dataset and maps it
    to the 6-class structure to improve model performance.
    """
    dataset_name = "mostafaabla/garbage-classification"
    temp_dir = Path("data/raw/garbage_12_temp")
    target_dir = Path("data/raw/garbage_classification/Garbage classification")
    
    print(f"Downloading {dataset_name}...")
    try:
        path = kagglehub.dataset_download(dataset_name)
        print(f"Dataset downloaded to cache at: {path}")
        
        # Mapping from 12-class to 6-class
        # Original: cardboard, glass, metal, paper, plastic, trash
        # 12-class: paper, cardboard, biological, metal, plastic, green-glass, brown-glass, white-glass, clothes, shoes, batteries, trash
        mapping = {
            'paper': 'paper',
            'cardboard': 'cardboard',
            'metal': 'metal',
            'plastic': 'plastic',
            'trash': 'trash',
            'biological': 'trash',
            'batteries': 'trash',
            'clothes': 'trash',
            'shoes': 'trash',
            'green-glass': 'glass',
            'brown-glass': 'glass',
            'white-glass': 'glass'
        }
        
        source_path = Path(path)
        # Check for nested 'garbage_classification' or similar
        potential_nested = source_path / "garbage_classification"
        if potential_nested.exists():
            source_path = potential_nested
        
        print(f"Merging images from {source_path} into {target_dir}...")
        
        for source_class, target_class in mapping.items():
            src_class_dir = source_path / source_class
            tgt_class_dir = target_dir / target_class
            
            if src_class_dir.exists():
                tgt_class_dir.mkdir(parents=True, exist_ok=True)
                print(f"  Mapping {source_class} -> {target_class}...")
                count = 0
                for img_file in src_class_dir.glob('*'):
                    if img_file.is_file():
                        # To avoid filename collisions, prefix with 'aug12_'
                        new_name = f"g12_{img_file.name}"
                        shutil.copy2(img_file, tgt_class_dir / new_name)
                        count += 1
                print(f"    Copied {count} images.")
            else:
                print(f"  Warning: Source class directory {src_class_dir} not found.")
                
        print("Data merging complete. You now have a much larger dataset!")
            
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    download_and_map_12_class()
