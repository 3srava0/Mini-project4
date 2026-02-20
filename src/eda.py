import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from PIL import Image
import numpy as np

DATA_DIR = Path("data/raw/garbage_classification")
OUTPUT_DIR = Path("reports/figures")

def perform_eda():
    """
    Analyzes the dataset structure, class distribution, and saves visualizations.
    """
    global DATA_DIR
    
    if not DATA_DIR.exists():
        print(f"Data directory {DATA_DIR} not found.")
        return

    # Check for nested directory structure
    nested_dir = DATA_DIR / "Garbage classification"
    if nested_dir.exists() and nested_dir.is_dir():
        DATA_DIR = nested_dir
        print(f"Using nested data directory: {DATA_DIR}")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Class Distribution
    classes = [d.name for d in DATA_DIR.iterdir() if d.is_dir()]
    class_counts = {c: len(list((DATA_DIR / c).glob('*'))) for c in classes}
    
    df = pd.DataFrame(list(class_counts.items()), columns=['Class', 'Count'])
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x='Class', y='Count', palette='viridis')
    plt.title('Class Distribution in Garbage Classification Dataset')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'class_distribution.png')
    print(f"Saved class distribution plot to {OUTPUT_DIR / 'class_distribution.png'}")
    
    print("\nClass Counts:")
    print(df)

    # 2. Sample Images
    plt.figure(figsize=(12, 8))
    for i, class_name in enumerate(classes):
        # Get first image
        img_path = next((DATA_DIR / class_name).glob('*'))
        try:
            img = Image.open(img_path)
            img = np.array(img)
            
            plt.subplot(3, 4, i + 1)
            plt.imshow(img)
            plt.title(f"{class_name}\n({class_counts[class_name]} images)")
            plt.axis('off')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'sample_images.png')
    print(f"Saved sample images plot to {OUTPUT_DIR / 'sample_images.png'}")

    # 3. Image Dimensions Analysis
    widths = []
    heights = []
    
    print("\nAnalyzing image dimensions...")
    for class_name in classes:
        for img_path in (DATA_DIR / class_name).glob('*'):
            try:
                img = Image.open(img_path)
                w, h = img.size
                widths.append(w)
                heights.append(h)
            except Exception as e:
                print(f"Error reading image {img_path}: {e}")
                
    widths = np.array(widths)
    heights = np.array(heights)
    
    print(f"Average Width: {widths.mean():.2f}, Max Width: {widths.max()}, Min Width: {widths.min()}")
    print(f"Average Height: {heights.mean():.2f}, Max Height: {heights.max()}, Min Height: {heights.min()}")
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    sns.histplot(widths, kde=True)
    plt.title('Image Width Distribution')
    
    plt.subplot(1, 2, 2)
    sns.histplot(heights, kde=True)
    plt.title('Image Height Distribution')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'image_dimensions.png')
    print(f"Saved image dimensions plot to {OUTPUT_DIR / 'image_dimensions.png'}")

if __name__ == "__main__":
    perform_eda()
