import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_training_history(csv_path, output_path):
    """
    Reads the CSV training log and plots Accuracy vs Validation Accuracy.
    """
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return
        
    df = pd.read_csv(csv_path)
    
    # Check if we have the needed columns
    if 'accuracy' not in df.columns or 'val_accuracy' not in df.columns:
        print("Required columns ('accuracy', 'val_accuracy') not found in CSV.")
        return
        
    epochs = range(1, len(df) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, df['accuracy'], marker='o', label='Training Accuracy', color='b')
    plt.plot(epochs, df['val_accuracy'], marker='s', label='Validation Accuracy', color='g')
    
    plt.title('Model Accuracy per Epoch', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    
    # Adding grid and specific epoch ticks
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(epochs)
    
    plt.legend()
    plt.tight_layout()
    
    # Ensure export directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    print(f"Accuracy graph saved to: {output_path}")

if __name__ == "__main__":
    log_file = 'models/optimized_training_log.csv'
    save_file = 'reports/figures/accuracy_vs_epochs.png'
    plot_training_history(log_file, save_file)
