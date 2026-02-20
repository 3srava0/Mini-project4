import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from src.data_loader import get_train_val_generators
import os
import pandas as pd
from pathlib import Path

def evaluate_model(model_path='models/final_model.keras'):
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        # Try checking for .h5 or other formats if needed, or check best_model
        fallback = 'models/best_model.weights.h5'
        if os.path.exists(fallback):
             print(f"Falling back to {fallback}")
             # Note: If it's weights only, we need to recreate architecture.
             # Ideally load_model handles full model files.
             model_path = fallback
        else:
             return

    # Load model
    print(f"Loading model from {model_path}...")
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"Error loading model directly: {e}")
        print("Attempting to recreate model and load weights...")
        from src.model import create_model
        model = create_model(num_classes=6) # standard
        model.load_weights(model_path)
    
    # Get validation data
    print("Preparing validation data...")
    _, val_gen = get_train_val_generators() # Assuming default split and directory
    
    # Important: Predict on the same order as classes
    # Generators shuffle by default? val_gen usually should not shuffle for evaluation if we want to match filenames easily,
    # but flow_from_directory with class_mode='categorical' returns (x, y) batches.
    # We can get strict order if we set shuffle=False.
    # However, get_train_val_generators sets validation_split but flow_from_directory might shuffle.
    # Let's re-create a clean generator with shuffle=False for evaluation to exactly match y_pred and y_true orders if we were iterating filenames.
    # But since we use val_gen.classes (which is ordered by file index in generator), we MUST ensure the generator yields in that order.
    # The standard way is to set shuffle=False.
    
    # Let's rebuild the generator locally to be safe or update data_loader.
    # For now, let's assume we can control it.
    val_gen.shuffle = False
    val_gen.reset()
    
    print("Generating predictions...")
    # Predict
    y_pred = model.predict(val_gen)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # True labels
    y_true = val_gen.classes
    class_labels = list(val_gen.class_indices.keys())
    
    # Classification Report
    print("\nClassification Report:")
    report = classification_report(y_true, y_pred_classes, target_names=class_labels, output_dict=True)
    df_report = pd.DataFrame(report).transpose()
    print(df_report)
    
    os.makedirs('reports', exist_ok=True)
    df_report.to_csv('reports/classification_report.csv')
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('reports/confusion_matrix.png')
    print("Saved confusion matrix to reports/confusion_matrix.png")

if __name__ == "__main__":
    evaluate_model()
