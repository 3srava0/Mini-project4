import os
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
from src.data_loader import get_train_val_generators
from src.model import create_model
from sklearn.utils import class_weight
import numpy as np
import json
import argparse

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

def train_optimized(epochs_stage1=10, epochs_stage2=20, batch_size=32):
    # 1. Data Loading
    print("Loading data with advanced augmentation...")
    train_gen, val_gen = get_train_val_generators(batch_size=batch_size)
    num_classes = train_gen.num_classes
    
    # Save class indices
    os.makedirs('models', exist_ok=True)
    with open('models/class_indices.json', 'w') as f:
        json.dump(train_gen.class_indices, f)
    
    # No Class Weights - Let the model naturally balance based on data volume
    stage1_path = 'models/stage1_model.keras'
    if os.path.exists(stage1_path):
        print(f"--- Stage 1 Model found at {stage1_path}. Loading and skipping to Stage 2 ---")
        model = tf.keras.models.load_model(stage1_path)
    else:
        print("--- Stage 1: Training Head Only ---")
        model = create_model(num_classes=num_classes)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        
        callbacks_s1 = [
            ModelCheckpoint(stage1_path, save_best_only=True),
            EarlyStopping(patience=3, restore_best_weights=True)
        ]
        
        model.fit(train_gen, epochs=epochs_stage1, validation_data=val_gen, 
                  callbacks=callbacks_s1)
    
    # 3. Stage 2: Fine-Tuning (Unfreeze base model)
    print("--- Stage 2: Fine-Tuning Base Model ---")
    # MobilnetV2 has 154 layers. 
    # To start fine-tuning, we unfreeze all layers.
    model.trainable = True
    
    # Recompile with a MUCH lower learning rate for fine-tuning
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    
    callbacks_s2 = [
        ModelCheckpoint('models/best_model_optimized.keras', monitor='val_accuracy', save_best_only=True),
        EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
        CSVLogger('models/optimized_training_log.csv')
    ]
    
    print("Starting deep fine-tuning...")
    history = model.fit(
        train_gen,
        epochs=epochs_stage2,
        validation_data=val_gen,
        callbacks=callbacks_s2
    )
    
    model.save('models/final_model_optimized.keras')
    print("Optimized training complete.")
    return history

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()
    
    train_optimized(batch_size=args.batch_size)
