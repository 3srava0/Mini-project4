import os
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from src.data_loader import get_train_val_generators
from src.model import create_model
import argparse
import json
import numpy as np
from sklearn.utils import class_weight

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

def train(epochs=20, batch_size=32):
    # Data Loading
    print("Loading data generators...")
    train_gen, val_gen = get_train_val_generators(batch_size=batch_size)
    num_classes = train_gen.num_classes
    print(f"Detected {num_classes} classes: {list(train_gen.class_indices.keys())}")
    
    # Calculate Class Weights
    print("Calculating class weights...")
    class_weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_gen.classes),
        y=train_gen.classes
    )
    class_weights_dict = dict(enumerate(class_weights))
    print(f"Class Weights: {class_weights_dict}")
    
    # Model Creation
    print("Building model...")
    model = create_model(num_classes=num_classes)
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')])
    
    model.summary()
    
    # Save class indices
    print("Saving class indices...")
    os.makedirs('models', exist_ok=True)
    with open('models/class_indices.json', 'w') as f:
        json.dump(train_gen.class_indices, f)
    
    # Callbacks
    checkpoint_dir = 'models'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Improved checkpoint naming and saving full model (not just weights)
    checkpoint = ModelCheckpoint(os.path.join(checkpoint_dir, 'best_model.keras'), 
                                 monitor='val_accuracy', 
                                 verbose=1, 
                                 save_best_only=True, 
                                 save_weights_only=False,
                                 mode='max')
    
    # Add CSV Logger
    csv_logger = tf.keras.callbacks.CSVLogger(os.path.join(checkpoint_dir, 'training_log.csv'))
    
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=0.00001)
    
    # Resume training logic (optional, but good practice)
    # if os.path.exists(os.path.join(checkpoint_dir, 'latest_model.keras')):
    #     print("Resuming from latest checkpoint...")
    #     model = tf.keras.models.load_model(os.path.join(checkpoint_dir, 'latest_model.keras'))
    
    # Training
    print(f"Starting training for {epochs} epochs with batch size {batch_size}...")
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        class_weight=class_weights_dict,
        callbacks=[checkpoint, early_stop, reduce_lr, csv_logger]
    )
    
    # Save final model
    print("Saving final model...")
    model.save(os.path.join(checkpoint_dir, 'final_model.keras')) # .keras recommended for newer TF
    
    return history

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    args = parser.parse_args()
    
    train(epochs=args.epochs, batch_size=args.batch_size)
