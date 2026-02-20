import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

BATCH_SIZE = 32
IMG_SIZE = (224, 224)
# DATA_DIR = os.path.join(os.getcwd(), 'data', 'raw', 'garbage_classification')
# The dataset extracted from kagglehub has a nested structure.
# It seems to be data/raw/garbage_classification/Garbage classification
DATA_DIR = os.path.join(os.getcwd(), 'data', 'raw', 'garbage_classification', 'Garbage classification')

def get_train_val_generators(data_dir=DATA_DIR, validation_split=0.2, batch_size=BATCH_SIZE):
    """
    Creates and returns training and validation data generators with augmentation.
    """
    # Check if data directory exists
    if not os.path.exists(data_dir):
        # Fallback if the hardcoded path above is wrong, try to find it dynamically
        base_dir = os.path.join(os.getcwd(), 'data', 'raw', 'garbage_classification')
        if os.path.exists(os.path.join(base_dir, 'Garbage classification')):
             data_dir = os.path.join(base_dir, 'Garbage classification')
        
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory not found at {data_dir}. Please check your dataset structure.")

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=validation_split
    )

    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    validation_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )

    return train_generator, validation_generator

def get_label_map(generator):
    """
    Returns a dictionary mapping class indices to class names.
    """
    return {v: k for k, v in generator.class_indices.items()}
