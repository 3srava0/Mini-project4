import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model

def create_model(input_shape=(224, 224, 3), num_classes=6):
    """
    Creates a transfer learning model based on MobileNetV2.
    """
    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(
        weights='imagenet', 
        include_top=False, 
        input_shape=input_shape
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model

def unfreeze_model(model, num_layers=20):
    """
    Unfreezes the top `num_layers` of the base model for fine-tuning.
    """
    # In Functional API, base_model layers are part of the full model.
    # We iterate from the end (skipping the head layers) to unfreeze the last conv layers.
    # The last layers are usually the added Dense layers, so we skip those first.
    # Let's count them: Dense(predictions), Dropout, Dense(128), GAP. That's 4 layers.
    
    # MobileNetV2 has 154 layers total.
    # We want to unfreeze the last `num_layers` of the base model.
    
    for layer in model.layers[:-num_layers]:
        layer.trainable = False
        
    for layer in model.layers[-num_layers:]:
        layer.trainable = True
        
    return model
