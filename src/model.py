# src/model.py

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam

def build_cnn_model(input_shape):
    """
    Builds a LIGHTER 2D Convolutional Neural Network.
    This version has fewer parameters to prevent overfitting on smaller datasets.
    """
    model = Sequential([
        # --- Feature Extraction Block 1 ---
        Conv2D(16, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        BatchNormalization(),

        # --- Feature Extraction Block 2 ---
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        BatchNormalization(),

        # --- Flatten and Classify ---
        Flatten(),
        Dense(64, activation='relu'), # Smaller dense layer
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])

    # Compile the model with a lower learning rate for more stable training
    optimizer = Adam(learning_rate=0.0001)
    
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model