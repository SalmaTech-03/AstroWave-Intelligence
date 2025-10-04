# src/train.py

import os
import matplotlib
# Set the backend BEFORE importing pyplot for script compatibility
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from data_loader import create_dataset
from model import build_cnn_model

# --- Configuration ---
BATCH_SIZE = 8
EPOCHS = 30

def plot_history(history):
    """Saves a plot of the training and validation accuracy/loss."""
    # This path should be fine, but the main issue is the model saving.
    output_dir = os.path.join('..', 'reports', 'figures')
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'training_history.png')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()

    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()

    plt.savefig(file_path)
    print(f"\nTraining history plot saved to {file_path}")

def main():
    """
    Main function to run the training pipeline.
    This version saves the model directly to the Desktop for testing.
    """
    print("--- AstroWave Intelligence: Training Pipeline (Desktop Save Test) ---")

    # 1. Load datasets
    print("Step 1: Loading datasets...")
    train_ds, val_ds, input_shape = create_dataset(batch_size=BATCH_SIZE)
    print(f"Model input shape: {input_shape}")

    # 2. Build the model
    print("Step 2: Building the CNN model...")
    model = build_cnn_model(input_shape)
    model.summary()

    # 3. Train the model
    print(f"\nStep 3: Starting training for {EPOCHS} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )

    # 4. Save the trained model to the DESKTOP
    print("\nStep 4: Attempting to save model to the Desktop...")
    try:
        # This is a robust way to find the Desktop path on Windows
        desktop_path = os.path.join(os.path.join(os.environ['USERPROFILE']), 'Desktop')
        model_save_path = os.path.join(desktop_path, 'astrowave_cnn_final.h5')
        
        model.save(model_save_path)
        print(f"\nSUCCESS: Model saved directly to your Desktop at: {model_save_path}")
        print("Please check your Desktop for the file 'astrowave_cnn_final.h5'.")

    except Exception as e:
        print(f"\nERROR: Could not save model to Desktop. Reason: {e}")
        print("The training is complete, but the model file could not be saved.")
    
    # 5. Plot and save the history
    plot_history(history)

if __name__ == '__main__':
    main()