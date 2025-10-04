# src/evaluate.py

import os
import numpy as np
import tensorflow as tf
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from data_loader import create_dataset

def evaluate_model():
    print("--- AstroWave Intelligence: Model Evaluation ---")
    
    # 1. Load the trained model
    print("Step 1: Loading saved model...")
    model_path = os.path.join('..', 'models', 'astrowave_cnn_final.h5')
    model = tf.keras.models.load_model(model_path)

    # 2. Create a new test dataset
    print("Step 2: Creating test dataset...")
    # Note: The train/val sets are created but we won't use them here.
    _, _, test_ds, _ = create_dataset(batch_size=8, include_test_set=True)

    # 3. Make predictions on the entire test set
    print("Step 3: Making predictions on the test set...")
    y_pred_probs = model.predict(test_ds)
    y_pred = (y_pred_probs > 0.5).astype("int32") # Convert probabilities to binary predictions (0 or 1)

    # 4. Get the true labels
    y_true = np.concatenate([y for x, y in test_ds], axis=0)

    # 5. Generate and print the Classification Report
    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=['Noise (0)', 'Signal (1)']))

    # 6. Generate and save the Confusion Matrix
    print("--- Generating Confusion Matrix ---")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Noise (0)', 'Signal (1)'], 
                yticklabels=['Noise (0)', 'Signal (1)'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    
    # Save the plot
    output_path = os.path.join('..', 'reports', 'figures', 'confusion_matrix.png')
    plt.savefig(output_path)
    print(f"\nConfusion matrix plot saved to {output_path}")

if __name__ == '__main__':
    # We need seaborn for the heatmap plot
    try:
        import seaborn
    except ImportError:
        print("\nPlease install seaborn for plotting: pip install seaborn\n")
        exit()
        
    evaluate_model()