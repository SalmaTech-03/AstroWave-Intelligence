# src/data_loader.py

import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

def load_and_preprocess_image(path, label):
    """Loads a .npy file, decodes it, and returns the image and its label."""
    image_bytes = tf.io.read_file(path)
    
    def _load_npy(path_tensor):
        return np.load(path_tensor.numpy()).astype(np.float32)

    image = tf.py_function(_load_npy, [path], tf.float32)
    image = tf.expand_dims(image, axis=-1)
    
    return image, label

def create_dataset(batch_size=32, include_test_set=False):
    """
    Builds the complete datasets.
    Can now optionally create a train/validation/test split.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    processed_data_dir = os.path.join(base_dir, '..', 'data', 'processed')
    positive_dir = os.path.join(processed_data_dir, 'positive')
    negative_dir = os.path.join(processed_data_dir, 'negative')

    positive_files = [os.path.join(positive_dir, f) for f in os.listdir(positive_dir)]
    negative_files = [os.path.join(negative_dir, f) for f in os.listdir(negative_dir)]

    positive_labels = [1] * len(positive_files)
    negative_labels = [0] * len(negative_files)

    all_files = positive_files + negative_files
    all_labels = positive_labels + negative_labels

    # --- THIS IS THE KEY CHANGE ---
    # First, split into training (60%) and a temporary set (40%)
    train_files, temp_files, train_labels, temp_labels = train_test_split(
        all_files, all_labels, test_size=0.4, random_state=42, stratify=all_labels
    )
    # Now split the temporary set into validation (20%) and test (20%)
    val_files, test_files, val_labels, test_labels = train_test_split(
        temp_files, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )

    AUTOTUNE = tf.data.AUTOTUNE
    
    # Create the datasets
    train_ds = tf.data.Dataset.from_tensor_slices((train_files, train_labels))
    val_ds = tf.data.Dataset.from_tensor_slices((val_files, val_labels))

    # Apply transformations to train and validation sets
    train_ds = train_ds.map(load_and_preprocess_image, num_parallel_calls=AUTOTUNE).shuffle(buffer_size=len(train_files)).batch(batch_size).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.map(load_and_preprocess_image, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(buffer_size=AUTOTUNE)
    
    sample_image, _ = next(iter(train_ds))
    input_shape = sample_image.shape[1:]

    if include_test_set:
        test_ds = tf.data.Dataset.from_tensor_slices((test_files, test_labels))
        test_ds = test_ds.map(load_and_preprocess_image, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(buffer_size=AUTOTUNE)
        return train_ds, val_ds, test_ds, input_shape
    else:
        return train_ds, val_ds, input_shape