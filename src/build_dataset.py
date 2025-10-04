# src/build_dataset.py

import os
import numpy as np
from tqdm import tqdm
import random # We'll need this to switch detectors

# Import the function we built
from preprocess import fetch_and_process_data

# --- Ensure the output directories exist ---
base_dir = os.path.dirname(os.path.abspath(__file__))
processed_data_dir = os.path.join(base_dir, '..', 'data', 'processed')
positive_dir = os.path.join(processed_data_dir, 'positive')
negative_dir = os.path.join(processed_data_dir, 'negative')

os.makedirs(positive_dir, exist_ok=True)
os.makedirs(negative_dir, exist_ok=True)

# --- Define Our Samples ---
positive_events = {
    'GW150914': 1126259462.422,
    'GW151226': 1135136350.6,
    'GW170104': 1167559936.6,
    'GW170814': 1186741861.5,
    'GW170817': 1187008882.4,
}

O2_NOISE_START_GPS = 1164556817
O2_NOISE_END_GPS = 1187733618
NUM_NEGATIVE_SAMPLES = 50

# --- Main Data Generation Loop ---

def generate_dataset():
    # This part for positive samples remains the same
    print("--- Generating Positive Samples ---")
    for name, gps_time in tqdm(positive_events.items(), desc="Processing Events"):
        q_transform = fetch_and_process_data(gps_time, detector='H1')
        if q_transform is not None:
            filename = os.path.join(positive_dir, f'{name}.npy')
            np.save(filename, q_transform)

    # --- THIS IS THE ROBUST LOGIC FOR NEGATIVE SAMPLES ---
    print("\n--- Generating Negative Samples ---")
    
    # Use a while loop to ensure we get the desired number of samples
    success_count = 0
    # A tqdm progress bar can be used with a while loop too
    with tqdm(total=NUM_NEGATIVE_SAMPLES, desc="Processing Noise") as pbar:
        while success_count < NUM_NEGATIVE_SAMPLES:
            # Generate one random GPS time
            gps_time = np.random.uniform(
                low=O2_NOISE_START_GPS,
                high=O2_NOISE_END_GPS
            )
            
            # Randomly choose between H1 and L1 detectors to increase chances of success
            detector = random.choice(['H1', 'L1'])
            
            # Try to process this one sample
            q_transform = fetch_and_process_data(gps_time, detector=detector)
            
            # If it succeeds...
            if q_transform is not None:
                filename = os.path.join(negative_dir, f'noise_{success_count}.npy')
                np.save(filename, q_transform)
                success_count += 1
                pbar.update(1) # Manually update the progress bar

if __name__ == '__main__':
    generate_dataset()
    print("\nDataset generation complete!")
    print(f"Data saved in: {processed_data_dir}")