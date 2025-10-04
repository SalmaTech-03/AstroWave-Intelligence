# src/preprocess.py

import numpy as np
from gwpy.timeseries import TimeSeries

# --- Constants ---
SAMPLE_RATE = 4096      # Hz
CROP_DURATION = 1       # We will generate a 1s Q-transform image

# We only need a few seconds of padding for the Q-transform to handle its edges
FETCH_DURATION = 8      # seconds

# --- Q-Transform parameters ---
Q_RANGE = (10, 14)
FREQ_RANGE = (30, 400) # Hz

def fetch_and_process_data(gps_time, detector='H1'):
    """
    Fetches raw data from GWOSC, processes it, and returns a Q-transform
    using the robust 'outseg' method.
    """
    try:
        start_time = gps_time - FETCH_DURATION / 2
        end_time = gps_time + FETCH_DURATION / 2

        # 1. Fetch raw data
        raw_strain = TimeSeries.fetch_open_data(
            detector, start_time, end_time,
            sample_rate=SAMPLE_RATE, cache=True, verbose=False
        )

        # 2. Whiten and bandpass the entire fetched segment
        whitened_strain = raw_strain.whiten()
        bandpassed_strain = whitened_strain.bandpass(FREQ_RANGE[0], FREQ_RANGE[1])

        # 3. Generate Q-transform for the central 1-second window
        # THIS IS THE KEY CHANGE: We use 'outseg' to specify the exact
        # 1-second output window we want, avoiding the manual crop.
        output_start = gps_time - CROP_DURATION / 2
        output_end = gps_time + CROP_DURATION / 2
        
        q_transform = bandpassed_strain.q_transform(
            frange=FREQ_RANGE,
            qrange=Q_RANGE,
            outseg=(output_start, output_end) # Specify the output time segment
        )
        
        return q_transform.value

    except Exception as e:
        print(f"Error processing data for time {gps_time}: {e}")
        return None

if __name__ == '__main__':
    print("Testing the preprocessing function with GW150914...")
    
    event_gps_time = 1126259462.422
    
    q_transform_data = fetch_and_process_data(event_gps_time)
    
    if q_transform_data is not None:
        print("\nSuccessfully generated Q-transform data.")
        print(f"Shape of the output array: {q_transform_data.shape}")
        
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=(10, 5))
        im = ax.imshow(q_transform_data, aspect='auto', origin='lower', cmap='viridis')
        ax.set_ylabel('Frequency Bins')
        ax.set_xlabel('Time Bins')
        ax.set_title('Test Q-Transform for GW150914')
        fig.colorbar(im, label='Normalized Energy')
        plt.show()