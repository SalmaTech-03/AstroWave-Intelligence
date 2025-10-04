## 🚀 Live Demo

**Experience the project live! Deployed and hosted on Hugging Face Spaces:**

### [➡️ Launch AstroWave Intelligence](https://huggingface.co/spaces/YOUR_GITHUB_USERNAME/YOUR_SPACE_NAME)

---

## 📖 Introduction

AstroWave Intelligence is an end-to-end deep learning project designed to uncover the faint whispers of the cosmos. This application analyzes raw, noisy time-series data from the Laser Interferometer Gravitational-Wave Observatory (LIGO) to detect cataclysmic events like the merging of black holes and neutron stars.

The core of the project is a **Convolutional Neural Network (CNN)** that has been trained to distinguish the unique "chirp" signature of a gravitational wave from the chaotic background noise of the detectors. This entire pipeline, from raw data processing to a live web deployment, demonstrates a complete and robust machine learning workflow.

---

## ✨ Key Features

*   **🛰️ End-to-End Pipeline:** Handles everything from raw data acquisition and complex signal processing to model training, evaluation, and deployment.
*   **🔬 Real Scientific Data:** Utilizes authentic, publicly available data from the [Gravitational-Wave Open Science Center (GWOSC)](https://www.gw-openscience.org/), the same data used by professional astrophysicists.
*   **🧠 Deep Learning Core:** Employs a custom-built CNN in TensorFlow/Keras, tuned to recognize the specific time-frequency patterns of gravitational waves.
*   **🌐 Interactive Web UI:** A user-friendly web interface built with Flask allows anyone to input a LIGO GPS time and receive a real-time prediction and signal visualization.
*   **📈 Robust Evaluation:** The model's performance is validated on an unseen test set, complete with a formal classification report and confusion matrix.

---

## 🛠️ Technology Stack

*   **Backend:** Python, Flask
*   **Deep Learning:** TensorFlow, Keras
*   **Scientific Computing & Data:** Gwpy, Gwosc, NumPy, Scikit-learn
*   **Plotting & Visualization:** Matplotlib, Seaborn
*   **Deployment:** Docker, Hugging Face Spaces, Git LFS

---

## 📂 Project Structure

The repository is organized into a modular and scalable structure:
AstroWave-Intelligence/
Code
---
│
├── app.py # Main Flask web application
├── Dockerfile # Docker configuration for deployment
├── README.md # You are here!
├── requirements.txt # Python dependencies
│
├── data/ # (local) Holds raw and processed data
├── models/ # Contains the final trained .h5 model
├── notebooks/ # Jupyter notebooks for exploration and prototyping
├── reports/ # Evaluation reports and figures (e.g., confusion matrix)
├── static/ # CSS, JS, and saved image assets for the web app
├── templates/ # HTML files for the Flask web app
│
└── src/ # Core source code for the project
├── preprocess.py # Data fetching and signal processing pipeline
├── build_dataset.py # Script to generate the training dataset
├── data_loader.py # TensorFlow data loader for training
├── model.py # The CNN model architecture
├── train.py # Script to train the model
└── evaluate.py # Script to evaluate the final model

Code
---

## ⚙️ Setup and Local Usage

To run this project on your local machine, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/YOUR_GITHUB_USERNAME/AstroWave-Intelligence.git
    cd AstroWave-Intelligence
    ```

2.  **Set up Git LFS to download the model:**
    ```bash
    git lfs install
    git lfs pull
    ```

3.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    # On Windows:
    .\venv\Scripts\activate
    # On Mac/Linux:
    source venv/bin/activate
    ```

4.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

5.  **Run the Flask web application:**
    ```bash
    python app.py
    ```

6.  Open your web browser and navigate to `http://127.0.0.1:5000`.

---

## 🔬 The Core ML Pipeline

The project follows a rigorous machine learning workflow:

1.  **Data Acquisition:** Fetches segments of raw strain data from the GWOSC servers based on GPS time.
2.  **Signal Processing:** Applies a whitening filter to flatten the noise spectrum and a bandpass filter to isolate the most sensitive frequency range (30-400 Hz).
3.  **Feature Engineering:** Converts the 1D time-series data into 2D time-frequency images (spectrograms) using a **Q-Transform**, which is optimized for "chirp-like" signals.
4.  **Model Training:** A custom CNN is trained on a dataset of these images, consisting of known gravitational wave events (positive samples) and random segments of pure detector noise (negative samples). The model was carefully tuned to overcome initial overfitting.
5.  **Deployment:** The final, trained model is served via a Flask API, which takes a GPS time, runs the entire processing pipeline, and returns a prediction with a confidence score and a visualization.

---

## 🔮 Future Improvements

*   **Expand the Dataset:** Incorporate more confirmed events from the GWTC-2 and GWTC-3 catalogs.
*   **"Hard Negative" Mining:** Specifically train the model on known "glitch" artifacts to improve its precision and reduce false positives.
*   **Hyperparameter Tuning:** Systematically experiment with different model architectures, learning rates, and optimizers to further enhance performance.

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

This project would not be possible without the incredible work of the LIGO, Virgo, and KAGRA collaborations and their commitment to open science. All data is gratefully sourced from the [Gravitational-Wave Open Science Center](https://www.gw-openscience.org/).
