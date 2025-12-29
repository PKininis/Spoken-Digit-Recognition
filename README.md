# Speech Recognition & Digit Classification

## Overview
This repository contains a complete pipeline for **Automatic Speech Recognition (ASR)** targeting isolated digit recognition (0-9). The project was developed as part of the **Pattern Recognition** course at **NTUA**.

The system utilizes the **Free Spoken Digit Dataset (FSDD)** and explores two distinct modeling approaches:
1.  **Probabilistic Modeling:** Hidden Markov Models with Gaussian Mixture Emissions (**GMM-HMM**).
2.  **Deep Learning:** Long Short-Term Memory Networks (**LSTM**) with variable-sequence length handling.

## Dataset
The project uses the **Free Spoken Digit Dataset (FSDD)**, an open dataset consisting of audio recordings of spoken digits.
* **Input:** `.wav` files at 8kHz sampling rate.
* **Classes:** Digits 0-9.
* **Speakers:** 6 different speakers (50 recordings per digit per speaker).

## Methodology

### 1. Feature Extraction & Signal Processing
* **Waveform Analysis:** Loading and visualizing raw audio signals.
* **Spectrograms:** Visualizing frequency spectrum variations over time.
* **MFCCs:** Extraction of **13 Mel-Frequency Cepstral Coefficients**.
* **Deltas & Delta-Deltas:** Calculation of 1st and 2nd order derivatives to capture temporal dynamics, resulting in feature vectors of size 39.

<p align="center">
  <img src="images/histogram.png" alt="MFCC gistogram" width="600">
</p>

### 2. Exploratory Data Analysis (EDA)
* **Dimensionality Reduction:** Applied **PCA** to visualize the 39-dimensional feature space in 2D and 3D.
* **Correlation Analysis:** Compared correlation matrices of MFCCs vs. MFSCs (Mel-Frequency Spectral Coefficients) to demonstrate the decorrelation properties of the DCT step in MFCCs.

### 3. HMM-GMM Classifier
* Implemented using `hmmlearn`.
*Modeled each digit (0-9) with a separate **Hidden Markov Model**.
* **Emission Probabilities:** Modeled using **Gaussian Mixture Models (GMM)**.
* **Grid Search:** Optimized the number of HMM states (1-4) and GMM components (1-5).
* **Best Configuration:** 3 States with 5 Gaussian Mixtures per state.

### 4. LSTM Neural Network (PyTorch)
* Implemented a custom **LSTM** architecture in PyTorch.
* **Variable Length Sequences:** Utilized `pack_padded_sequence` to efficiently handle audio files of different durations without excessive zero-padding.
* **Regularization:** Applied **L2 Regularization (Weight Decay)** and **Dropout** to prevent overfitting.
* **Early Stopping:** Implemented custom logic to stop training when validation loss plateaus.

<p align="center">
  <img src="images/lstm_loss.png" alt="LSTM Training Loss" width="600">
</p>

## Project Structure

```text
├── MainData/                 # Dataset folder
│   └── free-spoken-digit-dataset-master/
├── pr_lab2_2020-21_data/     # Supplementary data
├── lib2.py                   # Helper functions, Model classes (LSTM, RNN), and plotting utils
├── main_second_project.py    # Main execution pipeline (EDA -> HMM -> LSTM)
├── images/                   # Visualizations for README
├── README.md                 # Project documentation
└── requirements.txt          # Python dependencies
```

## Installation & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Data Setup

Ensure the FSDD dataset is placed in the MainData folder as shown in the structure above. The script expects the path: `./MainData/free-spoken-digit-dataset-master/recordings.`

### 3. Run the Pipeline

```bash
python main_second_project.py
```