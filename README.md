# Trigger Word Detector

This repository contains a deep learning model for #trigger_word_detection. The model is designed to recognize the specific trigger word "Activate" in real-time audio streams. This technology is similar to what you find in voice assistants like Amazon's Alexa, Apple's Siri, and Google Home, allowing them to wake up upon hearing a specific phrase. This implementation was inspired by the Deep Learning Specialization on Coursera by Andrew Ng.

## How it Works

The system continuously listens to an audio stream and processes it to detect the trigger word. When "Activate" is detected, the system outputs a "chiming" sound. The core of this project is a #machine_learning model trained on a synthesized speech dataset to distinguish the trigger word from other words and background noise.

### Data

The model is trained on a #dataset created by synthesizing audio clips. This involves:
*   **Positive words:** Recordings of people saying "Activate".
*   **Negative words:** Recordings of various words other than "Activate".
*   **Background noise:** Recordings from different environments like libraries, cafes, and offices.

These components are combined to generate a realistic training dataset that mimics real-world scenarios with diverse accents and background noises.

### Model Architecture

The model's architecture is built for processing sequential data like audio. It consists of:
*   **1D Convolutional Layers:** To extract features from the audio spectrogram.
*   **#GRU (Gated Recurrent Unit) Layers:** A type of #RNN (Recurrent Neural Network) to effectively learn temporal patterns in the audio data and address the vanishing gradient problem.
*   **Dense Layers:** For the final output classification.

The audio is first converted into a #spectrogram, which is a visual representation of the spectrum of frequencies of a signal as it varies with time. This spectrogram is then fed into the model.

## Features

*   **Trigger Word Detection:** The core functionality is to detect the wake word "Activate".
*   **Real-time Prediction:** The model is designed to make predictions on a continuous audio stream.
*   **Customizable:** While trained on "Activate", the framework can be adapted to detect other trigger words.

## Getting Started

### Prerequisites

To run this project, you will need to have #Python installed along with the libraries listed in `Requirements.txt`. These can be installed via `pip`:
```bash
pip install -r Requirements.txt
```

### Usage

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/amirmallaei/Trigger-Word-Detector.git
    ```
2.  **Navigate to the project directory:**
    ```bash
    cd Trigger-Word-Detector
    ```
3.  **Run the main script:**
    The main logic for data synthesis, model training, and prediction is contained within the `file.py` script.
4.  **Making Predictions:**
    The script includes functionality for real-time prediction. You will need a microphone to record your voice. The model will listen for the trigger word and indicate when it has been detected.
