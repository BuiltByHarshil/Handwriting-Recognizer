# Handwriting Recognition System

A deep learning-based handwriting recognition application built with Python, TensorFlow, and Streamlit. It recognizes handwritten digits and characters using Convolutional Neural Networks (CNNs).

## Overview

The project implements two handwriting recognition systems using the MNIST and EMNIST Balanced datasets.

- **Digit Recognition:** Identifies handwritten digits from 0 to 9 using MNIST.
- **Character Recognition:** Identifies 47 classes, including digits, uppercase letters, and selected lowercase letters, using EMNIST Balanced.

Users can draw directly on an interactive canvas and receive model predictions along with confidence scores.

## Features

- Handwritten digit recognition (0–9).
- Handwritten letter and digit recognition (47 classes).
- Interactive drawing canvas.
- Dense Neural Network and CNN architectures.
- Image preprocessing and normalization.
- Prediction probabilities and top alternative predictions.
- Separate models for digit and character recognition.
- Model evaluation and training result tracking.

## Tech Stack

- Python
- TensorFlow and Keras
- TensorFlow Datasets
- Streamlit
- Streamlit Drawable Canvas
- NumPy
- Pandas
- Matplotlib

## Project Structure

```text
Handwriting-Recognizer/
│
├── app.py
├── preprocess.py
├── train.py
├── train_letters.py
├── requirements.txt
├── results.json
├── emnist_orientation_check.png
├── models/
│   ├── dense.keras
│   ├── cnn.keras
│   └── emnist_cnn.keras
├── .gitignore
└── README.md
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

**2. Navigate to the project directory**

```bash
cd Handwriting-Recognizer
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the virtual environment**

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

**5. Install dependencies**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Training

Train the MNIST digit recognition models:

```bash
python train.py
```

Train the EMNIST character recognition model:

```bash
python train_letters.py
```

The datasets are downloaded automatically through TensorFlow Datasets when required.

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Datasets

MNIST

60,000 training images.

10,000 testing images.

10 classes representing digits 0–9.

28 × 28 grayscale images.

Dataset: TensorFlow Datasets - MNIST

EMNIST Balanced

47 character classes.

Includes digits, uppercase letters, and selected lowercase letters.

28 × 28 grayscale images.

Dataset: TensorFlow Datasets - EMNIST

- [MNIST Dataset](https://www.tensorflow.org/datasets/catalog/mnist)
- [EMNIST Dataset](https://www.tensorflow.org/datasets/catalog/emnist)

## How It Works

1. The user draws a handwritten character on the canvas.
2. The application captures the drawing as an image.
3. The preprocessing module converts, resizes, and normalizes the image.
4. The processed image is passed to the selected trained model.
5. The model generates class probabilities.
6. The application displays the predicted character and alternative predictions.

## Future Improvements

- Handwritten word and sentence recognition.
- Improved accuracy across different handwriting styles.
- Real-time prediction optimization.
- Support for additional character datasets.
- Model optimization for mobile deployment.

## Author

**Harshil**

[GitHub Profile](https://github.com/BuiltByHarshil)