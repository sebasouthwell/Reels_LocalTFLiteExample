# (Reels) Local TensorFlow Lite Example

A complete TensorFlow lite training, and inference example, that allows you to train a .tflite model, for your own custom dataset. This project shows a simple example of how to use TensorFlow lite, and OpenCV to train a model, and run inference on a webcam feed, you do not need a camera to train a model, although in order to use the "dataset_maker.py" script or the "run_tflife_opencv.py" script, you will need a camera.

This project was inspired to be a local alternative to the cloud-based Teachable Machine, of which both TensorFlow and Teachable Machine are owned by Google.
Teachable Machine is [available here](https://teachablemachine.withgoogle.com/).
## Features

- 📸 **Webcam Dataset Creation**: Creates image datasets for you, using your webcam similar to Teachable Machine.
- 🧠 **CNN Model Training**: Trains a Convolutional Neural Network (CNN) on your custom dataset, using TensorFlow.
- 📦 **TensorFlow Lite Export**: Convert trained models to the Microcontroller/browser-friendly .tflite format.
- 🎥 **Real-time Inference**: Run live predictions using your webcam and the trained model. (Be wary of overfitting, if you only use webcam images to train your model)
- ⚙️ **Configurable Parameters**: Easy-to-modify settings in `shared_variables.py` (This could've been a config file, but for ease of use, this is a Python script so any beginner can understand and modify it)

## Requirements
- Python 3.7+
- Webcam/Camera
- TensorFlow
- OpenCV

## Installation

1. Clone or download this repository

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

This will install:
- `tensorflow` - For model training and TensorFlow Lite conversion
- `opencv-python` - For webcam access and image processing

## Project Structure

```
Reels_LocalTFLiteExample/
├── dataset_maker.py          # Script to create datasets using webcam
├── main.py                   # Model training and TFLite export
├── run_tflife_opencv.py      # Real-time inference with webcam
├── shared_variables.py       # Configuration parameters
├── requirements.txt          # Python dependencies
├── LICENSE                   # License file
└── README.md                 # This file
```

## Usage

### Step 1: Create Your Dataset

Run the dataset creation script to capture training images:

```bash
python dataset_maker.py
```

**Instructions:**
- Enter the class name when prompted (e.g., "Cat", "Dog", "Person", "Seb")
- Press `s` to save the current frame
- Press `q` to finish capturing for the current class
- Repeat for each class you want to classify
- Press `q` when prompted for class name to exit

Images will be saved in the `dataset/` folder, organized by class name:
```
dataset/
├── Cat/
│   ├── 0.jpg
│   ├── 1.jpg
│   └── ...
├── Dog/
│   ├── 0.jpg
│   ├── 1.jpg
│   └── ...
├── Seb/
│   ├── 0.jpg
│   ├── 1.jpg
│   └── ...
└── ...
```

### Step 2: Train Your Model

Train the model on your dataset:

```bash
python main.py
```

This script will:
- Load images from the `dataset/` folder
- Split data into training and validation sets (80/20 by default)
- Train a CNN with 3 convolutional layers
- Export the trained model to `model.tflite`
- Export class labels to `labels.txt`

**Model Architecture:**
- Input: 128x128 RGB images (normalized to 0-1)
- 3 Convolutional layers (32, 64, 64 filters)
- MaxPooling layers for dimensionality reduction
- Dense layers for classification
- Softmax output layer for class probabilities

### Step 3: Run Real-time Inference

Use your trained model for live predictions:

```bash
python run_tflife_opencv.py
```

**Instructions:**
- The webcam feed will open in a window
- Predictions will appear on the video feed when confidence > 50%
- Press `q` to quit

## Configuration

Edit `shared_variables.py` to customize training parameters:

```python
DATASET_FOLDER = "dataset"          # Folder containing training images
BATCH_SIZE = 32                     # Number of images per training batch
VALIDATION_SPLIT = 0.2              # Fraction of data for validation (20%)
TFLITE_FILE_NAME = "model.tflite"   # Output model filename
IMG_DIMENSIONS = (128, 128)         # Input image size
LABELS_FILE_NAME = "labels.txt"     # Output labels filename
EPOCHS = 40                         # Number of training epochs
DEBUG = False                       # Enable debug output
```

## How It Works

1. **Dataset Creation**: `dataset_maker.py` captures frames from your webcam and saves them organized by class labels.

2. **Model Training**: `main.py` uses TensorFlow/Keras to:
   - Load images from organized folders
   - Create a CNN architecture
   - Train the model with validation
   - Convert to TensorFlow Lite format for efficient deployment

3. **Inference**: `run_tflife_opencv.py` loads the `.tflite` model and:
   - Captures frames from webcam
   - Preprocesses images to match model input
   - Runs inference using TensorFlow Lite interpreter
   - Displays predictions with confidence scores

## Tips for Better Results

- **Capture diverse images**: Include various angles, lighting conditions, and backgrounds
- **Balance your dataset**: Try to have similar numbers of images per class
- **Adjust epochs**: More epochs may improve accuracy but can lead to overfitting
- **Image quality**: Ensure good lighting and clear images when capturing
- **Confidence threshold**: Modify the 0.5 threshold in `run_tflife_opencv.py` if needed

## Troubleshooting

- **Camera not working**: Ensure your webcam is connected and not being used by another application
- **Low accuracy**: Try collecting more training images or adjusting the number of epochs
- **Import errors**: Make sure all dependencies are installed: `pip install -r requirements.txt`
- **Model not found**: Ensure `main.py` has been run successfully to generate `model.tflite`
- **Camera freezing after first label**: This does happen sometimes, but the OpenCV library is still reading the camera, so you can still take images even if the camera is frozen visually.

## License

See the LICENSE file for details.

## Acknowledgments

This project demonstrates a local alternative to cloud-based Teachable Machine, allowing you to train and deploy image classification models entirely on your machine.
