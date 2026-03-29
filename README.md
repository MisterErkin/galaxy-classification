# Galaxy Classification

A machine learning project that classifies galaxy images into morphological types — **spiral**, **elliptical**, and **irregular** — using both classical computer vision techniques and deep learning with CNNs.

---

## Task Objective

Given an image of a galaxy, automatically predict its morphological class. This is a multi-class image classification task with practical applications in astrophysics research and large-scale sky survey automation.

---

## Dataset

**Galaxy Zoo** from [Kaggle](https://www.kaggle.com/c/galaxy-zoo-the-galaxy-challenge)

- Large-scale dataset of galaxy images labeled by volunteers via crowdsourcing
- Labels include morphological properties such as spiral arms, ellipticity, and irregular shapes
- Images are RGB JPEG files cropped around individual galaxies

---

## Methods

### 1. Classical Computer Vision + Machine Learning

#### Preprocessing
- Resize images to a fixed resolution (e.g., 64x64 or 128x128)
- Convert to grayscale or normalize RGB channels
- Apply Gaussian blur and center cropping to reduce noise

#### Feature Extraction
- **HOG** (Histogram of Oriented Gradients) — captures shape and edge structure
- **LBP** (Local Binary Patterns) — captures texture information
- **Color histograms** — captures global color distribution

#### Classification
- Support Vector Machine (SVM) with RBF kernel
- Random Forest
- k-Nearest Neighbors (k-NN)

---

### 2. Deep Learning with CNNs

#### Neural Network Training
- Architecture: Custom CNN or pretrained backbone (e.g., ResNet18, EfficientNet)
- Transfer learning with ImageNet weights (optional)
- Data augmentation: random flips, rotations, and color jitter
- Optimizer: Adam with learning rate scheduling
- Loss function: Cross-entropy
- Trained for ~20-50 epochs with early stopping

---

## Evaluation Metrics

| Metric     | Description                                               |
|------------|-----------------------------------------------------------|
| Accuracy   | Overall fraction of correctly classified samples          |
| Precision  | Per-class ratio of true positives to predicted positives  |
| Recall     | Per-class ratio of true positives to actual positives     |
| F1-Score   | Harmonic mean of precision and recall                     |
| ROC-AUC    | Area under the ROC curve (one-vs-rest for multi-class)    |
| Speed      | Inference time per image (ms) on CPU/GPU                  |

---

## Project Structure

```
galaxy-classification/
├── data/                   # Raw and processed dataset
│   ├── raw/                # Original images from Kaggle
│   └── processed/          # Resized and normalized images
├── notebooks/              # Jupyter notebooks for exploration and experiments
├── src/                    # Source code
│   ├── preprocess.py       # Image preprocessing utilities
│   ├── features.py         # Feature extraction (HOG, LBP, etc.)
│   ├── train_classical.py  # Train classical ML models
│   ├── train_cnn.py        # Train CNN models
│   └── evaluate.py         # Evaluation and metrics
├── models/                 # Saved model weights and checkpoints
├── results/                # Evaluation results and plots
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/MisterErkin/galaxy-classification.git
   cd galaxy-classification
   ```

2. **Create and activate a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux/macOS
   venv\Scripts\activate           # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## Dataset Download

1. Go to the [Galaxy Zoo Kaggle page](https://www.kaggle.com/c/galaxy-zoo-the-galaxy-challenge/data)
2. Accept the competition rules and download the dataset
3. Extract the archives and place the images in `data/raw/`

Alternatively, use the Kaggle CLI:
```bash
pip install kaggle
kaggle competitions download -c galaxy-zoo-the-galaxy-challenge
unzip galaxy-zoo-the-galaxy-challenge.zip -d data/raw/
```

---

## Example Run Commands

**Preprocess the dataset:**
```bash
python src/preprocess.py --input data/raw/ --output data/processed/ --size 128
```

**Train a classical ML model:**
```bash
python src/train_classical.py --data data/processed/ --model svm
```

**Train the CNN:**
```bash
python src/train_cnn.py --data data/processed/ --epochs 30 --batch-size 32
```

**Evaluate a trained model:**
```bash
python src/evaluate.py --model models/cnn_best.pth --data data/processed/test/
```

---

## Future Improvements

- Experiment with larger pretrained models (ResNet50, EfficientNet-B4, ViT)
- Use self-supervised or semi-supervised learning to leverage unlabeled galaxy images
- Apply class-weighted loss to handle label imbalance
- Incorporate uncertainty estimation (Monte Carlo Dropout or ensembles)
- Build an interactive demo with Gradio or Streamlit
- Extend to finer-grained morphology prediction using Galaxy Zoo 2 labels

---

## License

This project is for educational purposes.
