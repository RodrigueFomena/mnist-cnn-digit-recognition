# Handwritten Digit Recognition with a CNN

Teaching a computer to read handwritten digits, from raw pixels to a reusable model.

This project builds, trains and evaluates a Convolutional Neural Network (CNN) on the MNIST dataset with PyTorch, following the CRISP-DM methodology from problem definition to deployment.

<p align="center">
  <img src="assets/sample_digits.png" alt="Sample MNIST digits" width="85%">
</p>

## Overview

| | |
|---|---|
| **Problem** | Classify 28×28 grayscale images of handwritten digits into 10 classes (0 to 9) |
| **Dataset** | [MNIST](https://en.wikipedia.org/wiki/MNIST_database): 70,000 images (60,000 train, 10,000 test) |
| **Model** | Custom CNN (2 convolutional blocks + 2 dense layers, about 420,000 parameters) |
| **Framework** | PyTorch |
| **Result** | 99.05% accuracy on unseen test images (target: at least 98%) |
| **Training time** | A few minutes on a standard laptop CPU |

## Motivation

Reading handwritten digits is easy for a human but hard to solve with hand-written rules. It is a classic example of a problem that becomes simple when a model learns from examples instead. Real-world applications include sorting mail by postal code and reading amounts on bank cheques.

The repository is written to be accessible to learners and curious readers, while showing a structured, reproducible workflow:

- a commented notebook that walks through every step of a Deep Learning project;
- a methodology based on CRISP-DM, the most widely used framework for data science projects;
- an honest evaluation on a held-out test set, with per-class metrics and error analysis.

## How it works

A Convolutional Neural Network looks at an image the way an inspector would with a small magnifying glass:

1. The first layers slide small filters over the image and detect simple patterns such as edges, lines and dots.
2. Deeper layers combine these patterns into shapes such as curves, loops and corners.
3. The final layers combine the shapes to make a decision, for example "this is an 8, with 97% confidence".

The network is never told what a loop or a line is. It discovers these patterns by itself by studying 54,000 labelled examples and gradually correcting its mistakes.

<p align="center">
  <img src="assets/cnn_architecture.png" alt="CNN architecture" width="95%">
</p>

## Methodology: CRISP-DM

```mermaid
flowchart LR
    A[1. Business<br>Understanding] --> B[2. Data<br>Understanding]
    B --> C[3. Data<br>Preparation]
    C --> D[4. Modeling]
    D --> E[5. Evaluation]
    E --> F[6. Deployment]
    E -.->|iterate| A
```

| Phase | What was done |
|---|---|
| **1. Business Understanding** | Defined the goal (10-class image classification) and the success criterion (test accuracy of at least 98%) |
| **2. Data Understanding** | Explored the images, checked class balance and pixel statistics |
| **3. Data Preparation** | Normalized pixels, split into train / validation / test sets (54k / 6k / 10k), built mini-batch loaders |
| **4. Modeling** | Designed and trained a CNN with the Adam optimizer and cross-entropy loss, monitored learning curves |
| **5. Evaluation** | Measured accuracy, per-class precision / recall / F1-score, confusion matrix, inspected errors |
| **6. Deployment** | Saved the trained model and wrote a reusable prediction function |

## Results

The model reaches **99.05% accuracy** on the 10,000 test images it never saw during training (95 errors), above the 98% target.

<table>
<tr>
<td width="50%"><img src="assets/learning_curves.png" alt="Learning curves"></td>
<td width="50%"><img src="assets/confusion_matrix.png" alt="Confusion matrix"></td>
</tr>
<tr>
<td align="center"><i>Validation loss is lowest at epoch 4 and rises slightly at epoch 5, an early sign of overfitting</i></td>
<td align="center"><i>Almost all predictions lie on the diagonal</i></td>
</tr>
</table>

### Error analysis

Most errors occur on digits that are genuinely ambiguous, such as a 4 with a closed top that resembles a 9, or a 7 without its bar that resembles a 1. Many of these would also confuse a human reader.

<p align="center">
  <img src="assets/misclassified.png" alt="Misclassified examples" width="90%">
</p>

### Example prediction

<p align="center">
  <img src="assets/prediction_example.png" alt="Prediction example" width="75%">
</p>

## Getting started

### Run in the browser

The notebook can be run without any installation in [Google Colab](https://colab.research.google.com/github/RodrigueFomena/mnist-cnn-digit-recognition/blob/master/notebooks/mnist_cnn_crisp_dm.ipynb). Open the link, then select *Runtime > Run all*.

### Run locally

Requirements: Python 3.13 (tested), PyTorch 2.6 or later.

```bash
# 1. Clone the repository
git clone https://github.com/RodrigueFomena/mnist-cnn-digit-recognition.git
cd mnist-cnn-digit-recognition

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 3. Install the dependencies
pip install -r requirements.txt

# 4. Open the notebook
jupyter notebook notebooks/mnist_cnn_crisp_dm.ipynb
```

The MNIST dataset (about 50 MB) is downloaded automatically on the first run.

## Project structure

```
mnist-cnn-digit-recognition/
├── notebooks/
│   └── mnist_cnn_crisp_dm.ipynb   # Full project, organized by CRISP-DM phase
├── assets/                        # Figures generated by the notebook
├── models/
│   └── mnist_cnn.pt               # Trained model weights and normalization parameters
├── requirements.txt
├── LICENSE
└── README.md
```

## Tech stack

| Purpose | Tools |
|---|---|
| Deep Learning | PyTorch, torchvision |
| Data handling | NumPy |
| Evaluation | scikit-learn |
| Visualization | Matplotlib |
| Environment | Python 3.13, Jupyter, PyCharm |

## Key learnings

- Structuring a Deep Learning project end to end with CRISP-DM, from problem definition to deployment
- How convolution, pooling, ReLU and dropout work together inside a CNN
- Writing a training loop from scratch in PyTorch (forward pass, loss, backpropagation, optimizer step)
- Keeping evaluation honest with a separate validation set and an untouched test set
- Going beyond a single accuracy number with per-class metrics, a confusion matrix and error analysis

## Next steps

- Data augmentation (random rotations and shifts)
- Early stopping on validation loss (the learning curves show it would stop at epoch 4)
- Batch Normalization
- Applying the same pipeline to Fashion-MNIST and CIFAR-10
- An interactive Streamlit app to draw a digit and get a live prediction
- Transfer learning on real-world images, such as satellite imagery or surface crack detection

## Acknowledgements

- MNIST dataset by Yann LeCun, Corinna Cortes and Christopher J. C. Burges
- The PyTorch and torchvision teams

## Author

**Rodrigue Ndountio Fomena**
Senior Data Analyst | M.Sc. Data Science | M.Sc. Geosciences
GitHub: [RodrigueFomena](https://github.com/RodrigueFomena)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
