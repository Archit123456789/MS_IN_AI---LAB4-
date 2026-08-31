# Lab 4 — Neural Networks with PyTorch

This lab introduces PyTorch through two small machine learning tasks:

* **Day 1:** Regression using California Housing
* **Day 2:** Classification using Fashion-MNIST

The main goal is to understand what a deep-learning framework such as PyTorch automates compared with implementing gradient descent manually using NumPy.

---

## Project Structure

```text
lab4_neural_networks/
│
├── train.py
├── stage_a_regression.py
├── stage_b_classification.py
│
├── day1_regression_starter.ipynb
├── day2_classification_starter.ipynb
│
├── requirements.txt
├── README.md
├── .gitignore
│
├── stage_a.pt
│
└── data/
```

The `data/` directory contains the downloaded datasets and should not be committed to GitHub.

---

# Environment Setup

This project uses Python and PyTorch.

## 1. Create a virtual environment

From the project directory:

```bash
python3.13 -m venv .venv
```

## 2. Activate the virtual environment

On macOS/Linux:

```bash
source .venv/bin/activate
```

After activation, the terminal should show:

```text
(.venv)
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

The main packages used are:

* PyTorch
* torchvision
* NumPy
* pandas
* scikit-learn
* Matplotlib
* Jupyter
* ipykernel

---

# Day 1 — Regression

## Dataset

Day 1 uses the **California Housing** dataset from scikit-learn.

The dataset contains 8 numerical input features and a continuous target representing the median house value.

The data is split into training and test sets.

### Preprocessing

The features are standardized using `StandardScaler`.

The scaler is:

1. Fit only on the training data.
2. Used to transform the training data.
3. Reused to transform the test data.

This prevents information from the test set from leaking into the training process.

The target is reshaped from:

```text
(n,)
```

to:

```text
(n, 1)
```

so that its shape matches the MLP output.

---

## MLP Architecture

The Day 1 model is a small multilayer perceptron:

```text
8 input features
       ↓
Linear(8 → 32)
       ↓
ReLU
       ↓
Linear(32 → 1)
       ↓
Prediction
```

The model uses:

```python
nn.MSELoss()
```

as its loss function and:

```python
optim.Adam()
```

as its optimizer.

---

## Training

The training loop performs the following steps:

```text
Forward pass
     ↓
Calculate loss
     ↓
Zero gradients
     ↓
Backpropagation
     ↓
Optimizer step
```

The loss value is stored using `.item()` so that the computation graph is not retained for every epoch.

A training loss curve is plotted and the final test MSE is reported.

---

## NumPy Comparison

The PyTorch MLP is compared against a manually implemented NumPy linear regression model using the same preprocessed data.

The NumPy implementation manually calculates:

```python
grad_w
grad_b
```

and updates the parameters using gradient descent.

The PyTorch implementation instead uses:

```python
loss.backward()
optimizer.step()
```

This demonstrates how PyTorch's automatic differentiation and optimizers replace the manual gradient calculations.

Because California Housing is reasonably close to linear, the MLP is not expected to dramatically outperform the linear model.

---

# Day 2 — Classification

## Dataset

Day 2 uses the **Fashion-MNIST** dataset.

Fashion-MNIST contains grayscale images of clothing items.

Each image has dimensions:

```text
28 × 28
```

There are 10 classes:

```text
T-shirt/top
Trouser
Pullover
Dress
Coat
Sandal
Shirt
Sneaker
Bag
Ankle boot
```

---

## Data Split

The original training set is divided into:

```text
50,000 training images
10,000 validation images
```

The official:

```text
10,000 test images
```

are kept separate and are only used for final evaluation.

The training DataLoader is shuffled, while validation and test DataLoaders are not shuffled.

---

## MLP Architecture

The Fashion-MNIST classifier uses:

```text
28 × 28 image
       ↓
Flatten
       ↓
784 features
       ↓
Linear(784 → 128)
       ↓
ReLU
       ↓
Linear(128 → 10)
       ↓
10 class scores
```

The final layer produces raw scores, or logits.

No Softmax layer is added because `CrossEntropyLoss` performs the required log-softmax operation internally.

---

## Training and Validation

The model is trained using mini-batches.

For each training batch:

```text
optimizer.zero_grad()
        ↓
forward pass
        ↓
calculate loss
        ↓
loss.backward()
        ↓
optimizer.step()
```

After each training epoch, the model is evaluated on the validation set.

Two metrics are recorded:

* Training loss
* Validation accuracy

Both are plotted after training.

---

# Early Stopping

Early stopping is implemented using a patience mechanism.

The lab uses a patience of 3 epochs.

This means training stops when validation accuracy fails to improve for three consecutive epochs.

The best model state is saved whenever a new best validation accuracy is achieved.

The tensors are cloned when saving the state:

```python
best_state = {
    key: value.clone()
    for key, value in model.state_dict().items()
}
```

After training finishes, the best model state is restored.

This prevents the final model from replacing the best-performing validation model.

---

# Test Evaluation

After training and early stopping, the restored best model is evaluated on the test set.

The expected test accuracy is approximately:

```text
87–89%
```

Small differences are expected depending on the random initialization and training details.

---

# Confusion Matrix

A confusion matrix is generated using:

```python
confusion_matrix()
```

and displayed using:

```python
ConfusionMatrixDisplay
```

The confusion matrix is used for error analysis rather than simply as a visualization.

Fashion-MNIST classes such as:

```text
Shirt
T-shirt/top
Pullover
Coat
```

can be visually similar at the low 28×28 resolution, so confusion between these categories is reasonable.

---

# Key Concepts Demonstrated

This lab demonstrates several important machine-learning concepts.

### Data preprocessing

Training data is used to fit preprocessing transformations, while validation and test data are transformed using the same fitted transformation.

### Tensor shapes

Correct tensor shapes are important for both regression and classification.

### Automatic differentiation

PyTorch automatically computes gradients during:

```python
loss.backward()
```

### Optimization

The Adam optimizer updates model parameters using the calculated gradients.

### Training vs evaluation mode

The model uses:

```python
model.train()
```

during training and:

```python
model.eval()
```

during validation and testing.

### Disabling gradients

Inference uses:

```python
with torch.no_grad():
```

to avoid unnecessary gradient calculations.

### Validation tracking

Validation accuracy is measured after every epoch to monitor generalization.

### Early stopping

Training is stopped after a sustained lack of validation improvement.

### Error analysis

The confusion matrix shows which classes the model has difficulty distinguishing.

---

# Running the Project

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Then launch Jupyter:

```bash
jupyter notebook
```

or open the project in VS Code and open:

```text
day1_regression_starter.ipynb
```

and:

```text
day2_classification_starter.ipynb
```

Run each notebook from top to bottom.

Before final submission, restart the notebook kernel and run all cells again to confirm that the notebooks work from a clean state.

---

# Saved Model

The trained Day 1 model is saved as:

```text
stage_a.pt
```

using:

```python
torch.save(model.state_dict(), "stage_a.pt")
```

The model can later be reconstructed using the same architecture and loaded with:

```python
model.load_state_dict(torch.load("stage_a.pt"))
```

---

# Requirements

Install all required packages with:

```bash
pip install -r requirements.txt
```

The project requires:

```text
torch
torchvision
numpy
pandas
scikit-learn
matplotlib
jupyter
ipykernel
```

---

# GitHub

Before submission, make sure the repository is public and contains at least:

```text
train.py
stage_a_regression.py
stage_b_classification.py
day1_regression_starter.ipynb
day2_classification_starter.ipynb
requirements.txt
README.md
.gitignore
```

The dataset directory should not be committed.

The `.gitignore` should include:

```text
data/
__pycache__/
.venv/
.ipynb_checkpoints/
```

---

# Learning Outcome

The main lesson from this lab is that PyTorch does not remove the need to understand machine learning.

Instead, it automates repetitive and difficult numerical operations such as gradient calculation and parameter updates.

The programmer still needs to correctly:

* prepare the data,
* choose the model architecture,
* select the loss function,
* choose an optimizer,
* manage tensor shapes,
* separate training, validation, and test data,
* monitor validation performance,
* prevent overfitting,
* and interpret model errors.

The comparison between NumPy gradient descent and PyTorch makes the transition from manually implemented machine learning to framework-based deep learning explicit.
