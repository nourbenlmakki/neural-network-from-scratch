# Neural Network from Scratch

## Overview

A feedforward neural network implemented using Python and NumPy, without relying on deep learning frameworks such as TensorFlow or PyTorch.

## Features

- Forward propagation
- Backpropagation
- Gradient descent
- ReLU activation function
- Weight and bias optimisation
- Mean squared error loss function
- Training and testing on separate synthetic datasets
- Training loss visualisation

## Technologies Used

- Python
- NumPy
- Matplotlib

## Network Architecture

- Input layer: 2 inputs
- Hidden layer: 3 neurons
- Output layer: 1 neuron
- Training epochs: 5,000

## Results

The neural network successfully matched all four unseen test targets to the displayed precision.

| Inputs | Prediction | Expected |
|--------|------------|----------|
| [6, 7] | 260.0 | 260.0 |
| [2, 2] | 80.0 | 80.0 |
| [4, 3] | 140.0 | 140.0 |
| [7, 8] | 300.0 | 300.0 |

Test mean squared error: approximately 2.29 × 10⁻²⁴.

## Training Loss

![Training Loss](training_loss.png)

## Installation and Usage

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the neural network:

```bash
python3 main.py
```

## Learning Objectives

This project was developed to build a practical understanding of the mathematical foundations of neural networks, including forward propagation, backpropagation, gradient descent and weight optimisation.

## Limitations and Future Improvements

- The current model uses a small synthetic dataset.
- Train and evaluate the model on larger, more complex datasets.
- Experiment with different activation functions.
- Explore alternative network architectures.
- Extend the implementation to classification problems.