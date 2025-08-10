# Task 1 — From Scratch Neural-Net Regression with NumPy

## Overview
This task implements a fully connected neural network **from scratch** using only NumPy to solve a regression problem on a noisy cubic dataset.

## Features
- Forward pass, backward pass, and parameter updates implemented manually.
- Mean Squared Error (MSE) loss.
- Stochastic Gradient Descent with adjustable learning rate and mini-batch size.
- ReLU activation function.
- Visualization of training loss and final predictions.

## Architecture
- Input layer: 1 neuron
- Hidden layers: Two layers, each with 64 neurons (ReLU)
- Output layer: 1 neuron (linear activation)

## How to Run
1. Install dependencies:
```bash
pip install numpy matplotlib
