# Incorporating neural networks in target tracking

This repository contains the implementation of a novel approach to target tracking using recurrent neural networks (RNNs) within the Probabilistic Data Association (PDA) target tracking algorithm. It aims to compare the performance of this method with the state-of-the-art Constant Velocity Model (CVM) in scenarios with noisy and nonlinear target trajectories.

## Project Overview

### Problem Statement

Target tracking traditionally relies on simple linear models like the CVM, which often struggle with complex dynamics. This project explores replacing the CVM with a recurrent neural network, specifically Long Short-Term Memory (LSTM) or Gated Recurrent Unit (GRU), to improve prediction accuracy. The integration of RNNs introduces challenges due to their nonlinearity and sensitivity to errors in estimated states.

### Key Contributions
1. **Data Generation**: Development of a sophisticated track generator for creating synthetic, nonlinear target trajectories.
2. **Neural Network Model**: Design, training, and evaluation of RNN architectures optimized for state prediction tasks.
3. **Integration with PDA**: Modification of the PDA algorithm to accommodate nonlinear predictions from the neural network.
4. **Performance Comparison**: Quantitative evaluation of neural network-based prediction versus the CVM in both standalone prediction and integrated tracking tasks.

## Directory Structure
```
.
├── config.py                   # Configuration constants and settings
├── constants.py                # Project-specific constants
├── DataGenerator/              # Tools for synthetic data generation
│   ├── MeasurementGenerator.py
│   ├── TrackGenerator.py
├── data-preview/               # Sample datasets for preview
│   ├── track_0.txt
│   └── track_1.txt
├── logs/                       # Logging directory
│   └── optuna.log
├── NeuralNetwork/              # Neural network implementation and utilities
│   ├── bestHyperparameters.py
│   ├── RecurrentModel.py
│   ├── trainAndEvaluate.py
│   ├── TrajectoryDataLoader.py
│   ├── TrajectoryDataset.py
│   ├── TrainedRecurrentModel.py
│   └── saved-models/
│       └── best_model.pth      # Trained neural network model
├── scripts/                    # Automation scripts
│   ├── generate-data.py        # Generate trajectory data
│   ├── train.py                # Train neural network
│   ├── tune-hyperparameters.py # Optimize hyperparameters
├── showcases/                  # Jupyter notebooks for analysis and visualization
│   ├── nn-vs-cvm.ipynb         # Comparison of neural network and CVM
│   └── pdann-vs-pdacvm.ipynb   # Analysis of PDA-NN vs PDA-CVM
├── Tracker/                    # Target tracking algorithms
│   ├── CVM.py
│   ├── PDACVM.py
│   ├── PDANN.py
│   ├── PDANN_allcubature.py
├── README.md                   # Project description
└── report.pdf                  # Detailed project report
```

## Usage Instructions

### Data Generation
To generate synthetic trajectory data:

- Run the Bash script:
    ```bash
    ./scripts/generate-data.sh
    ```
- Alternatively, execute the Python script directly:
    ```bash
    python scripts/generate-data.py
    ```

The generated data are located in the `data/` directory.

You can also preview the data in the `data-preview/` directory.


### Neural Network Training
To train the neural network model:
- Run the Bash script:
    ```bash
    ./scripts/train.sh
    ```
- Alternatively, execute the Python script directly:
    ```bash
    python scripts/train.py
    ```

### Hyperparameter Tuning
Optimize the neural network’s hyperparameters using Bayesian optimization:
```bash
./scripts/tune-hyperparameters.sh
```

### Model Evaluation
Jupyter notebooks in the `showcases/` directory provide detailed comparisons of the neural network and CVM:
- **`nn-vs-cvm.ipynb`**: Prediction performance comparison.
- **`pdann-vs-pdacvm.ipynb`**: Evaluation within the PDA framework.

## Results Summary

### Prediction Performance
- The neural network demonstrates significantly lower mean squared error (MSE) than the CVM for nonlinear trajectories.
- The neural network accurately captures sinusoidal motion where the CVM struggles.

### Tracking Performance
- While promising in standalone predictions, the neural network underperformed in tracking due to propagated estimation errors.
- This highlights the robustness of the CVM’s simplicity despite its limitations in handling complex dynamics.

## Future Work
- Experiment with alternative architectures and error mitigation strategies to better integrate neural networks into tracking systems.
- Extend the analysis to multi-target tracking scenarios and cluttered environments.

For more detailed insights, refer to the [project report](report.pdf).