# Quantum GAN Project

A comprehensive exploration of Generative Adversarial Networks (GANs) with both classical and quantum implementations. This project compares a traditional PyTorch-based GAN trained on MNIST digits with a cutting-edge quantum GAN leveraging Qiskit for quantum circuit simulation.

## Project Overview

This project demonstrates two distinct approaches to generative modeling:

1. **Classical GAN (GAN.py)** - A traditional generative adversarial network using fully connected neural networks
2. **Quantum GAN (QuantumGAN.py)** - A hybrid quantum-classical GAN using quantum circuits and classical neural networks

## Directory Structure

```
QuantumGANProject/
├── GAN.py                    # Classical GAN implementation
├── QuantumGAN.py             # Quantum GAN implementation
├── requirements.txt          # Project dependencies
├── test.ipynb               # Jupyter notebook for experimentation
├── data/
│   └── MNIST/               # MNIST dataset storage
│       └── raw/             # Raw MNIST binary files
├── generated_samples/       # Generated samples during training
│   └── First run/           # Historical results
└── training_plots/          # Training visualization plots
```

## Features

### Classical GAN Implementation (GAN.py)

- **Architecture**: Fully connected neural networks with 2 hidden layers
  - Generator: `100 → 256 → 256 → 784 (28×28 MNIST)`
  - Discriminator: `784 → 256 → 256 → 1`
  
- **Key Features**:
  - MNIST dataset integration with automatic download
  - CUDA support for GPU acceleration (with fallback to CPU)
  - Batch training with configurable hyperparameters
  - Real-time loss tracking and visualization
  - Timestamped output organization for easy experiment tracking
  - Sample generation and visualization at each epoch
  
- **Hyperparameters**:
  - Latent dimension: 100
  - Hidden dimension: 256
  - Batch size: 100
  - Epochs: 100
  - Learning rate: 0.0003
  - Optimizer: Adam
  - Loss function: Binary Cross-Entropy (BCE)

- **Output**:
  - Training loss plots saved with timestamp
  - 16-sample grid images generated at each epoch
  - Comprehensive epoch statistics (loss values, computation time)

### Quantum GAN Implementation (QuantumGAN.py)

- **Quantum Architecture**:
  - 2D probability distribution learning using quantum circuits
  - EfficientSU2 ansatz with parameterized quantum gates (6 repetitions)
  - Qiskit-based quantum circuit simulation
  - Statevector sampling for result extraction
  
- **Key Features**:
  - Hybrid classical-quantum approach:
    - Quantum Generator: Learns to generate 2D probability distributions
    - Classical Discriminator: PyTorch neural network (20 hidden units)
  - 2D Gaussian target distribution modeling
  - Relative entropy tracking for convergence analysis
  - 3D surface visualization of probability distributions
  - CDF (Cumulative Distribution Function) comparison analysis
  
- **Hyperparameters**:
  - Number of dimensions: 2
  - Discrete values per dimension: 8 (64 total samples)
  - Number of qubits: 6
  - Training epochs: 50
  - Learning rate: 0.01
  - Adam optimizer with momentum parameters (β₁=0.7, β₂=0.999)
  - Weight decay: 0.005

- **Output**:
  - Real vs. generated probability distributions (3D surface plots)
  - CDF comparisons showing goodness of fit
  - Difference analysis between real and generated CDFs
  - Loss curves for both generator and discriminator
  - Relative entropy progression during training

## Installation

### Prerequisites
- Python 3.8 or higher
- pip or conda package manager
- (Optional) NVIDIA GPU with CUDA for faster classical GAN training

### Setup

1. Clone or navigate to the project directory:
```bash
cd QuantumGANProject
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

For quantum GAN functionality, also install Qiskit packages:
```bash
pip install qiskit qiskit-machine-learning qiskit-aer scipy
```

## Usage

### Running the Classical GAN

```bash
python GAN.py
```

This will:
- Automatically download MNIST dataset to `data/MNIST/`
- Display CUDA availability and GPU information
- Train for 100 epochs
- Generate sample images at each epoch in `generated_samples/run_[timestamp]/`
- Save training loss plots to `training_plots/`

Expected runtime: ~30 minutes (GPU) to several hours (CPU)

### Running the Quantum GAN

```bash
python QuantumGAN.py
```

This will:
- Initialize a 2D Gaussian target distribution
- Train a hybrid quantum-classical GAN for 50 epochs
- Display real-time training progress with loss curves
- Visualize generated vs. real probability distributions
- Compare CDFs and calculate entropy metrics

Expected runtime: ~10-20 minutes

### Jupyter Notebook

Open and run `test.ipynb` for interactive experimentation with both implementations:

```bash
jupyter notebook test.ipynb
```

## Results

### Classical GAN Results

The classical GAN learns to generate MNIST-like handwritten digits through adversarial training:
- Progressive improvement in generated sample quality over epochs
- Decreasing loss values indicating better generator-discriminator balance
- Realistic digit generation after sufficient training

**Output**: 16-sample grids saved per epoch in timestamped folders

### Quantum GAN Results

The quantum GAN learns to approximate a 2D Gaussian distribution:
- Generated probability distribution converges toward the true distribution
- Entropy metrics quantify the approximation quality
- CDF analysis reveals how closely the generated samples match the target
- Quantum circuit parameters are optimized to maximize discriminator fooling

**Output**: 
- 3D surface plots of probability distributions
- CDF comparison visualizations
- Entropy convergence curves

## Technical Details

### Classical GAN - Training Process

The training loop alternates between:

1. **Discriminator training**:
   - Evaluate real images → maximize correct classification
   - Evaluate fake images → minimize false positives
   - Combined loss guides network to distinguish real from fake

2. **Generator training**:
   - Create fake samples from random noise
   - Fool discriminator into classifying fakes as real
   - Gradient flow drives generator to improve

### Quantum GAN - Training Process

1. **Generator (Quantum Circuit)**:
   - Parameterized quantum circuit generates probability distributions
   - Parameters optimized via gradient descent
   - Output sampled to obtain discrete probability distribution

2. **Discriminator (Classical Network)**:
   - Distinguishes real samples from generated samples
   - Weighted adversarial loss guides both networks

## Dependencies

- **torch** ≥1.9.0 - Deep learning framework for classical GAN
- **torchvision** ≥0.10.0 - Computer vision utilities and MNIST dataset
- **matplotlib** ≥3.4.0 - Visualization and plotting
- **numpy** ≥1.19.0 - Numerical computing
- **qiskit** - Quantum circuit framework (for quantum GAN)
- **qiskit-machine-learning** - Quantum ML utilities
- **scipy** - Scientific computing (distributions, entropy)

## Author & Course

**Course**: Duke University Quantum Computing House Course  
**Semester**: Spring 2025 (Second Semester, Freshman Year)  
**Topic**: Quantum Machine Learning - Generative Models

## Future Enhancements

- [ ] Implement more sophisticated quantum circuit architectures
- [ ] Extend classical GAN to generate higher-resolution images (CIFAR-10, CelebA)
- [ ] Add progressive training for better convergence
- [ ] Implement Wasserstein GAN for improved training stability
- [ ] Compare quantum vs. classical performance metrics
- [ ] Add noise robustness analysis for quantum circuit
- [ ] Implement conditional GANs for class-specific generation

## References

- Goodfellow et al. "Generative Adversarial Networks" (2014)
- Qiskit Machine Learning Documentation
- PyTorch Documentation

## Notes

- The classical GAN uses 28×28 flattened images (784 dimensions)
- The quantum GAN operates on discrete 2D probability distributions (8×8 grid)
- GPU acceleration significantly reduces training time for the classical GAN
- Quantum circuit simulation is performed classically using Qiskit's statevector simulator
- Random seeds are fixed for reproducibility in both implementations
