# Molecular Solubility Predictor (Graph Neural Network)

An AI-powered tool that predicts the aqueous solubility of chemical molecules directly from their SMILES strings using a state-of-the-art **Graph Neural Network (AttentiveFP)**.

## Overview

Molecules are mathematically represented as **Graphs** (Atoms = Nodes, Bonds = Edges). This project translates text-based chemical formulas (SMILES) into molecular graphs, extracts complex node and edge features, and feeds them into an AttentiveFP network to learn which specific structures drive solubility.

## Tech Stack
* **PyTorch & PyTorch Geometric**: Deep learning framework and Graph Neural Network architecture (AttentiveFP).
* **RDKit**: Cheminformatics library used to process SMILES strings and extract 18+ mathematical atom and bond features.
* **Pandas & Matplotlib**: Data handling and visualization.

## Files
* `data_processor.py`: Uses RDKit to convert SMILES strings into PyTorch Geometric `Data` objects, extracting atom features (mass, ring status, hybridization) and bond features (type, conjugation).
* `model.py`: Defines the `AttentiveFP` neural network architecture.
* `train.py`: The training loop. Downloads the ESOL dataset, trains the model for 300 epochs using a learning rate scheduler, saves the weights, and generates a Parity Plot.
* `predict.py`: A standalone inference script to predict the solubility of new, unseen molecules.

## Installation
Ensure you have Python installed, then install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Training the Model
To train the model from scratch, run the training script. This will automatically download the ESOL dataset, train the AttentiveFP model, save the weights to `solubility_gnn.pt`, and generate a `parity_plot.png` showing the model's accuracy.
```bash
python train.py
```

### 2. Predicting Solubility
Once the model is trained, you can predict the solubility of any molecule by passing its SMILES string to the prediction script.

**Command Line Mode:**
```bash
python predict.py "CCO"
```

**Interactive Mode:**
```bash
python predict.py
```
