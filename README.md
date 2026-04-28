# ACE GNN for Molecular Property Prediction

This project implements the **Adaptive Contextual Echo (ACE) GNN** architecture for predicting molecular properties on batched graph representations.

## Core Features

1. **Adaptive Contextual Echo (ACE)**: A highly-efficient graph neural network layer isolating direct 1-hop interactions alongside long-range K-hop echo signals with learnable distance decay.
2. **Dynamic Structural Roles**: Computes structural context (e.g. topology/degree proxies) purely on-the-fly and projects them to condition the attention weights, without needing expensive dataset recompilation.
3. **Versatile Regimes**: Completely compatible with Binary Classification (BACE, HIV, etc), Regression (ESOL, Lipophilicity), and Multitask objectives (ClinTox, Tox_21) out-of-the-box using the PyTorch Geometric platform.

## Requirements

```text
PyTorch >= 1.12.0
torch-geometric >= 2.0.4
rdkit >= 2019.03.4
pandas
pyyaml
```

## Configuration

The default execution paths, baseline architectures, and hyper-parameters are defined via the `config/config.yaml` file.
You can use it to set up different default runs securely.

```yaml
# Target dataset objective and general parameters
name: BBBP # Choose dataset: BACE, BBBP, HIV, Lipophilicity, ESOL, ClinTox, SIDER, Tox_21
out_path: ./outputs # Output path for training logs and checkpoints
type_split: scaffolds # Split strategy ('random' or 'scaffolds')
epochs: 25 # Total number of training epochs
patience: 12 # Early stopping patience
batch_size: 64 # Batch size per iteration
num_workers: 8 # Dataloader workers
learning_rate: 0.001 # Adam optimizer learning rate
seed: 0 # Random seed for reproducibility

# Architecture Definition
model: ace # Network architecture: 'ace'
max_hop: 16 # Hop distance limit for Echo message aggregation branch
hidden_dim: 64 # Dimensionality of the projected node embeddings
use_echo: true # Enable Echo tracking branches
use_role: true # Compute and embed dynamic structural node roles
learnable_decay: true # Explicit learnable exponential distance-decay coefficient
layers: [2, 2] # Number of Message Passing blocks per stage segment
filt_sizes: [64, 64] # Channel/Features sizes transitioning between stage segments
```

## Running Training

With the parameters set in `config/config.yaml`, you can simply run the script directly:

```bash
python run_training.py
```

**Overriding the config via CLI (Optional)**:
If you want to quickly test a different configuration without editing the `config.yaml` file, you can pass arguments directly via the command line to override the config file:

```bash
# Example: Quickly test a different dataset
python run_training.py --name ClinTox

# Example: Run an ablation without the echo branch (1-hop only)
python run_training.py --max_hop 1
```

## Ablation Testing

Because ACE is completely modularly decoupled, ablating its core features is straight-forward.

- **Removing Echo Branch (1-hop only)**: You can restrict the hop distance to disable the echo branch entirely during execution.

```bash
python run_training.py --model ace --max_hop 1
```

- **Disabling Role Embeddings/Explicit Decays**: You can pass the appropriate CLI flags to turn off these mechanisms dynamically:

```bash
python run_training.py --use_role False --learnable_decay False
```
