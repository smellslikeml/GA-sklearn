# syntax=docker/dockerfile:1.4

# ---- Builder Stage ----
# Use the devel image to get build tools like git
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel as builder

# Pin the repository version for reproducible builds
ARG GA_SKLEARN_REPO=https://github.com/ruid7181/GA-sklearn.git
ARG GA_SKLEARN_COMMIT=b7a8d83d1000631e5f8f553f1754020a455a1631

# Create and activate a virtual environment for clean dependency management
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

WORKDIR /app

# Install git, clone the specific commit, install dependencies, and clean up
RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    git clone ${GA_SKLEARN_REPO} . && \
    git checkout ${GA_SKLEARN_COMMIT} && \
    rm -rf .git && \
    pip install --no-cache-dir -r requirements.txt && \
    apt-get purge -y --auto-remove git && \
    rm -rf /var/lib/apt/lists/*


# ---- Final Stage ----
# Use a smaller runtime image for the final container
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

ENV CUDA_HOME=/usr/local/cuda-12.1
WORKDIR /app

# Copy the virtual environment from the builder stage
ENV VIRTUAL_ENV=/opt/venv
COPY --from=builder $VIRTUAL_ENV $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Copy application code from the builder stage
COPY --from=builder /app /app

# Create a self-contained Python script to run the core demo.
# This version adds seeding for reproducibility and argparse for flexibility.
COPY --chmod=755 <<'PYTHON' /app/run_demo.py
#!/usr/bin/env python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import sys
import torch
import numpy as np
import argparse

# --- Utility Functions ---
def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# --- Argument Parsing ---
def parse_args():
    parser = argparse.ArgumentParser(description="GA-sklearn Demo Experiment")
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--epochs', type=int, default=30, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Training batch size')
    parser.add_argument('--lr', type=float, default=5e-3, help='Learning rate')
    parser.add_argument('--d_model', type=int, default=32, help='Model dimension')
    return parser.parse_args()

# --- Main Execution ---
if __name__ == "__main__":
    args = parse_args()

    # Set seed for reproducibility
    set_seed(args.seed)

    # Add current directory to path to find local modules
    sys.path.append('.')
    from model.estimator import GARegressor

    print("--- Starting GA-sklearn Demo ---")
    print(f"Parameters: {vars(args)}")
    print(f"Using device: {'cuda:0' if torch.cuda.is_available() else 'cpu'}")

    # --- Step 1: Load and prepare the dataset ---
    print("\n[Step 1/3] Loading and preparing dataset...")
    tab_x = ['bathrooms', 'sqft_living', 'sqft_lot',
             'grade', 'condition', 'waterfront',
             'view', 'age']
    tab_l = ['UTM_X', 'UTM_Y']
    tab_y = ['log_price']

    # Load the tabular dataset from the cloned repo
    df = pd.read_csv(r'./data/tabular_datasets/cupum-demo.csv')

    # Normalize spatial coordinates
    df[tab_l] = df[tab_l].apply(
        lambda x: (x - x.min()) / (x.max() - x.min() + 1e-8)
    )

    # Train-Test split (using script's main seed for consistency)
    X, y = df[tab_x + tab_l], df[tab_y]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=args.seed)
    print("Dataset loaded and preprocessed.")


    # --- Step 2: Train the model ---
    print("\n[Step 2/3] Training the GeoAggregator model...")
    # Specify the hyperparameters for the GA model, using args for flexibility.
    params = {
        'x_cols': tab_x,
        'spa_cols': tab_l,
        'y_cols': tab_y,
        'attn_variant': 'MCPA',
        'd_model': args.d_model,
        'n_attn_layer': 1,
        'idu_points': 1,
        'seq_len': 144,
        'attn_dropout': 0.05,
        'attn_bias_factor': None,
        'reg_lin_dims': [16, 1],
        'epochs': args.epochs,
        'lr': args.lr,
        'batch_size': args.batch_size,
        'verbose': True   # show model summary and training progress
    }

    # Initialize and train the GA model.
    model = GARegressor(**params)
    model.fit(X=X_train[tab_x], l=X_train[tab_l], y=y_train)
    print("Model training complete.")


    # --- Step 3: Test the model ---
    print("\n[Step 3/3] Evaluating the model on the test set...")
    # Predict on the test dataset. Set verbose=False for a cleaner output.
    y_pred, y_pred_std = model.predict(X=X_test[tab_x], l=X_test[tab_l], n_estimate=8, get_std=True, verbose=False)

    r2 = r2_score(y_true=y_test[tab_y], y_pred=y_pred)
    mae = mean_absolute_error(y_true=y_test[tab_y], y_pred=y_pred)

    print(f"\n--- Demo Results ---")
    print(f"R-squared: {r2:.4f}")
    print(f"Mean Absolute Error: {mae:.4f}")
    print(f"--- Demo Finished ---\n")
PYTHON

# Set the command to run the demo script. Default parameters will be used.
# To run with custom parameters, e.g.:
# docker run <image> python run_demo.py --epochs 50 --lr 1e-3
CMD ["python", "run_demo.py"]