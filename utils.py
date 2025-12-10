import numpy as np
import matplotlib.pyplot as plt

def plot_loss(losses):
    """Plot training loss over time."""
    plt.plot(losses)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.show()

def normalize(X):
    """Normalize features between 0 and 1."""
    return (X - np.min(X)) / (np.max(X) - np.min(X))

def train_test_split(X, y, test_ratio=0.2):
    """Simple split of dataset into training and testing sets."""
    indices = np.random.permutation(len(X))
    test_size = int(len(X) * test_ratio)

    test_idx = indices[:test_size]
    train_idx = indices[test_size:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
