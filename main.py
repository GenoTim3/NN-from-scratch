import numpy as np
from neural_net import NeuralNet
from utils import plot_loss

# XOR input and output
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# Create neural network
nn = NeuralNet(input_size=2, hidden_size=2, output_size=1, lr=0.1)

# Train model
nn.train(X, y, epochs=20000)

# Show loss graph
plot_loss(nn.loss_history)

# Print final predictions
print("\nFinal Predictions:")
for sample in X:
    pred = nn.predict(sample.reshape(1, -1))[0][0]
    print(f"{sample} -> {pred:.4f}")
