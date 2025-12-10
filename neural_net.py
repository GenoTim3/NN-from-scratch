import numpy as np

class NeuralNet:
    def __init__(self, input_size, hidden_size, output_size, lr=0.1):
        self.lr = lr
        
        # Initialize weights
        self.W1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros((1, hidden_size))
        
        self.W2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros((1, output_size))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def forward(self, X):
        self.z1 = X.dot(self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)

        self.z2 = self.a1.dot(self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)

        return self.a2

    def backward(self, X, y):
        m = y.shape[0]

        # Output layer error
        error2 = (self.a2 - y)
        dW2 = self.a1.T.dot(error2)
        db2 = np.sum(error2, axis=0, keepdims=True)

        # Hidden layer error
        error1 = error2.dot(self.W2.T) * self.sigmoid_derivative(self.a1)
        dW1 = X.T.dot(error1)
        db1 = np.sum(error1, axis=0, keepdims=True)

        # Update weights
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    def train(self, X, y, epochs=10000):
        self.loss_history = []

        for epoch in range(epochs):
            output = self.forward(X)
            loss = np.mean((y - output) ** 2)
            self.loss_history.append(loss)

            self.backward(X, y)

            if epoch % 2000 == 0:
                print(f"Epoch {epoch} - Loss: {loss:.4f}")


    def predict(self, X):
        return self.forward(X)
