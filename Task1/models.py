import numpy as np

class NeuralNet:
    def __init__(self, layer_sizes, learning_rate=0.01):
        """Initialize network architecture and parameters."""
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.params = self.initialize_weights()

    def initialize_weights(self):
        """Initialize weights with He initialization and biases as zeros."""
        params = {}
        for i in range(len(self.layer_sizes) - 1):
            params[f"W{i+1}"] = np.random.randn(
                self.layer_sizes[i], self.layer_sizes[i+1]
            ) * np.sqrt(2 / self.layer_sizes[i])
            params[f"b{i+1}"] = np.zeros((1, self.layer_sizes[i+1]))
        return params

    @staticmethod
    def relu(Z):
        return np.maximum(0, Z)

    @staticmethod
    def relu_derivative(Z):
        return Z > 0

    def forward(self, X):
        """Forward pass through the network."""
        cache = {"A0": X}
        A = X
        for i in range(1, len(self.layer_sizes)):
            Z = A @ self.params[f"W{i}"] + self.params[f"b{i}"]
            A = self.relu(Z) if i < len(self.layer_sizes) - 1 else Z  # Linear output
            cache[f"Z{i}"] = Z
            cache[f"A{i}"] = A
        return A, cache

    @staticmethod
    def compute_loss(y_pred, y_true):
        """Mean Squared Error loss."""
        return np.mean((y_pred - y_true) ** 2)

    def backward(self, y_pred, y_true, cache):
        """Backward pass for gradient computation."""
        grads = {}
        m = y_true.shape[0]
        dA = 2 * (y_pred - y_true) / m

        for i in reversed(range(1, len(self.layer_sizes))):
            dZ = dA if i == len(self.layer_sizes) - 1 else dA * self.relu_derivative(cache[f"Z{i}"])
            grads[f"dW{i}"] = cache[f"A{i-1}"].T @ dZ
            grads[f"db{i}"] = np.sum(dZ, axis=0, keepdims=True)
            dA = dZ @ self.params[f"W{i}"].T

        return grads

    def update_params(self, grads):
        """SGD parameter update."""
        for i in range(1, len(self.layer_sizes)):
            self.params[f"W{i}"] -= self.learning_rate * grads[f"dW{i}"]
            self.params[f"b{i}"] -= self.learning_rate * grads[f"db{i}"]

    def predict(self, X):
        """Generate predictions."""
        y_pred, _ = self.forward(X)
        return y_pred
