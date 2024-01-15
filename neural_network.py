# Neural network from scratch (NumPy only)
import numpy as np


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


class NeuralNetwork:
    def __init__(self, layer_sizes, seed=42):
        rng = np.random.default_rng(seed)
        self.weights = [rng.normal(0, np.sqrt(2 / n), (n, m))
                        for n, m in zip(layer_sizes[:-1], layer_sizes[1:])]
        self.biases = [np.zeros((1, m)) for m in layer_sizes[1:]]
        self.activations = []

    def forward(self, x):
        self.activations = [x]
        a = x
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            a = relu(a @ w + b)
            self.activations.append(a)
        z = a @ self.weights[-1] + self.biases[-1]
        self.activations.append(1 / (1 + np.exp(-z)))
        return self.activations[-1]

    def predict(self, x):
        return (self.forward(x) > 0.5).astype(int)


if __name__ == '__main__':
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)  # XOR
    net = NeuralNetwork([2, 8, 1])
    print(net.predict(X).ravel())
