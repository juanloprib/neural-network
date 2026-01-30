import numpy as np

class NeuralNetwork:
    
    def __init__(
        self,
        X,
        y,
        layers,
        learning_rate=0.01,
        error_function=None,
        error_deriv=None,
        prediction_function=None,
        seed=42
    ):
        np.random.seed(seed)
        self.layers = layers
        self.learning_rate = learning_rate
        self.error_function = error_function
        self.error_deriv = error_deriv
        self.prediction_function = prediction_function
        self.weights = []
        self.biases = []
        self.zs = []
        self.activations = []
        self.X = X
        self.y = y
        self._initialize_weights_and_biases()

    def _initialize_weights_and_biases(self):
        for layer in self.layers:
            W = np.random.randn(layer["input_size"], layer["output_size"]) * np.sqrt(1 / layer["input_size"])
            b = np.zeros((1, layer["output_size"]))
            self.weights.append(W)
            self.biases.append(b)

    def forward(self):
        self.zs = []
        self.activations = [self.X]
        for i, layer in enumerate(self.layers):
            z = self.activations[i] @ self.weights[i] + self.biases[i]
            self.zs.append(z)
            a = layer["activation"](z)
            self.activations.append(a)

    def backward(self):
        deltas = [None] * len(self.layers)
        for i in reversed(range(len(self.layers))):
            if i == len(self.layers) - 1:
                dloss_da = self.error_deriv(self.activations[-1], self.y)
            else:
                dloss_da = deltas[i + 1] @ self.weights[i + 1].T

            da_dz = self.layers[i]["activation_deriv"](self.zs[i])
            deltas[i] = dloss_da * da_dz

            dloss_dW = self.activations[i].T @ deltas[i]
            dloss_db = np.sum(deltas[i], axis=0, keepdims=True)

            self.weights[i] -= self.learning_rate * dloss_dW
            self.biases[i] -= self.learning_rate * dloss_db

    def train(self, epochs=1000, epoch_print_interval=100):
        for epoch in range(epochs):
            self.forward()
            prediction = self.prediction_function(self.activations[-1])
            loss = self.error_function(self.activations[-1], self.y)
            self.backward()

            if epoch % epoch_print_interval == 0:
                print(f"Epoch {epoch}, Loss: {loss}")
                print(f"Predictions:\n{prediction}\n")
                print(f"Error:\n{prediction - self.y}\n")
            
        print("Training complete.")

    def predict(self, X_new):
        a = X_new
        for i, layer in enumerate(self.layers):
            z = a @ self.weights[i] + self.biases[i]
            a = layer["activation"](z)
        return self.prediction_function(a)
    
    def get_weights_and_biases(self):
        return self.weights, self.biases
