import numpy as np
from lib.functions import tanh, tanh_deriv, sigmoid, sigmoid_deriv, mse_loss, mse_loss_deriv, zero_or_one
from lib.nn import NeuralNetwork

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
y = np.array([[0], [1], [1], [0]])

layers = [
    {
        "input_size": 2,
        "output_size": 3,
        "activation": tanh,
        "activation_deriv": tanh_deriv
    },
    {
        "input_size": 3,
        "output_size": 1,
        "activation": sigmoid,
        "activation_deriv": sigmoid_deriv
    }
]

epochs = 1000
learning_rate = 0.5
epoch_print_interval = 100
error = mse_loss
error_deriv = mse_loss_deriv
prediction_function = zero_or_one

nn = NeuralNetwork(X, y, layers, learning_rate, error, error_deriv, prediction_function, 42)
nn.train(epochs, epoch_print_interval)
print(nn.get_weights_and_biases())