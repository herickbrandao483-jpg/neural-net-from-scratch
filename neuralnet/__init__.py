"""neuralnet -- rede neural do zero, so com NumPy.

Um framework minimo no estilo "camadas empilhadas", escrito para ser lido:
cada derivada esta explicita no ``backward`` da camada e verificada
numericamente por ``neuralnet.gradcheck``.

Uso tipico::

    import numpy as np
    from neuralnet import Network, Dense, Tanh, MSELoss, Adam

    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0.0], [1.0], [1.0], [0.0]])

    net = Network([Dense(2, 8, activation="tanh"), Tanh(), Dense(8, 1)],
                  loss=MSELoss())
    net.fit(X, y, optimizer=Adam(lr=0.05), epochs=500, batch_size=4)
    print(net.predict(X).round(3))
"""

from .gradcheck import (
    GradCheckResult,
    build_probe_network,
    check_layer_input_gradient,
    numerical_gradient_check,
    perturb_free_inputs,
    relative_error,
)
from .layers import Dense, Dropout, Layer, ReLU, Sigmoid, Softmax, Tanh, softmax
from .losses import CrossEntropyLoss, Loss, MSELoss, one_hot
from .network import History, Network
from .optimizers import SGD, Adam, Optimizer

__version__ = "0.1.0"

__all__ = [
    # camadas
    "Layer",
    "Dense",
    "ReLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "Dropout",
    "softmax",
    # perdas
    "Loss",
    "MSELoss",
    "CrossEntropyLoss",
    "one_hot",
    # otimizadores
    "Optimizer",
    "SGD",
    "Adam",
    # rede
    "Network",
    "History",
    # verificacao do gradiente
    "numerical_gradient_check",
    "check_layer_input_gradient",
    "build_probe_network",
    "perturb_free_inputs",
    "relative_error",
    "GradCheckResult",
    "__version__",
]
