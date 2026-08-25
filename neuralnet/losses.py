"""Funcoes de perda.

Cada perda expoe:

* ``forward(pred, target) -> float`` (escalar, ja mediado pelo tamanho do lote)
* ``backward() -> np.ndarray`` com dL/d(pred), mesma forma de ``pred``

A media pelo tamanho do lote fica dentro da perda. Isso mantem a escala do
gradiente independente do ``batch_size``, o que por sua vez permite usar a
mesma taxa de aprendizado com lotes de tamanhos diferentes.
"""

from __future__ import annotations

import numpy as np

from .layers import softmax

__all__ = ["Loss", "MSELoss", "CrossEntropyLoss", "one_hot"]


def one_hot(y: np.ndarray, n_classes: int | None = None) -> np.ndarray:
    """Converte rotulos inteiros ``(N,)`` em matriz ``(N, C)`` de 0/1."""
    y = np.asarray(y).astype(int).ravel()
    if n_classes is None:
        n_classes = int(y.max()) + 1
    if y.size and (y.min() < 0 or y.max() >= n_classes):
        raise ValueError(f"rotulos fora do intervalo [0, {n_classes - 1}]")
    out = np.zeros((y.size, n_classes), dtype=np.float64)
    out[np.arange(y.size), y] = 1.0
    return out


class Loss:
    """Contrato comum das perdas."""

    def __init__(self) -> None:
        self._cache = None

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        raise NotImplementedError

    def backward(self) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, pred: np.ndarray, target: np.ndarray) -> float:
        return self.forward(pred, target)

    def __repr__(self) -> str:  # pragma: no cover - cosmetico
        return f"{self.__class__.__name__}()"


class MSELoss(Loss):
    """Erro quadratico medio: ``L = mean((pred - target)**2)``.

    A media e sobre todos os elementos (N * D), logo o gradiente e
    ``2 * (pred - target) / (N * D)``.
    """

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        pred = np.asarray(pred, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if pred.shape != target.shape:
            raise ValueError(
                f"MSELoss: formas incompativeis pred={pred.shape} target={target.shape}"
            )
        diff = pred - target
        self._cache = diff
        return float(np.mean(diff * diff))

    def backward(self) -> np.ndarray:
        diff = self._cache
        if diff is None:
            raise RuntimeError("backward() chamado antes de forward()")
        return 2.0 * diff / diff.size


class CrossEntropyLoss(Loss):
    """Entropia cruzada sobre *logits* (saidas cruas, sem softmax).

    A camada de softmax esta embutida aqui de proposito. Duas razoes:

    1. **Estabilidade.** Calculamos ``log softmax`` pela forma
       ``x - max(x) - log(sum(exp(x - max(x))))``. Nunca aparece um
       ``log(0)``: se fizessemos softmax e depois ``log(p)`` separados, uma
       probabilidade que sofreu underflow para 0.0 daria ``-inf`` e, na
       sequencia, ``nan`` no gradiente. Subtrair o maximo antes do ``exp``
       tambem impede o overflow de ``exp`` para logits grandes (``exp(1000)``
       seria ``inf``).
    2. **Gradiente simples.** Combinando softmax e log-verossimilhanca, a
       derivada colapsa para ``(p - y) / N``, sem precisar multiplicar pela
       jacobiana do softmax.

    ``target`` aceita rotulos inteiros ``(N,)`` ou matriz one-hot ``(N, C)``.
    """

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        logits = np.asarray(pred, dtype=np.float64)
        if logits.ndim != 2:
            raise ValueError(f"CrossEntropyLoss espera logits 2D (N, C), recebeu {logits.shape}")
        n, n_classes = logits.shape

        target = np.asarray(target)
        if target.ndim == 1 or (target.ndim == 2 and target.shape[1] == 1):
            y = one_hot(target, n_classes)
        else:
            y = target.astype(np.float64)
        if y.shape != logits.shape:
            raise ValueError(
                f"CrossEntropyLoss: formas incompativeis logits={logits.shape} target={y.shape}"
            )

        # --- log-softmax estavel -----------------------------------------
        # Subtrair o maximo por linha e o passo que impede overflow no exp.
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        log_probs = shifted - log_sum_exp

        probs = np.exp(log_probs)
        self._cache = (probs, y, n)
        return float(-np.sum(y * log_probs) / n)

    def backward(self) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("backward() chamado antes de forward()")
        probs, y, n = self._cache
        # dL/dlogits = (softmax(logits) - y) / N
        return (probs - y) / n

    @staticmethod
    def probabilities(logits: np.ndarray) -> np.ndarray:
        """Probabilidades correspondentes aos logits (softmax estavel)."""
        return softmax(logits, axis=-1)
