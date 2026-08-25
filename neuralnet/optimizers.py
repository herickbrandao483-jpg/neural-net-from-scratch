"""Otimizadores.

Ambos seguem a mesma interface:

    opt = SGD(lr=0.1, momentum=0.9)
    opt.step(layers)   # atualiza layer.params usando layer.grads, in-place

O estado interno (velocidade do momentum, momentos do Adam) e indexado por
``(id(layer), nome_do_parametro)``, criado sob demanda no primeiro passo.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

__all__ = ["Optimizer", "SGD", "Adam"]


class Optimizer:
    """Base: percorre as camadas com parametros e delega a ``_update``."""

    def __init__(self, lr: float = 0.01) -> None:
        if lr <= 0:
            raise ValueError("lr precisa ser positivo")
        self.lr = float(lr)
        self.state: dict = {}
        self.t = 0

    def step(self, layers: Iterable) -> None:
        self.t += 1
        for layer in layers:
            for name, value in layer.params.items():
                grad = layer.grads.get(name)
                if grad is None:
                    continue
                key = (id(layer), name)
                layer.params[name] = self._update(key, value, np.asarray(grad, dtype=np.float64))

    def zero_grad(self, layers: Iterable) -> None:
        for layer in layers:
            layer.zero_grad()

    def _update(self, key, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - cosmetico
        return f"{self.__class__.__name__}(lr={self.lr})"


class SGD(Optimizer):
    """Gradiente descendente estocastico, com momentum opcional.

    Sem momentum (``momentum=0``)::

        p <- p - lr * g

    Com momentum classico (heavy ball)::

        v <- momentum * v - lr * g
        p <- p + v

    A velocidade ``v`` acumula uma media exponencial dos gradientes passados:
    acelera nas direcoes em que o gradiente e consistente e amortece as
    oscilacoes em ravinas estreitas.

    Com ``nesterov=True`` aplica-se a variante de Nesterov, que avalia o passo
    ja "olhando adiante" na direcao da velocidade::

        p <- p + momentum * v - lr * g
    """

    def __init__(self, lr: float = 0.01, momentum: float = 0.0, nesterov: bool = False) -> None:
        super().__init__(lr)
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum precisa estar em [0, 1)")
        if nesterov and momentum == 0.0:
            raise ValueError("nesterov exige momentum > 0")
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)

    def _update(self, key, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.momentum == 0.0:
            return param - self.lr * grad
        v = self.state.get(key)
        if v is None:
            v = np.zeros_like(param)
        v = self.momentum * v - self.lr * grad
        self.state[key] = v
        if self.nesterov:
            return param + self.momentum * v - self.lr * grad
        return param + v


class Adam(Optimizer):
    """Adam (Kingma & Ba, 2015).

    Mantem dois momentos por parametro::

        m <- b1 * m + (1 - b1) * g          (media do gradiente)
        v <- b2 * v + (1 - b2) * g**2       (media do gradiente ao quadrado)

    Como ``m`` e ``v`` comecam em zero, os primeiros passos ficam enviesados
    para baixo; a correcao de vies divide por ``1 - b^t``::

        m_hat = m / (1 - b1**t)
        v_hat = v / (1 - b2**t)
        p <- p - lr * m_hat / (sqrt(v_hat) + eps)

    O contador ``t`` e global do otimizador e avanca uma vez por ``step()``.
    """

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(lr)
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("beta1 e beta2 precisam estar em [0, 1)")
        if eps <= 0:
            raise ValueError("eps precisa ser positivo")
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)

    def _update(self, key, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        m, v = self.state.get(key, (None, None))
        if m is None:
            m = np.zeros_like(param)
            v = np.zeros_like(param)

        m = self.beta1 * m + (1.0 - self.beta1) * grad
        v = self.beta2 * v + (1.0 - self.beta2) * (grad * grad)
        self.state[key] = (m, v)

        m_hat = m / (1.0 - self.beta1**self.t)
        v_hat = v / (1.0 - self.beta2**self.t)
        return param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
