"""Rede sequencial e laco de treino."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from .layers import Layer
from .losses import CrossEntropyLoss, Loss, MSELoss
from .optimizers import Optimizer

__all__ = ["Network", "History"]


class History(dict):
    """Historico do treino: dicionario de listas, com ``__getattr__``.

    Chaves sempre presentes: ``loss``. Se houver conjunto de validacao,
    tambem ``val_loss``. Se a tarefa for de classificacao, ``acc`` e
    ``val_acc`` quando aplicavel.
    """

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:  # pragma: no cover - caminho de erro
            raise AttributeError(item) from exc


class Network:
    """Pilha sequencial de camadas + uma perda.

    Exemplo::

        net = Network([Dense(2, 8, activation="tanh"), Tanh(), Dense(8, 1)],
                      loss=MSELoss())
        net.fit(X, y, optimizer=Adam(lr=0.05), epochs=200)
    """

    def __init__(self, layers: Sequence[Layer], loss: Loss | None = None) -> None:
        layers = list(layers)
        for layer in layers:
            if not isinstance(layer, Layer):
                raise TypeError(f"{layer!r} nao e uma Layer")
        self.layers = layers
        self.loss = loss if loss is not None else MSELoss()

    # -- modos -------------------------------------------------------------
    def train(self) -> "Network":
        for layer in self.layers:
            layer.train()
        return self

    def eval(self) -> "Network":
        for layer in self.layers:
            layer.eval()
        return self

    # -- propagacao --------------------------------------------------------
    def forward(self, x: np.ndarray) -> np.ndarray:
        out = np.asarray(x, dtype=np.float64)
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, grad: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def zero_grad(self) -> None:
        for layer in self.layers:
            layer.zero_grad()

    def loss_and_grad(self, x: np.ndarray, y: np.ndarray) -> float:
        """Um forward + backward completo. Deixa os gradientes nas camadas."""
        self.zero_grad()
        out = self.forward(x)
        value = self.loss.forward(out, y)
        self.backward(self.loss.backward())
        return value

    # -- parametros --------------------------------------------------------
    @property
    def parameter_layers(self) -> list[Layer]:
        return [layer for layer in self.layers if layer.params]

    @property
    def n_params(self) -> int:
        return int(sum(layer.n_params for layer in self.layers))

    # -- treino ------------------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        optimizer: Optimizer,
        epochs: int = 100,
        batch_size: int | None = 32,
        shuffle: bool = True,
        validation_data: tuple | None = None,
        early_stopping: int | None = None,
        min_delta: float = 0.0,
        restore_best: bool = True,
        verbose: int = 0,
        seed: int | None = None,
    ) -> History:
        """Treina por mini-lotes.

        Parametros que merecem nota:

        ``batch_size``
            ``None`` ou ``>= len(X)`` faz gradiente de lote inteiro.
        ``shuffle``
            Embaralha os indices a cada epoca. Sem isso, a ordem fixa dos
            lotes introduz um vies ciclico na trajetoria do otimizador.
        ``early_stopping``
            Numero de epocas de paciencia. A perda observada e a de
            validacao quando ``validation_data`` e dado, senao a de treino.
            Com ``restore_best=True`` os pesos da melhor epoca sao
            restaurados ao parar.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(f"X precisa ser 2D (N, D), recebeu {X.shape}")
        if len(X) != len(y):
            raise ValueError(f"X e y com tamanhos diferentes: {len(X)} vs {len(y)}")
        if epochs <= 0:
            raise ValueError("epochs precisa ser positivo")

        n = len(X)
        bs = n if batch_size is None else int(min(max(1, batch_size), n))
        rng = np.random.default_rng(seed)

        history = History(loss=[])
        has_val = validation_data is not None
        if has_val:
            X_val = np.asarray(validation_data[0], dtype=np.float64)
            y_val = np.asarray(validation_data[1])
            history["val_loss"] = []

        is_clf = isinstance(self.loss, CrossEntropyLoss)
        if is_clf:
            history["acc"] = []
            if has_val:
                history["val_acc"] = []

        best_score = np.inf
        best_epoch = -1
        best_weights = None
        epochs_without_improve = 0
        started = time.perf_counter()

        for epoch in range(epochs):
            self.train()
            order = rng.permutation(n) if shuffle else np.arange(n)
            epoch_loss = 0.0

            for start in range(0, n, bs):
                idx = order[start : start + bs]
                batch_loss = self.loss_and_grad(X[idx], y[idx])
                optimizer.step(self.parameter_layers)
                # media ponderada pelo tamanho real do lote (o ultimo pode
                # ser menor que os demais)
                epoch_loss += batch_loss * len(idx)

            epoch_loss /= n
            history["loss"].append(epoch_loss)

            self.eval()
            if is_clf:
                history["acc"].append(self.accuracy(X, y))
            if has_val:
                val_loss = float(self.loss.forward(self.forward(X_val), y_val))
                history["val_loss"].append(val_loss)
                if is_clf:
                    history["val_acc"].append(self.accuracy(X_val, y_val))

            monitored = history["val_loss"][-1] if has_val else epoch_loss

            if monitored < best_score - min_delta:
                best_score = monitored
                best_epoch = epoch
                epochs_without_improve = 0
                if restore_best:
                    best_weights = self._snapshot()
            else:
                epochs_without_improve += 1

            if verbose and (epoch % max(1, verbose) == 0 or epoch == epochs - 1):
                msg = f"epoca {epoch + 1:4d}/{epochs}  perda={epoch_loss:.6f}"
                if is_clf:
                    msg += f"  acc={history['acc'][-1]:.4f}"
                if has_val:
                    msg += f"  val_perda={history['val_loss'][-1]:.6f}"
                    if is_clf:
                        msg += f"  val_acc={history['val_acc'][-1]:.4f}"
                print(msg)

            if early_stopping is not None and epochs_without_improve >= early_stopping:
                if verbose:
                    print(
                        f"early stopping na epoca {epoch + 1} "
                        f"(melhor: epoca {best_epoch + 1}, {best_score:.6f})"
                    )
                if restore_best and best_weights is not None:
                    self._restore(best_weights)
                history["stopped_early"] = True
                break
        else:
            history["stopped_early"] = False

        history["best_epoch"] = best_epoch
        history["best_score"] = best_score
        history["epochs_run"] = len(history["loss"])
        history["seconds"] = time.perf_counter() - started
        self.eval()
        return history

    # -- inferencia --------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Saida crua da rede (logits, se a perda for CrossEntropyLoss)."""
        was_training = [layer.training for layer in self.layers]
        self.eval()
        try:
            return self.forward(X)
        finally:
            for layer, flag in zip(self.layers, was_training):
                layer.training = flag

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probabilidades. Aplica softmax se a perda for CrossEntropyLoss."""
        out = self.predict(X)
        if isinstance(self.loss, CrossEntropyLoss):
            return CrossEntropyLoss.probabilities(out)
        return out

    def predict_classes(self, X: np.ndarray) -> np.ndarray:
        """Rotulos previstos.

        Multiclasse (saida com C > 1 colunas): ``argmax``.
        Binario com uma unica saida: limiar em 0.5.
        """
        out = self.predict_proba(X)
        if out.ndim == 2 and out.shape[1] == 1:
            return (out.ravel() >= 0.5).astype(int)
        return np.argmax(out, axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] > 1:
            y = np.argmax(y, axis=1)
        return float(np.mean(self.predict_classes(X) == y.ravel()))

    # -- pesos -------------------------------------------------------------
    def _snapshot(self) -> list[dict]:
        return [{k: v.copy() for k, v in layer.params.items()} for layer in self.layers]

    def _restore(self, snapshot: list[dict]) -> None:
        for layer, saved in zip(self.layers, snapshot):
            for k, v in saved.items():
                layer.params[k] = v.copy()

    def __repr__(self) -> str:  # pragma: no cover - cosmetico
        inner = ",\n  ".join(repr(layer) for layer in self.layers)
        return f"Network(\n  {inner}\n) loss={self.loss!r} params={self.n_params}"
