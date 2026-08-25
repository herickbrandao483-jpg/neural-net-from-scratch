"""Camadas da rede neural, implementadas apenas com NumPy.

Convencoes usadas em todo o pacote:

* Um lote (batch) e sempre uma matriz de forma ``(N, D)``: N amostras nas
  linhas, D atributos nas colunas.
* ``forward(x)`` guarda em ``self._cache`` o que for necessario para o
  ``backward``.
* ``backward(grad_out)`` recebe dL/d(saida) e devolve dL/d(entrada). Camadas
  com parametros preenchem ``self.grads[nome]`` com dL/d(parametro).
* Todos os arrays sao ``float64``. Isso importa: a verificacao numerica do
  gradiente por diferencas finitas so alcanca erro relativo < 1e-6 com
  precisao dupla; em float32 o ruido de arredondamento sozinho ja fica na
  casa de 1e-3.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "Layer",
    "Dense",
    "ReLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "Dropout",
]


class Layer:
    """Classe base. Define o contrato que o ``Network`` espera."""

    #: nome -> array de parametros treinaveis
    params: dict
    #: nome -> gradiente acumulado para o parametro de mesmo nome
    grads: dict

    def __init__(self) -> None:
        self.params = {}
        self.grads = {}
        self.training = True
        self._cache = None

    # -- API ---------------------------------------------------------------
    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # -- utilidades --------------------------------------------------------
    def train(self) -> "Layer":
        self.training = True
        return self

    def eval(self) -> "Layer":
        self.training = False
        return self

    def zero_grad(self) -> None:
        for name, value in self.params.items():
            self.grads[name] = np.zeros_like(value)

    @property
    def n_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def __repr__(self) -> str:  # pragma: no cover - cosmetico
        return f"{self.__class__.__name__}()"


class Dense(Layer):
    """Camada totalmente conectada: ``y = x @ W + b``.

    A inicializacao dos pesos e escolhida pelo argumento ``init``:

    ``"he"``
        ``W ~ N(0, sqrt(2 / fan_in))``. Feita para ReLU: como a ReLU zera
        metade das ativacoes, o fator 2 no numerador compensa a variancia
        perdida e mantem o sinal com escala estavel ao longo da profundidade.
    ``"xavier"``
        ``W ~ N(0, sqrt(2 / (fan_in + fan_out)))`` (Glorot). Feita para
        ativacoes simetricas e saturantes (tanh, sigmoid), onde o objetivo e
        preservar a variancia tanto no forward quanto no backward.
    ``"auto"`` (padrao)
        Decide pelo argumento ``activation``: ``"relu"`` -> He, qualquer
        outra coisa -> Xavier.

    O bias comeca em zero, que e o padrao usual: nao ha simetria a quebrar no
    bias porque os pesos ja sao aleatorios.
    """

    _VALID_INIT = ("auto", "he", "xavier", "zeros")

    def __init__(
        self,
        n_in: int,
        n_out: int,
        init: str = "auto",
        activation: str = "relu",
        rng: np.random.Generator | int | None = None,
    ) -> None:
        super().__init__()
        if n_in <= 0 or n_out <= 0:
            raise ValueError("n_in e n_out precisam ser inteiros positivos")
        if init not in self._VALID_INIT:
            raise ValueError(
                f"init invalido: {init!r}. Use um de {self._VALID_INIT}"
            )

        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.activation = activation
        self.init = self._resolve_init(init, activation)

        generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

        if self.init == "he":
            scale = np.sqrt(2.0 / self.n_in)
        elif self.init == "xavier":
            scale = np.sqrt(2.0 / (self.n_in + self.n_out))
        else:  # "zeros" existe so para testes deterministicos
            scale = 0.0

        W = generator.normal(0.0, 1.0, size=(self.n_in, self.n_out)) * scale
        self.params["W"] = W.astype(np.float64)
        self.params["b"] = np.zeros(self.n_out, dtype=np.float64)
        self.zero_grad()

    @staticmethod
    def _resolve_init(init: str, activation: str) -> str:
        if init != "auto":
            return init
        return "he" if str(activation).lower() == "relu" else "xavier"

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"Dense espera entrada 2D (N, {self.n_in}), recebeu {x.shape}")
        if x.shape[1] != self.n_in:
            raise ValueError(
                f"Dense({self.n_in}, {self.n_out}) recebeu entrada com {x.shape[1]} colunas"
            )
        self._cache = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        x = self._cache
        if x is None:
            raise RuntimeError("backward() chamado antes de forward()")
        # dL/dW = x^T @ dL/dy   ;   dL/db = soma das linhas de dL/dy
        self.grads["W"] = x.T @ grad_out
        self.grads["b"] = grad_out.sum(axis=0)
        # dL/dx = dL/dy @ W^T
        return grad_out @ self.params["W"].T

    def __repr__(self) -> str:  # pragma: no cover - cosmetico
        return f"Dense({self.n_in}, {self.n_out}, init={self.init!r})"


class ReLU(Layer):
    """``y = max(0, x)``.

    Em x = 0 a derivada nao existe; adotamos 0, como e padrao. Esse ponto e
    exatamente o "kink" que quebra a verificacao numerica do gradiente se uma
    entrada cair perto de zero, por isso o ``gradcheck`` sabe evitar a regiao.
    """

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        self._cache = x > 0.0
        return np.where(self._cache, x, 0.0)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("backward() chamado antes de forward()")
        return grad_out * self._cache


class Sigmoid(Layer):
    """``y = 1 / (1 + exp(-x))`` com derivada ``y * (1 - y)``."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        # Forma numericamente estavel: para x muito negativo, exp(-x) estoura;
        # entao usamos exp(x) / (1 + exp(x)) nesse ramo, onde exp(x) -> 0.
        out = np.empty_like(x)
        pos = x >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        exp_x = np.exp(x[~pos])
        out[~pos] = exp_x / (1.0 + exp_x)
        self._cache = out
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        out = self._cache
        if out is None:
            raise RuntimeError("backward() chamado antes de forward()")
        return grad_out * out * (1.0 - out)


class Tanh(Layer):
    """``y = tanh(x)`` com derivada ``1 - y**2``."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = np.tanh(np.asarray(x, dtype=np.float64))
        self._cache = out
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        out = self._cache
        if out is None:
            raise RuntimeError("backward() chamado antes de forward()")
        return grad_out * (1.0 - out * out)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax numericamente estavel.

    O truque essencial: subtrair o maximo de cada linha antes do ``exp``.

    ``softmax(x)_i = exp(x_i) / sum_j exp(x_j)``. Multiplicar numerador e
    denominador por ``exp(-max(x))`` nao muda o resultado matematico, mas
    muda tudo na aritmetica de ponto flutuante: sem isso, ``exp(1000)``
    estoura para ``inf`` (o maior float64 e ~1.8e308, e exp(710) ja passa
    disso) e a divisao vira ``inf/inf = nan``. Com a subtracao, o maior
    expoente vira ``exp(0) = 1`` e os demais caem entre 0 e 1 -- nunca ha
    overflow. Underflow ainda pode zerar termos muito negativos, mas isso e
    inofensivo: sao termos que valiam ~0 mesmo, e o denominador tem pelo
    menos o 1 vindo do maximo, logo nunca e zero.
    """
    x = np.asarray(x, dtype=np.float64)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / np.sum(exp_shifted, axis=axis, keepdims=True)


class Softmax(Layer):
    """Softmax como camada explicita.

    Util quando se quer as probabilidades no meio do grafo. Para
    classificacao, prefira ``CrossEntropyLoss`` direto sobre os logits: ela
    funde softmax e log-verossimilhanca e evita o produto pela jacobiana.
    """

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = softmax(x, axis=-1)
        self._cache = out
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        out = self._cache
        if out is None:
            raise RuntimeError("backward() chamado antes de forward()")
        # A jacobiana do softmax e J_ij = s_i (delta_ij - s_j). O produto
        # vetor-jacobiana se resolve sem montar a matriz NxCxC:
        #   dx_i = s_i * (g_i - sum_j g_j s_j)
        dot = np.sum(grad_out * out, axis=-1, keepdims=True)
        return out * (grad_out - dot)


class Dropout(Layer):
    """Dropout invertido.

    No treino, zera cada unidade com probabilidade ``p`` e divide as que
    sobraram por ``1 - p``; assim o valor esperado da saida e igual ao da
    entrada e a inferencia vira a identidade (nada a corrigir em tempo de
    teste). Em ``eval()`` a camada e um passa-tudo.

    ``deterministic=True`` re-semeia o gerador a cada ``forward``, produzindo
    sempre a mesma mascara. Isso existe para a verificacao do gradiente
    funcionar: diferencas finitas exigem que a funcao seja a mesma nas duas
    avaliacoes perturbadas, e uma mascara sorteada de novo a cada chamada
    tornaria a funcao aleatoria.
    """

    def __init__(
        self,
        p: float = 0.5,
        rng: np.random.Generator | int | None = None,
        deterministic: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("p precisa estar em [0, 1)")
        self.p = float(p)
        self.deterministic = bool(deterministic)
        self._seed = rng if isinstance(rng, (int, np.integer)) else None
        self.rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if not self.training or self.p == 0.0:
            self._cache = None
            return x
        if self.deterministic:
            self.rng = np.random.default_rng(self._seed if self._seed is not None else 0)
        keep = self.rng.random(x.shape) >= self.p
        mask = keep / (1.0 - self.p)
        self._cache = mask
        return x * mask

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._cache is None:
            return grad_out
        return grad_out * self._cache

    def __repr__(self) -> str:  # pragma: no cover - cosmetico
        return f"Dropout(p={self.p})"
