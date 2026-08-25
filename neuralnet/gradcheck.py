"""Verificacao numerica do gradiente.

Este e o modulo que prova que o backprop esta certo. A ideia:

O backward devolve um gradiente *analitico*, derivado a mao. Se a derivacao
tiver um sinal trocado, uma transposta errada ou um fator faltando, a rede
ainda "treina" -- so que pior, e nada no codigo reclama. A unica forma barata
de pegar esse tipo de erro e comparar com uma aproximacao independente,
obtida so a partir de avaliacoes da funcao de perda.

**Diferencas finitas centrais.** Para um parametro escalar ``theta``:

    dL/dtheta  ~=  (L(theta + h) - L(theta - h)) / (2h)

Por que a forma *central* e nao a progressiva ``(L(theta+h) - L(theta))/h``?
Expandindo em serie de Taylor:

    L(theta + h) = L + h L' + h^2/2 L'' + h^3/6 L''' + ...
    L(theta - h) = L - h L' + h^2/2 L'' - h^3/6 L''' + ...

Subtraindo, os termos de ordem par se cancelam:

    L(theta + h) - L(theta - h) = 2h L' + h^3/3 L''' + ...

logo o erro de truncamento e O(h^2), contra O(h) da forma progressiva, cujo
termo ``h/2 L''`` sobrevive. Na pratica isso significa cerca de tres ordens
de grandeza a mais de precisao pelo dobro do custo.

**Escolha de h.** Ha dois erros em disputa: o de truncamento, que cresce com
h (O(h^2)), e o de arredondamento de ponto flutuante, que cresce quando h
diminui (a subtracao ``L(+h) - L(-h)`` cancela algarismos significativos).
Em float64, ``h = 1e-5`` fica perto do minimo dessa soma para perdas de
escala O(1). Por isso todo o pacote trabalha em float64: em float32 o piso de
arredondamento sozinho ja ficaria na casa de 1e-3 e nenhuma tolerancia de
1e-6 seria alcancavel.

**Erro relativo.** Comparamos com

    err = |g_analitico - g_numerico| / max(eps_div, |g_analitico| + |g_numerico|)

em vez do erro absoluto, porque gradientes tem escalas muito diferentes entre
camadas. O denominador com a soma dos modulos evita divisao por zero e trata
bem o caso em que os dois gradientes sao minusculos.

**Cuidado com a ReLU.** Em x = 0 a derivada nao existe. Se uma entrada cair a
menos de ``h`` do zero, os pontos ``x+h`` e ``x-h`` ficam em ramos diferentes
e a diferenca finita mede a inclinacao errada -- um falso positivo classico.
``perturb_free_inputs`` afasta as entradas dessa faixa.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layers import Dense, Layer
from .losses import Loss, MSELoss
from .network import Network

__all__ = [
    "GradCheckResult",
    "relative_error",
    "numerical_gradient_check",
    "check_layer_input_gradient",
    "build_probe_network",
    "perturb_free_inputs",
]


def relative_error(a: np.ndarray, b: np.ndarray, eps_div: float = 1e-12) -> np.ndarray:
    """Erro relativo elemento a elemento entre dois gradientes."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.maximum(np.abs(a) + np.abs(b), eps_div)
    return np.abs(a - b) / denom


def perturb_free_inputs(x: np.ndarray, h: float = 1e-5, margin: float = 100.0) -> np.ndarray:
    """Afasta valores do zero para nao cair no "kink" da ReLU.

    Qualquer valor com modulo menor que ``margin * h`` e empurrado para
    ``+margin * h`` (preservando o sinal). Com o padrao, nenhuma entrada fica
    a menos de 1e-3 do zero, folga suficiente para h = 1e-5.
    """
    x = np.array(x, dtype=np.float64, copy=True)
    limiar = margin * h
    pequenos = np.abs(x) < limiar
    sinal = np.where(x >= 0, 1.0, -1.0)
    x[pequenos] = (sinal * limiar)[pequenos]
    return x


@dataclass
class GradCheckResult:
    """Resultado da verificacao, com o pior erro por parametro e global."""

    max_relative_error: float
    per_parameter: dict = field(default_factory=dict)
    n_checked: int = 0
    h: float = 1e-5
    tolerance: float = 1e-6

    @property
    def passed(self) -> bool:
        return bool(self.max_relative_error < self.tolerance)

    @property
    def worst_parameter(self) -> str | None:
        if not self.per_parameter:
            return None
        return max(self.per_parameter, key=lambda k: self.per_parameter[k])

    def report(self) -> str:
        linhas = [
            f"gradient check: {'OK' if self.passed else 'FALHOU'} "
            f"(h={self.h:g}, tolerancia={self.tolerance:g}, "
            f"{self.n_checked} entradas verificadas)"
        ]
        for nome, err in self.per_parameter.items():
            marca = "ok " if err < self.tolerance else "RUIM"
            linhas.append(f"  [{marca}] {nome:<28} erro relativo max = {err:.3e}")
        linhas.append(f"  erro relativo maximo global = {self.max_relative_error:.3e}")
        return "\n".join(linhas)

    def __str__(self) -> str:  # pragma: no cover - cosmetico
        return self.report()


def _iter_parameters(network: Network):
    for i, layer in enumerate(network.layers):
        for name in sorted(layer.params):
            yield f"{i}:{layer.__class__.__name__}.{name}", layer, name


def numerical_gradient_check(
    network: Network,
    X: np.ndarray,
    y: np.ndarray,
    h: float = 1e-5,
    tolerance: float = 1e-6,
    max_checks_per_param: int | None = 40,
    seed: int | None = 0,
    verbose: bool = False,
) -> GradCheckResult:
    """Compara o gradiente do backprop com diferencas finitas centrais.

    Para cada parametro treinavel da rede, sorteia ate
    ``max_checks_per_param`` entradas (ou todas, se ``None``), perturba cada
    uma por ``+/- h`` e mede a perda nos dois pontos. O resultado guarda o
    pior erro relativo por tensor e o pior global.

    A rede e colocada em ``eval()`` durante a checagem para o caso de haver
    Dropout nao-deterministico -- diferencas finitas exigem que a funcao
    avaliada seja a mesma nas duas perturbacoes.
    """
    if not isinstance(network, Network):
        raise TypeError("numerical_gradient_check espera um Network")

    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)

    estado_anterior = [layer.training for layer in network.layers]
    network.eval()
    try:
        # Gradiente analitico: um forward/backward completo.
        network.loss_and_grad(X, y)
        analiticos = {
            nome: np.array(layer.grads[name], dtype=np.float64, copy=True)
            for nome, layer, name in _iter_parameters(network)
        }

        def perda() -> float:
            return float(network.loss.forward(network.forward(X), y))

        por_parametro: dict[str, float] = {}
        total = 0

        for nome, layer, name in _iter_parameters(network):
            param = layer.params[name]
            g_analitico = analiticos[nome]

            plano = param.reshape(-1)
            n = plano.size
            if max_checks_per_param is None or n <= max_checks_per_param:
                indices = np.arange(n)
            else:
                indices = rng.choice(n, size=max_checks_per_param, replace=False)

            pior = 0.0
            for idx in indices:
                original = plano[idx]

                plano[idx] = original + h
                l_mais = perda()
                plano[idx] = original - h
                l_menos = perda()
                plano[idx] = original  # restaura exatamente o valor original

                g_numerico = (l_mais - l_menos) / (2.0 * h)
                err = float(relative_error(g_analitico.reshape(-1)[idx], g_numerico))
                pior = max(pior, err)
                total += 1

            por_parametro[nome] = pior
            if verbose:
                print(f"  {nome:<28} erro relativo max = {pior:.3e}")

        maximo = max(por_parametro.values()) if por_parametro else 0.0
        return GradCheckResult(
            max_relative_error=maximo,
            per_parameter=por_parametro,
            n_checked=total,
            h=h,
            tolerance=tolerance,
        )
    finally:
        for layer, flag in zip(network.layers, estado_anterior):
            layer.training = flag


def check_layer_input_gradient(
    layer: Layer,
    x: np.ndarray,
    h: float = 1e-5,
    tolerance: float = 1e-6,
    seed: int | None = 0,
) -> GradCheckResult:
    """Verifica dL/d(entrada) de uma camada isolada.

    Camadas de ativacao (ReLU, Tanh, Softmax, Dropout...) nao tem parametros,
    entao a checagem por parametros nao alcanca o ``backward`` delas. Aqui a
    perda usada e ``L(x) = sum(W * layer.forward(x))`` com ``W`` fixo e
    aleatorio -- uma funcao escalar arbitraria cujo gradiente exato e
    ``layer.backward(W)``.
    """
    x = np.asarray(x, dtype=np.float64).copy()
    rng = np.random.default_rng(seed)
    pesos = rng.normal(size=layer.forward(x).shape)

    def perda(entrada: np.ndarray) -> float:
        return float(np.sum(pesos * layer.forward(entrada)))

    layer.forward(x)
    g_analitico = layer.backward(pesos)
    if g_analitico.shape != x.shape:
        raise ValueError(
            f"{layer.__class__.__name__}.backward devolveu forma {g_analitico.shape}, "
            f"esperada {x.shape}"
        )

    g_numerico = np.zeros_like(x)
    plano = x.reshape(-1)
    plano_num = g_numerico.reshape(-1)
    for idx in range(plano.size):
        original = plano[idx]
        plano[idx] = original + h
        l_mais = perda(x)
        plano[idx] = original - h
        l_menos = perda(x)
        plano[idx] = original
        plano_num[idx] = (l_mais - l_menos) / (2.0 * h)

    erros = relative_error(g_analitico, g_numerico)
    nome = f"{layer.__class__.__name__}.input"
    maximo = float(erros.max())
    return GradCheckResult(
        max_relative_error=maximo,
        per_parameter={nome: maximo},
        n_checked=int(x.size),
        h=h,
        tolerance=tolerance,
    )


def build_probe_network(
    layer_factory,
    n_in: int = 4,
    n_hidden: int = 5,
    n_out: int = 3,
    loss: Loss | None = None,
    seed: int = 0,
) -> Network:
    """Monta ``Dense -> camada_testada -> Dense`` para sondar uma camada.

    Colocar a camada no meio garante que um erro no ``backward`` dela
    contamine os gradientes das duas ``Dense`` -- que sao justamente os
    parametros que ``numerical_gradient_check`` verifica.
    """
    rng = np.random.default_rng(seed)
    return Network(
        [
            Dense(n_in, n_hidden, init="xavier", rng=rng),
            layer_factory(),
            Dense(n_hidden, n_out, init="xavier", rng=rng),
        ],
        loss=loss if loss is not None else MSELoss(),
    )
