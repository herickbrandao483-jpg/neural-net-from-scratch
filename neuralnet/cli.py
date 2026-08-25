"""Interface de linha de comando com as demonstracoes.

    python3 -m neuralnet.cli --help
    python3 -m neuralnet.cli xor
    python3 -m neuralnet.cli moons
    python3 -m neuralnet.cli digits
    python3 -m neuralnet.cli gradcheck
    python3 -m neuralnet.cli all

Todos os conjuntos de dados sao gerados localmente ou vem embutidos no
scikit-learn (``load_digits`` le ``digits.csv.gz`` do proprio pacote). Nada
aqui acessa a rede.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .gradcheck import (
    build_probe_network,
    check_layer_input_gradient,
    numerical_gradient_check,
    perturb_free_inputs,
)
from .layers import Dense, Dropout, ReLU, Sigmoid, Softmax, Tanh
from .losses import CrossEntropyLoss, MSELoss
from .network import Network
from .optimizers import SGD, Adam

SEPARADOR = "=" * 68


def _titulo(texto: str) -> None:
    print(f"\n{SEPARADOR}\n{texto}\n{SEPARADOR}")


def _split(X, y, test_size=0.25, seed=0):
    """Divisao treino/teste estratificada, feita a mao com NumPy."""
    rng = np.random.default_rng(seed)
    treino, teste = [], []
    for classe in np.unique(y):
        idx = np.flatnonzero(y == classe)
        rng.shuffle(idx)
        corte = int(round(len(idx) * test_size))
        teste.append(idx[:corte])
        treino.append(idx[corte:])
    tr = np.concatenate(treino)
    te = np.concatenate(teste)
    rng.shuffle(tr)
    rng.shuffle(te)
    return X[tr], X[te], y[tr], y[te]


def _salvar_curva(history, caminho: str, titulo: str) -> None:
    """Salva a curva de perda, se matplotlib estiver disponivel."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"[aviso] matplotlib nao instalado; grafico '{caminho}' nao foi gerado")
        return
    import os

    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=120)
    ax.plot(history["loss"], label="treino")
    if "val_loss" in history:
        ax.plot(history["val_loss"], label="validacao")
    ax.set_xlabel("epoca")
    ax.set_ylabel("perda")
    ax.set_title(titulo)
    ax.legend()
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)
    print(f"grafico salvo em {caminho}")


# ---------------------------------------------------------------- demos ----
def demo_xor(args) -> float:
    """XOR: o exemplo minimo que uma rede linear NAO consegue resolver."""
    _titulo("DEMO 1/3 - XOR (nao-linearidade)")
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])

    rng = np.random.default_rng(args.seed)
    net = Network(
        [
            Dense(2, 8, activation="tanh", rng=rng),
            Tanh(),
            Dense(8, 1, activation="sigmoid", rng=rng),
            Sigmoid(),
        ],
        loss=MSELoss(),
    )
    print(f"arquitetura: 2 -> 8 (tanh) -> 1 (sigmoid), {net.n_params} parametros")
    print(f"otimizador : Adam(lr=0.05), {args.epochs} epocas, lote inteiro (4 amostras)\n")

    history = net.fit(
        X,
        y,
        optimizer=Adam(lr=0.05),
        epochs=args.epochs,
        batch_size=4,
        shuffle=True,
        verbose=max(1, args.epochs // 5),
        seed=args.seed,
    )

    saida = net.predict(X).ravel()
    print("\nentrada      esperado   previsto   classe")
    for xi, yi, pi in zip(X, y.ravel(), saida):
        print(f"  {xi[0]:.0f} {xi[1]:.0f}          {yi:.0f}        {pi:.4f}       {int(pi >= 0.5)}")

    acc = net.accuracy(X, y)
    print(f"\nperda final : {history['loss'][-1]:.8f}")
    print(f"acuracia    : {acc:.4f} ({int(acc * 4)}/4 corretos)")

    # Comparacao honesta: sem a camada escondida nao-linear, o XOR e
    # impossivel -- e o argumento historico de Minsky & Papert (1969).
    linear = Network([Dense(2, 1, activation="sigmoid", rng=np.random.default_rng(1)), Sigmoid()],
                     loss=MSELoss())
    linear.fit(X, y, optimizer=Adam(lr=0.05), epochs=args.epochs, batch_size=4, seed=args.seed)
    print(f"controle    : rede linear (sem camada escondida) -> acuracia "
          f"{linear.accuracy(X, y):.4f}")

    if args.plot:
        _salvar_curva(history, "outputs/xor_loss.png", "XOR - perda por epoca")
    return acc


def demo_moons(args) -> float:
    """make_moons: duas luas entrelacadas, nao separaveis linearmente."""
    _titulo("DEMO 2/3 - make_moons (fronteira nao-linear)")
    from sklearn.datasets import make_moons
    from sklearn.metrics import accuracy_score

    X, y = make_moons(n_samples=1000, noise=0.20, random_state=args.seed)
    X = (X - X.mean(axis=0)) / X.std(axis=0)  # padronizacao
    X_tr, X_te, y_tr, y_te = _split(X, y, test_size=0.25, seed=args.seed)
    print(f"dados : {X.shape[0]} amostras, {X.shape[1]} atributos, 2 classes")
    print(f"split : {len(X_tr)} treino / {len(X_te)} teste (estratificado)")

    rng = np.random.default_rng(args.seed)
    net = Network(
        [
            Dense(2, 32, activation="relu", rng=rng),
            ReLU(),
            Dense(32, 16, activation="relu", rng=rng),
            ReLU(),
            Dense(16, 2, activation="linear", rng=rng),
        ],
        loss=CrossEntropyLoss(),
    )
    print(f"rede  : 2 -> 32 (relu) -> 16 (relu) -> 2 logits, {net.n_params} parametros")
    print(f"treino: Adam(lr=0.01), lotes de 32, ate {args.epochs} epocas, "
          f"early stopping (paciencia 20)\n")

    history = net.fit(
        X_tr,
        y_tr,
        optimizer=Adam(lr=0.01),
        epochs=args.epochs,
        batch_size=32,
        validation_data=(X_te, y_te),
        early_stopping=20,
        verbose=max(1, args.epochs // 5),
        seed=args.seed,
    )

    acc_tr = net.accuracy(X_tr, y_tr)
    acc_te = accuracy_score(y_te, net.predict_classes(X_te))
    print(f"\nepocas rodadas   : {history['epochs_run']} "
          f"(parou cedo: {history['stopped_early']}, melhor epoca: {history['best_epoch'] + 1})")
    print(f"perda final      : treino {history['loss'][-1]:.6f} | "
          f"validacao {history['val_loss'][-1]:.6f}")
    print(f"acuracia treino  : {acc_tr:.4f}")
    print(f"acuracia teste   : {acc_te:.4f}")

    if args.plot:
        _salvar_curva(history, "outputs/moons_loss.png", "make_moons - perda por epoca")
    return float(acc_te)


def demo_digits(args) -> float:
    """load_digits: 1797 imagens 8x8 de digitos, embutidas no scikit-learn."""
    _titulo("DEMO 3/3 - load_digits (10 classes, dados embutidos no sklearn)")
    from sklearn.datasets import load_digits
    from sklearn.metrics import accuracy_score, confusion_matrix

    dados = load_digits()
    X = dados.data / 16.0  # pixels vao de 0 a 16; normaliza para [0, 1]
    y = dados.target
    X_tr, X_te, y_tr, y_te = _split(X, y, test_size=0.25, seed=args.seed)
    print(f"dados : {X.shape[0]} imagens 8x8 -> {X.shape[1]} atributos, "
          f"{len(np.unique(y))} classes")
    print(f"split : {len(X_tr)} treino / {len(X_te)} teste (estratificado)")

    rng = np.random.default_rng(args.seed)
    net = Network(
        [
            Dense(64, 128, activation="relu", rng=rng),
            ReLU(),
            Dropout(0.2, rng=rng),
            Dense(128, 64, activation="relu", rng=rng),
            ReLU(),
            Dense(64, 10, activation="linear", rng=rng),
        ],
        loss=CrossEntropyLoss(),
    )
    print(f"rede  : 64 -> 128 (relu) -> dropout 0.2 -> 64 (relu) -> 10 logits, "
          f"{net.n_params} parametros")
    print(f"treino: Adam(lr=0.001), lotes de 64, ate {args.epochs} epocas, "
          f"early stopping (paciencia 15)\n")

    history = net.fit(
        X_tr,
        y_tr,
        optimizer=Adam(lr=0.001),
        epochs=args.epochs,
        batch_size=64,
        validation_data=(X_te, y_te),
        early_stopping=15,
        verbose=max(1, args.epochs // 5),
        seed=args.seed,
    )

    pred = net.predict_classes(X_te)
    acc_tr = net.accuracy(X_tr, y_tr)
    acc_te = accuracy_score(y_te, pred)
    print(f"\nepocas rodadas   : {history['epochs_run']} "
          f"(parou cedo: {history['stopped_early']}, melhor epoca: {history['best_epoch'] + 1})")
    print(f"acuracia treino  : {acc_tr:.4f}")
    print(f"acuracia teste   : {acc_te:.4f}  ({int(round(acc_te * len(y_te)))}/{len(y_te)})")
    print(f"tempo de treino  : {history['seconds']:.2f}s")

    print("\nmatriz de confusao (linhas = verdadeiro, colunas = previsto):")
    cm = confusion_matrix(y_te, pred)
    print("    " + " ".join(f"{i:3d}" for i in range(10)))
    for i, linha in enumerate(cm):
        print(f"{i:2d} |" + " ".join(f"{v:3d}" for v in linha))

    if args.plot:
        _salvar_curva(history, "outputs/digits_loss.png", "load_digits - perda por epoca")
    return float(acc_te)


def demo_gradcheck(args) -> float:
    """Verificacao numerica do gradiente para todas as camadas."""
    _titulo("VERIFICACAO NUMERICA DO GRADIENTE")
    print("metodo: diferencas finitas centrais  (L(t+h) - L(t-h)) / 2h")
    print(f"h = {args.h:g}   tolerancia de erro relativo = {args.tol:g}   dtype = float64\n")

    rng = np.random.default_rng(0)
    X = perturb_free_inputs(rng.normal(size=(8, 4)), h=args.h)
    y_reg = rng.normal(size=(8, 3))
    y_clf = rng.integers(0, 3, size=8)

    casos = [
        ("Dense + ReLU", lambda: ReLU(), MSELoss(), y_reg),
        ("Dense + Sigmoid", lambda: Sigmoid(), MSELoss(), y_reg),
        ("Dense + Tanh", lambda: Tanh(), MSELoss(), y_reg),
        ("Dense + Softmax", lambda: Softmax(), MSELoss(), y_reg),
        ("Dense + Dropout(0.5)", lambda: Dropout(0.5, rng=7, deterministic=True), MSELoss(), y_reg),
        ("Dense + ReLU + CrossEntropy", lambda: ReLU(), CrossEntropyLoss(), y_clf),
    ]

    pior_global = 0.0
    print("parametros (dL/dW, dL/db) atraves de cada camada:")
    for nome, fabrica, perda, alvo in casos:
        net = build_probe_network(fabrica, n_in=4, n_hidden=5, n_out=3, loss=perda, seed=1)
        r = numerical_gradient_check(
            net, X, alvo, h=args.h, tolerance=args.tol, max_checks_per_param=None
        )
        estado = "OK  " if r.passed else "FALHA"
        print(f"  [{estado}] {nome:<30} erro rel. max = {r.max_relative_error:.3e} "
              f"({r.n_checked} entradas)")
        pior_global = max(pior_global, r.max_relative_error)

    print("\ngradiente em relacao a entrada, camada isolada (dL/dx):")
    isoladas = [
        ("ReLU", ReLU()),
        ("Sigmoid", Sigmoid()),
        ("Tanh", Tanh()),
        ("Softmax", Softmax()),
        ("Dropout(0.5)", Dropout(0.5, rng=7, deterministic=True)),
        ("Dense(4, 3)", Dense(4, 3, init="xavier", rng=3)),
    ]
    for nome, camada in isoladas:
        r = check_layer_input_gradient(camada, X, h=args.h, tolerance=args.tol)
        estado = "OK  " if r.passed else "FALHA"
        print(f"  [{estado}] {nome:<30} erro rel. max = {r.max_relative_error:.3e} "
              f"({r.n_checked} entradas)")
        pior_global = max(pior_global, r.max_relative_error)

    print(f"\nPIOR erro relativo em toda a bateria: {pior_global:.3e}")
    print(f"tolerancia exigida .................: {args.tol:.3e}")
    print("resultado ..........................: "
          f"{'TODOS OS GRADIENTES CONFEREM' if pior_global < args.tol else 'HA GRADIENTE ERRADO'}")
    return pior_global


def demo_all(args) -> None:
    acc_xor = demo_xor(args)
    acc_moons = demo_moons(args)
    acc_digits = demo_digits(args)
    pior = demo_gradcheck(args)
    _titulo("RESUMO")
    print(f"XOR .................. acuracia {acc_xor:.4f}")
    print(f"make_moons (teste) ... acuracia {acc_moons:.4f}")
    print(f"load_digits (teste) .. acuracia {acc_digits:.4f}")
    print(f"gradient check ....... pior erro relativo {pior:.3e}")


# ------------------------------------------------------------------ cli ----
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neuralnet",
        description="Rede neural do zero em NumPy: demonstracoes e verificacao do gradiente.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", type=int, default=42, help="semente aleatoria")
    parser.add_argument("--plot", action="store_true",
                        help="salva curvas de perda em outputs/ (exige matplotlib)")

    sub = parser.add_subparsers(dest="comando", required=True)

    p = sub.add_parser("xor", help="XOR: rede aprende funcao nao-linear")
    p.add_argument("--epochs", type=int, default=500)
    p.set_defaults(func=demo_xor)

    p = sub.add_parser("moons", help="classificacao binaria em make_moons")
    p.add_argument("--epochs", type=int, default=200)
    p.set_defaults(func=demo_moons)

    p = sub.add_parser("digits", help="10 classes em load_digits (dados embutidos)")
    p.add_argument("--epochs", type=int, default=100)
    p.set_defaults(func=demo_digits)

    p = sub.add_parser("gradcheck", help="verificacao numerica do gradiente")
    p.add_argument("--h", type=float, default=1e-5, help="passo das diferencas finitas")
    p.add_argument("--tol", type=float, default=1e-6, help="tolerancia de erro relativo")
    p.set_defaults(func=demo_gradcheck)

    p = sub.add_parser("all", help="roda as tres demos + gradient check")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--h", type=float, default=1e-5)
    p.add_argument("--tol", type=float, default=1e-6)
    p.set_defaults(func=demo_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # cada demo usa so os argumentos do proprio subcomando; preenche os que
    # faltarem para poder chamar qualquer uma a partir de "all"
    for nome, padrao in (("epochs", 200), ("h", 1e-5), ("tol", 1e-6)):
        if not hasattr(args, nome):
            setattr(args, nome, padrao)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
