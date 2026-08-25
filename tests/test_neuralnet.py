"""Testes do pacote neuralnet.

O nucleo do arquivo e a verificacao numerica do gradiente: para cada camada,
o gradiente do backprop e comparado com diferencas finitas centrais e o erro
relativo precisa ficar abaixo de 1e-6. Se algum ``backward`` estiver errado,
esses testes falham -- e sao a razao de confiar no resto.
"""

from __future__ import annotations

import numpy as np
import pytest

from neuralnet import (
    SGD,
    Adam,
    CrossEntropyLoss,
    Dense,
    Dropout,
    MSELoss,
    Network,
    ReLU,
    Sigmoid,
    Softmax,
    Tanh,
    build_probe_network,
    check_layer_input_gradient,
    numerical_gradient_check,
    one_hot,
    perturb_free_inputs,
    relative_error,
    softmax,
)

TOL = 1e-6
H = 1e-5


@pytest.fixture
def dados_regressao():
    """Entradas afastadas do zero (kink da ReLU) e alvos continuos."""
    rng = np.random.default_rng(0)
    X = perturb_free_inputs(rng.normal(size=(8, 4)), h=H)
    y = rng.normal(size=(8, 3))
    return X, y


@pytest.fixture
def dados_classificacao():
    rng = np.random.default_rng(1)
    X = perturb_free_inputs(rng.normal(size=(8, 4)), h=H)
    y = rng.integers(0, 3, size=8)
    return X, y


# =========================================================================
# 1. VERIFICACAO NUMERICA DO GRADIENTE -- uma entrada por camada
# =========================================================================

CAMADAS = [
    pytest.param(lambda: ReLU(), id="ReLU"),
    pytest.param(lambda: Sigmoid(), id="Sigmoid"),
    pytest.param(lambda: Tanh(), id="Tanh"),
    pytest.param(lambda: Softmax(), id="Softmax"),
    pytest.param(lambda: Dropout(0.5, rng=7, deterministic=True), id="Dropout"),
    pytest.param(lambda: Dropout(0.0), id="Dropout_p0"),
]


@pytest.mark.parametrize("fabrica", CAMADAS)
def test_gradcheck_parametros_atraves_de_cada_camada(fabrica, dados_regressao):
    """dL/dW e dL/db propagados ATRAVES da camada testada, com MSELoss.

    A camada fica entre duas Dense: se o ``backward`` dela estiver errado,
    os gradientes das duas Dense saem errados e o erro relativo estoura.
    """
    X, y = dados_regressao
    net = build_probe_network(fabrica, n_in=4, n_hidden=5, n_out=3, loss=MSELoss(), seed=1)
    r = numerical_gradient_check(net, X, y, h=H, tolerance=TOL, max_checks_per_param=None)
    assert r.passed, r.report()
    assert r.max_relative_error < TOL
    assert r.n_checked > 0


@pytest.mark.parametrize("fabrica", CAMADAS)
def test_gradcheck_parametros_com_cross_entropy(fabrica, dados_classificacao):
    """Mesma bateria, agora com CrossEntropyLoss sobre logits."""
    X, y = dados_classificacao
    net = build_probe_network(
        fabrica, n_in=4, n_hidden=5, n_out=3, loss=CrossEntropyLoss(), seed=2
    )
    r = numerical_gradient_check(net, X, y, h=H, tolerance=TOL, max_checks_per_param=None)
    assert r.passed, r.report()


@pytest.mark.parametrize(
    "camada",
    [
        pytest.param(ReLU(), id="ReLU"),
        pytest.param(Sigmoid(), id="Sigmoid"),
        pytest.param(Tanh(), id="Tanh"),
        pytest.param(Softmax(), id="Softmax"),
        pytest.param(Dropout(0.5, rng=7, deterministic=True), id="Dropout"),
        pytest.param(Dense(4, 3, init="xavier", rng=3), id="Dense"),
    ],
)
def test_gradcheck_entrada_de_cada_camada_isolada(camada, dados_regressao):
    """dL/dx de cada camada, verificado sozinho, sem rede em volta."""
    X, _ = dados_regressao
    r = check_layer_input_gradient(camada, X, h=H, tolerance=TOL)
    assert r.passed, r.report()
    assert r.max_relative_error < TOL


def test_gradcheck_rede_profunda_mista(dados_classificacao):
    """Rede com varias camadas de tipos diferentes empilhadas."""
    X, y = dados_classificacao
    rng = np.random.default_rng(5)
    net = Network(
        [
            Dense(4, 6, activation="relu", rng=rng),
            ReLU(),
            Dense(6, 5, activation="tanh", rng=rng),
            Tanh(),
            Dropout(0.3, rng=11, deterministic=True),
            Dense(5, 3, activation="linear", rng=rng),
        ],
        loss=CrossEntropyLoss(),
    )
    r = numerical_gradient_check(net, X, y, h=H, tolerance=TOL, max_checks_per_param=None)
    assert r.passed, r.report()


def test_gradcheck_detecta_backward_errado(dados_regressao):
    """Contraprova: um backward sabidamente errado PRECISA ser reprovado.

    Sem este teste, um gradcheck que sempre passa nao provaria nada.
    """
    X, y = dados_regressao

    class DenseComBugNoSinal(Dense):
        def backward(self, grad_out):
            super().backward(grad_out)
            self.grads["W"] = -self.grads["W"]  # sinal trocado de proposito
            return grad_out @ self.params["W"].T

    net = Network(
        [DenseComBugNoSinal(4, 5, init="xavier", rng=1), ReLU(), Dense(5, 3, init="xavier", rng=2)],
        loss=MSELoss(),
    )
    r = numerical_gradient_check(net, X, y, h=H, tolerance=TOL, max_checks_per_param=None)
    assert not r.passed
    assert r.max_relative_error > 0.1
    assert "W" in (r.worst_parameter or "")


def test_relative_error_zero_para_arrays_iguais():
    a = np.array([1.0, -2.5, 0.0])
    assert np.allclose(relative_error(a, a), 0.0)


def test_perturb_free_inputs_afasta_do_zero():
    x = np.array([0.0, 1e-9, -1e-8, 3.0])
    out = perturb_free_inputs(x, h=1e-5, margin=100.0)
    assert np.all(np.abs(out) >= 1e-3 - 1e-12)
    assert out[3] == 3.0  # valores longe do zero ficam intactos
    assert out[2] < 0  # o sinal e preservado


def test_gradcheck_result_report_menciona_estado(dados_regressao):
    X, y = dados_regressao
    net = build_probe_network(lambda: ReLU(), loss=MSELoss(), seed=1)
    r = numerical_gradient_check(net, X, y, h=H, tolerance=TOL)
    texto = r.report()
    assert "gradient check: OK" in texto
    assert "erro relativo maximo global" in texto


# =========================================================================
# 2. ESTABILIDADE NUMERICA DO SOFTMAX
# =========================================================================

def test_softmax_com_logits_gigantes_nao_estoura():
    """exp(1000) seria inf; com a subtracao do maximo, nao ha overflow."""
    x = np.array([[1000.0, 1000.0, 1000.0], [1000.0, 999.0, 998.0]])
    p = softmax(x)
    assert np.all(np.isfinite(p))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(p[0], 1.0 / 3.0)
    # Confirma que a versao ingenua realmente quebraria:
    with np.errstate(over="ignore", invalid="ignore"):
        ingenuo = np.exp(x[0])
        assert np.all(np.isinf(ingenuo))


def test_softmax_com_logits_muito_negativos():
    x = np.array([[-1000.0, -1000.0], [-1e5, -1e5 - 50.0]])
    p = softmax(x)
    assert np.all(np.isfinite(p))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(p[0], 0.5)


def test_softmax_invariante_a_deslocamento_constante():
    """softmax(x + c) == softmax(x): a propriedade que justifica o truque."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 4))
    assert np.allclose(softmax(x), softmax(x + 137.5))


def test_cross_entropy_com_logits_gigantes_e_finita():
    logits = np.array([[1000.0, -1000.0, 0.0], [0.0, 1000.0, -500.0]])
    perda = CrossEntropyLoss()
    valor = perda.forward(logits, np.array([0, 1]))
    assert np.isfinite(valor)
    assert valor >= 0.0
    assert valor < 1e-9  # previsoes perfeitas -> perda praticamente nula
    assert np.all(np.isfinite(perda.backward()))


def test_cross_entropy_penaliza_previsao_errada_com_confianca():
    logits = np.array([[1000.0, -1000.0]])
    perda = CrossEntropyLoss()
    valor = perda.forward(logits, np.array([1]))  # rotulo oposto ao previsto
    assert np.isfinite(valor)  # sem log(0) -> sem inf
    assert valor > 100.0


def test_softmax_layer_soma_um_e_positivo():
    rng = np.random.default_rng(2)
    camada = Softmax()
    p = camada.forward(rng.normal(size=(6, 5)) * 50)
    assert np.all(p > 0)
    assert np.allclose(p.sum(axis=1), 1.0)


# =========================================================================
# 3. FORMAS (SHAPES) E CONTRATOS
# =========================================================================

def test_dense_shapes_forward_e_backward():
    camada = Dense(7, 3, rng=0)
    x = np.zeros((11, 7))
    saida = camada.forward(x)
    assert saida.shape == (11, 3)
    grad_entrada = camada.backward(np.ones((11, 3)))
    assert grad_entrada.shape == (11, 7)
    assert camada.grads["W"].shape == (7, 3)
    assert camada.grads["b"].shape == (3,)


@pytest.mark.parametrize("camada", [ReLU(), Sigmoid(), Tanh(), Softmax(), Dropout(0.3)])
def test_ativacoes_preservam_a_forma(camada):
    x = np.random.default_rng(0).normal(size=(9, 6))
    assert camada.forward(x).shape == x.shape
    assert camada.backward(np.ones_like(x)).shape == x.shape


def test_dense_rejeita_entrada_com_largura_errada():
    camada = Dense(4, 2, rng=0)
    with pytest.raises(ValueError, match="colunas"):
        camada.forward(np.zeros((3, 5)))


def test_dense_rejeita_entrada_nao_2d():
    camada = Dense(4, 2, rng=0)
    with pytest.raises(ValueError, match="2D"):
        camada.forward(np.zeros(4))


def test_network_shapes_ponta_a_ponta():
    net = Network([Dense(5, 8, rng=0), ReLU(), Dense(8, 3, rng=1)], loss=CrossEntropyLoss())
    X = np.random.default_rng(0).normal(size=(12, 5))
    assert net.predict(X).shape == (12, 3)
    assert net.predict_proba(X).shape == (12, 3)
    assert net.predict_classes(X).shape == (12,)
    assert np.allclose(net.predict_proba(X).sum(axis=1), 1.0)


def test_network_conta_parametros_corretamente():
    net = Network([Dense(4, 6, rng=0), ReLU(), Dense(6, 2, rng=1)])
    assert net.n_params == (4 * 6 + 6) + (6 * 2 + 2)
    assert len(net.parameter_layers) == 2


def test_one_hot_forma_e_conteudo():
    y = np.array([0, 2, 1, 2])
    m = one_hot(y, 3)
    assert m.shape == (4, 3)
    assert np.array_equal(m.sum(axis=1), np.ones(4))
    assert m[1, 2] == 1.0


def test_mse_rejeita_formas_incompativeis():
    with pytest.raises(ValueError, match="incompativeis"):
        MSELoss().forward(np.zeros((4, 2)), np.zeros((4, 3)))


def test_backward_antes_de_forward_levanta_erro():
    with pytest.raises(RuntimeError, match="antes de forward"):
        Dense(3, 2, rng=0).backward(np.ones((2, 2)))
    with pytest.raises(RuntimeError, match="antes de forward"):
        MSELoss().backward()


# =========================================================================
# 4. INICIALIZACAO (He vs Xavier)
# =========================================================================

def test_init_auto_escolhe_he_para_relu_e_xavier_para_tanh():
    assert Dense(10, 5, activation="relu", rng=0).init == "he"
    assert Dense(10, 5, activation="tanh", rng=0).init == "xavier"
    assert Dense(10, 5, activation="sigmoid", rng=0).init == "xavier"


def test_desvio_padrao_das_inicializacoes_bate_com_a_formula():
    n_in, n_out = 400, 200
    he = Dense(n_in, n_out, init="he", rng=0)
    xav = Dense(n_in, n_out, init="xavier", rng=0)
    assert np.isclose(he.params["W"].std(), np.sqrt(2.0 / n_in), rtol=0.05)
    assert np.isclose(xav.params["W"].std(), np.sqrt(2.0 / (n_in + n_out)), rtol=0.05)
    assert np.all(he.params["b"] == 0.0)  # bias sempre comeca em zero


def test_he_preserva_a_escala_do_sinal_atraves_de_camadas_relu():
    """Motivo pratico do He: com 8 camadas ReLU, Xavier encolhe o sinal."""
    rng = np.random.default_rng(0)
    x0 = rng.normal(size=(256, 128))

    def propagar(init):
        x = x0
        for _ in range(8):
            x = ReLU().forward(Dense(128, 128, init=init, rng=rng).forward(x))
        return x.std()

    escala_he = propagar("he")
    escala_xavier = propagar("xavier")
    assert 0.3 < escala_he / x0.std() < 3.0  # He mantem a ordem de grandeza
    assert escala_xavier < escala_he / 2  # Xavier atenua bem mais


def test_init_invalido_e_rejeitado():
    with pytest.raises(ValueError, match="init invalido"):
        Dense(3, 2, init="mistico")


# =========================================================================
# 5. OTIMIZADORES
# =========================================================================

def test_sgd_sem_momentum_faz_o_passo_exato():
    camada = Dense(2, 2, init="zeros", rng=0)
    camada.params["W"] = np.ones((2, 2))
    camada.grads["W"] = np.full((2, 2), 2.0)
    camada.grads["b"] = np.zeros(2)
    SGD(lr=0.1).step([camada])
    assert np.allclose(camada.params["W"], 1.0 - 0.1 * 2.0)


def test_sgd_com_momentum_acelera_em_gradiente_constante():
    """Com gradiente fixo, o passo com momentum cresce a cada iteracao."""
    camada = Dense(2, 2, init="zeros", rng=0)
    camada.grads["W"] = np.ones((2, 2))
    camada.grads["b"] = np.zeros(2)
    opt = SGD(lr=0.1, momentum=0.9)

    anterior = camada.params["W"].copy()
    opt.step([camada])
    primeiro_passo = np.abs(camada.params["W"] - anterior).max()

    anterior = camada.params["W"].copy()
    camada.grads["W"] = np.ones((2, 2))
    opt.step([camada])
    segundo_passo = np.abs(camada.params["W"] - anterior).max()

    assert segundo_passo > primeiro_passo
    assert np.isclose(primeiro_passo, 0.1)
    assert np.isclose(segundo_passo, 0.1 * 1.9)


def test_adam_corrige_vies_no_primeiro_passo():
    """No passo 1, a correcao de vies faz o deslocamento valer ~lr."""
    camada = Dense(3, 3, init="zeros", rng=0)
    camada.grads["W"] = np.full((3, 3), 5.0)
    camada.grads["b"] = np.zeros(3)
    Adam(lr=0.01).step([camada])
    # m_hat/sqrt(v_hat) = g/|g| = 1 no primeiro passo, qualquer que seja g
    assert np.allclose(camada.params["W"], -0.01, atol=1e-6)


def test_adam_reduz_a_perda_em_problema_quadratico():
    """Minimiza L(W) = sum(W**2), cujo minimo esta em W = 0."""
    camada = Dense(4, 4, init="he", rng=0)
    opt = Adam(lr=0.1)
    inicial = float(np.sum(camada.params["W"] ** 2))
    for _ in range(200):
        camada.grads["W"] = 2.0 * camada.params["W"]
        camada.grads["b"] = np.zeros(4)
        opt.step([camada])
    final = float(np.sum(camada.params["W"] ** 2))
    assert final < inicial * 1e-3


def test_otimizadores_rejeitam_hiperparametros_invalidos():
    with pytest.raises(ValueError):
        SGD(lr=-1.0)
    with pytest.raises(ValueError):
        SGD(lr=0.1, momentum=1.5)
    with pytest.raises(ValueError):
        Adam(lr=0.1, beta1=1.0)


# =========================================================================
# 6. CONVERGENCIA E TREINO
# =========================================================================

@pytest.fixture
def xor():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])
    return X, y


def test_convergencia_no_xor_com_adam(xor):
    """A prova de que a rede aprende algo nao-linear."""
    X, y = xor
    rng = np.random.default_rng(42)
    net = Network(
        [Dense(2, 8, activation="tanh", rng=rng), Tanh(),
         Dense(8, 1, activation="sigmoid", rng=rng), Sigmoid()],
        loss=MSELoss(),
    )
    hist = net.fit(X, y, optimizer=Adam(lr=0.05), epochs=500, batch_size=4, seed=0)
    assert net.accuracy(X, y) == 1.0
    assert hist["loss"][-1] < 1e-3
    assert hist["loss"][-1] < hist["loss"][0] / 100


def test_convergencia_no_xor_com_sgd_momentum(xor):
    """Mesmo problema com outro otimizador, para nao depender do Adam."""
    X, y = xor
    rng = np.random.default_rng(7)
    net = Network(
        [Dense(2, 8, activation="tanh", rng=rng), Tanh(), Dense(8, 1, rng=rng), Sigmoid()],
        loss=MSELoss(),
    )
    net.fit(X, y, optimizer=SGD(lr=0.5, momentum=0.9), epochs=3000, batch_size=4, seed=0)
    assert net.accuracy(X, y) == 1.0


def test_rede_linear_falha_no_xor(xor):
    """Controle negativo: sem camada escondida, o XOR e insoluvel."""
    X, y = xor
    net = Network([Dense(2, 1, rng=0), Sigmoid()], loss=MSELoss())
    net.fit(X, y, optimizer=Adam(lr=0.05), epochs=1000, batch_size=4, seed=0)
    assert net.accuracy(X, y) <= 0.75


def test_convergencia_multiclasse_com_cross_entropy():
    """Tres blobs bem separados: acuracia de treino precisa chegar a 100%."""
    rng = np.random.default_rng(0)
    centros = np.array([[0.0, 0.0], [5.0, 5.0], [-5.0, 5.0]])
    X = np.vstack([c + rng.normal(scale=0.5, size=(40, 2)) for c in centros])
    y = np.repeat([0, 1, 2], 40)
    net = Network(
        [Dense(2, 16, activation="relu", rng=rng), ReLU(), Dense(16, 3, rng=rng)],
        loss=CrossEntropyLoss(),
    )
    hist = net.fit(X, y, optimizer=Adam(lr=0.05), epochs=100, batch_size=16, seed=0)
    assert net.accuracy(X, y) == 1.0
    assert hist["loss"][-1] < hist["loss"][0]


def test_historico_tem_as_chaves_esperadas():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = rng.integers(0, 2, size=40)
    net = Network([Dense(3, 4, rng=rng), ReLU(), Dense(4, 2, rng=rng)], loss=CrossEntropyLoss())
    hist = net.fit(
        X, y, optimizer=Adam(lr=0.01), epochs=5, batch_size=8,
        validation_data=(X, y), seed=0,
    )
    for chave in ("loss", "val_loss", "acc", "val_acc"):
        assert chave in hist and len(hist[chave]) == 5
    assert hist["epochs_run"] == 5
    assert hist["stopped_early"] is False


def test_early_stopping_interrompe_e_restaura_o_melhor():
    """Rede sem capacidade de melhorar: precisa parar antes do limite."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = rng.integers(0, 2, size=60)  # rotulos aleatorios: validacao nao melhora
    net = Network([Dense(4, 8, rng=rng), ReLU(), Dense(8, 2, rng=rng)], loss=CrossEntropyLoss())
    hist = net.fit(
        X, y, optimizer=Adam(lr=0.05), epochs=300, batch_size=16,
        validation_data=(rng.normal(size=(40, 4)), rng.integers(0, 2, size=40)),
        early_stopping=5, seed=0,
    )
    assert hist["stopped_early"] is True
    assert hist["epochs_run"] < 300
    assert hist["best_epoch"] < hist["epochs_run"]


def test_shuffle_muda_a_trajetoria_mas_ambas_treinam():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = (X.sum(axis=1) > 0).astype(int)

    def treinar(shuffle):
        r = np.random.default_rng(3)
        net = Network([Dense(3, 8, rng=r), ReLU(), Dense(8, 2, rng=r)], loss=CrossEntropyLoss())
        h = net.fit(X, y, optimizer=Adam(lr=0.02), epochs=30, batch_size=8,
                    shuffle=shuffle, seed=0)
        return h["loss"], net.accuracy(X, y)

    perdas_com, acc_com = treinar(True)
    perdas_sem, acc_sem = treinar(False)
    assert perdas_com != perdas_sem  # o embaralhamento realmente muda algo
    assert acc_com > 0.8 and acc_sem > 0.8


def test_mini_lotes_e_lote_inteiro_ambos_reduzem_a_perda():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 3))
    y = (X[:, 0] > 0).astype(int)
    for batch_size in (8, 32, None):
        r = np.random.default_rng(1)
        net = Network([Dense(3, 8, rng=r), ReLU(), Dense(8, 2, rng=r)], loss=CrossEntropyLoss())
        hist = net.fit(X, y, optimizer=Adam(lr=0.05), epochs=40, batch_size=batch_size, seed=0)
        assert hist["loss"][-1] < hist["loss"][0], f"batch_size={batch_size}"


def test_fit_valida_entradas():
    net = Network([Dense(2, 2, rng=0)], loss=MSELoss())
    with pytest.raises(ValueError, match="tamanhos diferentes"):
        net.fit(np.zeros((4, 2)), np.zeros((3, 2)), optimizer=SGD(0.1), epochs=1)
    with pytest.raises(ValueError, match="2D"):
        net.fit(np.zeros(4), np.zeros(4), optimizer=SGD(0.1), epochs=1)
    with pytest.raises(ValueError, match="epochs"):
        net.fit(np.zeros((4, 2)), np.zeros((4, 2)), optimizer=SGD(0.1), epochs=0)


# =========================================================================
# 7. DROPOUT
# =========================================================================

def test_dropout_zera_no_treino_e_e_identidade_no_teste():
    camada = Dropout(0.5, rng=0)
    x = np.ones((200, 50))
    treino = camada.train().forward(x)
    assert np.any(treino == 0.0)
    assert np.allclose(camada.eval().forward(x), x)


def test_dropout_invertido_preserva_a_media():
    """A divisao por (1 - p) mantem E[saida] == E[entrada]."""
    camada = Dropout(0.3, rng=0)
    x = np.ones((500, 200))
    assert np.isclose(camada.train().forward(x).mean(), 1.0, atol=0.02)


def test_dropout_deterministico_repete_a_mascara():
    """Requisito do gradcheck: a mesma entrada precisa dar a mesma saida."""
    camada = Dropout(0.5, rng=3, deterministic=True)
    x = np.ones((10, 10))
    assert np.array_equal(camada.forward(x), camada.forward(x))
    aleatorio = Dropout(0.5, rng=3, deterministic=False)
    assert not np.array_equal(aleatorio.forward(x), aleatorio.forward(x))


def test_dropout_rejeita_p_invalido():
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        Dropout(1.0)


# =========================================================================
# 8. INTEGRACAO COM OS DADOS DAS DEMOS
# =========================================================================

def test_load_digits_esta_embutido_e_nao_baixa_nada():
    """Confirma que o dataset vem do proprio pacote sklearn, em disco."""
    import os

    import sklearn.datasets
    from sklearn.datasets import load_digits

    caminho = os.path.join(os.path.dirname(sklearn.datasets.__file__), "data", "digits.csv.gz")
    assert os.path.isfile(caminho), "digits.csv.gz deveria vir empacotado no sklearn"
    d = load_digits()
    assert d.data.shape == (1797, 64)
    assert set(np.unique(d.target)) == set(range(10))


def test_treino_curto_em_digits_ja_supera_o_acaso():
    from sklearn.datasets import load_digits

    d = load_digits()
    X, y = d.data / 16.0, d.target
    rng = np.random.default_rng(0)
    net = Network(
        [Dense(64, 64, activation="relu", rng=rng), ReLU(), Dense(64, 10, rng=rng)],
        loss=CrossEntropyLoss(),
    )
    net.fit(X[:1000], y[:1000], optimizer=Adam(lr=0.01), epochs=20, batch_size=64, seed=0)
    assert net.accuracy(X[1000:], y[1000:]) > 0.85  # acaso seria 0.10


def test_cli_gradcheck_roda_ponta_a_ponta(capsys):
    from neuralnet.cli import main

    assert main(["gradcheck"]) == 0
    saida = capsys.readouterr().out
    assert "TODOS OS GRADIENTES CONFEREM" in saida
    assert "FALHA" not in saida


def test_cli_xor_roda_ponta_a_ponta(capsys):
    from neuralnet.cli import main

    assert main(["xor", "--epochs", "300"]) == 0
    assert "acuracia" in capsys.readouterr().out
