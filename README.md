# neural-net-from-scratch

Uma rede neural implementada do zero em **NumPy puro** — sem PyTorch, sem TensorFlow, sem autograd. Cada derivada do backpropagation está escrita à mão no `backward()` da camada correspondente, e cada uma delas é **verificada numericamente** contra diferenças finitas centrais com tolerância de erro relativo de `1e-6`.

Essa verificação é o ponto do repositório. É fácil escrever um backprop que treina *mais ou menos* e nunca descobrir que um gradiente está com sinal trocado ou com um fator faltando — a rede converge assim mesmo, só que pior, e nada reclama. O `gradcheck` fecha esse buraco: se uma derivada estiver errada, os testes falham.

## O que tem aqui

| Arquivo | Conteúdo |
| --- | --- |
| `neuralnet/layers.py` | `Dense` (inicialização He/Xavier automática pela ativação), `ReLU`, `Sigmoid`, `Tanh`, `Softmax`, `Dropout` (invertido) |
| `neuralnet/losses.py` | `MSELoss` e `CrossEntropyLoss` com log-softmax numericamente estável |
| `neuralnet/optimizers.py` | `SGD` (com momentum clássico e Nesterov) e `Adam` (com correção de viés) |
| `neuralnet/network.py` | `Network` sequencial: mini-lotes, embaralhamento por época, histórico de perda, early stopping com restauração do melhor peso |
| `neuralnet/gradcheck.py` | `numerical_gradient_check()`, `check_layer_input_gradient()` e utilitários — o diferencial do repo |
| `neuralnet/cli.py` | Demonstrações executáveis: `xor`, `moons`, `digits`, `gradcheck`, `all` |
| `tests/test_neuralnet.py` | 68 testes, incluindo gradient check de todas as camadas |

Tudo roda **offline**: o XOR é escrito na mão, `make_moons` é gerado proceduralmente e `load_digits` lê o arquivo `digits.csv.gz` que já vem empacotado dentro do scikit-learn (verificado em `test_load_digits_esta_embutido_e_nao_baixa_nada`). Nenhuma chave de API, nenhum download.

## Instalação

```bash
git clone <url-do-repositorio>
cd neural-net-from-scratch

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

O núcleo (`neuralnet`) depende **apenas de numpy**. O scikit-learn entra só para gerar os datasets de brinquedo das demos e calcular métricas; o matplotlib é opcional e só é usado com a flag `--plot`.

## Exemplo de uso

Como biblioteca:

```python
import numpy as np
from neuralnet import Network, Dense, Tanh, Sigmoid, MSELoss, Adam

X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = np.array([[0.], [1.], [1.], [0.]])

net = Network([
    Dense(2, 8, activation="tanh"), Tanh(),
    Dense(8, 1, activation="sigmoid"), Sigmoid(),
], loss=MSELoss())

net.fit(X, y, optimizer=Adam(lr=0.05), epochs=500, batch_size=4)
print(net.accuracy(X, y))
```

As três demos abaixo são saídas **reais**, copiadas da execução dos comandos indicados.

### 1. XOR — a rede aprende uma função não-linear

```console
$ python3 -m neuralnet.cli xor

====================================================================
DEMO 1/3 - XOR (nao-linearidade)
====================================================================
arquitetura: 2 -> 8 (tanh) -> 1 (sigmoid), 33 parametros
otimizador : Adam(lr=0.05), 500 epocas, lote inteiro (4 amostras)

epoca    1/500  perda=0.260707
epoca  101/500  perda=0.000212
epoca  201/500  perda=0.000094
epoca  301/500  perda=0.000052
epoca  401/500  perda=0.000033
epoca  500/500  perda=0.000023

entrada      esperado   previsto   classe
  0 0          0        0.0037       0
  0 1          1        0.9954       1
  1 0          1        0.9943       1
  1 1          0        0.0049       0

perda final : 0.00002310
acuracia    : 1.0000 (4/4 corretos)
controle    : rede linear (sem camada escondida) -> acuracia 0.2500
```

**Acurácia medida: 1.0000 (4/4).** A última linha é um controle negativo deliberado: a mesma rede sem a camada escondida não passa de 0.25, porque o XOR não é linearmente separável — é exatamente o argumento de Minsky & Papert (1969) que a camada escondida resolve.

### 2. `make_moons` — fronteira de decisão curva

```console
$ python3 -m neuralnet.cli moons

====================================================================
DEMO 2/3 - make_moons (fronteira nao-linear)
====================================================================
dados : 1000 amostras, 2 atributos, 2 classes
split : 750 treino / 250 teste (estratificado)
rede  : 2 -> 32 (relu) -> 16 (relu) -> 2 logits, 658 parametros
treino: Adam(lr=0.01), lotes de 32, ate 200 epocas, early stopping (paciencia 20)

epoca    1/200  perda=0.326657  acc=0.8773  val_perda=0.240259  val_acc=0.8840
epoca   41/200  perda=0.064662  acc=0.9733  val_perda=0.057202  val_acc=0.9760
early stopping na epoca 49 (melhor: epoca 29, 0.048289)

epocas rodadas   : 49 (parou cedo: True, melhor epoca: 29)
perda final      : treino 0.072371 | validacao 0.054096
acuracia treino  : 0.9813
acuracia teste   : 0.9800
```

**Acurácia medida no teste: 0.9800.** Com `noise=0.20` as duas luas se sobrepõem um pouco, então ~98% é próximo do teto para esse conjunto. O early stopping cortou o treino na época 49.

### 3. `load_digits` — 10 classes, dados embutidos no scikit-learn

```console
$ python3 -m neuralnet.cli digits

====================================================================
DEMO 3/3 - load_digits (10 classes, dados embutidos no sklearn)
====================================================================
dados : 1797 imagens 8x8 -> 64 atributos, 10 classes
split : 1347 treino / 450 teste (estratificado)
rede  : 64 -> 128 (relu) -> dropout 0.2 -> 64 (relu) -> 10 logits, 17226 parametros
treino: Adam(lr=0.001), lotes de 64, ate 100 epocas, early stopping (paciencia 15)

epoca    1/100  perda=2.088934  acc=0.6422  val_perda=1.738337  val_acc=0.6267
epoca   21/100  perda=0.100974  acc=0.9881  val_perda=0.118993  val_acc=0.9622
epoca   41/100  perda=0.047301  acc=0.9955  val_perda=0.098454  val_acc=0.9756
epoca   61/100  perda=0.028255  acc=0.9985  val_perda=0.098163  val_acc=0.9756
early stopping na epoca 72 (melhor: epoca 57, 0.089647)

epocas rodadas   : 72 (parou cedo: True, melhor epoca: 57)
acuracia treino  : 0.9978
acuracia teste   : 0.9756  (439/450)
tempo de treino  : 2.12s

matriz de confusao (linhas = verdadeiro, colunas = previsto):
      0   1   2   3   4   5   6   7   8   9
 0 | 44   0   0   0   0   0   0   0   0   0
 1 |  0  43   0   0   0   0   0   0   1   2
 2 |  0   1  43   0   0   0   0   0   0   0
 3 |  0   0   0  45   0   0   0   0   1   0
 4 |  0   0   0   0  44   0   0   1   0   0
 5 |  0   0   0   0   0  45   1   0   0   0
 6 |  1   0   0   0   0   0  43   0   1   0
 7 |  0   0   0   0   0   0   0  45   0   0
 8 |  0   1   0   0   0   0   0   0  43   0
 9 |  0   0   0   0   0   1   0   0   0  44
```

**Acurácia medida no teste: 0.9756 (439/450).** Onze erros em 450, espalhados pela matriz sem nenhum par de dígitos concentrando a confusão. Treino completo em 2,12 s numa CPU comum.

Para rodar as três de uma vez, com um resumo no final: `python3 -m neuralnet.cli all`. Para salvar as curvas de perda em `outputs/`: `python3 -m neuralnet.cli --plot digits`.

## Verificação do gradiente

Esta é a parte que dá confiança em todo o resto.

### O método

O backprop devolve um gradiente **analítico** — derivado à mão e digitado por um humano, portanto sujeito a erro de sinal, transposta invertida ou fator ausente. Para conferir, calculamos o mesmo gradiente por um caminho totalmente independente, que usa apenas avaliações da função de perda. Para um parâmetro escalar `θ`:

```
dL/dθ  ≈  (L(θ + h) − L(θ − h)) / (2h)
```

Essa é a fórmula das **diferenças finitas centrais**. A razão de usá-la em vez da diferença progressiva `(L(θ+h) − L(θ))/h` aparece na expansão de Taylor:

```
L(θ + h) = L + h·L′ + (h²/2)·L″ + (h³/6)·L‴ + …
L(θ − h) = L − h·L′ + (h²/2)·L″ − (h³/6)·L‴ + …
```

Subtraindo as duas, **todos os termos de ordem par se cancelam**:

```
L(θ + h) − L(θ − h) = 2h·L′ + (h³/3)·L‴ + …
```

O erro de truncamento é portanto `O(h²)`, contra `O(h)` da forma progressiva — cujo termo `(h/2)·L″` sobrevive. Custa o dobro de avaliações e entrega cerca de três ordens de grandeza a mais de precisão.

**A escolha de `h`** equilibra dois erros que puxam para lados opostos: o de truncamento cresce com `h`, e o de arredondamento cresce quando `h` diminui (a subtração `L(+h) − L(−h)` cancela algarismos significativos). Para perdas de escala `O(1)` em float64, `h = 1e-5` fica perto do mínimo dessa soma. Todo o pacote trabalha em **float64** por causa disso: em float32 o piso de arredondamento sozinho já ficaria na casa de `1e-3`, e nenhuma tolerância de `1e-6` seria alcançável.

**A métrica** é o erro relativo, não o absoluto, porque gradientes de camadas diferentes têm escalas muito diferentes:

```
err = |g_analítico − g_numérico| / max(1e-12, |g_analítico| + |g_numérico|)
```

**Um cuidado específico com a ReLU:** em `x = 0` a derivada não existe. Se uma entrada cair a menos de `h` do zero, os pontos `x+h` e `x−h` ficam em ramos diferentes da função e a diferença finita mede uma inclinação que o backprop nunca poderia reproduzir — um falso positivo clássico. A função `perturb_free_inputs()` afasta as entradas dessa faixa antes da verificação.

### A saída real

```console
$ python3 -m neuralnet.cli gradcheck

====================================================================
VERIFICACAO NUMERICA DO GRADIENTE
====================================================================
metodo: diferencas finitas centrais  (L(t+h) - L(t-h)) / 2h
h = 1e-05   tolerancia de erro relativo = 1e-06   dtype = float64

parametros (dL/dW, dL/db) atraves de cada camada:
  [OK  ] Dense + ReLU                   erro rel. max = 8.427e-08 (43 entradas)
  [OK  ] Dense + Sigmoid                erro rel. max = 4.091e-08 (43 entradas)
  [OK  ] Dense + Tanh                   erro rel. max = 1.806e-09 (43 entradas)
  [OK  ] Dense + Softmax                erro rel. max = 5.774e-09 (43 entradas)
  [OK  ] Dense + Dropout(0.5)           erro rel. max = 7.575e-10 (43 entradas)
  [OK  ] Dense + ReLU + CrossEntropy    erro rel. max = 3.699e-08 (43 entradas)

gradiente em relacao a entrada, camada isolada (dL/dx):
  [OK  ] ReLU                           erro rel. max = 1.286e-10 (32 entradas)
  [OK  ] Sigmoid                        erro rel. max = 2.106e-10 (32 entradas)
  [OK  ] Tanh                           erro rel. max = 2.707e-10 (32 entradas)
  [OK  ] Softmax                        erro rel. max = 5.429e-10 (32 entradas)
  [OK  ] Dropout(0.5)                   erro rel. max = 1.188e-10 (32 entradas)
  [OK  ] Dense(4, 3)                    erro rel. max = 2.994e-10 (32 entradas)

PIOR erro relativo em toda a bateria: 8.427e-08
tolerancia exigida .................: 1.000e-06
resultado ..........................: TODOS OS GRADIENTES CONFEREM
```

**Pior erro relativo em toda a bateria: `8.427e-08`** — cerca de 12 vezes abaixo da tolerância de `1e-6`. Os dois blocos são complementares: o primeiro coloca a camada testada entre duas `Dense` e verifica `dL/dW` e `dL/db` *através* dela (um `backward` errado contamina os gradientes das duas vizinhas); o segundo verifica `dL/dx` de cada camada isolada, o que também alcança as ativações, que não têm parâmetros próprios.

Há ainda um **controle negativo** em `test_gradcheck_detecta_backward_errado`: uma `Dense` com o sinal do gradiente invertido de propósito precisa ser **reprovada** pelo verificador. Sem esse teste, um gradcheck que sempre passa não provaria nada.

Usando como biblioteca:

```python
from neuralnet import Network, Dense, ReLU, MSELoss, numerical_gradient_check

net = Network([Dense(4, 5), ReLU(), Dense(5, 3)], loss=MSELoss())
resultado = numerical_gradient_check(net, X, y, h=1e-5, tolerance=1e-6)
print(resultado.report())
print(resultado.passed, resultado.max_relative_error)
```

## Decisões que valem explicação

### Estabilidade numérica do softmax

`softmax(x)ᵢ = exp(xᵢ) / Σⱼ exp(xⱼ)`. Escrito assim, ingenuamente, quebra: o maior float64 é da ordem de `1.8e308`, e `exp(710)` já passa disso. Com um logit de 1000 — nada absurdo numa rede mal escalada — o numerador vira `inf`, o denominador vira `inf`, e a divisão devolve `nan`. A partir daí a rede inteira é `nan` e o treino morre em silêncio.

A correção é subtrair o máximo de cada linha antes da exponencial:

```python
shifted = x - np.max(x, axis=-1, keepdims=True)
exp_shifted = np.exp(shifted)
return exp_shifted / np.sum(exp_shifted, axis=-1, keepdims=True)
```

Isso é matematicamente idêntico (equivale a multiplicar numerador e denominador por `exp(−max(x))`, que cancela), mas muda tudo na aritmética de ponto flutuante: o maior expoente vira `exp(0) = 1` e os demais caem entre 0 e 1 — **overflow torna-se impossível**. Underflow ainda pode zerar termos muito negativos, o que é inofensivo: eram termos que valiam ~0 de qualquer forma, e o denominador contém pelo menos o `1` vindo do máximo, logo nunca é zero.

Na `CrossEntropyLoss` o cuidado vai um passo além: a perda **recebe logits, não probabilidades**, e calcula o log-softmax pela forma `x − max(x) − log(Σ exp(x − max(x)))`. Se fizéssemos softmax e depois `log(p)` em duas etapas, uma probabilidade que sofreu underflow para `0.0` daria `log(0) = −inf` e, em seguida, `nan` no gradiente. Fundindo as duas operações, isso não acontece — e ainda há um bônus: o gradiente colapsa para `(p − y) / N`, sem precisar multiplicar pela jacobiana do softmax.

Três testes cobrem isso: `test_softmax_com_logits_gigantes_nao_estoura` (com logits de 1000, e confirmando que a versão ingênua de fato estouraria), `test_softmax_com_logits_muito_negativos` e `test_cross_entropy_penaliza_previsao_errada_com_confianca`, que verifica que uma previsão confiante e errada dá uma perda alta mas **finita**.

### He vs. Xavier: por que a inicialização depende da ativação

Ambas atacam o mesmo problema — manter a variância do sinal estável ao atravessar muitas camadas — e diferem em uma constante que vem da ativação usada.

- **Xavier/Glorot**, `W ~ N(0, √(2/(fan_in + fan_out)))`, foi derivada supondo uma ativação aproximadamente **linear em torno da origem e simétrica**, que é o comportamento de `tanh` e da `sigmoid` perto de zero. A média entre `fan_in` e `fan_out` busca preservar a variância tanto no forward quanto no backward.
- **He**, `W ~ N(0, √(2/fan_in))`, foi derivada para a **ReLU**. Como a ReLU zera metade das ativações, ela corta aproximadamente metade da variância a cada camada; o fator 2 no numerador é exatamente a compensação dessa perda.

Usar Xavier com ReLU não explode nada, mas **atenua o sinal progressivamente** — e numa rede profunda isso vira gradiente evanescente. O teste `test_he_preserva_a_escala_do_sinal_atraves_de_camadas_relu` mede o efeito empiricamente: propagando um sinal por 8 camadas ReLU de 128 unidades, He preserva o desvio padrão em **0,956×** o da entrada, enquanto Xavier o derruba para **0,071×** — uma atenuação de mais de 13 vezes, acumulada em apenas 8 camadas.

Por isso `Dense` aceita `init="auto"` (padrão) e decide pelo argumento `activation`: `"relu"` → He, qualquer outra coisa → Xavier. Dá para forçar com `init="he"` ou `init="xavier"`. O **bias sempre começa em zero**: não há simetria a quebrar nele, já que os pesos são aleatórios.

### Outras escolhas menores

- **Dropout invertido.** A escala `1/(1−p)` é aplicada no treino, não no teste. Assim `E[saída] = E[entrada]` e a inferência é literalmente a identidade — nada a corrigir em produção. O modo `deterministic=True` re-semeia o gerador a cada `forward` e existe para viabilizar o gradient check: diferenças finitas exigem que a função avaliada seja a mesma nas duas perturbações.
- **A média pelo tamanho do lote fica dentro da perda.** Isso mantém a escala do gradiente independente do `batch_size`, o que permite trocar o tamanho do lote sem reajustar a taxa de aprendizado.
- **Early stopping restaura o melhor peso** (`restore_best=True`), em vez de devolver o estado da última época — que é, por construção, pior que o melhor observado.

## Testes

```console
$ python3 -m pytest tests/ -q
....................................................................     [100%]
68 passed in 3.03s
```

Os 68 testes se dividem em oito blocos:

| Bloco | O que cobre |
| --- | --- |
| Gradient check | Cada camada verificada de duas formas (parâmetros através dela e `dL/dx` isolada), com `MSELoss` e `CrossEntropyLoss`, mais rede profunda mista e o controle negativo |
| Estabilidade numérica | Softmax com logits de ±1000, invariância a deslocamento, entropia cruzada finita em previsões erradas com confiança |
| Formas e contratos | Shapes de forward/backward, validação de entradas, erros levantados na ordem errada de chamada |
| Inicialização | `auto` escolhendo He/Xavier, desvio padrão batendo com a fórmula, efeito prático em 8 camadas |
| Otimizadores | Passo exato do SGD, aceleração do momentum, correção de viés do Adam, convergência em problema quadrático |
| Convergência e treino | XOR com Adam e com SGD+momentum, controle negativo linear, multiclasse, histórico, early stopping, mini-lotes |
| Dropout | Zera no treino e é identidade no teste, preserva a média, modo determinístico |
| Integração | `load_digits` embutido em disco, treino curto acima do acaso, CLI ponta a ponta |

## Status de verificação

Tudo abaixo foi executado nesta máquina; nenhum número deste README foi estimado ou escrito de memória.

| Item | Status |
| --- | --- |
| `python3 -m pytest tests/ -q` | ✅ 68 passed in 3.03s |
| `python3 -m neuralnet.cli xor` | ✅ acurácia 1.0000 (4/4) |
| `python3 -m neuralnet.cli moons` | ✅ acurácia de teste 0.9800 |
| `python3 -m neuralnet.cli digits` | ✅ acurácia de teste 0.9756 (439/450) |
| `python3 -m neuralnet.cli gradcheck` | ✅ pior erro relativo 8.427e-08 (< 1e-6) |
| `python3 -m neuralnet.cli all` | ✅ roda as quatro etapas em sequência |
| `python3 -m neuralnet.cli --plot xor` | ✅ gera `outputs/xor_loss.png` |
| Execução offline | ✅ `digits.csv.gz` vem empacotado no scikit-learn; nada é baixado |
| Determinismo | ✅ suíte executada 3 vezes com resultados idênticos |
| Dependência de framework de deep learning | ✅ nenhuma — nenhum import de torch/tensorflow no código |
| Uso de scikit-learn | ✅ restrito a `datasets` e `metrics`; o modelo é 100% NumPy |

Ambiente da verificação: Python 3.11.15, NumPy 2.4.4, scikit-learn 1.8.0, pytest 9.1.1, matplotlib 3.10.9, Linux x86_64.

**Não verificado:** o desempenho não foi comparado com implementações de referência (PyTorch/TensorFlow), já que instalá-las contrariaria o propósito do repositório; não há benchmark de velocidade contra outras bibliotecas; e as demos foram executadas apenas em CPU x86_64 com essas versões exatas — outras combinações de versões não foram testadas.

## Licença

[MIT](LICENSE)
