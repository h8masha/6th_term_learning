import pytest
import numpy as np
import builtins

# exercises импортируется через фикстуру student_module из conftest.py
# Устанавливаем TESTING=True до импорта ноутбука (smoke-режим)
builtins.TESTING = True


# ===========================================================================
# Вспомогательные фикстуры (student_module — из conftest.py)
# ===========================================================================

@pytest.fixture(scope='module')
def mlp_module(student_module):
    """Возвращает класс MLP из модуля студента."""
    assert hasattr(student_module, 'MLP'), "Класс MLP не определён"
    return student_module.MLP


@pytest.fixture(scope='module')
def small_model(mlp_module):
    """Небольшая модель [10, 8, 4, 3] для smoke-тестов прямого прохода."""
    np.random.seed(42)
    return mlp_module([10, 8, 4, 3], activation_name='ReLU')


@pytest.fixture(scope='module')
def small_model_with_backward(mlp_module):
    """Модель после forward+backward для тестов обратного прохода."""
    np.random.seed(42)
    model = mlp_module([10, 8, 4, 3], activation_name='ReLU')
    X_mock = np.random.randn(5, 10)
    y_oh_mock = np.eye(3)[[0, 1, 2, 0, 1]]
    model.forward(X_mock)
    grads_w, grads_b = model.backward(y_oh_mock)
    return model, X_mock, y_oh_mock, grads_w, grads_b


# ===========================================================================
# Блок 0: Настройка и загрузка данных (0 баллов)
# ===========================================================================

class TestTask0_Setup:
    """Блок 0: настройка варианта и загрузка данных."""

    def test_0_1_student_id(self, student_module):
        """Student_ID определён и является целым числом."""
        assert hasattr(student_module, 'Student_ID'), \
            "Переменная Student_ID не определена"
        sid = student_module.Student_ID
        assert sid is not None, \
            "Student_ID равен None — укажите свой порядковый номер"
        assert isinstance(sid, int), \
            f"Student_ID должен быть целым числом, получено {type(sid)}"
        assert sid > 0, \
            f"Student_ID должен быть > 0, получено {sid}"

    def test_0_2_variant_defined(self, student_module):
        """Переменная variant определена и содержит все ключи."""
        assert hasattr(student_module, 'variant'), \
            "Переменная variant не определена"
        v = student_module.variant
        assert v is not None, "variant равен None"
        required_keys = ['student_id', 'dataset_name', 'dataset_key',
                         'input_dim', 'loader', 'num_classes',
                         'architecture', 'activations', 'extra_optimizer']
        for key in required_keys:
            assert key in v, \
                f"В словаре variant отсутствует ключ '{key}'"

    def test_0_3_data_loaded(self, student_module):
        """Переменные X_train, X_val, X_test определены при TESTING=False."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("Загрузка данных пропускается в smoke-режиме (TESTING=True)")
        for name in ['X_train', 'X_val', 'X_test']:
            assert hasattr(student_module, name), \
                f"Переменная {name} не определена"
            val = getattr(student_module, name)
            assert val is not None, f"{name} равна None"
            assert isinstance(val, np.ndarray), \
                f"{name} должна быть np.ndarray, получено {type(val)}"

    def test_0_3_data_shapes(self, student_module):
        """Формы X_train/X_val/X_test соответствуют варианту."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("Загрузка данных пропускается в smoke-режиме (TESTING=True)")
        input_dim = student_module.variant['input_dim']
        for name in ['X_train', 'X_val', 'X_test']:
            arr = getattr(student_module, name)
            assert arr.ndim == 2, \
                f"{name} должна быть двумерной, получено ndim={arr.ndim}"
            assert arr.shape[1] == input_dim, \
                f"{name}.shape[1] ожидалось {input_dim}, получено {arr.shape[1]}"

    def test_0_3_data_normalized(self, student_module):
        """Данные нормализованы в диапазон [0, 1]."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("Загрузка данных пропускается в smoke-режиме (TESTING=True)")
        X_train = student_module.X_train
        assert X_train.min() >= 0.0, \
            f"X_train содержит значения < 0: min={X_train.min()}"
        assert X_train.max() <= 1.0, \
            f"X_train содержит значения > 1: max={X_train.max()}"
        assert not np.isnan(X_train).any(), \
            "X_train содержит NaN"

    def test_0_4_one_hot_encoding(self, student_module):
        """One-hot encoded метки имеют правильную форму и содержание."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("Загрузка данных пропускается в smoke-режиме (TESTING=True)")
        y_train = student_module.y_train
        y_train_oh = student_module.y_train_oh
        assert isinstance(y_train_oh, np.ndarray), \
            "y_train_oh должна быть np.ndarray"
        assert y_train_oh.shape == (len(y_train), 10), \
            f"y_train_oh ожидалась форма ({len(y_train)}, 10), получено {y_train_oh.shape}"
        row_sums = y_train_oh.sum(axis=1)
        assert np.allclose(row_sums, 1.0), \
            "Каждая строка y_train_oh должна суммироваться в 1 (ровно одна единица)"


# ===========================================================================
# Блок 1.1: Функции активации (8 баллов)
# ===========================================================================

class TestTask1_1_Activations:
    """Блок 1.1: проверка функций активации и их производных."""

    def test_1_1_sigmoid(self, student_module):
        """sigmoid и sigmoid_derivative корректны на известных входах."""
        sigmoid = getattr(student_module, 'sigmoid', None)
        sigmoid_derivative = getattr(student_module, 'sigmoid_derivative', None)
        assert sigmoid is not None, "Функция sigmoid не определена"
        assert sigmoid_derivative is not None, "Функция sigmoid_derivative не определена"

        assert np.isclose(sigmoid(np.array([0.0]))[0], 0.5, atol=1e-6), \
            "sigmoid(0) должен быть 0.5"
        assert np.isclose(sigmoid(np.array([100.0]))[0], 1.0, atol=1e-4), \
            "sigmoid(100) должен быть ≈1.0 (числовая стабильность)"
        assert np.isclose(sigmoid(np.array([-100.0]))[0], 0.0, atol=1e-4), \
            "sigmoid(-100) должен быть ≈0.0 (числовая стабильность)"

        z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        assert sigmoid(z).shape == z.shape, \
            f"sigmoid должна сохранять форму входа, получено {sigmoid(z).shape}"

        assert np.isclose(sigmoid_derivative(np.array([0.0]))[0], 0.25, atol=1e-6), \
            "sigmoid_derivative(0) должна быть 0.25"
        s = sigmoid(z)
        expected_deriv = s * (1 - s)
        assert np.allclose(sigmoid_derivative(z), expected_deriv, atol=1e-6), \
            "sigmoid_derivative(z) должна равняться sigmoid(z) * (1 - sigmoid(z))"

    def test_1_1_relu(self, student_module):
        """relu и relu_derivative корректны на известных входах."""
        relu = getattr(student_module, 'relu', None)
        relu_derivative = getattr(student_module, 'relu_derivative', None)
        assert relu is not None, "Функция relu не определена"
        assert relu_derivative is not None, "Функция relu_derivative не определена"

        z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        expected = np.array([0.0, 0.0, 0.0, 1.0, 2.0])
        assert np.array_equal(relu(z), expected), \
            f"relu({z}) ожидалось {expected}, получено {relu(z)}"
        assert relu(z).min() >= 0, "relu должна возвращать только неотрицательные значения"
        assert relu(z).shape == z.shape, \
            f"relu должна сохранять форму входа"

        assert relu_derivative(np.array([-1.0]))[0] == 0.0, \
            "relu_derivative(-1) должна быть 0"
        assert relu_derivative(np.array([1.0]))[0] == 1.0, \
            "relu_derivative(1) должна быть 1"

    def test_1_1_tanh(self, student_module):
        """tanh_act и tanh_derivative корректны на известных входах."""
        tanh_act = getattr(student_module, 'tanh_act', None)
        tanh_derivative = getattr(student_module, 'tanh_derivative', None)
        assert tanh_act is not None, "Функция tanh_act не определена"
        assert tanh_derivative is not None, "Функция tanh_derivative не определена"

        assert np.isclose(tanh_act(np.array([0.0]))[0], 0.0, atol=1e-8), \
            "tanh_act(0) должна быть 0"
        x = np.linspace(-3, 3, 10)
        assert np.allclose(tanh_act(x), np.tanh(x), atol=1e-7), \
            "tanh_act должна совпадать с np.tanh"
        assert tanh_act(x).shape == x.shape, \
            "tanh_act должна сохранять форму входа"

        assert np.isclose(tanh_derivative(np.array([0.0]))[0], 1.0, atol=1e-8), \
            "tanh_derivative(0) должна быть 1"
        t = tanh_act(x)
        assert np.allclose(tanh_derivative(x), 1 - t**2, atol=1e-7), \
            "tanh_derivative(z) должна равняться 1 - tanh_act(z)^2"

    def test_1_1_leaky_relu(self, student_module):
        """leaky_relu и leaky_relu_derivative корректны на известных входах."""
        leaky_relu = getattr(student_module, 'leaky_relu', None)
        leaky_relu_derivative = getattr(student_module, 'leaky_relu_derivative', None)
        assert leaky_relu is not None, "Функция leaky_relu не определена"
        assert leaky_relu_derivative is not None, "Функция leaky_relu_derivative не определена"

        assert np.isclose(leaky_relu(np.array([-1.0]))[0], -0.01, atol=1e-8), \
            "leaky_relu(-1) должна быть -0.01 (alpha=0.01)"
        assert leaky_relu(np.array([1.0]))[0] == 1.0, \
            "leaky_relu(1) должна быть 1.0"
        assert leaky_relu(np.array([0.0]))[0] == 0.0, \
            "leaky_relu(0) должна быть 0.0"
        z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        assert leaky_relu(z).shape == z.shape, \
            "leaky_relu должна сохранять форму входа"

        assert np.isclose(leaky_relu_derivative(np.array([-1.0]))[0], 0.01, atol=1e-8), \
            "leaky_relu_derivative(-1) должна быть 0.01"
        assert leaky_relu_derivative(np.array([1.0]))[0] == 1.0, \
            "leaky_relu_derivative(1) должна быть 1.0"

    def test_1_1_elu(self, student_module):
        """elu и elu_derivative корректны на известных входах."""
        elu = getattr(student_module, 'elu', None)
        elu_derivative = getattr(student_module, 'elu_derivative', None)
        assert elu is not None, "Функция elu не определена"
        assert elu_derivative is not None, "Функция elu_derivative не определена"

        assert np.isclose(elu(np.array([1.0]))[0], 1.0, atol=1e-8), \
            "elu(1) должна быть 1.0"
        assert np.isclose(elu(np.array([0.0]))[0], 0.0, atol=1e-8), \
            "elu(0) должна быть 0.0"
        expected_neg = 1.0 * (np.exp(-1.0) - 1)
        assert np.isclose(elu(np.array([-1.0]))[0], expected_neg, atol=1e-7), \
            f"elu(-1) ожидалось {expected_neg:.6f}, получено {elu(np.array([-1.0]))[0]:.6f}"
        z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        assert elu(z).shape == z.shape, \
            "elu должна сохранять форму входа"

        assert elu_derivative(np.array([1.0]))[0] == 1.0, \
            "elu_derivative(1) должна быть 1.0"
        expected_deriv_neg = 1.0 * np.exp(-1.0)
        assert np.isclose(elu_derivative(np.array([-1.0]))[0], expected_deriv_neg, atol=1e-7), \
            f"elu_derivative(-1) ожидалось {expected_deriv_neg:.6f}"

    def test_1_1_fig_activations(self, student_module):
        """fig_activations — корректная matplotlib Figure с 3 subplots."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("fig_activations создаётся только при TESTING=False")
        import matplotlib
        fig = getattr(student_module, 'fig_activations', None)
        assert fig is not None, "Переменная fig_activations не определена или равна None"
        assert isinstance(fig, matplotlib.figure.Figure), \
            f"fig_activations должна быть matplotlib.figure.Figure, получено {type(fig)}"
        assert len(fig.axes) == 3, \
            f"fig_activations должна содержать 3 subplots (по одному на каждую активацию), получено {len(fig.axes)}"
        for i, ax in enumerate(fig.axes):
            assert ax.get_xlabel() != '' or ax.get_ylabel() != '' or ax.get_title() != '', \
                f"Subplot {i} не имеет подписей осей или заголовка"


# ===========================================================================
# Блок 1.2: Softmax и Cross-Entropy (7 баллов)
# ===========================================================================

class TestTask1_2_SoftmaxCE:
    """Блок 1.2: проверка softmax, cross_entropy_loss, cross_entropy_softmax_grad."""

    def test_1_2_softmax(self, student_module):
        """softmax возвращает корректные вероятности, числово стабилен."""
        softmax = getattr(student_module, 'softmax', None)
        assert softmax is not None, "Функция softmax не определена"

        z_test = np.array([[2.0, 1.0, 0.1], [-1.0, 2.0, 3.0]])
        out = softmax(z_test)
        assert out.shape == z_test.shape, \
            f"softmax должна сохранять форму входа, получено {out.shape}"
        assert np.allclose(out.sum(axis=1), 1.0, atol=1e-7), \
            f"Суммы по строкам должны быть 1.0, получено {out.sum(axis=1)}"
        assert (out >= 0).all() and (out <= 1).all(), \
            "Все вероятности softmax должны быть в [0, 1]"

        z_large = np.array([[1000.0, 1001.0, 999.0]])
        out_large = softmax(z_large)
        assert not np.isnan(out_large).any(), \
            "softmax должна быть числово стабильна на больших входах (нет NaN)"
        assert not np.isinf(out_large).any(), \
            "softmax должна быть числово стабильна на больших входах (нет Inf)"

    def test_1_2_cross_entropy(self, student_module):
        """cross_entropy_loss возвращает положительный скаляр."""
        softmax = getattr(student_module, 'softmax', None)
        cross_entropy_loss = getattr(student_module, 'cross_entropy_loss', None)
        assert cross_entropy_loss is not None, "Функция cross_entropy_loss не определена"
        assert softmax is not None, "Функция softmax не определена"

        z_test = np.array([[2.0, 1.0, 0.1], [-1.0, 2.0, 3.0]])
        y_true_oh = np.array([[1, 0, 0], [0, 0, 1]])
        probs = softmax(z_test)
        loss = cross_entropy_loss(probs, y_true_oh)

        assert isinstance(float(loss), float), \
            f"cross_entropy_loss должна возвращать скаляр, получено {type(loss)}"
        assert loss > 0, \
            f"cross_entropy_loss должна быть > 0 для несовершенных предсказаний, получено {loss}"

        perfect_probs = np.eye(3)[[0, 2]]
        near_zero_loss = cross_entropy_loss(perfect_probs, y_true_oh)
        assert near_zero_loss < 0.01, \
            f"Loss для идеальных предсказаний должен быть < 0.01, получено {near_zero_loss}"

    def test_1_2_grad(self, student_module):
        """cross_entropy_softmax_grad возвращает (probs - y_true) / N."""
        softmax = getattr(student_module, 'softmax', None)
        grad_fn = getattr(student_module, 'cross_entropy_softmax_grad', None)
        assert grad_fn is not None, "Функция cross_entropy_softmax_grad не определена"
        assert softmax is not None, "Функция softmax не определена"

        z_test = np.array([[2.0, 1.0, 0.1], [-1.0, 2.0, 3.0]])
        y_true_oh = np.array([[1, 0, 0], [0, 0, 1]])
        probs = softmax(z_test)
        grad = grad_fn(probs, y_true_oh)

        assert grad.shape == probs.shape, \
            f"Градиент должен иметь форму {probs.shape}, получено {grad.shape}"
        expected = (probs - y_true_oh) / len(probs)
        assert np.allclose(grad, expected, atol=1e-7), \
            "Градиент должен быть (probs - y_true_oh) / N"


# ===========================================================================
# Блок 1.3: MLP прямой проход (10 баллов)
# ===========================================================================

class TestTask1_3_MLPForward:
    """Блок 1.3: проверка класса MLP и метода forward."""

    def test_1_3_mlp_exists(self, student_module):
        """Класс MLP определён и поддерживает конструктор с нужными аргументами."""
        assert hasattr(student_module, 'MLP'), "Класс MLP не определён"
        MLP = student_module.MLP
        np.random.seed(42)
        try:
            model = MLP([10, 8, 4, 3], activation_name='ReLU')
        except Exception as e:
            pytest.fail(f"MLP([10, 8, 4, 3], activation_name='ReLU') завершился с ошибкой: {e}")
        assert model is not None, "Конструктор MLP вернул None"

    def test_1_3_mlp_attributes(self, student_module):
        """MLP имеет атрибуты weights, biases правильных форм."""
        MLP = student_module.MLP
        np.random.seed(42)
        model = MLP([10, 8, 4, 3], activation_name='ReLU')

        assert hasattr(model, 'weights'), "MLP не имеет атрибута weights"
        assert hasattr(model, 'biases'), "MLP не имеет атрибута biases"
        assert len(model.weights) == 3, \
            f"len(weights) должно быть 3, получено {len(model.weights)}"
        assert len(model.biases) == 3, \
            f"len(biases) должно быть 3, получено {len(model.biases)}"

        expected_w = [(10, 8), (8, 4), (4, 3)]
        for i, (expected, actual) in enumerate(zip(expected_w, model.weights)):
            assert actual.shape == expected, \
                f"weights[{i}] ожидалась форма {expected}, получено {actual.shape}"

        expected_b = [(1, 8), (1, 4), (1, 3)]
        for i, (expected, actual) in enumerate(zip(expected_b, model.biases)):
            assert actual.shape == expected, \
                f"biases[{i}] ожидалась форма {expected}, получено {actual.shape}"

    def test_1_3_mlp_forward(self, student_module, small_model):
        """forward возвращает вероятности правильной формы, cache заполнен."""
        model = small_model
        np.random.seed(0)
        X_mock = np.random.randn(5, 10)

        try:
            output = model.forward(X_mock)
        except Exception as e:
            pytest.fail(f"model.forward завершился с ошибкой: {e}")

        assert output.shape == (5, 3), \
            f"forward должен возвращать (5, 3), получено {output.shape}"
        assert np.allclose(output.sum(axis=1), 1.0, atol=1e-6), \
            "Выход forward должен суммироваться в 1 по каждой строке (вероятности)"
        assert (output >= 0).all() and (output <= 1).all(), \
            "Выход forward должен содержать только значения в [0, 1]"

        assert hasattr(model, 'cache'), "MLP должен иметь атрибут cache"
        required_keys = {'a0', 'z1', 'a1', 'z2', 'a2', 'z3', 'y_pred'}
        assert required_keys.issubset(model.cache.keys()), \
            f"cache должен содержать ключи {required_keys}, есть только {set(model.cache.keys())}"

        assert model.cache['a0'].shape == (5, 10), \
            f"cache['a0'] должен иметь форму (5, 10), получено {model.cache['a0'].shape}"
        assert model.cache['z1'].shape == (5, 8), \
            f"cache['z1'] должен иметь форму (5, 8), получено {model.cache['z1'].shape}"
        assert model.cache['z2'].shape == (5, 4), \
            f"cache['z2'] должен иметь форму (5, 4), получено {model.cache['z2'].shape}"
        assert model.cache['z3'].shape == (5, 3), \
            f"cache['z3'] должен иметь форму (5, 3), получено {model.cache['z3'].shape}"


# ===========================================================================
# Блок 1.4: Обратный проход (20 баллов)
# ===========================================================================

class TestTask1_4_Backward:
    """Блок 1.4: проверка MLP.backward."""

    def test_1_4_backward_shapes(self, student_module, small_model_with_backward):
        """backward возвращает градиенты правильных форм."""
        _, _, _, grads_w, grads_b = small_model_with_backward

        assert len(grads_w) == 3, \
            f"grads_w должен содержать 3 элемента, получено {len(grads_w)}"
        assert len(grads_b) == 3, \
            f"grads_b должен содержать 3 элемента, получено {len(grads_b)}"

        expected_w = [(10, 8), (8, 4), (4, 3)]
        for i, expected in enumerate(expected_w):
            assert grads_w[i].shape == expected, \
                f"grads_w[{i}] ожидалась форма {expected}, получено {grads_w[i].shape}"

        expected_b = [(1, 8), (1, 4), (1, 3)]
        for i, expected in enumerate(expected_b):
            assert grads_b[i].shape == expected, \
                f"grads_b[{i}] ожидалась форма {expected}, получено {grads_b[i].shape}"

    def test_1_4_backward_no_nan(self, student_module, small_model_with_backward):
        """Градиенты backward не содержат NaN или Inf."""
        _, _, _, grads_w, grads_b = small_model_with_backward

        for i in range(3):
            assert not np.isnan(grads_w[i]).any(), \
                f"grads_w[{i}] содержит NaN"
            assert not np.isinf(grads_w[i]).any(), \
                f"grads_w[{i}] содержит Inf"
            assert not np.isnan(grads_b[i]).any(), \
                f"grads_b[{i}] содержит NaN"
            assert not np.isinf(grads_b[i]).any(), \
                f"grads_b[{i}] содержит Inf"

    def test_1_4_gradient_check(self, student_module):
        """Проверка корректности градиентов методом конечных разностей."""
        MLP = getattr(student_module, 'MLP', None)
        softmax = getattr(student_module, 'softmax', None)
        cross_entropy_loss = getattr(student_module, 'cross_entropy_loss', None)
        if MLP is None or softmax is None or cross_entropy_loss is None:
            pytest.skip("MLP, softmax или cross_entropy_loss не определены")

        np.random.seed(42)
        model = MLP([10, 8, 4, 3], activation_name='ReLU')
        X_check = np.random.randn(3, 10)
        y_check = np.eye(3)[[0, 1, 2]]

        model.forward(X_check)
        grads_w, grads_b = model.backward(y_check)

        epsilon = 1e-5
        threshold = 1e-4

        for layer_idx in [2]:  # проверяем только выходной слой для скорости
            W = model.weights[layer_idx]
            num_grad = np.zeros_like(W)
            flat_indices = [(0, 0), (0, 1), (1, 0)]  # 3 элемента для скорости
            for idx in flat_indices:
                old_val = W[idx]
                W[idx] = old_val + epsilon
                loss_plus = cross_entropy_loss(model.forward(X_check), y_check)
                W[idx] = old_val - epsilon
                loss_minus = cross_entropy_loss(model.forward(X_check), y_check)
                W[idx] = old_val
                model.forward(X_check)
                num_grad[idx] = (loss_plus - loss_minus) / (2 * epsilon)

            anal = grads_w[layer_idx]
            for idx in flat_indices:
                rel_err = abs(anal[idx] - num_grad[idx]) / (abs(anal[idx]) + abs(num_grad[idx]) + 1e-8)
                assert rel_err < threshold, \
                    (f"Градиент weights[{layer_idx}][{idx}] не совпадает с численным: "
                     f"аналитический={anal[idx]:.6f}, численный={num_grad[idx]:.6f}, "
                     f"rel_err={rel_err:.2e} > {threshold}")


# ===========================================================================
# Блок 1.5: Оптимизаторы и обучение (10 баллов)
# ===========================================================================

class TestTask1_5_Optimizers:
    """Блок 1.5: проверка SGD, дополнительного оптимизатора и функции train."""

    def test_1_5_sgd(self, student_module):
        """SGD обновляет веса по формуле W = W - lr * dW."""
        MLP = getattr(student_module, 'MLP', None)
        SGD = getattr(student_module, 'SGD', None)
        assert SGD is not None, "Класс SGD не определён"
        assert MLP is not None, "Класс MLP не определён"

        np.random.seed(42)
        model = MLP([10, 5, 3], activation_name='ReLU')
        X_mock = np.random.randn(4, 10)
        y_oh_mock = np.eye(3)[[0, 1, 2, 0]]

        initial_w0 = model.weights[0].copy()
        optimizer = SGD(model, lr=0.01)

        model.forward(X_mock)
        grads_w, grads_b = model.backward(y_oh_mock)
        optimizer.step(grads_w, grads_b)

        assert not np.array_equal(model.weights[0], initial_w0), \
            "SGD.step() не обновил веса"
        expected = initial_w0 - 0.01 * grads_w[0]
        assert np.allclose(model.weights[0], expected, atol=1e-10), \
            "SGD.step() не соответствует формуле W = W - lr * dW"

    def test_1_5_extra_optimizer(self, student_module):
        """Дополнительный оптимизатор (MomentumSGD или Adam) определён и работает."""
        MLP = getattr(student_module, 'MLP', None)
        variant = getattr(student_module, 'variant', None)
        assert MLP is not None, "Класс MLP не определён"
        assert variant is not None, "variant не определён"

        extra = variant.get('extra_optimizer', '')
        if extra == 'Momentum':
            OptimizerClass = getattr(student_module, 'MomentumSGD', None)
            assert OptimizerClass is not None, "Класс MomentumSGD не определён"

            np.random.seed(42)
            model = MLP([10, 5, 3], activation_name='ReLU')
            X_mock = np.random.randn(4, 10)
            y_oh_mock = np.eye(3)[[0, 1, 2, 0]]

            optimizer = OptimizerClass(model, lr=0.01, beta=0.9)
            assert hasattr(optimizer, 'v_w'), "MomentumSGD должен иметь атрибут v_w"
            assert hasattr(optimizer, 'v_b'), "MomentumSGD должен иметь атрибут v_b"

            model.forward(X_mock)
            grads_w, grads_b = model.backward(y_oh_mock)
            optimizer.step(grads_w, grads_b)

            # На первом шаге: v = 0.9*0 + grad = grad
            assert np.allclose(optimizer.v_w[0], grads_w[0], atol=1e-10), \
                "После первого шага v_w[0] должен равняться grads_w[0] (v_init=0)"

        elif extra == 'Adam':
            OptimizerClass = getattr(student_module, 'Adam', None)
            assert OptimizerClass is not None, "Класс Adam не определён"

            np.random.seed(42)
            model = MLP([10, 5, 3], activation_name='ReLU')
            X_mock = np.random.randn(4, 10)
            y_oh_mock = np.eye(3)[[0, 1, 2, 0]]

            optimizer = OptimizerClass(model, lr=0.001)
            assert hasattr(optimizer, 'm_w'), "Adam должен иметь атрибут m_w"
            assert hasattr(optimizer, 'v_w'), "Adam должен иметь атрибут v_w"
            assert hasattr(optimizer, 't'), "Adam должен иметь счётчик шагов t"

            initial_w0 = model.weights[0].copy()
            model.forward(X_mock)
            grads_w, grads_b = model.backward(y_oh_mock)
            optimizer.step(grads_w, grads_b)

            assert not np.array_equal(model.weights[0], initial_w0), \
                "Adam.step() не обновил веса"
            assert optimizer.t == 1, \
                f"После первого шага t должен быть 1, получено {optimizer.t}"
        else:
            pytest.skip(f"Неизвестный extra_optimizer: '{extra}'")

    def test_1_5_train(self, student_module):
        """Функция train возвращает историю с корректной структурой."""
        MLP = getattr(student_module, 'MLP', None)
        SGD = getattr(student_module, 'SGD', None)
        train = getattr(student_module, 'train', None)
        assert train is not None, "Функция train не определена"
        assert MLP is not None, "Класс MLP не определён"
        assert SGD is not None, "Класс SGD не определён"

        np.random.seed(42)
        N_mock, D, C = 32, 10, 3
        X_tr = np.random.randn(N_mock, D)
        y_tr = np.random.randint(0, C, N_mock)
        y_tr_oh = np.eye(C)[y_tr]
        X_v = np.random.randn(8, D)
        y_v = np.random.randint(0, C, 8)
        y_v_oh = np.eye(C)[y_v]

        model = MLP([D, 8, 4, C], activation_name='ReLU')
        optimizer = SGD(model, lr=0.01)

        try:
            history = train(model, optimizer, X_tr, y_tr_oh, y_tr,
                            X_v, y_v_oh, y_v, epochs=3, batch_size=8, verbose=False)
        except Exception as e:
            pytest.fail(f"train() завершился с ошибкой: {e}")

        assert isinstance(history, dict), \
            f"train должна возвращать dict, получено {type(history)}"
        required_keys = {'train_loss', 'val_loss', 'train_acc', 'val_acc'}
        assert required_keys == set(history.keys()), \
            f"history должен содержать ключи {required_keys}, получено {set(history.keys())}"
        assert len(history['train_loss']) == 3, \
            f"train_loss должен содержать 3 записи (по одной на эпоху), получено {len(history['train_loss'])}"
        assert all(l >= 0 for l in history['train_loss']), \
            "Все значения train_loss должны быть >= 0"
        assert all(0 <= a <= 1 for a in history['train_acc']), \
            "Все значения train_acc должны быть в [0, 1]"
        assert all(0 <= a <= 1 for a in history['val_acc']), \
            "Все значения val_acc должны быть в [0, 1]"


# ===========================================================================
# Блок 2.1: Обучение модели (15 баллов)
# ===========================================================================

class TestTask2_1_Training:
    """Блок 2.1: кривые обучения, история и финальная точность."""

    def test_2_1_history_sgd(self, student_module):
        """history_sgd определён и содержит все ключи."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("history_sgd создаётся только при TESTING=False")
        h = getattr(student_module, 'history_sgd', None)
        assert h is not None, "Переменная history_sgd не определена или равна None"
        for key in ['train_loss', 'val_loss', 'train_acc', 'val_acc']:
            assert key in h, f"history_sgd не содержит ключ '{key}'"
        assert len(h['train_loss']) > 0, "history_sgd['train_loss'] пуст"
        assert all(l >= 0 for l in h['train_loss']), \
            "Все значения history_sgd['train_loss'] должны быть >= 0"
        assert all(0 <= a <= 1 for a in h['val_acc']), \
            "Все значения history_sgd['val_acc'] должны быть в [0, 1]"

    def test_2_1_history_extra(self, student_module):
        """history_extra определён и содержит все ключи."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("history_extra создаётся только при TESTING=False")
        h = getattr(student_module, 'history_extra', None)
        assert h is not None, "Переменная history_extra не определена или равна None"
        for key in ['train_loss', 'val_loss', 'train_acc', 'val_acc']:
            assert key in h, f"history_extra не содержит ключ '{key}'"
        assert len(h['train_loss']) > 0, "history_extra['train_loss'] пуст"
        h_sgd = getattr(student_module, 'history_sgd', None)
        if h_sgd is not None:
            assert len(h['train_loss']) == len(h_sgd['train_loss']), \
                "history_extra и history_sgd должны иметь одинаковое число эпох"

    def test_2_1_fig_training_curves(self, student_module):
        """fig_training_curves — Figure с 2 subplots."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("fig_training_curves создаётся только при TESTING=False")
        import matplotlib
        fig = getattr(student_module, 'fig_training_curves', None)
        assert fig is not None, "Переменная fig_training_curves не определена или равна None"
        assert isinstance(fig, matplotlib.figure.Figure), \
            f"fig_training_curves должна быть matplotlib.figure.Figure, получено {type(fig)}"
        assert len(fig.axes) >= 2, \
            f"fig_training_curves должна иметь минимум 2 subplots, получено {len(fig.axes)}"

    def test_2_1_final_test_acc(self, student_module):
        """final_test_acc определён и является корректным числом в [0, 1]."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("final_test_acc создаётся только при TESTING=False")
        acc = getattr(student_module, 'final_test_acc', None)
        assert acc is not None, "Переменная final_test_acc не определена или равна None"
        assert isinstance(float(acc), float), \
            f"final_test_acc должна быть числом, получено {type(acc)}"
        assert 0 < float(acc) <= 1.0, \
            f"final_test_acc должна быть в (0, 1], получено {acc}"


# ===========================================================================
# Блок 2.2: Сравнение активаций (10 баллов)
# ===========================================================================

class TestTask2_2_ActivationComparison:
    """Блок 2.2: сравнение функций активации."""

    def test_2_2_activation_comparison_results(self, student_module):
        """activation_comparison_results содержит ключи act_1/act_2/act_3 со значениями в [0, 1]."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("activation_comparison_results создаётся только при TESTING=False")
        res = getattr(student_module, 'activation_comparison_results', None)
        assert res is not None, \
            "Переменная activation_comparison_results не определена или равна None"
        assert isinstance(res, dict), \
            f"activation_comparison_results должна быть dict, получено {type(res)}"
        assert len(res) == 3, \
            f"activation_comparison_results должна содержать 3 ключа, получено {len(res)}"
        for name, acc in res.items():
            assert 0 <= float(acc) <= 1, \
                f"Значение accuracy для '{name}' должно быть в [0, 1], получено {acc}"

    def test_2_2_fig_activation_comparison(self, student_module):
        """fig_activation_comparison — корректная matplotlib Figure."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("fig_activation_comparison создаётся только при TESTING=False")
        import matplotlib
        fig = getattr(student_module, 'fig_activation_comparison', None)
        assert fig is not None, \
            "Переменная fig_activation_comparison не определена или равна None"
        assert isinstance(fig, matplotlib.figure.Figure), \
            f"fig_activation_comparison должна быть matplotlib.figure.Figure, получено {type(fig)}"

    def test_2_2_activation_analysis(self, student_module):
        """activation_analysis — непустая строка длиной >= 50 символов."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("activation_analysis создаётся только при TESTING=False")
        text = getattr(student_module, 'activation_analysis', None)
        assert text is not None, "Переменная activation_analysis не определена"
        assert isinstance(text, str), \
            f"activation_analysis должна быть строкой, получено {type(text)}"
        assert len(text.strip()) >= 50, \
            f"activation_analysis слишком короткая ({len(text.strip())} символов), нужно >= 50"


# ===========================================================================
# Блок 2.3: Анализ ошибок (10 баллов)
# ===========================================================================

class TestTask2_3_ErrorAnalysis:
    """Блок 2.3: матрица ошибок и текстовый анализ."""

    def test_2_3_fig_confusion_matrix(self, student_module):
        """fig_confusion_matrix — корректная matplotlib Figure."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("fig_confusion_matrix создаётся только при TESTING=False")
        import matplotlib
        fig = getattr(student_module, 'fig_confusion_matrix', None)
        assert fig is not None, \
            "Переменная fig_confusion_matrix не определена или равна None"
        assert isinstance(fig, matplotlib.figure.Figure), \
            f"fig_confusion_matrix должна быть matplotlib.figure.Figure, получено {type(fig)}"
        assert len(fig.axes) >= 1, \
            "fig_confusion_matrix должна содержать хотя бы один subplot"
        ax = fig.axes[0]
        assert ax.get_xlabel() != '' or ax.get_ylabel() != '', \
            "Оси матрицы ошибок должны быть подписаны"

    def test_2_3_error_analysis(self, student_module):
        """error_analysis — непустая строка длиной >= 50 символов."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("error_analysis создаётся только при TESTING=False")
        text = getattr(student_module, 'error_analysis', None)
        assert text is not None, "Переменная error_analysis не определена"
        assert isinstance(text, str), \
            f"error_analysis должна быть строкой, получено {type(text)}"
        assert len(text.strip()) >= 50, \
            f"error_analysis слишком короткая ({len(text.strip())} символов), нужно >= 50"


# ===========================================================================
# Блок 2.4: Сравнение с LogReg (5 баллов)
# ===========================================================================

class TestTask2_4_Comparison:
    """Блок 2.4: сравнение MLP с LogisticRegression."""

    def test_2_4_comparison_table(self, student_module):
        """comparison_table — непустая строка длиной >= 50 символов."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("comparison_table создаётся только при TESTING=False")
        text = getattr(student_module, 'comparison_table', None)
        assert text is not None, "Переменная comparison_table не определена"
        assert isinstance(text, str), \
            f"comparison_table должна быть строкой, получено {type(text)}"
        assert len(text.strip()) >= 50, \
            f"comparison_table слишком короткая ({len(text.strip())} символов), нужно >= 50"


# ===========================================================================
# Блок 2.5: Рефлексия (5 баллов)
# ===========================================================================

class TestTask2_5_Reflection:
    """Блок 2.5: рефлексия студента."""

    def test_2_5_reflection(self, student_module):
        """reflection — непустая строка длиной >= 50 символов."""
        testing = getattr(student_module, 'TESTING', True)
        if testing:
            pytest.skip("reflection создаётся только при TESTING=False")
        text = getattr(student_module, 'reflection', None)
        assert text is not None, "Переменная reflection не определена"
        assert isinstance(text, str), \
            f"reflection должна быть строкой, получено {type(text)}"
        assert len(text.strip()) >= 50, \
            f"reflection слишком короткая ({len(text.strip())} символов), нужно >= 50"


# ===========================================================================
# Бонус A: Numerical gradient check (+10 баллов)
# ===========================================================================

class TestBonusA:
    """[Бонус A] Numerical gradient check."""

    def test_bonus_a_gradient_check_passed(self, student_module):
        """[Бонус A] gradient_check_passed определён и равен True."""
        if not hasattr(student_module, 'gradient_check_passed') \
                or student_module.gradient_check_passed is None:
            pytest.skip("Бонус A не выполнен (gradient_check_passed не определён или None)")
        val = student_module.gradient_check_passed
        assert isinstance(val, bool), \
            f"gradient_check_passed должна быть bool, получено {type(val)}"
        assert val is True, \
            "gradient_check_passed равен False — проверьте обратный проход"


# ===========================================================================
# Бонус B: Инициализация весов (+20 баллов)
# ===========================================================================

class TestBonusB:
    """[Бонус B] Инициализация весов Xavier и He."""

    def test_bonus_b_fig_initialization(self, student_module):
        """[Бонус B] fig_initialization — Figure, Xavier/He инициализация работает."""
        if not hasattr(student_module, 'fig_initialization') \
                or student_module.fig_initialization is None:
            pytest.skip("Бонус B не выполнен (fig_initialization не определён или None)")
        import matplotlib
        fig = student_module.fig_initialization
        assert isinstance(fig, matplotlib.figure.Figure), \
            f"fig_initialization должна быть matplotlib.figure.Figure, получено {type(fig)}"

        MLP = getattr(student_module, 'MLP', None)
        assert MLP is not None, "Класс MLP не определён"
        for init_name in ['xavier', 'he']:
            try:
                m = MLP([10, 8, 4, 3], activation_name='ReLU', init=init_name)
            except TypeError:
                pytest.skip(f"MLP не поддерживает параметр init='{init_name}' — Бонус B не реализован")
            except Exception as e:
                pytest.fail(f"MLP(init='{init_name}') завершился с ошибкой: {e}")

        m_xavier = MLP([10, 8, 4, 3], activation_name='ReLU', init='xavier')
        n_in, n_out = 10, 8
        expected_std = np.sqrt(2 / (n_in + n_out))
        actual_std = np.std(m_xavier.weights[0])
        assert np.isclose(actual_std, expected_std, rtol=0.3), \
            (f"Xavier init: std весов первого слоя ожидалось ≈{expected_std:.4f}, "
             f"получено {actual_std:.4f} (допуск rtol=0.3)")

    def test_bonus_b_init_analysis(self, student_module):
        """[Бонус B] init_analysis — непустая строка длиной >= 50 символов."""
        if not hasattr(student_module, 'fig_initialization') \
                or student_module.fig_initialization is None:
            pytest.skip("Бонус B не выполнен (fig_initialization не определён или None)")
        text = getattr(student_module, 'init_analysis', None)
        assert text is not None, "Переменная init_analysis не определена"
        assert isinstance(text, str), \
            f"init_analysis должна быть строкой, получено {type(text)}"
        assert len(text.strip()) >= 50, \
            f"init_analysis слишком короткая ({len(text.strip())} символов), нужно >= 50"
