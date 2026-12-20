import subprocess
import builtins
import os
import time
import sys
import types


class DummyIPython:
    def system(self, cmd):
        """Эмуляция !<shell command> с логированием"""
        print(f"[conftest] Выполняем shell-команду: !{cmd}")
        return subprocess.run(cmd, shell=True, check=True).returncode

    def magic(self, cmd):
        """Эмуляция %<magic command> с логированием"""
        print(f"[conftest] Вызов магии: %{cmd}")
        parts = cmd.strip().split(maxsplit=1)
        name = parts[0] if parts else ""
        arg = parts[1] if len(parts) > 1 else ""

        if name == "pwd":
            cwd = os.getcwd()
            print(cwd)
            return cwd

        if name == "cd":
            os.chdir(arg)
            return

        if name == "ls":
            print("\n".join(os.listdir(arg or ".")))
            return

        if name in {"who", "whos"}:
            print("[conftest] Магия %who/%whos проигнорирована")
            return

        if name == "time":
            start = time.time()
            try:
                exec(arg, globals(), locals())
            except Exception as e:
                print(f"[conftest] Ошибка при %time: {e}")
            print(f"[conftest] Время выполнения: {time.time() - start:.4f} сек")
            return

        if name == "timeit":
            N = 5
            times = []
            for _ in range(N):
                start = time.time()
                try:
                    exec(arg, globals(), locals())
                except Exception as e:
                    print(f"[conftest] Ошибка при %timeit: {e}")
                times.append(time.time() - start)
            print(f"[conftest] Среднее время выполнения: {sum(times)/N:.6f} сек")
            return

        if name == "matplotlib":
            print("[conftest] Игнорируем %matplotlib (визуализация отключена)")
            return

        if name == "reset":
            print("[conftest] Игнорируем %reset (сброс переменных отключён)")
            return

        print(f"[conftest] Неизвестная магия: %{cmd} (игнорируем)")

    def run_line_magic(self, name, arg):
        """Эмуляция line-магий (например, %matplotlib inline) с логированием

        Этот метод нужен, потому что nbconvert при конвертации ноутбука в Python
        генерирует код вида: get_ipython().run_line_magic('matplotlib', 'inline')
        вместо прямого вызова magic(). Метод просто перенаправляет вызов в magic().
        """
        # Объединяем имя и аргумент для передачи в метод magic
        cmd = f"{name} {arg}" if arg else name
        return self.magic(cmd)

    def run_cell_magic(self, name, line, cell):
        """Эмуляция cell-магий с логированием"""
        print(f"[conftest] Вызов cell-магии %%{name} с аргументом: {line}")

        if name == "bash":
            print("[conftest] Исполняем %%bash как shell-скрипт")
            return subprocess.run(cell, shell=True, check=True).returncode

        if name == "time":
            import inspect
            # Получаем frame вызывающего кода (exercises.py)
            caller_frame = inspect.currentframe().f_back
            start = time.time()
            try:
                # Выполняем в глобальном namespace вызывающего модуля
                exec(cell, caller_frame.f_globals)
            except Exception as e:
                print(f"[conftest] Ошибка при %%time: {e}")
            elapsed = time.time() - start
            print(f"[conftest] CPU times: user {elapsed:.2f} s")
            return

        if name == "timeit":
            import inspect
            # Получаем frame вызывающего кода (exercises.py)
            caller_frame = inspect.currentframe().f_back
            N = 5
            times = []
            for _ in range(N):
                start = time.time()
                try:
                    # Выполняем в глобальном namespace вызывающего модуля
                    exec(cell, caller_frame.f_globals)
                except Exception as e:
                    print(f"[conftest] Ошибка при %%timeit: {e}")
                times.append(time.time() - start)
            avg_time = sum(times) / N
            std_dev = (max(times) - min(times)) / 2
            print(f"[conftest] {avg_time*1000:.2f} ms ± {std_dev*1000:.2f} ms per loop (mean ± std. dev. of {N} runs)")
            return

        print(f"[conftest] Неизвестная cell-магия %%{name} (игнорируем)")

def get_ipython():
    return DummyIPython()

def fake_input(prompt=""):
    """Эмуляция функции input()"""
    print(f"[conftest] Вызван input с подсказкой: {prompt!r}")
    return "test_value"

def fake_display(*args, **kwargs):
    """Эмуляция функции display()"""
    print("[conftest] Вызов display():")
    for obj in args:
        print(obj)
    return args[0] if args else None


builtins.input = fake_input
builtins.display = fake_display
fake_mod = types.ModuleType("IPython.display")
fake_mod.display = fake_display
sys.modules["IPython.display"] = fake_mod

builtins.get_ipython = get_ipython


# ============================================================================
# СИСТЕМА ПОДСЧЁТА БАЛЛОВ ДЛЯ ЛАБОРАТОРНОЙ РАБОТЫ №5
# ============================================================================

import importlib.util
import pytest

TEST_POINTS = {
    # Блок 0: Настройка и загрузка данных (0 баллов)
    'test_0_1_student_id': 0,
    'test_0_2_variant_defined': 0,
    'test_0_3_data_loaded': 0,
    'test_0_3_data_shapes': 0,
    'test_0_3_data_normalized': 0,
    'test_0_4_one_hot_encoding': 0,

    # Блок 1.1: Функции активации (8 баллов)
    'test_1_1_sigmoid': 1,
    'test_1_1_relu': 1,
    'test_1_1_tanh': 1,
    'test_1_1_leaky_relu': 1,
    'test_1_1_elu': 1,
    'test_1_1_fig_activations': 3,

    # Блок 1.2: Softmax и Cross-Entropy (7 баллов)
    'test_1_2_softmax': 2,
    'test_1_2_cross_entropy': 2,
    'test_1_2_grad': 3,

    # Блок 1.3: MLP прямой проход (10 баллов)
    'test_1_3_mlp_exists': 2,
    'test_1_3_mlp_attributes': 3,
    'test_1_3_mlp_forward': 5,

    # Блок 1.4: Обратный проход (20 баллов)
    'test_1_4_backward_shapes': 7,
    'test_1_4_backward_no_nan': 3,
    'test_1_4_gradient_check': 10,

    # Блок 1.5: Оптимизаторы и обучение (10 баллов)
    'test_1_5_sgd': 2,
    'test_1_5_extra_optimizer': 4,
    'test_1_5_train': 4,

    # Блок 2.1: Обучение модели (15 баллов)
    'test_2_1_history_sgd': 4,
    'test_2_1_history_extra': 4,
    'test_2_1_fig_training_curves': 4,
    'test_2_1_final_test_acc': 3,

    # Блок 2.2: Сравнение активаций (10 баллов)
    'test_2_2_activation_comparison_results': 4,
    'test_2_2_fig_activation_comparison': 3,
    'test_2_2_activation_analysis': 3,

    # Блок 2.3: Анализ ошибок (10 баллов)
    'test_2_3_fig_confusion_matrix': 7,
    'test_2_3_error_analysis': 3,

    # Блок 2.4: Сравнение с LogReg (5 баллов)
    'test_2_4_comparison_table': 5,

    # Блок 2.5: Рефлексия (5 баллов)
    'test_2_5_reflection': 5,

    # Бонус A: Numerical gradient check (+10 баллов)
    'test_bonus_a_gradient_check_passed': 10,

    # Бонус B: Инициализация весов (+20 баллов)
    'test_bonus_b_fig_initialization': 10,
    'test_bonus_b_init_analysis': 10,
}

# Группировка тестов по блокам для отчёта
TEST_BLOCKS = {
    'Блок 0: Настройка и загрузка данных (0 баллов)': [
        'test_0_1_student_id',
        'test_0_2_variant_defined',
        'test_0_3_data_loaded',
        'test_0_3_data_shapes',
        'test_0_3_data_normalized',
        'test_0_4_one_hot_encoding',
    ],
    'Блок 1.1: Функции активации (8 баллов)': [
        'test_1_1_sigmoid',
        'test_1_1_relu',
        'test_1_1_tanh',
        'test_1_1_leaky_relu',
        'test_1_1_elu',
        'test_1_1_fig_activations',
    ],
    'Блок 1.2: Softmax и Cross-Entropy (7 баллов)': [
        'test_1_2_softmax',
        'test_1_2_cross_entropy',
        'test_1_2_grad',
    ],
    'Блок 1.3: MLP прямой проход (10 баллов)': [
        'test_1_3_mlp_exists',
        'test_1_3_mlp_attributes',
        'test_1_3_mlp_forward',
    ],
    'Блок 1.4: Обратный проход (20 баллов)': [
        'test_1_4_backward_shapes',
        'test_1_4_backward_no_nan',
        'test_1_4_gradient_check',
    ],
    'Блок 1.5: Оптимизаторы и обучение (10 баллов)': [
        'test_1_5_sgd',
        'test_1_5_extra_optimizer',
        'test_1_5_train',
    ],
    'Блок 2.1: Обучение модели (15 баллов)': [
        'test_2_1_history_sgd',
        'test_2_1_history_extra',
        'test_2_1_fig_training_curves',
        'test_2_1_final_test_acc',
    ],
    'Блок 2.2: Сравнение активаций (10 баллов)': [
        'test_2_2_activation_comparison_results',
        'test_2_2_fig_activation_comparison',
        'test_2_2_activation_analysis',
    ],
    'Блок 2.3: Анализ ошибок (10 баллов)': [
        'test_2_3_fig_confusion_matrix',
        'test_2_3_error_analysis',
    ],
    'Блок 2.4: Сравнение с LogReg (5 баллов)': [
        'test_2_4_comparison_table',
    ],
    'Блок 2.5: Рефлексия (5 баллов)': [
        'test_2_5_reflection',
    ],
    'Бонус A: Numerical gradient check (+10 баллов)': [
        'test_bonus_a_gradient_check_passed',
    ],
    'Бонус B: Инициализация весов (+20 баллов)': [
        'test_bonus_b_fig_initialization',
        'test_bonus_b_init_analysis',
    ],
}

# Список датасетов (порядок совпадает с ноутбуком)
DATASETS = [
    ('MNIST',          'Рукописные цифры 0-9 (28x28)'),
    ('Fashion-MNIST',  'Предметы одежды (28x28)'),
    ('KMNIST',         'Японские иероглифы Kuzushiji (28x28)'),
    ('USPS',           'Почтовые цифры USPS (16x16)'),
    ('EMNIST-Letters', 'Рукописные буквы (28x28)'),
]

# Архитектуры скрытых слоёв (h1, h2)
ARCHITECTURES = [
    (256, 128),
    (128, 64),
    (200, 100),
    (128, 128),
]

# Глобальное хранилище результатов тестов
test_results = {}


@pytest.fixture(scope='session')
def student_module():
    """Импортирует exercises.py один раз на всю сессию тестирования."""
    return import_student_notebook()

# Кэш для импортированного модуля студента (избегаем повторного выполнения)
_cached_student_module = None


def import_student_notebook(notebook_path='exercises.py'):
    """Импортирует студенческий ноутбук как модуль (с кэшированием)"""
    global _cached_student_module
    if _cached_student_module is not None:
        return _cached_student_module

    # Если tests.py уже импортировал exercises, переиспользуем этот модуль
    # и не выполняем код ноутбука повторно.
    if 'exercises' in sys.modules:
        _cached_student_module = sys.modules['exercises']
        return _cached_student_module

    spec = importlib.util.spec_from_file_location("student_notebook", notebook_path)
    student = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(student)
    _cached_student_module = student
    return student


def pytest_runtest_makereport(item, call):
    """Hook для сохранения результатов каждого теста"""
    if call.when == 'call':
        test_name = item.name
        if test_name in TEST_POINTS:
            # Проверяем, был ли тест пропущен через pytest.skip() внутри тела теста
            is_skipped = False
            if call.excinfo is not None:
                try:
                    from _pytest.outcomes import Skipped
                    is_skipped = issubclass(call.excinfo.type, Skipped)
                except Exception:
                    pass
            test_results[test_name] = {
                'passed': call.excinfo is None,
                'skipped': is_skipped,
                'points': TEST_POINTS[test_name]
            }
    elif call.when == 'setup' and call.excinfo is not None:
        # Тест был пропущен на этапе setup (через @pytest.mark.skipif)
        test_name = item.name
        if test_name in TEST_POINTS:
            test_results[test_name] = {
                'passed': False,
                'skipped': True,
                'points': TEST_POINTS[test_name]
            }


def pytest_sessionfinish(session, exitstatus):
    """Hook для вывода итогового отчёта после всех тестов"""
    print("\n")
    print("=" * 80)
    print("        ИТОГОВЫЙ ОТЧЁТ ПО ЛАБОРАТОРНОЙ РАБОТЕ №5")
    print("           Нейронные сети с нуля (MLP на NumPy)")
    print("=" * 80)

    # Попробуем получить информацию о студенте из уже загруженного модуля
    # Сначала пытаемся использовать кэш из tests.py, чтобы избежать повторной загрузки
    try:
        # Импортируем tests.py чтобы получить доступ к его кэшу
        import sys
        if 'tests' in sys.modules:
            tests_module = sys.modules['tests']
            student = getattr(tests_module, '_student_module', None)
            if student is None:
                # Если модуль еще не загружен в tests.py, пробуем загрузить сами
                student = import_student_notebook()
        else:
            student = import_student_notebook()

        student_id = getattr(student, 'Student_ID', None)
        if student_id is not None:
            sid = student_id - 1
            dataset_id = sid % len(DATASETS)
            arch_id = (sid // len(DATASETS)) % len(ARCHITECTURES)
            dataset_name, dataset_desc = DATASETS[dataset_id]
            h1, h2 = ARCHITECTURES[arch_id]

            print(f"\n  Студент № {student_id}")
            print(f"  Датасет: {dataset_name} — {dataset_desc}")
            print(f"  Архитектура скрытых слоёв: {h1} -> {h2}")
            print(f"  TASKID is {dataset_id + 1}")
        else:
            print("\n  (Student_ID не указан)")
    except Exception:
        # Подавляем вывод ошибки - она уже была показана при выполнении тестов
        print("\n  (Информация о студенте недоступна - см. ошибки тестов выше)")

    print("\n" + "-" * 80)
    print("  РЕЗУЛЬТАТЫ ПО ЗАДАНИЯМ:")
    print("-" * 80)

    total_earned = 0
    total_possible = 0
    bonus_earned = 0
    bonus_possible = 0
    total_skipped_points = 0
    bonus_skipped_points = 0

    for block_name, tests in TEST_BLOCKS.items():
        block_earned = 0
        block_possible = 0
        block_skipped = 0
        is_bonus = 'Бонус' in block_name

        for test_name in tests:
            points = TEST_POINTS.get(test_name, 0)
            result = test_results.get(test_name, {'passed': False, 'skipped': False})

            # Накапливаем возможные баллы для блока
            block_possible += points

            if is_bonus:
                bonus_possible += points

            if result['passed']:
                block_earned += points
                if is_bonus:
                    bonus_earned += points
            elif result['skipped']:
                block_skipped += points
                if is_bonus:
                    bonus_skipped_points += points
                else:
                    total_skipped_points += points

        if not is_bonus:
            total_earned += block_earned
            total_possible += block_possible
            status = "✓ OK" if block_earned == block_possible else "~ ЧАСТИЧНО" if block_earned > 0 else "✗ НЕ ВЫПОЛНЕНО"
            if block_skipped > 0:
                status = f"⊘ ПРОПУЩЕНО ({block_skipped} балл.)"
            print(f"  {block_name:55} {block_earned:3}/{block_possible:3}  [{status}]")
        else:
            status = "✓ OK" if block_earned == block_possible else "~ ЧАСТИЧНО" if block_earned > 0 else "✗ НЕ ВЫПОЛНЕНО"
            if block_skipped > 0:
                status = f"⊘ ПРОПУЩЕНО ({block_skipped} балл.)"
            print(f"  {block_name:55} +{block_earned:2}/{block_possible:2}  [{status}]")

    print("-" * 80)
    print(f"\n  АВТОМАТИЧЕСКИ ПРОВЕРЯЕМЫЕ:")
    print(f"    Основные:  {total_earned}/{total_possible} баллов")
    print(f"    Бонусные:  +{bonus_earned}/{bonus_possible} баллов")

    # Информация о пропущенных тестах (Блок 3 и бонусы — требуют полного запуска ноутбука)
    if total_skipped_points > 0 or bonus_skipped_points > 0:
        print(f"\n  ⚠️  ВНИМАНИЕ: Часть тестов пропущена (ноутбук не выполнен полностью):")
        if total_skipped_points > 0:
            print(f"      Основные тесты:  {total_skipped_points} баллов пропущено")
        if bonus_skipped_points > 0:
            print(f"      Бонусные тесты:  +{bonus_skipped_points} баллов пропущено")
        print(f"\n  📝 Пропущенные тесты (Блок 3) будут проверены преподавателем вручную")
        print(f"      на основе результатов обучения в вашем ноутбуке.")
        print(f"\n  💡 Чтобы проверить корректность решения локально, выполните ноутбук")
        print(f"      полностью (Kernel → Restart & Run All) и запустите тесты снова.")

    print(f"\n  {'='*50}")
    print(f"  ИТОГО: {total_earned + bonus_earned} баллов из {total_possible} (+{bonus_possible} бонус)")
    print(f"  ПРЕДВАРИТЕЛЬНАЯ ОЦЕНКА В ЖУРНАЛ: {(total_earned + bonus_earned) / 10:.1f}")
    print(f"  {'='*50}")
    print("=" * 80)
