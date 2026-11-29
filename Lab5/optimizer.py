"""
Генетический алгоритм с критерием Метрополиса, вариант № 2.
Автор: Петрова Мария Валерьевна.

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         — np.ndarray shape (2,) — найденная точка (обязательно)
    f         — float — значение f(x) (обязательно)
    nfe       — int — число вычислений f (обязательно)
    history   — list[float] — лучшее значение после каждого вычисления f (для графика сходимости)
    switches  — list[(int, str)] — моменты переключения методов: (nfe, "название этапа")
    snapshots — list[(int, str, np.ndarray)] — положения популяции/роя: (nfe, подпись, точки (n, 2))

Правила:
  * все компоненты гибрида — собственная реализация; scipy.optimize и другие готовые оптимизаторы запрещены;
  * не импортируйте functions.py и не используйте известный минимум: метод знает только f и bounds;
  * никакой печати и рисования внутри optimize (это искажает время);
  * все случайные числа — только из rng = np.random.default_rng(seed);
  * не превышать max_nfe: на битве лишнее вычисление прерывает запуск (запуск — неуспешный);
  * параметры метода задаются значениями по умолчанию ниже и на защите не меняются.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
# Основные параметры алгоритмов
DEFAULTS = dict(
    pop_size=40,
    crossover_prob=0.8,
    mutation_prob=0.3,
    mutation_scale=0.1,
    temperature=0.1,
    cooling=1e-8,
    mode="hybrid",
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self.trajectory = []  # Координаты лучших найденных точек

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
            self.trajectory.append(x.copy())
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots, "trajectory": self.trajectory}


# Критерий Метрополиса: лучшее решение принимаем всегда,
# худшее — с вероятностью, зависящей от температуры.
def accept_solution(old_value, new_value, temperature, rng):
    difference = new_value - old_value
    if difference <= 0:
        return True
    if temperature <= 0:
        return False
    return rng.random() < np.exp(-difference / temperature)


# Из трёх случайных особей выбираем лучшую.
def tournament_selection(values, rng):
    indices = rng.integers(0, len(values), size=3)
    best_index = indices[0]
    for index in indices:
        if values[index] < values[best_index]:
            best_index = index
    return best_index


# Арифметическое скрещивание двух родителей.
def crossover(parent1, parent2, rng):
    alpha = rng.random(2)
    return alpha * parent1 + (1 - alpha) * parent2


# Мутация: случайно изменяем отдельные координаты.
def mutation(child, mutation_prob, step, rng):
    child = child.copy()
    for i in range(len(child)):
        if rng.random() < mutation_prob:
            child[i] += rng.normal(0, step[i])
    return child


# Обычный ГА или гибрид ГА + SA в зависимости от режима.
def genetic_algorithm(B, rng, params, hybrid=False):
    pop_size = min(params["pop_size"], B.left)
    if pop_size <= 0:
        return

    if hybrid:
        B.stage("ГА + критерий Метрополиса")
    else:
        B.stage("Генетический алгоритм")

    # Создаём и оцениваем начальную популяцию.
    population = rng.uniform(B.lo, B.hi, size=(pop_size, 2))
    values = np.zeros(pop_size)
    for i in range(pop_size):
        values[i] = B.eval(population[i])
    B.snap("Начальная популяция", population)

    # Температура зависит от разброса значений функции.
    initial_temperature = max(np.std(values), 1e-12)
    initial_temperature *= params["temperature"]
    search_range = B.hi - B.lo
    first_snapshot = False
    second_snapshot = False

    while B.left > 0:
        # Чем больше вычислений сделано, тем меньше температура и шаг.
        progress = B.nfe / B.max_nfe
        temperature = initial_temperature * params["cooling"] ** progress
        step = search_range * params["mutation_scale"] * 0.0001 ** progress

        index1 = tournament_selection(values, rng)
        index2 = tournament_selection(values, rng)
        parent1 = population[index1]
        parent2 = population[index2]

        if rng.random() < params["crossover_prob"]:
            child = crossover(parent1, parent2, rng)
        else:
            child = parent1.copy()

        child = mutation(child, params["mutation_prob"], step, rng)
        child = B.clip(child)
        child_value = B.eval(child)

        # В гибриде заменяем родителя по критерию Метрополиса.
        # В обычном ГА принимаем только не худшего потомка.
        if hybrid:
            accepted = accept_solution(values[index1], child_value,
                                       temperature, rng)
        else:
            accepted = child_value <= values[index1]

        if accepted:
            population[index1] = child
            values[index1] = child_value

        # Сохраняем состояния популяции для графика.
        if 3 * B.nfe >= B.max_nfe and not first_snapshot:
            B.snap("Первая треть поиска", population)
            first_snapshot = True
        if 3 * B.nfe >= 2 * B.max_nfe and not second_snapshot:
            B.snap("Вторая треть поиска", population)
            second_snapshot = True

    B.snap("Конечная популяция", population)


# Отдельная имитация отжига для сравнения с гибридом.
def simulated_annealing(B, rng, params):
    if B.left <= 0:
        return
    B.stage("Имитация отжига")

    current = rng.uniform(B.lo, B.hi)
    current_value = B.eval(current)
    best_value = current_value
    best_point = current.copy()
    sample_values = [current_value]

    # Несколько случайных проб для оценки начальной температуры.
    # Эти вычисления тоже входят в общий бюджет.
    for i in range(min(params["pop_size"] - 1, B.left)):
        point = rng.uniform(B.lo, B.hi)
        value = B.eval(point)
        sample_values.append(value)
        if value < best_value:
            best_value = value
            best_point = point.copy()

    current = best_point
    current_value = best_value
    initial_temperature = max(np.std(sample_values), 1e-12)
    initial_temperature *= params["temperature"]
    search_range = B.hi - B.lo
    B.snap("Начальная точка", [current])
    first_snapshot = False
    second_snapshot = False

    while B.left > 0:
        progress = B.nfe / B.max_nfe
        temperature = initial_temperature * params["cooling"] ** progress
        step = search_range * params["mutation_scale"] * 0.0001 ** progress
        new_point = B.clip(current + rng.normal(0, step))
        new_value = B.eval(new_point)

        if accept_solution(current_value, new_value, temperature, rng):
            current = new_point
            current_value = new_value

        if 3 * B.nfe >= B.max_nfe and not first_snapshot:
            B.snap("Первая треть поиска", [current])
            first_snapshot = True
        if 3 * B.nfe >= 2 * B.max_nfe and not second_snapshot:
            B.snap("Вторая треть поиска", [current])
            second_snapshot = True

    B.snap("Конечная точка", [current])


# Единая функция запуска из шаблона преподавателя.
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)

    if p["mode"] == "ga":
        genetic_algorithm(B, rng, p)
    elif p["mode"] == "sa":
        simulated_annealing(B, rng, p)
    elif p["mode"] == "hybrid":
        genetic_algorithm(B, rng, p, hybrid=True)
    else:
        raise ValueError("Неизвестный режим оптимизации")

    return B.result()
