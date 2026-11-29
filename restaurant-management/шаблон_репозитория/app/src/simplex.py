import numpy as np

from models import get_dishes, recipe_matrix, scenario_demand


# Симплекс-метод для задачи максимизации
# при ограничениях Ax <= b, x >= 0, b >= 0
def simplex(c, A, b, eps=1e-9, max_iter=10000):
    c = np.array(c, dtype=float)
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    if A.ndim != 2:
        raise ValueError("Матрица A должна быть двумерной")

    m, n = A.shape

    if n == 0 or m == 0:
        raise ValueError("Пустая задача")

    if len(c) != n or len(b) != m:
        raise ValueError("Размеры данных не совпадают")

    if not (
        np.all(np.isfinite(c))
        and np.all(np.isfinite(A))
        and np.all(np.isfinite(b))
    ):
        raise ValueError("Все значения должны быть конечными")

    if np.any(b < -eps):
        raise ValueError(
            "Метод требует неотрицательную правую часть"
        )

    b = np.maximum(b, 0)

    # Создаём симплекс-таблицу
    table = np.zeros((m + 1, n + m + 1))

    table[:m, :n] = A

    # Добавляем дополнительные переменные
    table[:m, n:n + m] = np.eye(m)

    table[:m, -1] = b

    # Строка целевой функции
    table[-1, :n] = -c

    # Начальный базис состоит из дополнительных переменных
    basis = list(range(n, n + m))

    iterations = 0
    history = [0.0]

    while iterations < max_iter:

        # Выбираем разрешающий столбец.
        # Используем первый отрицательный коэффициент.
        negative = np.where(table[-1, :-1] < -eps)[0]

        if len(negative) == 0:
            break

        column = negative[0]

        # Выбираем строки с положительным коэффициентом
        possible_rows = np.where(
            table[:m, column] > eps
        )[0]

        if len(possible_rows) == 0:
            raise ValueError(
                "Целевая функция не ограничена сверху"
            )

        # Находим минимальное положительное отношение
        ratios = (
            table[possible_rows, -1]
            / table[possible_rows, column]
        )

        min_ratio = np.min(ratios)

        # При равенстве отношений выбираем
        # переменную с меньшим номером
        candidates = possible_rows[
            np.abs(ratios - min_ratio) <= eps
        ]

        row = min(candidates, key=lambda r: basis[r])

        # Разрешающий элемент
        pivot = table[row, column]

        # Делим разрешающую строку на разрешающий элемент
        table[row] = table[row] / pivot

        # Обнуляем остальные элементы разрешающего столбца
        for i in range(m + 1):
            if i != row:
                coefficient = table[i, column]

                table[i] -= coefficient * table[row]

        basis[row] = column

        iterations += 1

        history.append(float(table[-1, -1]))

    # Проверяем, достигнут ли оптимум
    if np.any(table[-1, :-1] < -eps):
        raise RuntimeError(
            "Достигнут предел итераций симплекс-метода"
        )

    # Восстанавливаем значения исходных переменных
    solution = np.zeros(n)

    for i in range(m):
        if basis[i] < n:
            solution[basis[i]] = table[i, -1]

    solution[np.abs(solution) < eps] = 0

    return {
        "x": solution,
        "value": float(c @ solution),
        "iterations": iterations,
        "history": history
    }


# Проверка допустимости плана приготовления
def check_plan(data, menu, stocks, portions):
    settings = data["settings"]

    if len(menu) != len(portions):
        return False

    if len(menu) > settings["menu_limit"]:
        return False

    if len(set(menu)) != len(menu):
        return False

    portions = np.array(portions, dtype=float)

    if not np.all(np.isfinite(portions)):
        return False

    if np.any(portions < 0):
        return False

    if np.any(np.abs(portions - np.round(portions)) > 1e-8):
        return False

    if np.sum(portions) > settings["kitchen_capacity"]:
        return False

    matrix = recipe_matrix(data, menu)

    stock_vector = np.array([
        stocks[product["id"]]
        for product in data["products"]
    ])

    used = matrix @ portions

    if np.any(used > stock_vector + 1e-8):
        return False

    return True


# Расчёт ожидаемой выручки
def expected_revenue(data, menu, portions, scenarios=None):
    dishes = get_dishes(data)

    if scenarios is None:
        scenarios = data["scenarios"]

    prices = np.array([
        dishes[dish_id]["price"]
        for dish_id in menu
    ])

    revenue = 0

    for scenario in scenarios:
        demand = scenario_demand(data, menu, scenario)

        sold = np.minimum(portions, demand)

        revenue += (
            scenario["probability"]
            * np.dot(prices, sold)
        )

    return float(revenue)


# Расчёт оставшихся продуктов
def remaining_stocks(data, menu, stocks, portions):
    matrix = recipe_matrix(data, menu)
    used = matrix @ portions

    result = {}

    for i, product in enumerate(data["products"]):
        product_id = product["id"]

        result[product_id] = max(
            0,
            stocks[product_id] - used[i]
        )

    return result


# Расчёт стоимости хранения продуктов
def holding_cost(data, stocks):
    cost = 0

    for product in data["products"]:
        cost += (
            product["holding_cost"]
            * stocks[product["id"]]
        )

    return cost


# Оценка производственного плана
def plan_value(data, menu, stocks, portions, scenarios=None):
    revenue = expected_revenue(
        data, menu, portions, scenarios
    )

    remaining = remaining_stocks(
        data, menu, stocks, portions
    )

    return revenue - holding_cost(data, remaining)


# Оптимизация количества приготовленных блюд
def optimize_production(
    data,
    menu,
    stocks,
    available_for_holding=None,
    scenarios=None
):
    if scenarios is None:
        scenarios = data["scenarios"]

    if len(menu) > data["settings"]["menu_limit"]:
        raise ValueError("Превышен размер меню")

    if len(set(menu)) != len(menu):
        raise ValueError("В меню есть повторяющиеся блюда")

    if available_for_holding is None:
        available_for_holding = float("inf")

    if np.isnan(available_for_holding) or available_for_holding < 0:
        raise ValueError("Недостаточно средств на обязательные расходы")

    for product in data["products"]:
        amount = stocks[product["id"]]

        if not np.isfinite(amount) or amount < 0:
            raise ValueError("Некорректные запасы")

    if not menu:
        cost = holding_cost(data, stocks)

        if cost > available_for_holding + 1e-8:
            raise ValueError("Недостаточно средств на хранение")

        return {
            "portions": {},
            "expected_revenue": 0,
            "holding_cost": cost,
            "value": -cost,
            "iterations": 0,
            "history": [0.0],
            "remaining_stocks": stocks.copy()
        }

    dishes = get_dishes(data)

    n = len(menu)
    k = len(scenarios)

    matrix = recipe_matrix(data, menu)

    stock_vector = np.array([
        stocks[product["id"]]
        for product in data["products"]
    ])

    prices = np.array([
        dishes[dish_id]["price"]
        for dish_id in menu
    ])

    holding_prices = np.array([
        product["holding_cost"]
        for product in data["products"]
    ])

    # Переменные:
    # x_j — приготовленные порции;
    # u_kj — проданные порции в каждом сценарии
    variables = n + n * k

    c = np.zeros(variables)

    # Учитываем уменьшение расходов на хранение
    c[:n] = holding_prices @ matrix

    # Коэффициенты ожидаемой выручки
    for scenario_index, scenario in enumerate(scenarios):
        start = n + scenario_index * n

        c[start:start + n] = (
            scenario["probability"] * prices
        )

    A = []
    b = []

    # Ограничения по запасам продуктов
    for i in range(len(stock_vector)):
        row = np.zeros(variables)
        row[:n] = matrix[i]

        A.append(row)
        b.append(stock_vector[i])

    # Ограничение производительности кухни
    row = np.zeros(variables)
    row[:n] = 1

    A.append(row)
    b.append(data["settings"]["kitchen_capacity"])

    # Ограничения по продажам в каждом сценарии
    for scenario_index, scenario in enumerate(scenarios):
        demand = scenario_demand(data, menu, scenario)

        for j in range(n):
            index = n + scenario_index * n + j

            # Продажи не превышают приготовленные порции
            row = np.zeros(variables)
            row[index] = 1
            row[j] = -1

            A.append(row)
            b.append(0)

            # Продажи не превышают спрос
            row = np.zeros(variables)
            row[index] = 1

            A.append(row)
            b.append(demand[j])

    result = simplex(c, A, b)

    # Округляем количество порций вниз
    portions = np.floor(
        result["x"][:n] + 1e-9
    ).astype(int)

    if not check_plan(data, menu, stocks, portions):
        raise RuntimeError("Получен недопустимый план")

    # Пытаемся улучшить целочисленное решение
    while True:
        best_plan = None

        best_value = plan_value(
            data, menu, stocks, portions, scenarios
        )

        for j in range(n):
            candidate = portions.copy()
            candidate[j] += 1

            if not check_plan(
                data, menu, stocks, candidate
            ):
                continue

            value = plan_value(
                data, menu, stocks, candidate, scenarios
            )

            if value > best_value + 1e-8:
                best_value = value
                best_plan = candidate

        if best_plan is None:
            break

        portions = best_plan

    remaining = remaining_stocks(
        data, menu, stocks, portions
    )

    revenue = expected_revenue(
        data, menu, portions, scenarios
    )

    cost = holding_cost(data, remaining)

    # Проверяем финансовое ограничение после округления
    if cost > available_for_holding + 1e-8:
        raise ValueError(
            "Полученный план не укладывается в бюджет хранения"
        )

    return {
        "portions": {
            dish_id: int(portions[j])
            for j, dish_id in enumerate(menu)
        },
        "expected_revenue": revenue,
        "holding_cost": cost,
        "value": revenue - cost,
        "iterations": result["iterations"],
        "history": result["history"],
        "remaining_stocks": remaining
    }


# Проверка симплекс-метода на небольшой задаче
if __name__ == "__main__":
    c = [450, 390]

    A = [
        [0.15, 0.15],
        [0.12, 0],
        [0, 0.12],
        [1, 0],
        [0, 1]
    ]

    b = [3, 3, 3, 25, 22]

    result = simplex(c, A, b)

    print("Оптимальное решение:", result["x"])
    print("Значение функции:", result["value"])
    print("Количество итераций:", result["iterations"])