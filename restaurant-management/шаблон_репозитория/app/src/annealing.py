import math
import random

from models import load_data, initial_state
from simplex import optimize_production


# Получение соседнего варианта меню
def get_neighbor(menu, all_dishes, menu_limit, rng):

    neighbor = list(menu)

    available = [
        dish for dish in all_dishes
        if dish not in neighbor
    ]

    actions = []

    # Добавление нового блюда
    if len(neighbor) < menu_limit and available:
        actions.append("add")

    # Удаление блюда
    if neighbor:
        actions.append("remove")

    # Замена одного блюда другим
    if neighbor and available:
        actions.append("replace")

    if not actions:
        return neighbor

    action = rng.choice(actions)

    if action == "add":
        neighbor.append(rng.choice(available))

    elif action == "remove":
        neighbor.remove(rng.choice(neighbor))

    elif action == "replace":
        old_dish = rng.choice(neighbor)
        new_dish = rng.choice(available)

        neighbor.remove(old_dish)
        neighbor.append(new_dish)

    return sorted(neighbor)


# Расчёт штрафа за повторение блюд
def menu_penalty(data, menu, previous_menu):

    repeated = set(menu) & set(previous_menu)

    return (
        len(repeated)
        * data["settings"]["repeat_penalty"]
    )


# Оценка выбранного меню
def evaluate_menu(
    data,
    menu,
    stocks,
    previous_menu,
    available_budget=None,
    scenarios=None
):
    penalty = menu_penalty(
        data,
        menu,
        previous_menu
    )

    if available_budget is None:
        available_for_holding = None

    else:
        available_for_holding = (
            available_budget - penalty
        )

        if available_for_holding < 0:
            return None

    try:
        production = optimize_production(
            data,
            menu,
            stocks,
            available_for_holding,
            scenarios
        )

    except ValueError:
        return None

    value = production["value"] - penalty

    return {
        "menu": list(menu),
        "production": production,
        "penalty": penalty,
        "value": value
    }


# Оптимизация меню методом имитации отжига
def optimize_menu(
    data,
    stocks,
    previous_menu=None,
    available_budget=None,
    scenarios=None,
    initial_temperature=1000,
    cooling_rate=0.97,
    iterations=300,
    seed=42
):
    if not math.isfinite(initial_temperature):
        raise ValueError("Некорректная температура")

    if initial_temperature <= 0:
        raise ValueError(
            "Температура должна быть положительной"
        )

    if not 0 < cooling_rate < 1:
        raise ValueError(
            "Коэффициент охлаждения должен быть между 0 и 1"
        )

    if type(iterations) is not int or iterations <= 0:
        raise ValueError(
            "Количество итераций должно быть положительным"
        )

    if previous_menu is None:
        previous_menu = []

    rng = random.Random(seed)

    all_dishes = [
        dish["id"]
        for dish in data["dishes"]
    ]

    menu_limit = data["settings"]["menu_limit"]

    # Сохраняем результаты уже оценённых меню
    cache = {}

    def evaluate(menu):

        key = tuple(sorted(menu))

        if key not in cache:
            cache[key] = evaluate_menu(
                data,
                list(key),
                stocks,
                previous_menu,
                available_budget,
                scenarios
            )

        return cache[key]

    # Создаём случайное начальное меню
    current_menu = sorted(
        rng.sample(all_dishes, menu_limit)
    )

    current_result = evaluate(current_menu)

    # Если начальное меню недопустимо,
    # пытаемся найти другое начальное решение
    if current_result is None:

        for _ in range(100):

            menu_size = rng.randint(0, menu_limit)

            current_menu = sorted(
                rng.sample(all_dishes, menu_size)
            )

            current_result = evaluate(current_menu)

            if current_result is not None:
                break

    if current_result is None:
        raise ValueError(
            "Не удалось найти допустимое начальное меню"
        )

    best_result = current_result

    temperature = initial_temperature

    history = [best_result["value"]]

    accepted_worse = 0

    # Основной цикл метода имитации отжига
    for _ in range(iterations):

        neighbor_menu = get_neighbor(
            current_result["menu"],
            all_dishes,
            menu_limit,
            rng
        )

        neighbor_result = evaluate(neighbor_menu)

        if neighbor_result is not None:

            delta = (
                neighbor_result["value"]
                - current_result["value"]
            )

            # Улучшающее решение принимается всегда
            if delta >= 0:

                current_result = neighbor_result

            # Ухудшающее решение принимается
            # с некоторой вероятностью
            else:

                probability = math.exp(
                    delta / max(temperature, 1e-12)
                )

                if rng.random() < probability:

                    current_result = neighbor_result

                    accepted_worse += 1

            # Сохраняем лучшее найденное решение
            if (
                current_result["value"]
                > best_result["value"]
            ):
                best_result = current_result

        history.append(best_result["value"])

        temperature *= cooling_rate

    return {
        "menu": best_result["menu"],
        "production": best_result["production"],
        "penalty": best_result["penalty"],
        "value": best_result["value"],
        "history": history,
        "iterations": iterations,
        "evaluated_menus": len(cache),
        "accepted_worse": accepted_worse
    }


if __name__ == "__main__":

    data = load_data()
    state = initial_state(data)

    result = optimize_menu(
        data,
        state["stocks"]
    )

    print("Лучшее найденное меню:")

    for dish in data["dishes"]:

        if dish["id"] in result["menu"]:
            print(dish["name"])

    print(
        "\nЗначение целевой функции:",
        round(result["value"], 2)
    )

    print(
        "Рассмотрено вариантов меню:",
        result["evaluated_menus"]
    )

    print(
        "Принято ухудшающих решений:",
        result["accepted_worse"]
    )