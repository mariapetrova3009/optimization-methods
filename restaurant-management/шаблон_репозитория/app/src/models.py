import json
import math
from pathlib import Path

import numpy as np


# Путь к файлу с игровыми данными
DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "restaurant.json"
)


# Загрузка данных ресторана
def load_data(path=DATA_PATH):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    validate_data(data)

    return data


# Проверка числового параметра
def check_number(value, name, minimum=0):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < minimum
    ):
        raise ValueError(f"Некорректное значение: {name}")


# Проверка исходных данных
def validate_data(data):
    required = ["settings", "products", "dishes", "scenarios"]

    for key in required:
        if key not in data:
            raise ValueError(f"Отсутствует раздел {key}")

    settings = data["settings"]
    products = data["products"]
    dishes = data["dishes"]
    scenarios = data["scenarios"]

    if not products or not dishes or not scenarios:
        raise ValueError("Списки данных не должны быть пустыми")

    for key in [
        "initial_budget",
        "daily_cost",
        "repeat_penalty"
    ]:
        check_number(settings[key], key)

    for key in [
        "days",
        "kitchen_capacity",
        "menu_limit"
    ]:
        value = settings[key]

        if type(value) is not int or value <= 0:
            raise ValueError(f"Некорректный параметр: {key}")

    check_number(settings["purchase_step"], "purchase_step")

    if settings["purchase_step"] <= 0:
        raise ValueError("Шаг закупки должен быть положительным")

    if settings["menu_limit"] > len(dishes):
        raise ValueError("Размер меню превышает число блюд")

    product_ids = set()

    # Проверяем данные продуктов
    for product in products:
        product_id = product["id"]

        if product_id in product_ids:
            raise ValueError(
                f"Повторяющийся продукт: {product_id}"
            )

        product_ids.add(product_id)

        check_number(product["price"], product_id)

        if product["price"] <= 0:
            raise ValueError("Цена продукта должна быть положительной")

        check_number(product["initial_stock"], product_id)
        check_number(product["max_stock"], product_id)
        check_number(product["holding_cost"], product_id)

        if product["initial_stock"] > product["max_stock"]:
            raise ValueError(
                f"Превышена вместимость склада: {product_id}"
            )

    dish_ids = set()

    # Проверяем рецепты блюд
    for dish in dishes:
        dish_id = dish["id"]

        if dish_id in dish_ids:
            raise ValueError(f"Повторяющееся блюдо: {dish_id}")

        dish_ids.add(dish_id)

        check_number(dish["price"], dish_id)

        if dish["price"] <= 0:
            raise ValueError("Цена блюда должна быть положительной")

        if type(dish["demand"]) is not int or dish["demand"] < 0:
            raise ValueError(f"Некорректный спрос: {dish_id}")

        if not dish["recipe"]:
            raise ValueError(f"Отсутствует рецепт: {dish_id}")

        for product_id, amount in dish["recipe"].items():
            if product_id not in product_ids:
                raise ValueError(
                    f"Неизвестный продукт: {product_id}"
                )

            check_number(amount, product_id)

            if amount <= 0:
                raise ValueError("Расход продукта должен быть больше нуля")

    # Проверяем случайные сценарии
    probability_sum = 0
    scenario_ids = set()

    for scenario in scenarios:
        if scenario["id"] in scenario_ids:
            raise ValueError("Повторяющийся сценарий")

        scenario_ids.add(scenario["id"])

        check_number(scenario["probability"], "Вероятность")
        check_number(scenario["demand_multiplier"], "Спрос")
        check_number(scenario["price_multiplier"], "Цена")

        if scenario["price_multiplier"] <= 0:
            raise ValueError("Коэффициент цены должен быть положительным")

        probability_sum += scenario["probability"]

    if abs(probability_sum - 1) > 1e-8:
        raise ValueError("Сумма вероятностей должна быть равна 1")


# Получение начального состояния ресторана
def initial_state(data):
    stocks = {}

    for product in data["products"]:
        stocks[product["id"]] = product["initial_stock"]

    return {
        "day": 1,
        "budget": data["settings"]["initial_budget"],
        "stocks": stocks,
        "previous_menu": [],
        "total_profit": 0
    }


# Получение продуктов по их идентификаторам
def get_products(data):
    return {
        product["id"]: product
        for product in data["products"]
    }


# Получение блюд по их идентификаторам
def get_dishes(data):
    return {
        dish["id"]: dish
        for dish in data["dishes"]
    }


# Матрица расхода продуктов на приготовление блюд
def recipe_matrix(data, menu):
    products = data["products"]
    dishes = get_dishes(data)

    matrix = np.zeros((len(products), len(menu)))

    for i, product in enumerate(products):
        for j, dish_id in enumerate(menu):
            recipe = dishes[dish_id]["recipe"]

            matrix[i, j] = recipe.get(product["id"], 0)

    return matrix


# Спрос на блюда для выбранного сценария
def scenario_demand(data, menu, scenario):
    dishes = get_dishes(data)
    multiplier = scenario["demand_multiplier"]

    demands = []

    for dish_id in menu:
        demand = dishes[dish_id]["demand"]

        demands.append(
            math.floor(demand * multiplier + 1e-9)
        )

    return np.array(demands, dtype=int)


# Закупочные цены для выбранного сценария
def scenario_prices(data, scenario):
    prices = {}

    for product in data["products"]:
        prices[product["id"]] = (
            product["price"]
            * scenario["price_multiplier"]
        )

    return prices


if __name__ == "__main__":
    data = load_data()
    state = initial_state(data)

    print("Данные успешно загружены")
    print("Количество продуктов:", len(data["products"]))
    print("Количество блюд:", len(data["dishes"]))
    print("Начальный бюджет:", state["budget"])
    print("Начальные запасы:", state["stocks"])