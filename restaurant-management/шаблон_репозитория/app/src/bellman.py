import math
from functools import lru_cache

from models import load_data, initial_state


# Перевод килограммов в граммы
def to_grams(amount):
    return round(amount * 1000)


# Планирование закупок одного продукта
def optimize_product_purchases(
    initial_stock,
    demands,
    prices,
    holding_cost,
    max_stock,
    purchase_step=0.5
):
    if len(demands) != len(prices) or not demands:
        raise ValueError("Некорректные данные по дням")

    values = [
        initial_stock,
        holding_cost,
        max_stock,
        purchase_step,
        *demands,
        *prices
    ]

    if any(
        not math.isfinite(value) or value < 0
        for value in values
    ):
        raise ValueError("Некорректные параметры закупок")

    if purchase_step <= 0:
        raise ValueError("Шаг закупки должен быть положительным")

    if initial_stock > max_stock:
        raise ValueError("Превышена вместимость склада")

    if any(price <= 0 for price in prices):
        raise ValueError("Цена должна быть положительной")

    days = len(demands)

    # Используем целые граммы вместо дробных килограммов
    # для удобного хранения состояний
    initial_stock = to_grams(initial_stock)
    max_stock = to_grams(max_stock)
    step = to_grams(purchase_step)

    if step <= 0:
        raise ValueError("Слишком маленький шаг закупки")

    demands = [
        to_grams(demand)
        for demand in demands
    ]

    # Словарь оптимальных управлений
    decisions = {}

    # Функция Беллмана
    @lru_cache(maxsize=None)
    def value(day, stock):

        # После последнего дня будущих расходов нет
        if day == days:
            return 0.0

        demand = demands[day]
        price = prices[day]

        best_cost = float("inf")
        best_purchase = None

        # Максимальное количество единиц закупки
        max_packages = (max_stock - stock) // step

        # Перебираем возможные закупки
        for packages in range(max_packages + 1):

            purchase = packages * step

            available = stock + purchase

            # Проверяем возможность покрыть спрос
            if available < demand:
                continue

            remaining = available - demand

            # Расходы на закупку
            purchase_cost = purchase / 1000 * price

            # Расходы на хранение
            storage_cost = remaining / 1000 * holding_cost

            # Расходы будущих дней
            future_cost = value(day + 1, remaining)

            total_cost = (
                purchase_cost
                + storage_cost
                + future_cost
            )

            # Запоминаем лучшее управление
            if total_cost < best_cost - 1e-9:
                best_cost = total_cost
                best_purchase = purchase

        decisions[(day, stock)] = best_purchase

        return best_cost

    # Вычисляем минимальные затраты
    minimum_cost = value(0, initial_stock)

    if not math.isfinite(minimum_cost):
        raise ValueError(
            "Невозможно покрыть прогнозируемую потребность"
        )

    # Восстанавливаем оптимальный план закупок
    plan = []

    stock = initial_stock

    for day in range(days):

        purchase = decisions[(day, stock)]

        remaining = stock + purchase - demands[day]

        purchase_cost = purchase / 1000 * prices[day]

        storage_cost = (
            remaining / 1000
            * holding_cost
        )

        plan.append({
            "day": day + 1,
            "initial_stock": stock / 1000,
            "purchase": purchase / 1000,
            "demand": demands[day] / 1000,
            "remaining_stock": remaining / 1000,
            "purchase_cost": purchase_cost,
            "holding_cost": storage_cost,
            "total_cost": purchase_cost + storage_cost
        })

        stock = remaining

    return {
        "plan": plan,
        "total_cost": minimum_cost,
        "states": value.cache_info().currsize
    }


# Прогноз расхода продуктов на основе плана приготовления
def forecast_consumption(data, portions):

    consumption = {
        product["id"]: 0.0
        for product in data["products"]
    }

    for dish in data["dishes"]:

        count = portions.get(dish["id"], 0)

        for product_id, amount in dish["recipe"].items():

            consumption[product_id] += count * amount

    return consumption


# Планирование закупок всех продуктов
def optimize_purchases(
    data,
    state,
    forecast,
    price_forecast
):
    results = {}

    for product in data["products"]:

        product_id = product["id"]

        demands = [
            day.get(product_id, 0)
            for day in forecast
        ]

        prices = [
            day[product_id]
            for day in price_forecast
        ]

        result = optimize_product_purchases(
            initial_stock=state["stocks"][product_id],
            demands=demands,
            prices=prices,
            holding_cost=product["holding_cost"],
            max_stock=product["max_stock"],
            purchase_step=data["settings"]["purchase_step"]
        )

        results[product_id] = result

    # Закупки на ближайший день
    today = {
        product_id: result["plan"][0]["purchase"]
        for product_id, result in results.items()
    }

    # Стоимость закупок ближайшего дня
    today_cost = sum(
        result["plan"][0]["purchase_cost"]
        for result in results.values()
    )

    # Общие прогнозируемые расходы
    total_cost = sum(
        result["total_cost"]
        for result in results.values()
    )

    total_states = sum(
        result["states"]
        for result in results.values()
    )

    return {
        "products": results,
        "today": today,
        "today_cost": today_cost,
        "total_cost": total_cost,
        "states": total_states
    }


# Проверка на небольшом примере
if __name__ == "__main__":

    result = optimize_product_purchases(
        initial_stock=0,
        demands=[2, 2, 2],
        prices=[100, 200, 300],
        holding_cost=10,
        max_stock=10,
        purchase_step=1
    )

    print("Оптимальный план закупок:\n")

    for day in result["plan"]:

        print(
            f"День {day['day']}: "
            f"закупка {day['purchase']} кг, "
            f"остаток {day['remaining_stock']} кг, "
            f"расходы {day['total_cost']:.2f} руб."
        )

    print(
        "\nОбщие расходы:",
        result["total_cost"],
        "руб."
    )

    print(
        "Количество состояний:",
        result["states"]
    )