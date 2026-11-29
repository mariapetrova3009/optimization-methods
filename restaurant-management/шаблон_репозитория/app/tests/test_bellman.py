import sys
from pathlib import Path

import pytest


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from bellman import optimize_product_purchases


# Проверка выгодной закупки заранее
def test_purchase_in_advance():

    result = optimize_product_purchases(
        initial_stock=0,
        demands=[2, 2, 2],
        prices=[100, 200, 300],
        holding_cost=10,
        max_stock=10,
        purchase_step=1
    )

    assert result["total_cost"] == pytest.approx(660)

    assert result["plan"][0]["purchase"] == 6
    assert result["plan"][1]["purchase"] == 0
    assert result["plan"][2]["purchase"] == 0


# Проверка одинаковых цен
def test_constant_prices():

    result = optimize_product_purchases(
        initial_stock=0,
        demands=[2, 2, 2],
        prices=[100, 100, 100],
        holding_cost=10,
        max_stock=10,
        purchase_step=1
    )

    purchases = [
        day["purchase"]
        for day in result["plan"]
    ]

    assert purchases == [2, 2, 2]

    assert result["total_cost"] == pytest.approx(600)


# Проверка использования начального запаса
def test_initial_stock():

    result = optimize_product_purchases(
        initial_stock=4,
        demands=[2, 2],
        prices=[100, 100],
        holding_cost=10,
        max_stock=10,
        purchase_step=1
    )

    assert result["plan"][0]["purchase"] == 0
    assert result["plan"][1]["purchase"] == 0

    assert result["total_cost"] == pytest.approx(20)


# Проверка отсутствия потребности
def test_zero_demand():

    result = optimize_product_purchases(
        initial_stock=0,
        demands=[0, 0, 0],
        prices=[100, 100, 100],
        holding_cost=10,
        max_stock=10,
        purchase_step=1
    )

    assert result["total_cost"] == 0


# Проверка вместимости склада
def test_storage_limit():

    result = optimize_product_purchases(
        initial_stock=0,
        demands=[2, 2, 2],
        prices=[100, 200, 300],
        holding_cost=10,
        max_stock=4,
        purchase_step=1
    )

    assert result["total_cost"] == pytest.approx(840)

    for day in result["plan"]:

        available = (
            day["initial_stock"]
            + day["purchase"]
        )

        assert available <= 4

        assert day["remaining_stock"] >= 0


# Проверка невозможной задачи
def test_impossible_demand():

    with pytest.raises(ValueError):

        optimize_product_purchases(
            initial_stock=0,
            demands=[10],
            prices=[100],
            holding_cost=10,
            max_stock=5,
            purchase_step=1
        )


# Проверка дробного шага закупки
def test_fractional_purchase():

    result = optimize_product_purchases(
        initial_stock=0,
        demands=[0.7],
        prices=[100],
        holding_cost=10,
        max_stock=5,
        purchase_step=0.5
    )

    assert result["plan"][0]["purchase"] == 1

    assert result["plan"][0]["remaining_stock"] == (
        pytest.approx(0.3)
    )

    assert result["total_cost"] == pytest.approx(103)