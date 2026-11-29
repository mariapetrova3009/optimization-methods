import sys
from pathlib import Path

import numpy as np
import pytest


# Добавляем папку src для импорта функций
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from models import load_data, initial_state

from simplex import (
    simplex,
    optimize_production,
    check_plan
)


# Проверка примера из математической постановки
def test_manual_example():
    result = simplex(
        c=[450, 390],
        A=[
            [0.15, 0.15],
            [0.12, 0],
            [0, 0.12],
            [1, 0],
            [0, 1]
        ],
        b=[3, 3, 3, 25, 22]
    )

    assert np.allclose(result["x"], [20, 0])
    assert np.isclose(result["value"], 9000)


# Проверка простой задачи линейного программирования
def test_simple_problem():
    result = simplex(
        c=[3, 2],
        A=[
            [1, 1],
            [1, 0],
            [0, 1]
        ],
        b=[4, 2, 3]
    )

    assert np.allclose(result["x"], [2, 2])
    assert np.isclose(result["value"], 10)


# Проверка задачи с нулевыми ресурсами
def test_zero_resources():
    result = simplex(
        c=[3, 2],
        A=[[1, 1]],
        b=[0]
    )

    assert np.allclose(result["x"], [0, 0])
    assert np.isclose(result["value"], 0)


# Проверка неограниченной задачи
def test_unbounded_problem():
    with pytest.raises(ValueError):
        simplex(
            c=[1],
            A=[[-1]],
            b=[1]
        )


# Проверка вырожденной задачи
def test_degenerate_problem():
    result = simplex(
        c=[1, 1],
        A=[
            [1, 0],
            [0, 1],
            [1, 1]
        ],
        b=[1, 1, 1]
    )

    assert np.isclose(result["value"], 1)


# Проверка загрузки данных ресторана
def test_load_data():
    data = load_data()

    assert len(data["products"]) == 6
    assert len(data["dishes"]) == 8
    assert data["settings"]["days"] == 7


# Проверка допустимости производственного плана
def test_restaurant_plan():
    data = load_data()
    state = initial_state(data)

    menu = [
        "chicken_pasta",
        "chicken_rice",
        "tomato_pasta"
    ]

    result = optimize_production(
        data,
        menu,
        state["stocks"]
    )

    portions = [
        result["portions"][dish_id]
        for dish_id in menu
    ]

    assert check_plan(
        data,
        menu,
        state["stocks"],
        portions
    )

    assert result["expected_revenue"] > 0

    assert sum(portions) <= 100


# Проверка пустого меню
def test_empty_menu():
    data = load_data()
    state = initial_state(data)

    result = optimize_production(
        data,
        [],
        state["stocks"]
    )

    assert result["expected_revenue"] == 0
    assert result["portions"] == {}


# Проверка ограничения бюджета хранения
def test_holding_budget():
    data = load_data()
    state = initial_state(data)

    with pytest.raises(ValueError):
        optimize_production(
            data,
            [],
            state["stocks"],
            available_for_holding=0
        )