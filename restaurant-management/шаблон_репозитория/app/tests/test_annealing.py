import sys
import random
from pathlib import Path

import pytest


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from models import load_data, initial_state

from simplex import check_plan

from annealing import (
    get_neighbor,
    menu_penalty,
    optimize_menu
)


# Проверка генерации соседних решений
def test_neighbor():

    all_dishes = ["a", "b", "c", "d", "e"]

    menu = ["a", "b"]

    rng = random.Random(42)

    for _ in range(100):

        menu = get_neighbor(
            menu,
            all_dishes,
            3,
            rng
        )

        assert len(menu) <= 3

        assert len(menu) == len(set(menu))

        assert set(menu).issubset(all_dishes)


# Проверка штрафа за повторение блюд
def test_menu_penalty():

    data = load_data()

    result = menu_penalty(
        data,
        ["a", "b", "c"],
        ["a", "b"]
    )

    assert result == 200


# Проверка допустимости найденного меню
def test_menu_limit():

    data = load_data()
    state = initial_state(data)

    result = optimize_menu(
        data,
        state["stocks"]
    )

    assert len(result["menu"]) <= 4

    assert len(result["menu"]) == len(
        set(result["menu"])
    )


# Проверка воспроизводимости
def test_reproducibility():

    data = load_data()
    state = initial_state(data)

    first = optimize_menu(
        data,
        state["stocks"],
        seed=42
    )

    second = optimize_menu(
        data,
        state["stocks"],
        seed=42
    )

    assert first["menu"] == second["menu"]

    assert first["value"] == second["value"]


# Проверка истории лучших решений
def test_history():

    data = load_data()
    state = initial_state(data)

    result = optimize_menu(
        data,
        state["stocks"],
        iterations=100
    )

    history = result["history"]

    assert len(history) == 101

    for i in range(1, len(history)):

        assert history[i] >= history[i - 1]


# Проверка производственного плана
def test_production_plan():

    data = load_data()
    state = initial_state(data)

    result = optimize_menu(
        data,
        state["stocks"]
    )

    menu = result["menu"]

    portions = [
        result["production"]["portions"][dish]
        for dish in menu
    ]

    assert check_plan(
        data,
        menu,
        state["stocks"],
        portions
    )


# Проверка некорректной температуры
def test_invalid_temperature():

    data = load_data()
    state = initial_state(data)

    with pytest.raises(ValueError):

        optimize_menu(
            data,
            state["stocks"],
            initial_temperature=0
        )