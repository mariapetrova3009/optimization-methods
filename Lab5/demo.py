"""
Визуализация для отчёта. Создаёт в папке img/:
  contour.png      — линии уровня, популяция в моменты snapshots и траектория лучшего решения
  convergence.png  — сходимость (lg ошибки от числа вычислений) с моментами переключения методов
  boxplot.png      — гибрид против отдельных компонентов (серия запусков)
  surface.png      — 3D-поверхность функции

    python demo.py --func rastrigin --runs 30
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import optimizer as OPT
from functions import get_function
from run import run_once

os.makedirs("img", exist_ok=True)


def grid(tf, n=300):
    x1 = np.linspace(*tf.bounds[0], n)
    x2 = np.linspace(*tf.bounds[1], n)
    X1, X2 = np.meshgrid(x1, x2)
    Z = np.apply_along_axis(tf, 0, np.stack([X1, X2]))
    return X1, X2, Z


def plot_contour(tf, res, X1, X2, Z):
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    levels = np.linspace(Z.min(), Z.max(), 21)
    filled = ax.contourf(X1, X2, Z, levels=levels, cmap="Blues", alpha=0.65)
    ax.contour(X1, X2, Z, levels=levels, colors="#324d68", linewidths=0.5, alpha=0.6)
    fig.colorbar(filled, ax=ax, location="bottom", shrink=0.8, label=r"$f(x_1, x_2)$")

    colors = ("#ffffff", "#ffc75f", "#e583e5", "#65e4bc")
    markers = ("o", "^", "s", "D")
    for (nfe, name, pts), color, marker in zip(res["snapshots"], colors, markers):
        ax.scatter(pts[:, 0], pts[:, 1], s=24, c=color, marker=marker,
                   edgecolors="#202830", linewidths=0.6, alpha=0.85,
                   label=f"{name} (NFE = {nfe})", zorder=3)

    trajectory = np.asarray(res["trajectory"])
    if len(trajectory):
        ax.plot(trajectory[:, 0], trajectory[:, 1], ".-", color="#152536",
                linewidth=1.6, label="Траектория лучшего решения", zorder=4)

    minima = np.asarray(tf.x_star)
    ax.scatter(minima[:, 0], minima[:, 1], marker="*", s=400,
               facecolors="white", edgecolors="#172b42", linewidths=1.3,
               label="Известный глобальный минимум", zorder=5)
    ax.plot(*res["x"], marker="x", color="#ba1637", markersize=9,
            markeredgewidth=2.2, label="Найденное решение", zorder=6)
    ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$", title=f"Функция {tf.title} · линии уровня")
    ax.set_aspect("equal")
    ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.5), fontsize=9)
    fig.savefig("img/contour.png", dpi=140)
    plt.close(fig)


def plot_convergence(tf, res):
    h = np.array(res["history"], dtype=float)
    e = np.maximum(tf.error(h), 1e-12)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.semilogy(np.arange(1, len(e) + 1), e, lw=1.6, label="Лучшая ошибка")
    for nfe, name in res.get("switches", []):
        if nfe == 0:
            continue  # Запись при NFE = 0 обозначает старт метода.
        ax.axvline(nfe, color="gray", ls="--", lw=1)
        ax.text(nfe, 0.96, f"{name} ", rotation=90, va="top", ha="right", fontsize=8,
                transform=ax.get_xaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.axhline(tf.eps, color="tab:red", ls=":", label="порог успеха ε")
    ax.set(xlabel="Число вычислений функции (NFE)", ylabel="Нормированная ошибка",
           title=f"Функция {tf.title} · сходимость при seed = 1")
    ax.legend()
    ax.grid(alpha=0.25, which="both")
    fig.savefig("img/convergence.png", dpi=140)
    plt.close(fig)


def plot_box(tf, runs, nfe, variants):
    data, labels = [], []
    rows = []
    print("| Метод | Лучшее f | Медиана f | Худшее f | Доля успехов | Среднее время, с | Среднее NFE |")
    print("|---|---|---|---|---|---|---|")
    for label, params in variants:
        errs = []
        results = []
        old = dict(OPT.DEFAULTS)
        OPT.DEFAULTS.update(params)
        try:
            run_once(tf, 1, nfe)  # Прогрев перед замерами данного режима.
            for seed in range(1, runs + 1):
                out, _ = run_once(tf, seed, nfe)
                errs.append(np.log10(max(out["e"], 1e-12)))
                results.append(out)
                rows.append({"method": label, **out})
        finally:
            OPT.DEFAULTS.clear()
            OPT.DEFAULTS.update(old)
        data.append(errs)
        labels.append(label)
        values = [r["f"] for r in results]
        success = np.mean([r["success"] for r in results])
        elapsed = np.mean([r["time_s"] for r in results])
        mean_nfe = np.mean([r["nfe"] for r in results])
        print(f"| {label} | {min(values):.8g} | {np.median(values):.8g} | {max(values):.8g} | {success:.2%} | {elapsed:.4f} | {mean_nfe:.0f} |")
    with open("img/results.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.axhline(np.log10(tf.eps), color="tab:red", ls=":", label="порог успеха ε")
    ax.set_ylabel(r"$\lg(\max(e, 10^{-12}))$")
    ax.set_title(f"Функция {tf.title} · запусков на метод: {runs}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig("img/boxplot.png", dpi=140)
    plt.close(fig)


def plot_surface(X1, X2, Z, tf):
    fig = plt.figure(figsize=(8, 6))
    fig.subplots_adjust(left=0.04, right=0.86, bottom=0.06, top=0.92)
    ax = fig.add_subplot(projection="3d")
    s = slice(None, None, 3)
    ax.plot_surface(X1[s, s], X2[s, s], Z[s, s], cmap="viridis", lw=0, antialiased=True)
    ax.set_title(f"Поверхность функции {tf.title}")
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_zlabel(r"$f(x_1, x_2)$")
    fig.savefig("img/surface.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="schwefel")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--nfe", type=int, default=10_000)
    a = ap.parse_args()
    if a.runs < 1 or a.nfe < 1:
        ap.error("Число запусков и бюджет должны быть положительными")
    tf = get_function(a.func)
    out, res = run_once(tf, 1, a.nfe)
    print(f"x* = ({out['x1']:.6f}, {out['x2']:.6f})  f = {out['f']:.10g}  время = {out['time_s']:.4f} с")
    X1, X2, Z = grid(tf)
    plot_contour(tf, res, X1, X2, Z)
    plot_convergence(tf, res)
    plot_surface(X1, X2, Z, tf)
    plot_box(tf, a.runs, a.nfe, [
        ("ГА", {"mode": "ga"}),
        ("SA", {"mode": "sa"}),
        ("ГА + SA", {"mode": "hybrid"}),
    ])
    print("Рисунки сохранены в img/")
