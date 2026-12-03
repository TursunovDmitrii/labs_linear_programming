# -*- coding: utf-8 -*-
"""
ЛР № 1. ЛП-модель распределения ресурсов.
Рацион кормления в зоопарке с требованием разнообразия (10 кормов, 5 норм, 3 вида).

Вариант V = 16 (N = 26, Q = 1, Y = 26), seed = 10126.

Один файл, разделённый на разделы:
    1) ДАННЫЕ      - генерация и загрузка данных варианта (CSV);
    2) МОДЕЛЬ      - построение ЛП (переменные, цель, ограничения);
    3) РЕШЕНИЕ     - вызов HiGHS, статусы, двойственные переменные;
    4) ПРОВЕРКА    - независимая проверка на NumPy;
    5) СЦЕНАРИИ    - сценарии, теневые цены, диапазоны, эластичный фильтр;
    6) ГРАФИКИ     - две сводные диаграммы для отчёта;
    7) РЕЗУЛЬТАТЫ  - таблица результатов в CSV (long-format);
    8) MAIN        - запуск полного цикла.

Запуск:  python lab1.py
"""

from __future__ import annotations

import argparse
import io
import time
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "axes.grid": True, "grid.alpha": 0.25,
    "figure.dpi": 160, "savefig.bbox": "tight",
})


def ensure_dirs() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)


def read_csv(path_or_name) -> pd.DataFrame:
    p = Path(path_or_name)
    if p.suffix != ".csv":
        p = DATA / p
    return pd.read_csv(p, encoding="utf-8")


# ==========================================================================
# МОДУЛЬ: lp_common
# ==========================================================================

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


@dataclass
class Row:
    """Строка ограничения в «естественном» виде:  sum(coef*x) {>=,<=} rhs."""

    name: str
    kind: str  # "ge" или "le"
    sense: str  # человекочитаемая расшифровка: nutrient / dm_min / supply / ...
    rhs: float
    coefs: dict[int, float] = field(default_factory=dict)
    unit: str = ""


@dataclass
class LP:
    """Задача ЛП: min c^T x, строки Row, границы 0 <= x <= ub."""

    c: np.ndarray
    rows: list[Row]
    var_names: list[str]
    ub: np.ndarray
    sense: str = "min"

    def __post_init__(self) -> None:
        self.c = np.asarray(self.c, dtype=float)
        self.ub = np.asarray(self.ub, dtype=float)

    # ---- преобразование к виду scipy (A_ub x <= b_ub) --------------------
    def to_scipy(self) -> tuple[np.ndarray, np.ndarray]:
        A = np.zeros((len(self.rows), len(self.c)))
        b = np.zeros(len(self.rows))
        for i, row in enumerate(self.rows):
            sign = 1.0 if row.kind == "le" else -1.0
            for j, v in row.coefs.items():
                A[i, j] = sign * v
            b[i] = sign * row.rhs
        return A, b

    # ---- значения левых частей ------------------------------------------
    def lhs(self, x: np.ndarray) -> np.ndarray:
        return np.array(
            [sum(v * x[j] for j, v in row.coefs.items()) for row in self.rows]
        )

    def objective(self, x: np.ndarray) -> float:
        return float(self.c @ x)


def ensure_dirs() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, encoding="utf-8")


STATUS_TEXT = {
    0: "optimal (оптимум найден)",
    1: "iteration limit (достигнут лимит итераций)",
    2: "infeasible (допустимого плана нет)",
    3: "unbounded (целевая функция не ограничена)",
    4: "numerical difficulties (численные проблемы)",
}


# ==========================================================================
# МОДУЛЬ: model
# ==========================================================================

from dataclasses import dataclass

import numpy as np
import pandas as pd


NUTRIENTS = [
    ("energy",  "energy_mj_per_kg_dm",  "Обменная энергия", "МДж"),
    ("protein", "protein_g_per_kg_dm",  "Сырой протеин",    "г"),
    ("fiber",   "fiber_g_per_kg_dm",    "Сырая клетчатка",  "г"),
    ("ca",      "ca_g_per_kg_dm",       "Кальций",          "г"),
    ("p",       "p_g_per_kg_dm",        "Фосфор",           "г"),
]


@dataclass
class RationData:
    feeds: pd.DataFrame
    animals: pd.DataFrame
    diversity: pd.DataFrame
    limits: pd.DataFrame

    @property
    def species(self) -> list[str]:
        return list(self.animals["species"])

    @property
    def feed_codes(self) -> list[str]:
        return list(self.feeds["feed"])

    def animal_row(self, s: str) -> pd.Series:
        return self.animals.set_index("species").loc[s]

    def feed_row(self, j: str) -> pd.Series:
        return self.feeds.set_index("feed").loc[j]


def load_data() -> RationData:
    """Читает единственный CSV варианта и восстанавливает четыре таблицы."""
    tables = read_variant_csv(DATA / "variant16.csv")
    return RationData(
        feeds=tables["feeds"],
        animals=tables["animals"],
        diversity=tables["diversity"],
        limits=tables["limits"],
    )


def var_name(feed: str, species: str) -> str:
    return f"x[{feed},{species}]"


def build_model(data: RationData, *, scale: dict[str, float] | None = None) -> LP:
    """Собирает ЛП. scale позволяет менять сценарии: {'herd':1.2,'supply':0.8,...}."""
    scale = scale or {}
    herd_mult = scale.get("herd", 1.0)
    supply_mult = scale.get("supply", 1.0)
    norm_mult = scale.get("norms", 1.0)
    supply_only = scale.get("supply_only")  # dict[feed] -> множитель

    feeds = data.feeds
    animals = data.animals
    species = list(animals["species"])
    feed_codes = list(feeds["feed"])

    # индексация переменных: сначала вид, затем корм
    index: dict[tuple[str, str], int] = {}
    var_names: list[str] = []
    for s in species:
        for j in feed_codes:
            index[(j, s)] = len(var_names)
            var_names.append(var_name(j, s))

    c = np.zeros(len(var_names))
    price = feeds.set_index("feed")["price_rub_per_kg_dm"]
    for s in species:
        for j in feed_codes:
            c[index[(j, s)]] = float(price[j])

    rows: list[Row] = []

    # (R1) нормы питательности
    for s in species:
        a = animals.set_index("species").loc[s]
        herd = float(a["herd"]) * herd_mult
        for key, col, title, unit in NUTRIENTS:
            coefs = {
                index[(j, s)]: float(feeds.set_index("feed").loc[j, col])
                for j in feed_codes
            }
            rhs = float(a[f"{key}_g_per_head_day" if key != "energy" else "energy_mj_per_head_day"])
            rhs = rhs * herd * norm_mult
            rows.append(
                Row(
                    name=f"R1 {title} · {s}",
                    kind="ge",
                    sense=f"nutrient:{key}:{s}",
                    rhs=rhs,
                    coefs=coefs,
                    unit=unit,
                )
            )

    # (R2)-(R3) объём рациона
    for s in species:
        a = animals.set_index("species").loc[s]
        herd = float(a["herd"]) * herd_mult
        coefs = {index[(j, s)]: 1.0 for j in feed_codes}
        rows.append(Row(f"R2 мин. СВ · {s}", "ge", f"dm_min:{s}",
                        float(a["dm_min_kg_per_head_day"]) * herd, coefs, "кг СВ"))
        rows.append(Row(f"R3 макс. СВ · {s}", "le", f"dm_max:{s}",
                        float(a["dm_max_kg_per_head_day"]) * herd, coefs, "кг СВ"))

    # (R4) разнообразие: sum_{j in g} x - rho * sum_j x >= 0
    div = data.diversity
    for s in species:
        for g in div["feed_group"].unique():
            rho = float(div[(div["feed_group"] == g) & (div["species"] == s)]["min_share_dm"].iloc[0])
            if rho <= 0:
                continue  # ограничение отсутствует (вид не потребляет группу)
            coefs = {}
            for j in feed_codes:
                is_g = feeds.set_index("feed").loc[j, "group"] == g
                coefs[index[(j, s)]] = (1.0 - rho) if is_g else -rho
            rows.append(Row(f"R4 разнообразие «{g}» · {s}", "ge",
                            f"diversity:{g}:{s}", 0.0, coefs, "кг СВ"))

    # (R5) индивидуальные пределы скармливания
    lim = data.limits.set_index(["feed", "species"])["max_kg_dm_per_head_day"]
    for s in species:
        herd = float(animals.set_index("species").loc[s, "herd"]) * herd_mult
        for j in feed_codes:
            rows.append(Row(f"R5 предел {j} · {s}", "le", f"limit:{j}:{s}",
                            float(lim[(j, s)]) * herd, {index[(j, s)]: 1.0}, "кг СВ"))

    # (R6) лимиты поставки
    sup = feeds.set_index("feed")["supply_kg_dm_per_day"]
    for j in feed_codes:
        mult = supply_mult
        if supply_only and j in supply_only:
            mult *= supply_only[j]
        coefs = {index[(j, s)]: 1.0 for s in species}
        rows.append(Row(f"R6 поставка {j}", "le", f"supply:{j}",
                        float(sup[j]) * mult, coefs, "кг СВ"))

    ub = np.full(len(var_names), np.inf)
    return LP(c=c, rows=rows, var_names=var_names, ub=ub, sense="min")


def solution_frame(data: RationData, x: np.ndarray, tol: float = 1e-9) -> pd.DataFrame:
    """Таблица решения в предметных терминах (кг СВ/сут на вид и на голову)."""
    species = data.species
    feeds = data.feed_codes
    name_map = data.feeds.set_index("feed")["name"]
    group_map = data.feeds.set_index("feed")["group"]
    herd = data.animals.set_index("species")["herd"]
    price = data.feeds.set_index("feed")["price_rub_per_kg_dm"]

    recs = []
    k = 0
    for s in species:
        for j in feeds:
            v = float(x[k]); k += 1
            recs.append(dict(
                species=s,
                feed=j,
                feed_name=name_map[j],
                group=group_map[j],
                kg_dm_per_day_total=v,
                kg_dm_per_head_day=v / float(herd[s]),
                price_rub_per_kg_dm=float(price[j]),
                cost_rub_per_day=v * float(price[j]),
            ))
    df = pd.DataFrame(recs)
    return df[df["kg_dm_per_day_total"] > tol].sort_values(
        ["species", "kg_dm_per_day_total"], ascending=[True, False]
    ).reset_index(drop=True)


# ==========================================================================
# МОДУЛЬ: solve
# ==========================================================================

import io
import time
from contextlib import redirect_stdout
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog


@dataclass
class SolveResult:
    status: int
    status_text: str
    message: str
    x: np.ndarray | None
    fun: float | None
    y_rows: np.ndarray | None        # y_i = dz*/db_i (знак как в теории двойственности)
    reduced_costs: np.ndarray | None  # c_bar_j = c_j - A_j^T y
    iterations: int
    log: str
    wall_time_s: float
    presolve: bool = True

    @property
    def ok(self) -> bool:
        return self.status == 0


def solve_lp(lp: LP, *, disp: bool = False, presolve: bool = True) -> SolveResult:
    """Решает min c^T x при A_ub x <= b_ub, 0 <= x <= ub методом HiGHS."""
    A_ub, b_ub = lp.to_scipy()
    bounds = [(0.0, None if not np.isfinite(u) else float(u)) for u in lp.ub]

    buf = io.StringIO()
    t0 = time.perf_counter()
    with redirect_stdout(buf):
        res = linprog(
            lp.c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs",
            options={"disp": disp, "presolve": presolve},
        )
    wall = time.perf_counter() - t0
    log = buf.getvalue()

    x = res.x if res.status == 0 else None
    y = None
    rc = None
    if res.status == 0:
        # marginals - это dz/d(правая часть) в ТОЙ записи строки, которую видел
        # солвер: для ">=" мы умножали строку на -1. Возвращаем y в естественном
        # знаке: y_i = dz*/db_i, где b_i - правая часть исходной постановки.
        raw = np.asarray(res.ineqlin.marginals, dtype=float)
        sign = np.array([1.0 if row.kind == "le" else -1.0 for row in lp.rows])
        y = raw * sign
        rc = np.asarray(res.lower.marginals, dtype=float)

    return SolveResult(
        status=int(res.status),
        status_text=STATUS_TEXT.get(int(res.status), "unknown"),
        message=str(res.message),
        x=None if x is None else np.asarray(x, dtype=float),
        fun=None if res.fun is None else float(res.fun),
        y_rows=y,
        reduced_costs=rc,
        iterations=int(getattr(res, "nit", 0)),
        log=log if log else str(res.message),
        wall_time_s=wall,
        presolve=presolve,
    )


# ==========================================================================
# МОДУЛЬ: verify
# ==========================================================================

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


TOL = 1e-7


@dataclass
class RowCheck:
    name: str
    kind: str
    sense: str
    rhs: float
    lhs: float
    slack: float          # >= 0 в обеих трактовках
    y: float
    active: bool
    satisfied: bool
    scale: float


@dataclass
class Verification:
    tol: float
    max_violation: float
    nonneg_ok: bool
    rows_ok: bool
    z_recomputed: float
    z_solver: float
    z_abs_diff: float
    dual_feasible: bool
    dual_sign_ok: bool
    max_dual_violation: float
    complementarity_ok: bool
    max_complementarity: float
    strong_duality_ok: bool
    dual_objective: float
    duality_gap: float
    reduced_costs_ok: bool
    max_reduced_cost_violation: float
    rows: list[RowCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all([
            self.nonneg_ok, self.rows_ok, self.dual_feasible, self.dual_sign_ok,
            self.complementarity_ok, self.strong_duality_ok, self.reduced_costs_ok,
        ])


def verify(lp: LP, x: np.ndarray, z_solver: float,
           y: np.ndarray | None = None,
           reduced_costs: np.ndarray | None = None,
           tol: float = TOL) -> Verification:
    x = np.asarray(x, dtype=float)
    checks: list[RowCheck] = []
    max_viol = 0.0
    rows_ok = True

    for i, row in enumerate(lp.rows):
        lhs = sum(v * x[j] for j, v in row.coefs.items())
        scale = max(1.0, abs(row.rhs))
        allowed = tol * scale
        if row.kind == "ge":
            slack = lhs - row.rhs
            ok = slack >= -allowed
        else:
            slack = row.rhs - lhs
            ok = slack >= -allowed
        max_viol = max(max_viol, max(0.0, -slack))
        rows_ok = rows_ok and ok
        checks.append(RowCheck(
            name=row.name, kind=row.kind, sense=row.sense, rhs=row.rhs, lhs=lhs,
            slack=slack, y=float(y[i]) if y is not None else float("nan"),
            active=abs(slack) <= allowed, satisfied=ok, scale=scale,
        ))

    z_rec = float(lp.c @ x)
    nonneg_ok = bool(np.all(x >= -tol))

    dual_ok = signs_ok = comp_ok = strong_ok = rc_ok = True
    max_dual = max_comp = max_rc = 0.0
    dual_obj = float("nan")
    gap = float("nan")

    if y is not None:
        # 1) знаки: для min y_i >= 0 при ">=", y_i <= 0 при "<="
        for i, row in enumerate(lp.rows):
            if row.kind == "ge":
                signs_ok = signs_ok and (y[i] >= -tol)
            else:
                signs_ok = signs_ok and (y[i] <= tol)

        # 2) двойственная допустимость A^T y <= c
        for j in range(len(lp.c)):
            lhs = sum(row.coefs.get(j, 0.0) * y[i] for i, row in enumerate(lp.rows))
            viol = lhs - lp.c[j]
            max_dual = max(max_dual, max(0.0, viol))
            dual_ok = dual_ok and viol <= tol * max(1.0, abs(lp.c[j]))

        # 3) дополняющая нежёсткость
        for i, ch in enumerate(checks):
            val = abs(ch.y * ch.slack)
            max_comp = max(max_comp, val)
            comp_ok = comp_ok and val <= 1e-6 * max(1.0, abs(ch.rhs))

        # 4) сильная двойственность
        dual_obj = float(sum(ch.y * ch.rhs for ch in checks))
        gap = dual_obj - z_solver
        strong_ok = abs(gap) <= 1e-6 * max(1.0, abs(z_solver))

        # 5) приведённые стоимости
        if reduced_costs is not None:
            for j in range(len(lp.c)):
                lhs = sum(row.coefs.get(j, 0.0) * y[i] for i, row in enumerate(lp.rows))
                rc_formula = lp.c[j] - lhs
                err = abs(rc_formula - reduced_costs[j])
                max_rc = max(max_rc, err)
                rc_ok = rc_ok and err <= 1e-6 * max(1.0, abs(lp.c[j]))

    return Verification(
        tol=tol,
        max_violation=float(max_viol),
        nonneg_ok=nonneg_ok,
        rows_ok=rows_ok,
        z_recomputed=z_rec,
        z_solver=float(z_solver),
        z_abs_diff=abs(z_rec - z_solver),
        dual_feasible=dual_ok,
        dual_sign_ok=signs_ok,
        max_dual_violation=float(max_dual),
        complementarity_ok=comp_ok,
        max_complementarity=float(max_comp),
        strong_duality_ok=strong_ok,
        dual_objective=dual_obj,
        duality_gap=gap,
        reduced_costs_ok=rc_ok,
        max_reduced_cost_violation=float(max_rc),
        rows=checks,
    )


def checks_frame(v: Verification) -> pd.DataFrame:
    return pd.DataFrame([
        dict(
            constraint=c.name,
            kind=">=" if c.kind == "ge" else "<=",
            unit_sense=c.sense,
            rhs=c.rhs,
            lhs=c.lhs,
            slack=c.slack,
            active=c.active,
            satisfied=c.satisfied,
            dual_y=c.y,
        )
        for c in v.rows
    ])


def nutrient_satisfaction(data, x, var_index: dict[tuple[str, str], int]) -> pd.DataFrame:
    """Фактическое потребление нутриентов по видам против нормы."""
    recs = []
    for s in data.species:
        a = data.animals.set_index("species").loc[s]
        herd = float(a["herd"])
        feed_idx = data.feeds.set_index("feed")
        for key, col, title, unit in NUTRIENTS:
            fact = sum(float(feed_idx.loc[j, col]) * float(x[var_index[(j, s)]])
                       for j in data.feed_codes)
            norm_col = "energy_mj_per_head_day" if key == "energy" else f"{key}_g_per_head_day"
            norm = float(a[norm_col]) * herd
            recs.append(dict(
                species=s, nutrient=title, unit=unit,
                norm=norm, actual=fact,
                ratio=fact / norm if norm else float("nan"),
                surplus=fact - norm,
            ))
    return pd.DataFrame(recs)


# ==========================================================================
# МОДУЛЬ: diagnostics
# ==========================================================================

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class ElasticResult:
    total_violation: float
    violated: list[tuple[str, float]]  # (имя строки, величина нарушения)
    solve_ok: bool


def elastic_filter(lp: LP, *, rel_weight: bool = True) -> ElasticResult:
    """Минимизирует суммарное (нормированное) нарушение строк."""
    n = len(lp.c)
    m = len(lp.rows)
    # переменные: x (n), затем v (m); v >= 0
    c = np.zeros(n + m)
    for i, row in enumerate(lp.rows):
        c[n + i] = 1.0 / max(1.0, abs(row.rhs)) if rel_weight else 1.0

    A = np.zeros((m, n + m))
    b = np.zeros(m)
    for i, row in enumerate(lp.rows):
        if row.kind == "ge":
            # sum a x + v >= rhs  ->  -sum a x - v <= -rhs
            for j, val in row.coefs.items():
                A[i, j] = -val
            A[i, n + i] = -1.0
            b[i] = -row.rhs
        else:
            # sum a x - v <= rhs
            for j, val in row.coefs.items():
                A[i, j] = val
            A[i, n + i] = -1.0
            b[i] = row.rhs

    bounds = [(0.0, None)] * (n + m)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if res.status != 0:
        return ElasticResult(float("nan"), [], False)

    v = res.x[n:]
    violated = [
        (lp.rows[i].name, float(v[i])) for i in range(m) if v[i] > 1e-8
    ]
    return ElasticResult(float(res.fun), violated, True)


# ==========================================================================
# МОДУЛЬ: scenarios
# ==========================================================================

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Описание сценариев
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Scenario:
    sid: str
    title: str
    description: str
    scale: dict


SCENARIOS: list[Scenario] = [
    Scenario("base", "Базовый",
             "Исходные данные варианта", {}),
    Scenario("deficit_supply", "Дефицитный (ресурс)",
             "Поставка силоса кукурузного уменьшена на 20%",
             {"supply_only": {"silage": 0.8}}),
    Scenario("deficit_demand", "Дефицитный (спрос)",
             "Поголовье всех видов увеличено на 20%",
             {"herd": 1.2}),
    Scenario("stress", "Стрессовый",
             "Поголовье +30% одновременно с поставкой люцерны -30%",
             {"herd": 1.3, "supply_only": {"hay_alfalfa": 0.7}}),
    Scenario("stress_hard", "Проверка статуса (infeasible)",
             "Поголовье +60% одновременно с поставкой люцерны -40%",
             {"herd": 1.6, "supply_only": {"hay_alfalfa": 0.6}}),
]


@dataclass
class ScenarioResult:
    sid: str
    title: str
    description: str
    status: int
    status_text: str
    z: float | None
    delta_z: float | None
    delta_pct: float | None
    n_feeds_used: int
    cost_by_species: dict[str, float] = field(default_factory=dict)
    kg_by_feed: dict[str, float] = field(default_factory=dict)
    dm_by_species: dict[str, float] = field(default_factory=dict)
    elastic_total: float | None = None
    conflicts: list[tuple[str, float]] = field(default_factory=list)
    iterations: int = 0


def run_scenario(data: RationData, sc: Scenario, base_z: float | None) -> ScenarioResult:
    lp = build_model(data, scale=sc.scale)
    r = solve_lp(lp)
    if not r.ok:
        e = elastic_filter(lp)
        return ScenarioResult(
            sid=sc.sid, title=sc.title, description=sc.description,
            status=r.status, status_text=r.status_text, z=None,
            delta_z=None, delta_pct=None, n_feeds_used=0,
            elastic_total=e.total_violation,
            conflicts=e.violated, iterations=r.iterations,
        )

    df = solution_frame(data, r.x)
    cost_by_species = {
        s: float(df[df.species == s]["cost_rub_per_day"].sum()) for s in data.species
    }
    kg_by_feed = {
        j: float(df[df.feed == j]["kg_dm_per_day_total"].sum()) for j in data.feed_codes
    }
    dm_by_species = {
        s: float(df[df.species == s]["kg_dm_per_day_total"].sum()) for s in data.species
    }
    dz = None if base_z is None else float(r.fun - base_z)
    dpct = None if not base_z else 100.0 * dz / base_z
    return ScenarioResult(
        sid=sc.sid, title=sc.title, description=sc.description,
        status=r.status, status_text=r.status_text, z=float(r.fun),
        delta_z=dz, delta_pct=dpct,
        n_feeds_used=int(df["feed"].nunique()),
        cost_by_species=cost_by_species, kg_by_feed=kg_by_feed,
        dm_by_species=dm_by_species, iterations=r.iterations,
    )


# ---------------------------------------------------------------------------
# Теневые цены и диапазоны их устойчивости
# ---------------------------------------------------------------------------
def shadow_price_range(
    data: RationData,
    scale: dict,
    row_index: int,
    delta_max: float = 1.0,
    steps: int = 40,
) -> tuple[float, float]:
    """
    Численно находит границы изменения правой части b_i, при которых
    теневая цена строки row_index остаётся неизменной (базис не меняется).

    Возвращает (b_min, b_max) в абсолютных единицах правой части.
    """
    lp0 = build_model(data, scale=scale)
    r0 = solve_lp(lp0)
    y0 = float(r0.y_rows[row_index])
    b0 = float(lp0.rows[row_index].rhs)

    def price_at(b: float) -> float | None:
        lp = build_model(data, scale=scale)
        lp.rows[row_index].rhs = b
        r = solve_lp(lp)
        if not r.ok:
            return None
        return float(r.y_rows[row_index])

    def search(direction: int) -> float:
        """Максимальное |d| в направлении direction, где цена не изменилась."""
        lo, hi = 0.0, delta_max
        # расширяем hi, пока цена держится
        while True:
            y = price_at(b0 + direction * hi)
            if y is None or abs(y - y0) > 1e-6:
                break
            lo = hi
            hi *= 2.0
            if hi > 1e6:
                return direction * lo
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            y = price_at(b0 + direction * mid)
            if y is not None and abs(y - y0) <= 1e-6:
                lo = mid
            else:
                hi = mid
        return direction * lo

    d_plus = search(+1)
    d_minus = search(-1)
    return b0 + d_minus, b0 + d_plus


# ==========================================================================
# МОДУЛЬ: generate_data
# ==========================================================================

from pathlib import Path

import numpy as np
import pandas as pd

N, Q, Y = 26, 1, 26
VARIANT = 1 + ((17 * N + 7 * Q + Y) % 20)
SEED = 10000 + 100 * Q + N

LAB_TASK = (
    "Рацион кормления в зоопарке с требованием разнообразия: "
    "10 кормов, 5 норм, 3 вида животных"
)

# (код, название, группа, энергия МДж/кг СВ, протеин г/кг, клетчатка г/кг,
#  Ca г/кг, P г/кг, цена руб/кг СВ, лимит поставки кг СВ/сут)
FEEDS = [
    ("hay_grass", "Сено злаковое", "грубые", 8.50, 90.0, 280.0, 4.5, 2.0, 11.5, 120.0),
    ("hay_alfalfa", "Сено люцерновое", "грубые", 9.00, 150.0, 260.0, 14.0, 2.4, 14.2, 13.5),
    ("haylage", "Сенаж", "сочные", 9.20, 110.0, 250.0, 6.0, 3.0, 9.8, 140.0),
    ("silage", "Силос кукурузный", "сочные", 9.80, 75.0, 230.0, 3.5, 2.2, 7.6, 110.0),
    ("carrot", "Морковь", "сочные", 11.50, 60.0, 90.0, 4.0, 3.5, 19.5, 15.0),
    ("beet", "Свёкла кормовая", "сочные", 11.00, 55.0, 100.0, 2.5, 2.0, 8.9, 9.0),
    ("potato", "Картофель", "сочные", 13.00, 70.0, 40.0, 1.5, 2.5, 24.0, 8.0),
    ("compound", "Комбикорм", "концентраты", 13.50, 180.0, 70.0, 8.0, 6.0, 27.5, 55.0),
    ("meal", "Жмых подсолнечный", "концентраты", 14.50, 380.0, 130.0, 4.0, 10.0, 33.0, 45.0),
    ("fishmeal", "Рыбная мука", "животные корма", 15.00, 620.0, 5.0, 25.0, 30.0, 96.0, 12.0),
]

GROUPS = ["грубые", "сочные", "концентраты", "животные корма"]

# (код, название, поголовье, энергия МДж/гол, протеин г/гол, клетчатка г/гол,
#  Ca г/гол, P г/гол, СВ мин кг/гол, СВ макс кг/гол)
ANIMALS = [
    ("zebra", "Зебра", 25, 95.0, 900.0, 2200.0, 45.0, 30.0, 8.0, 14.0),
    ("primate", "Макака", 60, 12.0, 180.0, 250.0, 8.0, 5.0, 1.2, 2.4),
    ("ostrich", "Страус", 18, 28.0, 350.0, 500.0, 20.0, 12.0, 1.8, 3.2),
]

DIVERSITY = {
    "грубые": (0.30, 0.10, 0.15),
    "сочные": (0.20, 0.40, 0.20),
    "концентраты": (0.10, 0.25, 0.25),
    "животные корма": (0.00, 0.03, 0.05),
}

UMAX_SHARE = {
    "hay_grass": 0.45, "hay_alfalfa": 0.45, "haylage": 0.45, "silage": 0.45,
    "carrot": 0.15, "beet": 0.20, "potato": 0.12,
    "compound": 0.30, "meal": 0.15, "fishmeal": 0.08,
}

FEED_PARAMS = ["name", "group", "energy_mj_per_kg_dm", "protein_g_per_kg_dm",
               "fiber_g_per_kg_dm", "ca_g_per_kg_dm", "p_g_per_kg_dm",
               "price_rub_per_kg_dm", "supply_kg_dm_per_day"]
ANIMAL_PARAMS = ["name", "herd", "energy_mj_per_head_day", "protein_g_per_head_day",
                 "fiber_g_per_head_day", "ca_g_per_head_day", "p_g_per_head_day",
                 "dm_min_kg_per_head_day", "dm_max_kg_per_head_day"]


def build_tables() -> dict[str, pd.DataFrame]:
    """Строит четыре таблицы данных варианта (детерминированно по seed)."""
    rng = np.random.default_rng(SEED)

    feeds = []
    for code, name, group, e, pr, fi, ca, p, price, sup in FEEDS:
        def noisy(v: float, nd: int) -> float:
            return round(float(v * (1.0 + rng.uniform(-0.05, 0.05))), nd)

        feeds.append(dict(
            feed=code, name=name, group=group,
            energy_mj_per_kg_dm=noisy(e, 2),
            protein_g_per_kg_dm=round(noisy(pr, 0), 1),
            fiber_g_per_kg_dm=round(noisy(fi, 0), 1),
            ca_g_per_kg_dm=round(noisy(ca, 1), 1),
            p_g_per_kg_dm=round(noisy(p, 1), 1),
            price_rub_per_kg_dm=round(noisy(price, 2), 2),
            supply_kg_dm_per_day=sup,
        ))

    animals = []
    for code, name, herd, e, pr, fi, ca, p, dmin, dmax in ANIMALS:
        animals.append(dict(
            species=code, name=name, herd=herd,
            energy_mj_per_head_day=e, protein_g_per_head_day=pr,
            fiber_g_per_head_day=fi, ca_g_per_head_day=ca,
            p_g_per_head_day=p, dm_min_kg_per_head_day=dmin,
            dm_max_kg_per_head_day=dmax,
        ))

    species = [a[0] for a in ANIMALS]
    diversity = [
        dict(feed_group=g, species=species[i], min_share_dm=DIVERSITY[g][i])
        for g in GROUPS for i in range(len(species))
    ]

    limits = [
        dict(feed=code, species=s, max_kg_dm_per_head_day=round(UMAX_SHARE[code] * dmax, 2))
        for code in [f[0] for f in FEEDS]
        for s, _n, _h, *_rest, dmax in ANIMALS
    ]

    return {
        "feed": pd.DataFrame(feeds),
        "species": pd.DataFrame(animals),
        "diversity": pd.DataFrame(diversity),
        "limit": pd.DataFrame(limits),
    }


def write_variant_csv(path: Path) -> pd.DataFrame:
    """Записывает данные варианта в один CSV в длинном формате."""
    tables = build_tables()
    rows: list[dict] = []

    def add(block: str, row_id: str, param: str, value) -> None:
        rows.append(dict(block=block, row_id=row_id, param=param, value=value))

    for rec in tables["feed"].to_dict("records"):
        code = rec["feed"]
        for k in FEED_PARAMS:
            add("feed", code, k, rec[k])

    for rec in tables["species"].to_dict("records"):
        code = rec["species"]
        for k in ANIMAL_PARAMS:
            add("species", code, k, rec[k])

    for rec in tables["diversity"].to_dict("records"):
        add("diversity", f"{rec['feed_group']}|{rec['species']}",
            "min_share_dm", rec["min_share_dm"])

    for rec in tables["limit"].to_dict("records"):
        add("limit", f"{rec['feed']}|{rec['species']}",
            "max_kg_dm_per_head_day", rec["max_kg_dm_per_head_day"])

    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return df


def read_variant_csv(path: Path) -> dict[str, pd.DataFrame]:
    """Читает длинный CSV и восстанавливает четыре широкие таблицы."""
    df = pd.read_csv(path, encoding="utf-8", dtype={"row_id": str})
    numeric = pd.to_numeric(df["value"], errors="coerce")
    df["value"] = np.where(numeric.notna(), numeric, df["value"])

    tables: dict[str, pd.DataFrame] = {}
    for block, sub in df.groupby("block", sort=False):
        wide = (sub.pivot_table(index="row_id", columns="param", values="value",
                                aggfunc="first")
                .reset_index())
        for col in wide.columns:
            if col == "row_id":
                continue
            conv = pd.to_numeric(wide[col], errors="coerce")
            if conv.notna().all():
                wide[col] = conv
        tables[block] = wide

    feeds = tables["feed"].rename(columns={"row_id": "feed"})
    animals = tables["species"].rename(columns={"row_id": "species"})

    div = tables["diversity"].copy()
    div[["feed_group", "species"]] = div["row_id"].str.split("|", expand=True)
    div = div.drop(columns=["row_id"])

    lim = tables["limit"].copy()
    lim[["feed", "species"]] = lim["row_id"].str.split("|", expand=True)
    lim = lim.drop(columns=["row_id"])

    return {"feeds": feeds, "animals": animals, "diversity": div, "limits": lim}

# ==========================================================================
# 6. ГРАФИКИ ДЛЯ ОТЧЁТА (две сводные диаграммы)
# ==========================================================================

FEED_COLORS = {
    "hay_grass": "#8c7b6b", "hay_alfalfa": "#b5a642", "haylage": "#7f9a5b",
    "silage": "#4f7f3f", "carrot": "#e08a2e", "beet": "#a4306a",
    "potato": "#c8a86b", "compound": "#3d6fa5", "meal": "#7b4fa0",
    "fishmeal": "#c0453b",
}


def fig_plan(solution: pd.DataFrame, species_names: dict[str, str],
             nutr: pd.DataFrame, path: str = "fig_plan.png") -> str:
    """Рисунок 1: состав рациона (а) и выполнение норм (б)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.0))

    feeds = list(dict.fromkeys(solution["feed"]))
    species = list(dict.fromkeys(solution["species"]))
    bottom = np.zeros(len(species))
    for f in feeds:
        vals = np.array([
            solution[(solution.species == s) & (solution.feed == f)]["kg_dm_per_day_total"].sum()
            for s in species])
        if vals.sum() <= 0:
            continue
        ax1.bar([species_names.get(s, s) for s in species], vals, bottom=bottom,
                label=solution[solution.feed == f]["feed_name"].iloc[0],
                color=FEED_COLORS.get(f), edgecolor="white", linewidth=0.5)
        bottom += vals
    for i, total in enumerate(bottom):
        ax1.text(i, total * 1.01, f"{total:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_ylabel("кг сухого вещества в сутки")
    ax1.set_title("(а) Оптимальный суточный рацион")
    ax1.set_ylim(0, max(bottom) * 1.12)
    ax1.tick_params(axis="x", labelsize=8)
    ax1.legend(fontsize=6.6, ncol=3, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, -0.10))

    piv = nutr.pivot_table(index="nutrient", columns="species", values="ratio")
    order = ["Обменная энергия", "Сырой протеин", "Сырая клетчатка", "Кальций", "Фосфор"]
    piv = piv.reindex(order)
    width = 0.8 / len(piv.columns)
    for k, s in enumerate(piv.columns):
        ax2.bar(np.arange(len(piv.index)) + k * width, piv[s].values * 100, width,
                label=species_names.get(s, s))
    ax2.axhline(100, color="black", linewidth=0.8, linestyle="--")
    ax2.set_xticks(np.arange(len(piv.index)) + width * (len(piv.columns) - 1) / 2)
    ax2.set_xticklabels(["энергия", "протеин", "клетчатка", "Ca", "P"], fontsize=8)
    ax2.set_ylabel("факт / норма, %")
    ax2.set_title("(б) Выполнение норм кормления")
    ax2.set_ylim(90, 135)
    ax2.legend(fontsize=7, frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGURES / path)
    plt.close(fig)
    return path


def fig_prices(shadow_plot: pd.DataFrame, xs, zs, y_silage: float, b_silage: float,
               lo: float, hi: float, path: str = "fig_prices.png") -> str:
    """Рисунок 2: теневые цены (а) и чувствительность к лимиту силоса (б)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.6))

    d = shadow_plot[(shadow_plot["group"].isin(["R1", "R6"])) &
                    (shadow_plot["abs_y"] > 1e-9)].sort_values("abs_y")
    colors = ["#3d6fa5" if g == "R6" else "#c0453b" for g in d["group"]]
    ax1.barh(range(len(d)), d["abs_y"], color=colors)
    ax1.set_yticks(range(len(d)))
    ax1.set_yticklabels(d["name"], fontsize=6.6)
    for i, v in enumerate(d["abs_y"]):
        ax1.text(v, i, f" {v:.2f}", va="center", fontsize=6.4)
    ax1.set_xlim(0, d["abs_y"].max() * 1.18)
    ax1.set_xlabel("прирост стоимости при +1 к правой части, руб/сут")
    ax1.set_title("(а) Теневые цены активных ограничений")
    from matplotlib.patches import Patch
    ax1.legend(handles=[Patch(color="#c0453b", label="норма (R1)"),
                        Patch(color="#3d6fa5", label="лимит поставки (R6)")],
               fontsize=6.8, frameon=False, loc="lower right")

    ax2.plot(xs, zs, marker="o", markersize=3, color="#3d6fa5", label="z*(b)")
    ax2.axvline(lo, color="#c0453b", linestyle="--", linewidth=0.9)
    ax2.axvline(hi, color="#c0453b", linestyle="--", linewidth=0.9,
                label="границы действия цены")
    seg = [x for x in xs if lo - 1e-9 <= x <= hi + 1e-9]
    if seg:
        z0 = float(np.interp(b_silage, xs, zs))
        ax2.plot(seg, [z0 + y_silage * (x - b_silage) for x in seg],
                 color="black", linewidth=1.0, linestyle=":",
                 label=f"наклон y = {y_silage:.2f}")
    ax2.axvline(b_silage, color="grey", linewidth=0.8)
    ax2.set_xlabel("лимит поставки силоса, кг СВ/сут")
    ax2.set_ylabel("стоимость рациона, руб/сут")
    ax2.set_title("(б) Чувствительность к лимиту поставки")
    ax2.legend(fontsize=6.8, frameon=False)

    fig.tight_layout()
    fig.savefig(FIGURES / path)
    plt.close(fig)
    return path


# ==========================================================================
# 7. ТАБЛИЦА РЕЗУЛЬТАТОВ (один CSV, длинный формат)
# ==========================================================================

def _scalar(v):
    if isinstance(v, (list, tuple)):
        return "; ".join(str(x) for x in v)
    if isinstance(v, dict):
        return "; ".join(f"{k}={x}" for k, x in v.items())
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def write_results_csv(summary: dict, path: Path) -> pd.DataFrame:
    """Сводит все таблицы результатов в один CSV: table, row_id, param, value."""
    rows: list[dict] = []

    def add(table: str, row_id: str, rec: dict) -> None:
        for k, v in rec.items():
            rows.append(dict(table=table, row_id=str(row_id), param=str(k),
                             value=_scalar(v)))

    add("model", "size", summary["model_size"])
    add("model", "solver", summary["solver"])

    for s, recs in summary["solution"]["ration_by_species"].items():
        for r in recs:
            add("solution", f"{r['feed']}|{s}", r)

    for r in summary["nutrients"]:
        add("nutrient", f"{r['species']}|{r['nutrient']}", r)

    for r in summary["shadow_prices"]["resources"]:
        add("shadow", r["name"], r)
    for r in summary["shadow_prices"]["diversity"]:
        add("diversity_price", r["name"], r)
    for r in summary["zeros"]["items"]:
        add("zero_variable", r["var"], r)
    for r in summary["scenarios"]:
        add("scenario", r["sid"], r)
    add("verification", "checks", summary["verification"])

    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", float_format="%.6g")
    return df


# ==========================================================================
# 8. ЗАПУСК
# ==========================================================================

ROW_GROUP = {
    "nutrient": ("R1", "нормы питательности"),
    "dm_min": ("R2", "минимум объёма рациона"),
    "dm_max": ("R3", "максимум объёма рациона"),
    "diversity": ("R4", "разнообразие"),
    "limit": ("R5", "предел скармливания"),
    "supply": ("R6", "лимит поставки"),
}


def build_var_index(data) -> dict[tuple[str, str], int]:
    return {(j, s): i for i, (s, j) in enumerate(
        (s, j) for s in data.species for j in data.feed_codes)}


def variant_info() -> dict:
    """Сведения о варианте (без отдельного JSON-файла)."""
    return dict(
        N=N, Q=Q, Y=Y, variant=VARIANT, seed=SEED, lab="ЛР № 1", task=LAB_TASK,
        scale=dict(feeds=len(FEEDS), species=len(ANIMALS), nutrients=5),
        formula="V = 1 + ((17*N + 7*Q + Y) mod 20)",
        seed_formula="seed = 10000 + 100*Q + N",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="ЛР № 1: рацион зоопарка (ЛП)")
    ap.add_argument("--no-plots", action="store_true", help="без графиков")
    args = ap.parse_args()

    ensure_dirs()
    variant = variant_info()

    data_path = DATA / "variant16.csv"
    if not data_path.exists():
        print(f"генерация данных варианта (seed = {SEED}) -> {data_path.name}")
        write_variant_csv(data_path)
    data = load_data()
    species_names = dict(zip(data.animals["species"], data.animals["name"]))

    # ---------------- базовое решение ----------------
    lp = build_model(data)
    res = solve_lp(lp, disp=True)

    log_text = (
        "== HiGHS, базовый сценарий ==\n"
        f"переменных: {len(lp.var_names)}, строк: {len(lp.rows)}\n"
        f"статус: {res.status} ({res.status_text})\n"
        f"итераций симплекса: {res.iterations}\n"
        f"время: {res.wall_time_s:.4f} с\n\n" + res.log)
    (RESULTS / "solver_log.txt").write_text(log_text, encoding="utf-8")

    print(f"статус: {res.status} ({res.status_text}), z* = {res.fun:.2f} руб/сут, "
          f"итераций {res.iterations}")
    if not res.ok:
        print("Базовый сценарий не решён - дальнейшие шаги невозможны.")
        return

    # ---------------- независимая проверка ----------------
    ver = verify(lp, res.x, res.fun, res.y_rows, res.reduced_costs)
    print(f"независимая проверка: {'ПРОЙДЕНА' if ver.passed else 'НЕ ПРОЙДЕНА'}, "
          f"max нарушение {ver.max_violation:.2e}, зазор двойственности {ver.duality_gap:.2e}")

    # ---------------- решение в предметных терминах ----------------
    sol = solution_frame(data, res.x)
    vi = build_var_index(data)
    nutr = nutrient_satisfaction(data, res.x, vi)

    # ---------------- теневые цены ----------------
    shadow_rows = []
    for i, row in enumerate(lp.rows):
        lhs = sum(v * res.x[j] for j, v in row.coefs.items())
        slack = lhs - row.rhs if row.kind == "ge" else row.rhs - lhs
        grp, grp_name = ROW_GROUP[row.sense.split(":")[0]]
        shadow_rows.append(dict(
            idx=i, name=row.name, group=grp, group_name=grp_name,
            kind=">=" if row.kind == "ge" else "<=", sense=row.sense,
            rhs=row.rhs, lhs=lhs, slack=slack,
            active=abs(slack) <= 1e-7 * max(1.0, abs(row.rhs)),
            y=float(res.y_rows[i]), abs_y=abs(float(res.y_rows[i])), unit=row.unit))
    shadow = pd.DataFrame(shadow_rows)

    candidates = shadow[(shadow["active"]) & (shadow["abs_y"] > 1e-9) &
                        (shadow["group"].isin(["R1", "R6"]))]
    key_rows = pd.concat([
        candidates[candidates["group"] == "R6"].nlargest(2, "abs_y"),
        candidates[candidates["group"] == "R1"].nlargest(3, "abs_y"),
    ]).drop_duplicates(subset="idx")

    ranges = {}
    for _, r in key_rows.iterrows():
        lo_b, hi_b = shadow_price_range(data, {}, int(r["idx"]))
        ranges[int(r["idx"])] = (float(lo_b), float(hi_b))
    shadow["b_min_valid"] = shadow["idx"].map(lambda i: ranges.get(i, (np.nan, np.nan))[0])
    shadow["b_max_valid"] = shadow["idx"].map(lambda i: ranges.get(i, (np.nan, np.nan))[1])

    # ---------------- вырожденность вершины ----------------
    active_vecs = []
    for i, row in enumerate(lp.rows):
        if bool(shadow.loc[shadow["idx"] == i, "active"].iloc[0]):
            v = np.zeros(len(lp.c))
            for j, coef in row.coefs.items():
                v[j] = coef
            active_vecs.append(v)
    n_zero = 0
    for j in range(len(lp.c)):
        if abs(res.x[j]) < 1e-9:
            v = np.zeros(len(lp.c))
            v[j] = 1.0
            active_vecs.append(v)
            n_zero += 1
    rank = int(np.linalg.matrix_rank(np.vstack(active_vecs), tol=1e-9))

    zeros = [{"var": name, "price": float(lp.c[j]),
              "reduced_cost": float(res.reduced_costs[j])}
             for j, name in enumerate(lp.var_names) if abs(res.x[j]) < 1e-9]
    zeros.sort(key=lambda d: -d["reduced_cost"])
    degenerate = len(active_vecs) > len(lp.c)

    # ---------------- сценарии ----------------
    base_z = res.fun
    results = [run_scenario(data, sc, base_z) for sc in SCENARIOS]

    predictions = {}
    for sc in SCENARIOS:
        lp_sc = build_model(data, scale=sc.scale)
        db = (np.array([r.rhs for r in lp_sc.rows])
              - np.array([r.rhs for r in lp.rows]))
        predictions[sc.sid] = float(res.y_rows @ db)

    # ---------------- чувствительность к лимиту силоса ----------------
    b_silage = float(data.feeds.set_index("feed").loc["silage", "supply_kg_dm_per_day"])
    idx_silage = int(shadow[shadow["sense"] == "supply:silage"]["idx"].iloc[0])
    y_silage = float(res.y_rows[idx_silage])
    lo_b, hi_b = ranges.get(idx_silage, (b_silage, b_silage))
    xs = np.round(np.arange(0.55 * b_silage, 1.65 * b_silage + 0.1, 2.0), 2)
    zs = []
    for b in xs:
        lp2 = build_model(data)
        lp2.rows[idx_silage].rhs = float(b)
        r2 = solve_lp(lp2)
        zs.append(float(r2.fun) if r2.ok else np.nan)

    # ---------------- графики ----------------
    feed_ru = dict(zip(data.feeds["feed"], data.feeds["name"]))
    sp_ru = {"zebra": "зебра", "primate": "приматы", "ostrich": "страусы"}

    def humanize(name: str) -> str:
        out = name
        for code, ru in feed_ru.items():
            out = out.replace(code, ru)
        for code, ru in sp_ru.items():
            out = out.replace(code, ru)
        return out

    shadow_plot = shadow.copy()
    shadow_plot["name"] = shadow_plot["name"].map(humanize)

    figs = {}
    if not args.no_plots:
        figs["plan"] = fig_plan(sol, species_names, nutr)
        figs["prices"] = fig_prices(shadow_plot, xs, zs, y_silage, b_silage, lo_b, hi_b)
        print("графики:", ", ".join(f"figures/{v}" for v in figs.values()))

    # ---------------- сводка ----------------
    active = shadow[shadow["active"]]
    dm_by_species = {s: float(sol[sol.species == s]["kg_dm_per_day_total"].sum())
                     for s in data.species}
    div_table = active[active["group"] == "R4"].copy()
    div_table["species"] = div_table["sense"].str.split(":").str[2]
    div_table["dm_species"] = div_table["species"].map(dm_by_species)
    div_table["cost_per_pp"] = div_table["y"] * 0.01 * div_table["dm_species"]

    summary = {
        "variant": variant,
        "model_size": {"variables": len(lp.var_names), "rows": len(lp.rows),
                       "nonzeros": int(sum(len(r.coefs) for r in lp.rows))},
        "solver": {
            "name": "HiGHS 1.8.0 (scipy.optimize.linprog, method='highs')",
            "status": res.status, "status_text": res.status_text,
            "message": res.message, "iterations": res.iterations,
            "wall_time_s": res.wall_time_s, "z_star": res.fun,
            "z_per_head": res.fun / float(data.animals["herd"].sum()),
        },
        "verification": {
            "passed": ver.passed, "nonnegativity_ok": ver.nonneg_ok,
            "rows_ok": ver.rows_ok, "max_violation": ver.max_violation,
            "z_recomputed": ver.z_recomputed, "z_solver": ver.z_solver,
            "z_abs_diff": ver.z_abs_diff, "dual_feasible": ver.dual_feasible,
            "dual_signs_ok": ver.dual_sign_ok,
            "max_dual_violation": ver.max_dual_violation,
            "complementarity_ok": ver.complementarity_ok,
            "complementarity_max": ver.max_complementarity,
            "strong_duality_ok": ver.strong_duality_ok,
            "dual_objective": ver.dual_objective, "duality_gap": ver.duality_gap,
            "reduced_costs_ok": ver.reduced_costs_ok,
            "max_reduced_cost_violation": ver.max_reduced_cost_violation,
        },
        "solution": {
            "z_star": res.fun,
            "feeds_used": sorted(sol["feed"].unique().tolist()),
            "feeds_unused": sorted(set(data.feed_codes) - set(sol["feed"].unique())),
            "cost_share_by_species": {
                s: float(sol[sol.species == s]["cost_rub_per_day"].sum() / res.fun)
                for s in data.species},
            "dm_share_by_species": dm_by_species,
            "ration_by_species": {
                s: sol[sol.species == s][
                    ["feed", "feed_name", "kg_dm_per_day_total", "kg_dm_per_head_day",
                     "cost_rub_per_day"]].round(4).to_dict("records")
                for s in data.species},
        },
        "active_constraints": {
            "count": int(len(active)),
            "by_group": active.groupby("group_name").size().to_dict(),
            "supply_active": active[active["group"] == "R6"]["name"].tolist(),
            "nutrient_active": active[active["group"] == "R1"]["name"].tolist(),
            "diversity_active": active[active["group"] == "R4"]["name"].tolist(),
            "zero_variables": n_zero, "rank_of_active_set": rank,
            "degenerate_vertex": bool(degenerate),
        },
        "zeros": {"count": len(zeros), "items": zeros[:12]},
        "shadow_prices": {
            "resources": active[active["group"].isin(["R1", "R6"])][
                ["name", "group", "kind", "rhs", "y", "b_min_valid", "b_max_valid",
                 "unit"]].round(4).to_dict("records"),
            "diversity": div_table[
                ["name", "y", "dm_species", "cost_per_pp"]].round(4).to_dict("records"),
            "silage": {"y": y_silage, "b": b_silage,
                       "b_min_valid": float(lo_b), "b_max_valid": float(hi_b)},
        },
        "nutrients": nutr.round(4).to_dict("records"),
        "scenarios": [{
            "sid": r.sid, "title": r.title, "description": r.description,
            "status": r.status, "status_text": r.status_text, "z": r.z,
            "delta_z": r.delta_z, "delta_pct": r.delta_pct,
            "linear_prediction": predictions.get(r.sid),
            "feeds_used": sorted([j for j, v in r.kg_by_feed.items() if v > 1e-9]),
            "cost_by_species": r.cost_by_species, "kg_by_feed": r.kg_by_feed,
            "dm_by_species": r.dm_by_species, "elastic_total": r.elastic_total,
            "conflicts": r.conflicts,
        } for r in results],
        "sensitivity": {"xs": xs.tolist(), "zs": zs, "b0": b_silage,
                        "y": y_silage, "lo": float(lo_b), "hi": float(hi_b)},
        "figures": figs,
        "data_tables": {
            "feeds": data.feeds.round(4).to_dict("records"),
            "animals": data.animals.round(4).to_dict("records"),
            "diversity": data.diversity.round(4).to_dict("records"),
        },
    }
    write_results_csv(summary, RESULTS / "results.csv")

    print("\nсценарии:")
    for r in results:
        z_txt = f"{r.z:9.1f}" if r.z is not None else "        -"
        print(f"  {r.title:34s} {r.status_text:22s} z = {z_txt}")
    print(f"\nрезультаты: {RESULTS / 'results.csv'}")
    print("графики:    results/figures/")


if __name__ == "__main__":
    main()
