# -*- coding: utf-8 -*-
"""
ЛР № 2. Транспортные и сетевые модели.
Балансировка запасов между складами розничной сети (8 складов, 4 недели).

Вариант V = 16 (N = 26, Q = 1, Y = 26), seed = 10126.

Один файл, разделённый на разделы:
    1) ДАННЫЕ      - генерация и загрузка данных варианта (CSV);
    2) МОДЕЛЬ      - сетевая ЛП: узлы (i,t), дуги перевозки и хранения;
    3) РЕШЕНИЕ     - вызов HiGHS, статусы, двойственные переменные;
    4) ПРОВЕРКА    - независимая проверка баланса, границ и потенциалов;
    5) СЦЕНАРИИ    - отказ дуги, рост спроса, стресс, предел по спросу;
    6) ЭВРИСТИКА   - жадная эвристика «сначала самые дешёвые маршруты»;
    7) ГРАФИКИ     - схема сети, недельные потоки, динамика;
    8) РЕЗУЛЬТАТЫ  - сводная таблица результатов в CSV;
    9) MAIN        - запуск полного цикла.

Запуск:  python lab2.py
"""

from __future__ import annotations

import argparse
import io
import time
import zlib
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Patch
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

    # ---- преобразование к виду scipy (A_ub x <= b_ub, A_eq x = b_eq) -----
    def to_scipy(self):
        ub_idx = [i for i, r in enumerate(self.rows) if r.kind != "eq"]
        eq_idx = [i for i, r in enumerate(self.rows) if r.kind == "eq"]

        A_ub = np.zeros((len(ub_idx), len(self.c)))
        b_ub = np.zeros(len(ub_idx))
        for k, i in enumerate(ub_idx):
            row = self.rows[i]
            sign = 1.0 if row.kind == "le" else -1.0
            for j, v in row.coefs.items():
                A_ub[k, j] = sign * v
            b_ub[k] = sign * row.rhs

        A_eq = np.zeros((len(eq_idx), len(self.c)))
        b_eq = np.zeros(len(eq_idx))
        for k, i in enumerate(eq_idx):
            row = self.rows[i]
            for j, v in row.coefs.items():
                A_eq[k, j] = v
            b_eq[k] = row.rhs

        return A_ub, b_ub, A_eq, b_eq, ub_idx, eq_idx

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


@dataclass
class NetworkData:
    warehouses: pd.DataFrame
    routes: pd.DataFrame
    demand: pd.DataFrame

    @property
    def codes(self) -> list[str]:
        return list(self.warehouses["code"])

    @property
    def weeks(self) -> list[int]:
        return sorted(self.demand["week"].unique())


def load_data() -> NetworkData:
    """Читает единственный CSV варианта и восстанавливает три таблицы."""
    tables = read_variant_csv(DATA / "variant16.csv")
    return NetworkData(
        warehouses=tables["warehouses"],
        routes=tables["routes"],
        demand=tables["demand"],
    )


def var_stock(i: str, t: int) -> str:
    return f"s[{i},{t}]"


def var_flow(arc: str, t: int) -> str:
    return f"x[{arc},{t}]"


def build_model(
    data: NetworkData,
    *,
    scale: dict | None = None,
    closed_arcs: set[str] | None = None,
    demand_mult: float = 1.0,
    final_share: float | None = None,
) -> LP:
    """Собирает ЛП балансировки запасов."""
    scale = scale or {}
    closed_arcs = closed_arcs or set()
    demand_mult = scale.get("demand_mult", demand_mult)
    weeks = data.weeks
    T = max(weeks)
    codes = data.codes

    wh = data.warehouses.set_index("code")
    routes = data.routes.set_index("arc")
    demand = data.demand.set_index(["warehouse", "week"])["demand"]

    def d(i: str, t: int) -> float:
        return float(demand.loc[(i, t)]) * demand_mult

    # ---------- индексация переменных ----------
    var_names: list[str] = []
    idx: dict[str, int] = {}

    arcs = list(routes.index)
    for t in weeks:
        for a in arcs:
            if a in closed_arcs:
                continue
            name = var_flow(a, t)
            idx[name] = len(var_names); var_names.append(name)
    for t in weeks:
        for i in codes:
            name = var_stock(i, t)
            idx[name] = len(var_names); var_names.append(name)

    c = np.zeros(len(var_names))
    for t in weeks:
        for a in arcs:
            name = var_flow(a, t)
            if name in idx:
                c[idx[name]] = float(routes.loc[a, "cost_rub_per_unit"])
    for t in weeks:
        for i in codes:
            c[idx[var_stock(i, t)]] = float(wh.loc[i, "holding"])

    rows: list[Row] = []

    # ---------- (B) баланс запаса ----------
    for t in weeks:
        for i in codes:
            coefs: dict[int, float] = {}
            coefs[idx[var_stock(i, t)]] = 1.0
            if t > 1:
                coefs[idx[var_stock(i, t - 1)]] = -1.0
            for a in arcs:
                if a in closed_arcs:
                    continue
                o, dd = routes.loc[a, "origin"], routes.loc[a, "destination"]
                if o == i:
                    coefs[idx[var_flow(a, t)]] = 1.0
                elif dd == i:
                    coefs[idx[var_flow(a, t)]] = -1.0
            rhs = -d(i, t)
            if t == 1:
                rhs += float(wh.loc[i, "stock0"])   # s[i,0] переносим вправо
            rows.append(Row(
                name=f"B баланс · {i} · нед.{t}", kind="eq",
                sense=f"balance:{i}:{t}", rhs=rhs, coefs=coefs, unit="ед."))

    # ---------- (S) ёмкость хранения ----------
    for t in weeks:
        for i in codes:
            rows.append(Row(
                name=f"S ёмкость · {i} · нед.{t}", kind="le",
                sense=f"capacity:{i}:{t}",
                rhs=float(wh.loc[i, "capacity"]),
                coefs={idx[var_stock(i, t)]: 1.0}, unit="ед."))

    # ---------- (A) пропускная способность ----------
    for t in weeks:
        for a in arcs:
            if a in closed_arcs:
                continue
            rows.append(Row(
                name=f"A маршрут {a} · нед.{t}", kind="le",
                sense=f"arc:{a}:{t}",
                rhs=float(routes.loc[a, "capacity_units_per_week"]),
                coefs={idx[var_flow(a, t)]: 1.0}, unit="ед./нед."))

    # ---------- (F) конечный запас ----------
    share = final_share if final_share is not None else 0.4
    for i in codes:
        rows.append(Row(
            name=f"F конечный запас · {i}", kind="ge",
            sense=f"final:{i}",
            rhs=share * float(wh.loc[i, "demand_base"]) * demand_mult,
            coefs={idx[var_stock(i, T)]: 1.0}, unit="ед."))

    ub = np.full(len(var_names), np.inf)
    return LP(c=c, rows=rows, var_names=var_names, ub=ub, sense="min")


def solution_frames(data: NetworkData, lp: LP, x: np.ndarray):
    """Возвращает (перевозки, запасы) в предметных терминах."""
    pos = {n: k for k, n in enumerate(lp.var_names)}
    wh = data.warehouses.set_index("code")
    routes = data.routes.set_index("arc")
    demand = data.demand.set_index(["warehouse", "week"])["demand"]

    flows = []
    for t in data.weeks:
        for arc in routes.index:
            name = var_flow(arc, t)
            if name not in pos:
                continue
            v = float(x[pos[name]])
            flows.append(dict(
                week=t, arc=arc,
                origin=routes.loc[arc, "origin"],
                destination=routes.loc[arc, "destination"],
                flow=v,
                capacity=float(routes.loc[arc, "capacity_units_per_week"]),
                cost_per_unit=float(routes.loc[arc, "cost_rub_per_unit"]),
                cost=v * float(routes.loc[arc, "cost_rub_per_unit"]),
                utilisation_pct=100 * v / float(routes.loc[arc, "capacity_units_per_week"]),
            ))
    flows = pd.DataFrame(flows)

    stocks = []
    for t in data.weeks:
        for i in data.codes:
            v = float(x[pos[var_stock(i, t)]])
            stocks.append(dict(
                week=t, warehouse=i, stock=v,
                capacity=float(wh.loc[i, "capacity"]),
                holding_cost=float(wh.loc[i, "holding"]),
                cost=v * float(wh.loc[i, "holding"]),
                demand=float(demand.loc[(i, t)]),
            ))
    stocks = pd.DataFrame(stocks)
    return flows, stocks


# ==========================================================================
# МОДУЛЬ: solve
# ==========================================================================

import io
import time
from contextlib import redirect_stdout
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class SolveResult:
    status: int
    status_text: str
    message: str
    x: np.ndarray | None
    fun: float | None
    y_rows: np.ndarray | None        # y_i = dz*/db_i
    reduced_costs: np.ndarray | None  # c_bar_j
    iterations: int
    log: str
    wall_time_s: float
    presolve: bool = True

    @property
    def ok(self) -> bool:
        return self.status == 0


def solve_lp(lp: LP, *, disp: bool = False, presolve: bool = True) -> SolveResult:
    A_ub, b_ub, A_eq, b_eq, ub_idx, eq_idx = lp.to_scipy()
    bounds = [(0.0, None if not np.isfinite(u) else float(u)) for u in lp.ub]

    buf = io.StringIO()
    t0 = time.perf_counter()
    with redirect_stdout(buf):
        res = linprog(
            lp.c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
            method="highs", options={"disp": disp, "presolve": presolve},
        )
    wall = time.perf_counter() - t0
    log = buf.getvalue()

    x = res.x if res.status == 0 else None
    y = None
    rc = None
    if res.status == 0:
        y = np.zeros(len(lp.rows))
        raw_ub = np.asarray(res.ineqlin.marginals, dtype=float)
        for k, i in enumerate(ub_idx):
            sign = 1.0 if lp.rows[i].kind == "le" else -1.0
            y[i] = raw_ub[k] * sign
        if len(eq_idx):
            y[eq_idx] = np.asarray(res.eqlin.marginals, dtype=float)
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
class Verification:
    tol: float
    max_balance_violation: float
    max_bound_violation: float
    nonneg_ok: bool
    balance_ok: bool
    bounds_ok: bool
    final_ok: bool
    z_recomputed: float
    z_solver: float
    z_abs_diff: float
    dual_feasible: bool
    max_dual_violation: float
    complementarity_ok: bool
    max_complementarity: float
    strong_duality_ok: bool
    dual_objective: float
    duality_gap: float
    potential_checks: int
    max_potential_violation: float
    balance_rows: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def passed(self) -> bool:
        return all([self.nonneg_ok, self.balance_ok, self.bounds_ok, self.final_ok,
                    self.dual_feasible, self.complementarity_ok,
                    self.strong_duality_ok,
                    self.max_potential_violation <= 1e-6])


def verify(data: NetworkData, lp: LP, x: np.ndarray, z_solver: float,
           y: np.ndarray | None = None,
           reduced_costs: np.ndarray | None = None,
           final_share: float = 0.4, demand_mult: float = 1.0,
           closed_arcs: set[str] | None = None) -> Verification:
    closed_arcs = closed_arcs or set()
    pos = {n: k for k, n in enumerate(lp.var_names)}
    wh = data.warehouses.set_index("code")
    routes = data.routes.set_index("arc")
    demand = data.demand.set_index(["warehouse", "week"])["demand"]
    weeks = data.weeks

    x = np.asarray(x, dtype=float)
    nonneg_ok = bool(np.all(x >= -TOL))

    # ---- 2) независимый пересчёт баланса --------------------------------
    rows = []
    max_bal = 0.0
    for t in weeks:
        for i in data.codes:
            inflow = 0.0
            outflow = 0.0
            for a in routes.index:
                if a in closed_arcs:
                    continue
                o, dd = routes.loc[a, "origin"], routes.loc[a, "destination"]
                name = var_flow(a, t)
                if name not in pos:
                    continue
                v = float(x[pos[name]])
                if o == i:
                    outflow += v
                elif dd == i:
                    inflow += v
            s_t = float(x[pos[var_stock(i, t)]])
            s_prev = (float(wh.loc[i, "stock0"]) if t == 1
                      else float(x[pos[var_stock(i, t - 1)]]))
            d = float(demand.loc[(i, t)]) * demand_mult
            residual = s_t - s_prev + outflow - inflow + d
            scale = max(1.0, abs(d), abs(s_t))
            max_bal = max(max_bal, abs(residual) / scale)
            rows.append(dict(warehouse=i, week=t, stock_prev=s_prev,
                             inflow=inflow, outflow=outflow, demand=d,
                             stock=s_t, residual=residual))
    bal_df = pd.DataFrame(rows)
    balance_ok = max_bal <= TOL

    # ---- 3) границы ------------------------------------------------------
    max_bound = 0.0
    for t in weeks:
        for a in routes.index:
            name = var_flow(a, t)
            if name not in pos:
                continue
            v = float(x[pos[name]])
            cap = float(routes.loc[a, "capacity_units_per_week"])
            max_bound = max(max_bound, max(0.0, v - cap), max(0.0, -v) / max(1.0, cap))
        for i in data.codes:
            v = float(x[pos[var_stock(i, t)]])
            cap = float(wh.loc[i, "capacity"])
            max_bound = max(max_bound, max(0.0, v - cap), max(0.0, -v) / max(1.0, cap))
    bounds_ok = max_bound <= TOL * 100  # абсолютно, в единицах потока

    # ---- 4) конечный запас ----------------------------------------------
    final_ok = True
    for i in data.codes:
        s_T = float(x[pos[var_stock(i, max(weeks))]])
        target = final_share * float(wh.loc[i, "demand_base"]) * demand_mult
        final_ok = final_ok and s_T >= target - TOL * max(1.0, target)

    # ---- 5) целевая функция ---------------------------------------------
    z_rec = float(lp.c @ x)
    transfer_cost = 0.0
    holding_cost = 0.0
    for t in weeks:
        for a in routes.index:
            name = var_flow(a, t)
            if name in pos:
                transfer_cost += float(x[pos[name]]) * float(routes.loc[a, "cost_rub_per_unit"])
        for i in data.codes:
            holding_cost += float(x[pos[var_stock(i, t)]]) * float(wh.loc[i, "holding"])

    dual_ok = comp_ok = strong_ok = True
    max_dual = max_comp = 0.0
    dual_obj = float("nan")
    gap = float("nan")
    max_pot = 0.0
    n_pot = 0

    if y is not None and reduced_costs is not None:
        # двойственная допустимость через приведённые стоимости
        for j in range(len(lp.c)):
            viol = -reduced_costs[j]  # rc должен быть >= 0
            max_dual = max(max_dual, max(0.0, viol))
            dual_ok = dual_ok and viol <= TOL * max(1.0, abs(lp.c[j]))

        # дополняющая нежёсткость: rc_j * x_j = 0 и y_i * s_i = 0
        for j in range(len(lp.c)):
            val = abs(reduced_costs[j] * x[j])
            max_comp = max(max_comp, val)
        for i, row in enumerate(lp.rows):
            lhs = sum(v * x[j] for j, v in row.coefs.items())
            slack = (lhs - row.rhs) if row.kind == "ge" else (row.rhs - lhs)
            if row.kind == "eq":
                continue
            max_comp = max(max_comp, abs(float(y[i]) * slack))
        comp_ok = max_comp <= 1e-6 * max(1.0, abs(z_solver))

        # сильная двойственность
        dual_obj = float(sum(y[i] * row.rhs for i, row in enumerate(lp.rows)
                             if row.kind != "eq"))
        dual_obj += float(sum(y[i] * row.rhs for i, row in enumerate(lp.rows)
                              if row.kind == "eq"))
        gap = dual_obj - z_solver
        strong_ok = abs(gap) <= 1e-6 * max(1.0, abs(z_solver))

        # ---- 7) потенциалы узлов ----
        pot_index = {(i, t): None for i in data.codes for t in weeks}
        for k, row in enumerate(lp.rows):
            if row.sense.startswith("balance"):
                _, i, t = row.sense.split(":")
                pot_index[(i, int(t))] = float(y[k])
        for t in weeks:
            for a in routes.index:
                if a in closed_arcs:
                    continue
                name = var_flow(a, t)
                if name not in pos:
                    continue
                v = float(x[pos[name]])
                cap = float(routes.loc[a, "capacity_units_per_week"])
                if v <= 1e-9 or v >= cap - 1e-9:
                    continue  # на границе: дополняющая нежёсткость не требует равенства
                o, dd = routes.loc[a, "origin"], routes.loc[a, "destination"]
                lhs = pot_index[(o, t)]
                rhs = pot_index[(dd, t)]
                if lhs is None or rhs is None:
                    continue
                err = abs(float(routes.loc[a, "cost_rub_per_unit"]) - (lhs - rhs))
                max_pot = max(max_pot, err)
                n_pot += 1

    return Verification(
        tol=TOL,
        max_balance_violation=float(max_bal),
        max_bound_violation=float(max_bound),
        nonneg_ok=nonneg_ok,
        balance_ok=balance_ok,
        bounds_ok=bounds_ok,
        final_ok=final_ok,
        z_recomputed=z_rec,
        z_solver=float(z_solver),
        z_abs_diff=abs(z_rec - z_solver),
        dual_feasible=dual_ok,
        max_dual_violation=float(max_dual),
        complementarity_ok=comp_ok,
        max_complementarity=float(max_comp),
        strong_duality_ok=strong_ok,
        dual_objective=dual_obj,
        duality_gap=gap,
        potential_checks=n_pot,
        max_potential_violation=float(max_pot),
        balance_rows=bal_df,
    )


# ==========================================================================
# МОДУЛЬ: diagnostics
# ==========================================================================

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class ShortageResult:
    total: float
    by_node: list[tuple[str, int, float]]
    ok: bool


def min_shortage(lp: LP, row_sense_prefix: str = "balance") -> ShortageResult:
    """Минимальный суммарный дефицит по строкам-балансам lp."""
    A_ub, b_ub, A_eq, b_eq, ub_idx, eq_idx = lp.to_scipy()
    m_eq = A_eq.shape[0]
    n = A_eq.shape[1]

    # балансы: A_eq x - v = b_eq  (v >= 0 - дефицит)
    A_aug = np.hstack([A_eq, -np.eye(m_eq)])
    A_ub_aug = np.hstack([A_ub, np.zeros((A_ub.shape[0], m_eq))])
    c_aug = np.concatenate([np.zeros(n), np.ones(m_eq)])
    bounds = [(0.0, None)] * n + [(0.0, None)] * m_eq

    res = linprog(c_aug, A_ub=A_ub_aug, b_ub=b_ub, A_eq=A_aug, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if res.status != 0:
        return ShortageResult(float("nan"), [], False)

    v = res.x[n:]
    nodes = []
    for k, i in enumerate(eq_idx):
        if v[k] > 1e-7:
            sense = lp.rows[i].sense
            parts = sense.split(":")
            if parts[0] == row_sense_prefix and len(parts) == 3:
                nodes.append((parts[1], int(parts[2]), float(v[k])))
    return ShortageResult(float(res.fun), nodes, True)


def max_feasible_demand_mult(data: NetworkData, *, closed_arcs=(), tol: float = 1e-3,
                             max_mult: float = 8.0, iters: int = 40) -> float:
    """Наибольший множитель спроса, при котором сеть ещё разрешима (бисекция)."""

    def feasible(m: float) -> bool:
        lp = build_model(data, demand_mult=m, closed_arcs=set(closed_arcs))
        return solve_lp(lp).ok

    lo, hi = 0.0, 0.5
    while feasible(hi) and hi < max_mult:
        lo, hi = hi, hi * 2.0
    for _ in range(iters):
        if hi - lo <= tol:
            break
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo


# ==========================================================================
# МОДУЛЬ: greedy
# ==========================================================================

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class GreedyResult:
    cost: float
    transfer_cost: float
    holding_cost: float
    unmet: list[tuple[str, int, float]] = field(default_factory=list)
    target_shortfall: dict[str, float] = field(default_factory=dict)
    flows: pd.DataFrame = field(default_factory=pd.DataFrame)
    stocks: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def feasible(self) -> bool:
        return not self.unmet and not self.target_shortfall

    @property
    def unmet_total(self) -> float:
        return float(sum(v for _, _, v in self.unmet))


def greedy(data: NetworkData, *, demand_mult: float = 1.0,
           closed_arcs: set[str] | None = None,
           final_share: float = 0.4,
           protect_target: bool = True) -> GreedyResult:
    closed = closed_arcs or set()
    wh = data.warehouses.set_index("code")
    routes = data.routes.set_index("arc")
    demand = data.demand.set_index(["warehouse", "week"])["demand"]
    T = max(data.weeks)

    stock = {i: float(wh.loc[i, "stock0"]) for i in data.codes}
    cap = {i: float(wh.loc[i, "capacity"]) for i in data.codes}
    hold = {i: float(wh.loc[i, "holding"]) for i in data.codes}
    target = {i: final_share * float(wh.loc[i, "demand_base"]) * demand_mult
              for i in data.codes}

    arcs = [(a, routes.loc[a, "origin"], routes.loc[a, "destination"],
             float(routes.loc[a, "cost_rub_per_unit"]),
             float(routes.loc[a, "capacity_units_per_week"]))
            for a in routes.index if a not in closed]

    flow_recs = []
    stock_recs = []
    unmet: list[tuple[str, int, float]] = []
    transfer_cost = 0.0
    holding_cost = 0.0

    for t in data.weeks:
        d = {i: float(demand.loc[(i, t)]) * demand_mult for i in data.codes}
        # неприкосновенный страховой запас: либо всегда, либо только в последнюю неделю
        need_target = {i: (target[i] if (t == T or protect_target) else 0.0)
                       for i in data.codes}

        # избыток и нехватка считаются до перевозок
        surplus = {i: max(0.0, stock[i] - d[i] - need_target[i]) for i in data.codes}
        lack = {i: max(0.0, d[i] + need_target[i] - stock[i]) for i in data.codes}
        # свободное место после продаж текущей недели
        room = {i: max(0.0, cap[i] - (stock[i] - d[i])) for i in data.codes}

        # все пары донор->получатель по возрастанию стоимости
        pairs = sorted(
            [(a, o, dst, cost, capa) for (a, o, dst, cost, capa) in arcs
             if surplus[o] > 1e-9 and lack[dst] > 1e-9],
            key=lambda e: e[3])
        used = {e[0]: 0.0 for e in arcs}
        for a, o, dst, cost, capa in pairs:
            qty = min(lack[dst], surplus[o], room[dst], capa - used[a])
            if qty <= 1e-9:
                continue
            lack[dst] -= qty
            surplus[o] -= qty
            room[dst] -= qty
            used[a] += qty
            stock[o] -= qty
            stock[dst] += qty
            transfer_cost += qty * cost
            flow_recs.append(dict(
                week=t, arc=a, origin=o, destination=dst, flow=qty,
                capacity=capa, cost_per_unit=cost, cost=qty * cost))

        for i in data.codes:
            stock[i] -= d[i]
            if stock[i] < -1e-6:
                unmet.append((i, t, -stock[i]))
                stock[i] = 0.0
            stock_recs.append(dict(week=t, warehouse=i, stock=stock[i],
                                   capacity=cap[i], demand=d[i]))
            holding_cost += stock[i] * hold[i]

    shortfall = {i: max(0.0, target[i] - stock[i]) for i in data.codes}
    shortfall = {i: v for i, v in shortfall.items() if v > 1e-6}

    return GreedyResult(
        target_shortfall=shortfall,
        cost=transfer_cost + holding_cost,
        transfer_cost=transfer_cost,
        holding_cost=holding_cost,
        unmet=unmet,
        flows=pd.DataFrame(flow_recs),
        stocks=pd.DataFrame(stock_recs),
    )


# ==========================================================================
# МОДУЛЬ: scenarios
# ==========================================================================

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scenario:
    sid: str
    title: str
    description: str
    closed_arcs: tuple[str, ...] = ()
    demand_mult: float = 1.0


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
    transfer_cost: float | None
    holding_cost: float | None
    total_flow: float | None
    saturated_arcs: int
    greedy_cost: float | None
    greedy_feasible: bool
    greedy_unmet_total: float
    greedy_shortfall: float
    greedy_gap_pct: float | None
    iterations: int
    shortage: float | None = None
    shortage_nodes: list | None = None
    flows: object = None
    stocks: object = None


def make_scenarios(data: NetworkData, base_flows) -> list[Scenario]:
    """Сценарии строятся после базового решения (отказ - самая загруженная дуга)."""
    busiest = None
    if base_flows is not None and len(base_flows):
        agg = base_flows.groupby("arc")["flow"].sum().sort_values(ascending=False)
        busiest = agg.index[0] if len(agg) and agg.iloc[0] > 0 else None

    scen = [Scenario("base", "Базовый", "Исходные запасы и спрос варианта")]
    if busiest:
        scen.append(Scenario(
            "arc_failure", "Отказ дуги",
            f"Закрыта самая загруженная дуга {busiest} на всех неделях",
            closed_arcs=(busiest,)))
    scen.append(Scenario("growth10", "Рост спроса +10%",
                         "Спрос всех складов увеличен на 10%", demand_mult=1.1))
    if busiest:
        scen.append(Scenario(
            "stress", "Стрессовый",
            f"Отказ дуги {busiest} одновременно с ростом спроса на 10%",
            closed_arcs=(busiest,), demand_mult=1.1))
    scen.append(Scenario("growth20", "Рост спроса +20%",
                         "Спрос всех складов увеличен на 20%", demand_mult=1.2))
    return scen


def run_scenario(data: NetworkData, sc: Scenario, base_z: float | None) -> ScenarioResult:
    lp = build_model(data, closed_arcs=set(sc.closed_arcs), demand_mult=sc.demand_mult)
    r = solve_lp(lp)

    g = greedy(data, demand_mult=sc.demand_mult, closed_arcs=set(sc.closed_arcs))

    if not r.ok:
        sh = min_shortage(lp)
        return ScenarioResult(
            sid=sc.sid, title=sc.title, description=sc.description,
            status=r.status, status_text=r.status_text, z=None, delta_z=None,
            delta_pct=None, transfer_cost=None, holding_cost=None,
            total_flow=None, saturated_arcs=0,
            greedy_cost=g.cost,
            greedy_feasible=g.feasible, greedy_unmet_total=g.unmet_total,
            greedy_shortfall=float(sum(g.target_shortfall.values())),
            greedy_gap_pct=None, iterations=r.iterations,
            shortage=sh.total, shortage_nodes=sh.by_node)

    flows, stocks = solution_frames(data, lp, r.x)
    dz = None if base_z is None else float(r.fun - base_z)
    dpct = None if not base_z else 100.0 * dz / base_z
    saturated = int(flows.loc[flows["flow"] >= flows["capacity"] - 1e-6, "arc"].nunique())
    gap = (None if not g.feasible or r.fun == 0
           else 100.0 * (g.cost - r.fun) / r.fun)
    return ScenarioResult(
        sid=sc.sid, title=sc.title, description=sc.description,
        status=r.status, status_text=r.status_text, z=float(r.fun),
        delta_z=dz, delta_pct=dpct,
        transfer_cost=float(flows["cost"].sum()),
        holding_cost=float(stocks["cost"].sum()),
        total_flow=float(flows["flow"].sum()),
        saturated_arcs=saturated,
        greedy_cost=g.cost,
        greedy_feasible=g.feasible, greedy_unmet_total=g.unmet_total,
        greedy_shortfall=float(sum(g.target_shortfall.values())),
        greedy_gap_pct=gap,
        iterations=r.iterations, flows=flows, stocks=stocks)


def demand_sweep(data: NetworkData, mults: np.ndarray, closed_arcs=()) -> list[float]:
    """Стоимость оптимума (NaN, если несовместно) при разных множителях спроса."""
    out = []
    for m in mults:
        lp = build_model(data, demand_mult=float(m), closed_arcs=set(closed_arcs))
        r = solve_lp(lp)
        out.append(float(r.fun) if r.ok else float("nan"))
    return out


# ==========================================================================
# МОДУЛЬ: plots
# ==========================================================================

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 160,
    "savefig.bbox": "tight",
})

# примерные географические координаты (долгота, широта)
GEO = {
    "MSK": (37.6, 55.75), "SPB": (30.3, 59.94), "NNV": (44.0, 56.33),
    "KZN": (49.1, 55.79), "VRN": (39.2, 51.67), "SAM": (50.15, 53.20),
    "RND": (39.7, 47.23), "EKB": (60.6, 56.84),
}


def draw_network(ax, data, flows_agg, *, title: str, labels: bool = True,
                 node_labels: bool = True, cap_scale: float = 1.0,
                 node_size: int = 200, font: float = 6.2):
    """Рисует сеть: дуги с подписями f/c, узлы подписаны кодами."""
    routes = data.routes.set_index("arc")

    for arc, row in routes.iterrows():
        x1, y1 = GEO[row["origin"]]
        x2, y2 = GEO[row["destination"]]
        f = float(flows_agg.get(arc, 0.0))
        cap = float(row["capacity_units_per_week"]) * cap_scale
        if f <= 1e-6:
            continue
        frac = min(1.0, f / cap) if cap else 0.0
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#2f4f7f",
                                    lw=0.9 + 2.2 * frac,
                                    alpha=0.45 + 0.5 * frac,
                                    shrinkA=22, shrinkB=22))
        if labels and frac >= 0.05:
            tpos = 0.30 + 0.10 * (zlib.crc32(arc.encode("utf-8")) % 3)
            mx, my = x1 + tpos * (x2 - x1), y1 + tpos * (y2 - y1)
            dx, dy = x2 - x1, y2 - y1
            length = max(1e-9, (dx ** 2 + dy ** 2) ** 0.5)
            px, py = -dy / length, dx / length
            side = 1.0 if row["origin"] < row["destination"] else -1.0
            ax.text(mx + side * px * 0.35, my + side * py * 0.35,
                    f"{f:.0f}/{cap:.0f}", fontsize=font, color="#1f3555",
                    ha="center", va="center", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.10", fc="white",
                              ec="none", alpha=0.82))

    xs = [GEO[c][0] for c in data.codes]
    ys = [GEO[c][1] for c in data.codes]
    for code in data.codes:
        x, y = GEO[code]
        if node_labels:
            ax.text(x, y, code, fontsize=font + 0.8, color="white",
                    ha="center", va="center", zorder=6, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.30", fc="#c94f4f",
                              ec="white", linewidth=0.8))
        else:
            ax.scatter([x], [y], s=node_size, color="#c94f4f", zorder=5,
                       edgecolor="white", linewidth=1.0)
    ax.set_title(title, fontsize=8.6)
    ax.set_xlim(min(xs) - 1.6, max(xs) + 1.6)
    ax.set_ylim(min(ys) - 1.2, max(ys) + 1.2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_network(data, flows, path: str = "fig_network.png") -> str:
    agg = flows.groupby("arc")["flow"].sum()
    weeks = len(data.weeks)
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    draw_network(ax, data, agg, cap_scale=weeks,
                 title="Сеть складов и суммарные перевозки за 4 недели "
                       "(подпись дуги: суммарный поток / пропускная способность за 4 недели, ед.)",
                 node_size=300, font=6.6)
    fig.savefig(FIGURES / path)
    plt.close(fig)
    return path


def fig_weekly(data, flows, path: str = "fig_weekly.png") -> str:
    """Четыре недели: потоки каждой недели на той же схеме сети."""
    weeks = data.weeks
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.2))
    for ax, t in zip(axes.ravel(), weeks):
        sub = flows[flows.week == t]
        agg = sub.groupby("arc")["flow"].sum()
        total = float(agg.sum())
        draw_network(ax, data, agg,
                     title=f"Неделя {t}: перевозки {total:.0f} ед. (f/c)",
                     node_size=150, font=6.0)
    fig.suptitle("Перевозки по неделям (подписи дуг: поток/пропускная способность, ед.)",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIGURES / path)
    plt.close(fig)
    return path


def _wrap2(s: str, n: int = 14) -> str:
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return "\n".join(lines)


# ==========================================================================
# МОДУЛЬ: generate_data
# ==========================================================================

from pathlib import Path

import numpy as np
import pandas as pd

N, Q, Y = 26, 1, 26
VARIANT = 1 + ((17 * N + 7 * Q + Y) % 20)
SEED = 10000 + 100 * Q + N

LAB_TASK = ("Балансировка запасов между складами розничной сети: "
            "8 складов, горизонт 4 недели")

# (код, название, базовый недельный спрос, начальный запас, ёмкость,
#  стоимость хранения руб/(ед·нед))
WAREHOUSES = [
    ("MSK", "Москва", 520, 4500, 5600, 0.30),
    ("SPB", "Санкт-Петербург", 380, 3000, 3900, 0.34),
    ("NNV", "Нижний Новгород", 260, 900, 1400, 0.24),
    ("KZN", "Казань", 240, 700, 1300, 0.20),
    ("VRN", "Воронеж", 220, 800, 1250, 0.22),
    ("SAM", "Самара", 200, 700, 1200, 0.19),
    ("RND", "Ростов-на-Дону", 230, 800, 1250, 0.26),
    ("EKB", "Екатеринбург", 210, 600, 1250, 0.28),
]

# (склад A, склад B, расстояние км)
ROUTES = [
    ("MSK", "SPB", 650), ("MSK", "NNV", 400), ("MSK", "VRN", 480),
    ("MSK", "KZN", 720), ("MSK", "SAM", 900), ("MSK", "RND", 900),
    ("SPB", "NNV", 900), ("SPB", "EKB", 1900), ("NNV", "KZN", 340),
    ("NNV", "VRN", 520), ("NNV", "SAM", 600), ("KZN", "SAM", 330),
    ("KZN", "EKB", 900), ("VRN", "RND", 500), ("VRN", "SAM", 700),
    ("SAM", "EKB", 800), ("SAM", "RND", 900), ("RND", "EKB", 1700),
]

SEASON = [1.00, 1.05, 0.95, 1.15]

WAREHOUSE_PARAMS = ["name", "demand_base", "stock0", "capacity", "holding"]
ROUTE_PARAMS = ["origin", "destination", "distance_km", "cost_rub_per_unit",
                "capacity_units_per_week"]
DEMAND_PARAMS = ["warehouse", "week", "demand"]


def build_tables() -> dict[str, pd.DataFrame]:
    """Строит три таблицы данных варианта (детерминированно по seed)."""
    rng = np.random.default_rng(SEED)

    warehouses = pd.DataFrame(
        [dict(code=c, name=n, demand_base=d, stock0=s, capacity=cap, holding=h)
         for c, n, d, s, cap, h in WAREHOUSES])

    # важно: сначала спрос, потом маршруты - порядок обращений к rng фиксирован
    demand_rows = []
    for code, _n, base, *_rest in WAREHOUSES:
        for t, k in enumerate(SEASON, start=1):
            noise = 1.0 + rng.uniform(-0.06, 0.06)
            demand_rows.append(dict(warehouse=code, week=t,
                                    demand=float(round(base * k * noise))))
    demand = pd.DataFrame(demand_rows)

    route_rows = []
    for a, b, dist in ROUTES:
        for (u, v) in ((a, b), (b, a)):
            tariff = 0.35 + rng.uniform(0.0, 0.20)
            route_rows.append(dict(
                arc=f"{u}->{v}", origin=u, destination=v, distance_km=dist,
                cost_rub_per_unit=float(round(tariff * dist / 100.0, 2)),
                capacity_units_per_week=float(round(180 + 0.09 * dist))))
    routes = pd.DataFrame(route_rows)

    return {"warehouse": warehouses, "route": routes, "demand": demand}


def write_variant_csv(path: Path) -> pd.DataFrame:
    """Записывает данные варианта в один CSV в длинном формате."""
    tables = build_tables()
    rows: list[dict] = []

    def add(block: str, row_id: str, param: str, value) -> None:
        rows.append(dict(block=block, row_id=row_id, param=param, value=value))

    for rec in tables["warehouse"].to_dict("records"):
        code = rec["code"]
        for k in WAREHOUSE_PARAMS:
            add("warehouse", code, k, rec[k])

    for rec in tables["route"].to_dict("records"):
        arc = rec["arc"]
        for k in ROUTE_PARAMS:
            add("route", arc, k, rec[k])

    for rec in tables["demand"].to_dict("records"):
        add("demand", f"{rec['warehouse']}|{rec['week']}", "demand", rec["demand"])

    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return df


def read_variant_csv(path: Path) -> dict[str, pd.DataFrame]:
    """Читает длинный CSV и восстанавливает три широкие таблицы."""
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

    warehouses = tables["warehouse"].rename(columns={"row_id": "code"})

    routes = tables["route"].rename(columns={"row_id": "arc"})
    routes["arc"] = routes["arc"].astype(str)

    demand = tables["demand"]
    demand[["warehouse", "week"]] = demand["row_id"].str.split("|", expand=True)
    demand["week"] = demand["week"].astype(int)
    demand = demand.drop(columns=["row_id"])

    return {"warehouses": warehouses, "routes": routes, "demand": demand}

# ==========================================================================
# 7. ДИНАМИКА: ЗАПАСЫ, СЦЕНАРИИ, ПРЕДЕЛ ПО СПРОСУ
# ==========================================================================

def fig_dynamics(data, stocks: pd.DataFrame, scen: pd.DataFrame, base_z: float,
                 mults, zs, m_max: float, path: str = "fig_dynamics.png") -> str:
    """Рисунок 3: динамика запасов (а), сценарии (б), предел по спросу (в)."""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(7.2, 8.6))

    piv = stocks.pivot_table(index="week", columns="warehouse", values="stock")
    for c in piv.columns:
        ax1.plot(piv.index, piv[c], marker="o", markersize=3.0, label=c, linewidth=1.2)
    ax1.set_xlabel("неделя")
    ax1.set_ylabel("запас на конец недели, ед.")
    ax1.set_title("(а) Динамика запасов")
    ax1.set_xticks(list(piv.index))
    ax1.legend(fontsize=6.2, ncol=2, frameon=False, loc="upper right")

    d = scen.dropna(subset=["z"])
    bars = ax2.bar(range(len(d)), d["z"],
                   color=["#3d6fa5"] + ["#c0453b"] * (len(d) - 1))
    ax2.axhline(base_z, color="black", linestyle=":", linewidth=0.8)
    for i, (v, p_) in enumerate(zip(d["z"], d["delta_pct"])):
        txt = f"{v:,.0f}".replace(",", " ")
        if i > 0 and p_ is not None:
            txt += f"\n({p_:+.1f}%)"
        ax2.text(i, v * 1.01, txt, ha="center", va="bottom", fontsize=6.4)
    labels = []
    for t in d["title"]:
        labels.append("\n".join(
            [t[i:i + 12] for i in range(0, len(t), 12)]))
    ax2.set_xticks(range(len(d)))
    ax2.set_xticklabels(labels, fontsize=6.2)
    ax2.set_ylabel("затраты, руб")
    ax2.set_title("(б) Затраты по сценариям")
    ax2.set_ylim(0, d["z"].max() * 1.20)

    ax3.plot(np.array(mults) * 100, zs, marker="o", markersize=2.6, color="#3d6fa5")
    ax3.axvline(m_max * 100, color="#c0453b", linestyle="--", linewidth=0.9)
    ax3.axvline(100, color="grey", linestyle=":", linewidth=0.9)
    ax3.text(m_max * 100 - 1.5, float(np.nanmin(zs)) + 0.55 * (
        float(np.nanmax(zs)) - float(np.nanmin(zs))),
        f"предел\n{m_max * 100:.1f}%", color="#c0453b", fontsize=6.8, ha="right")
    ax3.set_xlabel("спрос, % от базового")
    ax3.set_ylabel("оптимальные затраты, руб")
    ax3.set_title("(в) Предел сети по спросу")

    fig.tight_layout()
    fig.savefig(FIGURES / path)
    plt.close(fig)
    return path


# ==========================================================================
# 8. ТАБЛИЦА РЕЗУЛЬТАТОВ (один CSV, длинный формат)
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
    add("verification", "checks", summary["verification"])

    for rec in summary["bottlenecks"]["top_utilisation"]:
        add("arc_utilisation", rec["arc"], rec)
    for rec in summary["bottlenecks"]["capacity_dual_top"]:
        add("arc_dual", f"{rec['arc']}|{rec['week']}", rec)
    for rec in summary["potentials_week4"]:
        add("node_potential", f"{rec['warehouse']}|{rec['week']}", rec)
    for rec in summary["data_tables"]["warehouses"]:
        add("warehouse", rec["code"], rec)
    for rec in summary["data_tables"]["routes"]:
        add("route", rec["arc"], rec)
    add("greedy", "base", summary["greedy"])
    for rec in summary["scenarios"]:
        add("scenario", rec["sid"], rec)
    add("demand_limit", "sweep", summary["demand_limit"])
    for step, (m, z) in enumerate(zip(summary["sweep"]["mults"], summary["sweep"]["z"])):
        add("demand_sweep", f"{m:.3f}", {"demand_mult": m, "z": z})

    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", float_format="%.6g")
    return df


# ==========================================================================
# 9. ЗАПУСК
# ==========================================================================

def variant_info() -> dict:
    """Сведения о варианте (без отдельного JSON-файла)."""
    return dict(
        N=N, Q=Q, Y=Y, variant=VARIANT, seed=SEED, lab="ЛР № 2", task=LAB_TASK,
        scale=dict(warehouses=len(WAREHOUSES), weeks=len(SEASON),
                   routes=len(ROUTES), arcs=2 * len(ROUTES)),
        formula="V = 1 + ((17*N + 7*Q + Y) mod 20)",
        seed_formula="seed = 10000 + 100*Q + N",
        horizon_weeks=len(SEASON), season_profile=SEASON, final_target_share=0.4,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="ЛР № 2: балансировка запасов (сеть)")
    ap.add_argument("--no-plots", action="store_true", help="без графиков")
    args = ap.parse_args()

    ensure_dirs()
    variant = variant_info()

    data_path = DATA / "variant16.csv"
    if not data_path.exists():
        print(f"генерация данных варианта (seed = {SEED}) -> {data_path.name}")
        write_variant_csv(data_path)
    data = load_data()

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

    print(f"статус: {res.status} ({res.status_text}), z* = {res.fun:.2f} руб, "
          f"итераций {res.iterations}")
    if not res.ok:
        return

    # ---------------- независимая проверка ----------------
    ver = verify(data, lp, res.x, res.fun, res.y_rows, res.reduced_costs)
    print(f"проверка: {'ПРОЙДЕНА' if ver.passed else 'НЕ ПРОЙДЕНА'} | "
          f"баланс {ver.max_balance_violation:.2e} | зазор двойств. "
          f"{ver.duality_gap:.2e} | потенциалы: {ver.potential_checks} дуг, "
          f"max ошибка {ver.max_potential_violation:.2e}")

    # ---------------- решение и узкие места ----------------
    flows, stocks = solution_frames(data, lp, res.x)

    routes = data.routes.set_index("arc")
    flows["saturated_week"] = flows["flow"] >= flows["capacity"] - 1e-6
    agg = flows.groupby("arc", as_index=False)[["flow", "cost"]].sum()
    agg["capacity_per_week"] = agg["arc"].map(
        routes["capacity_units_per_week"]).astype(float)
    agg["capacity_horizon"] = agg["capacity_per_week"] * len(data.weeks)
    agg["utilisation_pct"] = 100 * agg["flow"] / agg["capacity_horizon"]
    agg["weeks_saturated"] = agg["arc"].map(
        flows.groupby("arc")["saturated_week"].sum()).astype(int)
    agg["saturated"] = agg["weeks_saturated"] > 0
    agg = agg.sort_values("flow", ascending=False)
    saturated = agg[agg["saturated"]].sort_values("weeks_saturated", ascending=False)

    arc_rows = [(k, r) for k, r in enumerate(lp.rows) if r.sense.startswith("arc")]
    arc_duals = pd.DataFrame([
        {"arc": r.sense.split(":")[1], "week": int(r.sense.split(":")[2]),
         "capacity": r.rhs, "y": float(res.y_rows[k])}
        for k, r in arc_rows])
    arc_duals["price_abs"] = arc_duals["y"].abs()

    pot = [(r.sense.split(":")[1], int(r.sense.split(":")[2]), float(res.y_rows[k]))
           for k, r in enumerate(lp.rows) if r.sense.startswith("balance")]
    potentials = pd.DataFrame(pot, columns=["warehouse", "week", "potential"])

    # ---------------- жадная эвристика ----------------
    g = greedy(data)
    greedy_rec = {
        "cost": g.cost, "transfer_cost": g.transfer_cost,
        "holding_cost": g.holding_cost, "feasible": g.feasible,
        "unmet": g.unmet_total,
        "target_shortfall_total": float(sum(g.target_shortfall.values())),
        "gap_vs_lp_pct": 100 * (g.cost - res.fun) / res.fun,
    }

    # ---------------- сценарии ----------------
    scen = make_scenarios(data, flows)
    results = [run_scenario(data, sc, res.fun) for sc in scen]

    # ---------------- предел по спросу ----------------
    m_max = max_feasible_demand_mult(data)
    mults = np.round(np.arange(0.85, 1.35, 0.025), 4)
    zs = demand_sweep(data, mults)
    print(f"предельный рост спроса: {(m_max - 1) * 100:.2f}%")

    # ---------------- графики ----------------
    scen_df = pd.DataFrame([{
        "title": r.title, "z": r.z, "delta_pct": r.delta_pct} for r in results])
    figs = {}
    if not args.no_plots:
        figs["network"] = fig_network(data, flows)
        figs["weekly"] = fig_weekly(data, flows)
        figs["dynamics"] = fig_dynamics(data, stocks, scen_df, res.fun,
                                        mults, zs, m_max)
        print("графики:", ", ".join(f"figures/{v}" for v in figs.values()))

    # ---------------- сводка ----------------
    summary = {
        "variant": variant,
        "model_size": {
            "variables": len(lp.var_names), "rows": len(lp.rows),
            "nonzeros": int(sum(len(r.coefs) for r in lp.rows)),
            "arcs": int(len(data.routes)), "warehouses": len(data.codes),
            "weeks": len(data.weeks),
            "total_demand": float(data.demand["demand"].sum()),
            "total_stock0": float(data.warehouses["stock0"].sum()),
        },
        "solver": {
            "name": "HiGHS 1.8.0 (scipy.optimize.linprog, method='highs')",
            "status": res.status, "status_text": res.status_text,
            "iterations": res.iterations, "wall_time_s": res.wall_time_s,
            "z_star": res.fun,
            "transfer_cost": float(flows["cost"].sum()),
            "holding_cost": float(stocks["cost"].sum()),
            "transfer_share": float(flows["cost"].sum() / res.fun),
        },
        "verification": {
            "passed": ver.passed,
            "max_balance_violation": ver.max_balance_violation,
            "balance_ok": ver.balance_ok, "bounds_ok": ver.bounds_ok,
            "duality_gap": ver.duality_gap,
            "potential_checks": ver.potential_checks,
            "max_potential_violation": ver.max_potential_violation,
            "complementarity_max": ver.max_complementarity,
        },
        "bottlenecks": {
            "saturated_arcs": saturated["arc"].tolist(),
            "n_saturated": int(len(saturated)),
            "top_utilisation": agg.head(10)[
                ["arc", "flow", "capacity_horizon", "utilisation_pct"]].round(2).to_dict("records"),
            "capacity_dual_top": arc_duals.nlargest(10, "price_abs")[
                ["arc", "week", "capacity", "y"]].round(4).to_dict("records"),
        },
        "greedy": {k: _scalar(v) for k, v in greedy_rec.items()},
        "scenarios": [{
            "sid": r.sid, "title": r.title, "description": r.description,
            "status": r.status, "status_text": r.status_text, "z": r.z,
            "delta_z": r.delta_z, "delta_pct": r.delta_pct,
            "transfer_cost": r.transfer_cost, "holding_cost": r.holding_cost,
            "total_flow": r.total_flow, "saturated_arcs": r.saturated_arcs,
            "greedy_cost": r.greedy_cost, "greedy_gap_pct": r.greedy_gap_pct,
            "greedy_unmet": r.greedy_unmet_total,
            "greedy_shortfall": r.greedy_shortfall,
            "greedy_feasible": r.greedy_feasible,
            "shortage": r.shortage, "shortage_nodes": r.shortage_nodes or [],
        } for r in results],
        "demand_limit": {"max_multiplier": m_max,
                         "max_growth_pct": (m_max - 1) * 100},
        "sweep": {"mults": mults.tolist(), "z": zs},
        "potentials_week4": potentials[potentials["week"] == 4].round(4).to_dict("records"),
        "figures": figs,
        "data_tables": {
            "warehouses": data.warehouses.round(4).to_dict("records"),
            "routes": data.routes.round(4).to_dict("records"),
        },
        "flows": flows.round(4).to_dict("records"),
        "stocks": stocks.round(4).to_dict("records"),
        "flows_week1": flows[(flows.week == 1) & (flows.flow > 1e-6)][
            ["arc", "flow", "capacity"]].round(2).to_dict("records"),
    }
    write_results_csv(summary, RESULTS / "results.csv")

    print("\nсценарии:")
    for r in results:
        z_txt = f"{r.z:9.0f}" if r.z is not None else "        -"
        d_txt = f"{r.delta_pct:+7.2f}%" if r.delta_pct is not None else "       -"
        print(f"  {r.title:26s} {r.status_text:22s} z = {z_txt}  {d_txt}")
    print(f"\nрезультаты: {RESULTS / 'results.csv'}")
    print("графики:    results/figures/")


if __name__ == "__main__":
    main()
