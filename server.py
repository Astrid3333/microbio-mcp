from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
from typing import Any

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("microbio-mcp")


def _logistic(t, n0, k_cap, r):
    return k_cap / (1 + ((k_cap - n0) / n0) * np.exp(-r * t))


def _gompertz(t, n0, k_cap, r, lag):
    return n0 * np.exp(
        np.log(k_cap / n0) * np.exp(-np.e * r * (lag - t) / np.log(k_cap / n0) + 1)
    )


@mcp.tool()
def fit_growth_curve(
    time_points: list[float],
    measurements: list[float],
    model: str = "logistic",
) -> dict[str, Any]:
    """Ajusta una curva de crecimiento bacteriano (logistica o Gompertz) a
    datos reales de tiempo vs. densidad (OD600, UFC/ml, etc). Devuelve
    capacidad de carga, tasa de crecimiento, y tiempo de duplicacion o lag."""
    t = np.array(time_points, dtype=float)
    y = np.array(measurements, dtype=float)

    if model == "logistic":
        p0 = [y[0], max(y) * 1.2, 0.5]
        popt, _ = curve_fit(_logistic, t, y, p0=p0, maxfev=10000)
        n0, k_cap, r = popt
        return {
            "model": "logistic",
            "n0": float(n0),
            "carrying_capacity": float(k_cap),
            "growth_rate": float(r),
            "doubling_time": float(np.log(2) / r),
        }
    elif model == "gompertz":
        p0 = [y[0], max(y) * 1.2, 0.5, t[len(t) // 4]]
        popt, _ = curve_fit(_gompertz, t, y, p0=p0, maxfev=10000)
        n0, k_cap, r, lag = popt
        return {
            "model": "gompertz",
            "n0": float(n0),
            "carrying_capacity": float(k_cap),
            "growth_rate": float(r),
            "lag_time": float(lag),
        }
    else:
        raise RuntimeError(f"Modelo '{model}' no reconocido. Use 'logistic' o 'gompertz'.")


@mcp.tool()
def simulate_growth(
    n0: float,
    carrying_capacity: float,
    growth_rate: float,
    model: str = "logistic",
    lag_time: float = 0.0,
    t_max: float = 24.0,
    n_points: int = 100,
) -> dict[str, Any]:
    """Simula una curva de crecimiento bacteriano (logistica o Gompertz) dados
    los parametros, sin necesidad de datos reales."""
    t = np.linspace(0, t_max, n_points)
    if model == "logistic":
        y = _logistic(t, n0, carrying_capacity, growth_rate)
        doubling = float(np.log(2) / growth_rate)
    elif model == "gompertz":
        y = _gompertz(t, n0, carrying_capacity, growth_rate, lag_time)
        doubling = None
    else:
        raise RuntimeError(f"Modelo '{model}' no reconocido. Use 'logistic' o 'gompertz'.")

    return {"t": t.tolist(), "population": y.tolist(), "model": model, "doubling_time": doubling}


@mcp.tool()
def simulate_sir(
    population: float,
    initial_infected: float,
    beta: float,
    gamma_recovery: float,
    initial_recovered: float = 0.0,
    t_max: float = 100.0,
    n_points: int = 200,
) -> dict[str, Any]:
    """Simula un modelo epidemiologico SIR (Susceptibles-Infectados-
    Recuperados). beta = tasa de transmision, gamma_recovery = tasa de
    recuperacion (1/duracion infecciosa)."""
    s0 = population - initial_infected - initial_recovered
    y0 = [s0, initial_infected, initial_recovered]

    def rhs(t, y):
        s, i, r = y
        ds = -beta * s * i / population
        di = beta * s * i / population - gamma_recovery * i
        dr = gamma_recovery * i
        return [ds, di, dr]

    t_eval = np.linspace(0, t_max, n_points)
    sol = solve_ivp(rhs, [0, t_max], y0, t_eval=t_eval, method="RK45")
    peak_idx = int(np.argmax(sol.y[1]))

    return {
        "t": sol.t.tolist(),
        "susceptible": sol.y[0].tolist(),
        "infected": sol.y[1].tolist(),
        "recovered": sol.y[2].tolist(),
        "r0": float(beta / gamma_recovery),
        "peak_infected": float(sol.y[1][peak_idx]),
        "peak_time": float(sol.t[peak_idx]),
    }


@mcp.tool()
def simulate_seir(
    population: float,
    initial_exposed: float,
    initial_infected: float,
    beta: float,
    sigma_incubation: float,
    gamma_recovery: float,
    initial_recovered: float = 0.0,
    t_max: float = 100.0,
    n_points: int = 200,
) -> dict[str, Any]:
    """Simula un modelo epidemiologico SEIR (agrega clase Expuesto/latente).
    sigma_incubation = tasa de progresion de expuesto a infeccioso
    (1/periodo de incubacion)."""
    s0 = population - initial_exposed - initial_infected - initial_recovered
    y0 = [s0, initial_exposed, initial_infected, initial_recovered]

    def rhs(t, y):
        s, e, i, r = y
        ds = -beta * s * i / population
        de = beta * s * i / population - sigma_incubation * e
        di = sigma_incubation * e - gamma_recovery * i
        dr = gamma_recovery * i
        return [ds, de, di, dr]

    t_eval = np.linspace(0, t_max, n_points)
    sol = solve_ivp(rhs, [0, t_max], y0, t_eval=t_eval, method="RK45")
    peak_idx = int(np.argmax(sol.y[2]))

    return {
        "t": sol.t.tolist(),
        "susceptible": sol.y[0].tolist(),
        "exposed": sol.y[1].tolist(),
        "infected": sol.y[2].tolist(),
        "recovered": sol.y[3].tolist(),
        "r0": float(beta / gamma_recovery),
        "peak_infected": float(sol.y[2][peak_idx]),
        "peak_time": float(sol.t[peak_idx]),
    }


@mcp.tool()
def estimate_r0_from_growth_rate(
    exponential_growth_rate: float,
    generation_time: float,
) -> dict[str, Any]:
    """Estima R0 a partir de la tasa de crecimiento exponencial observada al
    inicio de un brote y el tiempo de generacion, formula simplificada tipo
    SIR: R0 = 1 + r * Tg."""
    r0 = 1 + exponential_growth_rate * generation_time
    return {
        "exponential_growth_rate": exponential_growth_rate,
        "generation_time": generation_time,
        "estimated_r0": float(r0),
    }


@mcp.tool()
def simulate_viral_infection(
    target_cells0: float,
    virus0: float,
    infection_rate: float,
    viral_production_rate: float,
    infected_cell_death_rate: float,
    virus_clearance_rate: float,
    t_max: float = 20.0,
    n_points: int = 200,
) -> dict[str, Any]:
    """Simula un modelo de infeccion viral intracelular 'target cell-limited'
    (celulas diana, celulas infectadas, virus libre). Util para dinamica de
    infeccion dentro de un huesped."""
    y0 = [target_cells0, 0.0, virus0]

    def rhs(t, y):
        target, infected, virus = y
        dtarget = -infection_rate * target * virus
        dinfected = infection_rate * target * virus - infected_cell_death_rate * infected
        dvirus = viral_production_rate * infected - virus_clearance_rate * virus
        return [dtarget, dinfected, dvirus]

    t_eval = np.linspace(0, t_max, n_points)
    sol = solve_ivp(rhs, [0, t_max], y0, t_eval=t_eval, method="RK45", rtol=1e-8)
    peak_idx = int(np.argmax(sol.y[2]))

    return {
        "t": sol.t.tolist(),
        "target_cells": sol.y[0].tolist(),
        "infected_cells": sol.y[1].tolist(),
        "virus": sol.y[2].tolist(),
        "peak_viral_load": float(sol.y[2][peak_idx]),
        "peak_time": float(sol.t[peak_idx]),
    }


if __name__ == "__main__":
    mcp.run()
