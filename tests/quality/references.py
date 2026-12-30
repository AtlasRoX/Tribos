"""The reference answers of the twelve questions in data/questions.json, calculated here with SciPy and no Tribos code."""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.optimize import brentq
from scipy.stats import t as student

PI = math.pi


def beam() -> dict[str, float]:
    w, span, over, p, ei = 8e3, 6.0, 2.0, 10e3, 200e9 * 8.0e-5
    rb = (w * span**2 / 2 + p * (span + over)) / span
    ra = w * span + p - rb
    x0 = ra / w
    # The deflection of the tip by the unit load method.
    xs = np.linspace(0, span, 200001)
    tip = trapezoid((ra * xs - w * xs**2 / 2) * (-over * xs / span), xs) / ei + p * over**3 / (3 * ei)
    return {"RA_kN": ra / 1e3, "Mmax_kNm": (ra * x0 - w * x0**2 / 2) / 1e3, "defl_mm": tip * 1e3}


def pipe() -> dict[str, float]:
    rho, mu, d, length, rough, head, minor, g = 998.0, 1.0e-3, 0.1, 250.0, 4.5e-5, 12.0, 3.5, 9.81

    def energy(v: float) -> float:
        re = rho * v * d / mu
        root_f = brentq(lambda s: 1 / s + 2 * math.log10(rough / d / 3.7 + 2.51 / (re * s)), 0.05, 0.5)
        return (root_f**2 * length / d + minor + 1) * v * v / (2 * g) - head

    v = brentq(energy, 0.1, 20)
    return {"V": v, "Q_Ls": v * PI * d * d / 4 * 1e3}


def insulated_pipe() -> dict[str, float]:
    r1, r2, r3, steam, air = 0.025, 0.028, 0.058, 453.15, 293.15
    r_in = 1 / (800 * 2 * PI * r1) + math.log(r2 / r1) / (2 * PI * 45) + math.log(r3 / r2) / (2 * PI * 0.05)
    outside = lambda t: 2 * PI * r3 * (8 * (t - air) + 0.8 * 5.670374e-8 * (t**4 - air**4))  # noqa: E731
    t = brentq(lambda t: (steam - t) / r_in - outside(t), air, steam)
    return {"Ts_C": t - 273.15, "q_Wm": (steam - t) / r_in}


def rlc() -> dict[str, float]:
    r, ind, cap, v = 20.0, 10e-3, 10e-6, 12.0
    alpha = r / 2 / ind
    wd = math.sqrt(1 / (ind * cap) - alpha**2)
    angle = math.atan2(wd, alpha)
    return {"wd": wd, "Vpk": v * (1 + math.exp(-alpha * PI / wd)),
            "Ipk": v / (wd * ind) * math.exp(-alpha * angle / wd) * math.sin(angle)}


def power_factor() -> dict[str, float]:
    p, v = 50e3, 400.0
    q = p * (math.tan(math.acos(0.72)) - math.tan(math.acos(0.95)))
    return {"I": p / 0.72 / (math.sqrt(3) * v), "Q_kvar": q / 1e3, "C_uF": q / 3 / (2 * PI * 50 * v**2) * 1e6}


def loop_margins() -> dict[str, float]:
    k = 60.0
    wc = brentq(lambda w: k / (w * math.hypot(w, 2) * math.hypot(w, 10)) - 1, 0.1, 20)
    return {"GM": 20 * math.log10(240 / k), "wc": wc, "PM": 90 - math.degrees(math.atan(wc / 2) + math.atan(wc / 10))}


def batch_reactor() -> dict[str, float]:
    rate = lambda t: 7.2e10 * math.exp(-72.75e3 / (8.314 * t))  # noqa: E731
    done = lambda _t, y: y[0] - 100.0  # noqa: E731
    run = solve_ivp(lambda _t, y: [-rate(y[1]) * y[0], 5e4 * rate(y[1]) * y[0] / 4.0e6], (0, 60), [1000.0, 350.0],
                    rtol=1e-10, atol=1e-10, method="LSODA", events=done)
    return {"T90": 350 + 0.9 * 1000 * 5e4 / 4.0e6, "t90": float(run.t_events[0][0])}


def gas_turbine() -> dict[str, float]:
    t1, t3, ratio, cp = 300.0, 1400.0, 12.0 ** (0.4 / 1.4), 1.005
    t2 = t1 * (1 + (ratio - 1) / 0.84)
    t4 = t3 * (1 - 0.88 * (1 - 1 / ratio))
    work = cp * ((t3 - t4) - (t2 - t1))
    return {"T2": t2, "w": work, "eta": 100 * work / (cp * (t3 - t2))}


def unbalance() -> dict[str, float]:
    m, k, c, w = 120.0, 4.8e5, 1200.0, 1500 * 2 * PI / 60
    x = 0.25 * w**2 / math.hypot(k - m * w**2, c * w)
    return {"X_mm": x * 1e3, "F": x * math.hypot(k, c * w)}


def thrown_ball() -> dict[str, float]:
    drag = 0.5 * 1.2 * 0.4 * PI * 0.0366**2 / 0.145

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        v = math.hypot(y[2], y[3])
        return [y[2], y[3], -drag * v * y[2], -9.81 - drag * v * y[3]]

    lands = lambda _t, y: y[1]  # noqa: E731
    lands.terminal, lands.direction = True, -1
    angle = math.radians(40)
    run = solve_ivp(rhs, (0, 20), [0, 0, 40 * math.cos(angle), 40 * math.sin(angle)], events=lands, rtol=1e-10,
                    atol=1e-11, dense_output=True)
    height = run.sol(np.linspace(0, run.t[-1], 200001))[1].max()
    return {"range": float(run.y[0, -1]), "h": float(height), "v": math.hypot(run.y[2, -1], run.y[3, -1])}


def shaft() -> dict[str, float]:
    m, t, factor = 900.0, 1400.0, 32 * 2.5 / (PI * 350e6)
    return {"d_vm": (factor * math.sqrt(m**2 + 0.75 * t**2)) ** (1 / 3) * 1e3,
            "d_tr": (factor * math.sqrt(m**2 + t**2)) ** (1 / 3) * 1e3}


def straight_line() -> dict[str, float]:
    x, y = np.array([10, 20, 30, 40, 50, 60.0]), np.array([12.1, 18.9, 27.2, 33.8, 42.5, 48.7])
    slope, start = np.polyfit(x, y, 1)
    error = math.sqrt(((y - start - slope * x) ** 2).sum() / 4 / ((x - x.mean()) ** 2).sum())
    return {"b": float(slope), "se": error, "ci": error * float(student.ppf(0.975, 4))}


REFERENCES = (beam, pipe, insulated_pipe, rlc, power_factor, loop_margins, batch_reactor, gas_turbine, unbalance,
              thrown_ball, shaft, straight_line)  # in the order of the questions
