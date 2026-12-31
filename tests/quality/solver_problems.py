"""Initial value problems from engineering and science with reference values, for judging the integration methods of Tribos.

No method of Tribos had a part in a reference value. Three sources, stated in `obtained` of each problem:

- closed form: the solution as a formula, evaluated with 40 digits (mpmath);
- Taylor: mpmath's Taylor integrator with 20 and with 25 digits; `digits` is what the two runs share;
- two methods: two SciPy methods of different families at rtol 1e-13; `digits` is what they share. For stiff equations.

The equations are written twice: as the text that dynamis_simulate_ode takes, and, apart from it, as a formula or a Python
function that the reference comes from. A slip in one of them shows as a disagreement.

`python tests/quality/solver_problems.py [name ...]` calculates the references again and prints them beside the stored ones.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mpmath
import numpy as np
from mpmath import mp, mpf

KINDS = ("smooth", "stiff", "oscillating", "conservative", "switching", "chaotic", "non_autonomous", "blow_up", "late_stiff")
_CLOSED = "closed form, evaluated with 40 digits"
_TAYLOR = "Taylor integrator of mpmath with 20 and with 25 digits"
_TWO = "two SciPy methods of different families at rtol 1e-13"
_FLOOR = 1e-2  # of the largest value of a state: below it an error is measured against that share, as cross_check does


@dataclass(frozen=True)
class Problem:
    name: str
    field: str
    kind: str
    rhs: dict[str, str]  # as dynamis_simulate_ode takes it
    initial_state: dict[str, float]
    t_span: tuple[float, float]
    parameters: dict[str, float]
    expected: dict[str, float]  # at the end of t_span
    largest: dict[str, float]  # the largest absolute value of each state on the way
    digits: int  # of the expected values, that are known to be right
    obtained: str
    closed: Callable[[dict[str, Any], Any], Sequence[Any]] | None = None  # (parameters, end time) -> the states
    plain: Callable[[Any, Any, Any], Sequence[Any]] | None = None  # (t, states, math or mpmath) -> their rates
    breaks: tuple[float, ...] = ()  # times at which `plain` switches
    separable: bool = False  # x' = v, v' = f(x), with all positions before all velocities in the order of the states

    @property
    def stiff(self) -> bool:
        return self.kind in ("stiff", "late_stiff")


# --- Closed forms. p holds the parameters and "<state>0" the initial values, both as mpmath numbers.

def _logistic(p: dict[str, Any], t: Any) -> Sequence[Any]:
    return [p["K"] / (1 + (p["K"] / p["N0"] - 1) * mp.exp(-p["r"] * t))]


def _tank(p: dict[str, Any], t: Any) -> Sequence[Any]:
    return [(mp.sqrt(p["h0"]) - p["Cd"] * p["a"] / p["A"] * mp.sqrt(2 * p["g"]) * t / 2) ** 2]


def _plate(p: dict[str, Any], t: Any) -> Sequence[Any]:
    """Radiation to surroundings at S: the time as a function of T, turned round."""
    s = p["S"]

    def primitive(x: Any) -> Any:  # of 1/(x^4 - S^4)
        return (mp.log((x - s) / (x + s)) / 2 - mp.atan(x / s)) / (2 * s**3)

    return [mp.findroot(lambda x: primitive(x) - primitive(p["T0"]) + p["k"] * t, (400, 700), solver="anderson", tol=1e-60)]


def _rod(p: dict[str, Any], t: Any) -> Sequence[Any]:
    """The steady line less the decaying sine modes of the ten nodes."""
    n = 10
    steady = [p["Tw"] * (1 - mpf(i) / (n + 1)) for i in range(1, n + 1)]
    out = list(steady)
    for k in range(1, n + 1):
        shape = [mp.sin(k * mp.pi * i / (n + 1)) for i in range(1, n + 1)]
        amount = 2 * mp.fdot(steady, shape) / (n + 1) * mp.exp(-4 * p["r"] * mp.sin(k * mp.pi / (2 * (n + 1))) ** 2 * t)
        out = [v - amount * s for v, s in zip(out, shape, strict=True)]
    return out


def _rlc(p: dict[str, Any], t: Any) -> Sequence[Any]:
    a = p["R"] / (2 * p["L"])
    w = mp.sqrt(1 / (p["L"] * p["C"]) - a * a)
    fade = mp.exp(-a * t)
    return [p["C"] * p["U"] * (1 - fade * (mp.cos(w * t) + a / w * mp.sin(w * t))), p["U"] / (w * p["L"]) * fade * mp.sin(w * t)]


def _beats(p: dict[str, Any], t: Any) -> Sequence[Any]:
    a = p["f"] / (p["w0"] ** 2 - p["w"] ** 2)
    return [a * (mp.cos(p["w"] * t) - mp.cos(p["w0"] * t)), a * (p["w0"] * mp.sin(p["w0"] * t) - p["w"] * mp.sin(p["w"] * t))]


def _oscillator(p: dict[str, Any], t: Any) -> Sequence[Any]:
    return [p["x0"] * mp.cos(p["w"] * t), -p["w"] * p["x0"] * mp.sin(p["w"] * t)]


def _airy(p: dict[str, Any], t: Any) -> Sequence[Any]:
    """The mixture of Ai(-t) and Bi(-t) that has the start as given: a double is not exactly Ai(0)."""
    ai, bi = [(f(0), -f(0, derivative=1)) for f in (mp.airyai, mp.airybi)]
    a, b = mp.lu_solve(mp.matrix([[ai[0], bi[0]], [ai[1], bi[1]]]), mp.matrix([p["y0"], p["u0"]]))
    return [a * mp.airyai(-t) + b * mp.airybi(-t), -a * mp.airyai(-t, derivative=1) - b * mp.airybi(-t, derivative=1)]


def _pendulum(p: dict[str, Any], t: Any) -> Sequence[Any]:
    """Let go at rest: sin(theta/2) = k cd(w t)."""
    k, w = mp.sin(p["theta0"] / 2), mp.sqrt(p["g"] / p["L"])

    def angle(s: Any) -> Any:
        return 2 * mp.asin(k * mp.ellipfun("cd", w * s, m=k * k))

    return [angle(t), mp.diff(angle, t)]


def _top(p: dict[str, Any], t: Any) -> Sequence[Any]:
    return [mp.ellipfun(f, t, m=p["m"]) for f in ("sn", "cn", "dn")]


def _kepler(p: dict[str, Any], t: Any) -> Sequence[Any]:
    """Kepler's equation for an orbit about the mass 1 that starts at its nearest point. The half axis comes from the start,
    for with the double nearest to 0.4 it is not exactly 1."""
    half = 1 / (2 / p["x0"] - p["vy0"] ** 2)
    e, mean = 1 - p["x0"] / half, mp.sqrt(1 / half**3)
    u = mp.findroot(lambda s: s - e * mp.sin(s) - mean * t, mean * t)
    b, rate = mp.sqrt(1 - e * e), half * mean / (1 - e * mp.cos(u))
    return [half * (mp.cos(u) - e), half * b * mp.sin(u), -mp.sin(u) * rate, b * mp.cos(u) * rate]


def _flame(p: dict[str, Any], t: Any) -> Sequence[Any]:
    a = 1 / p["y0"] - 1
    return [1 / (mp.lambertw(a * mp.exp(a - t)).real + 1)]


def _flame_front(p: dict[str, Any], t: Any) -> Sequence[Any]:
    """The integral of y over the time is t + 1/y - 1/y0, as d(1/y)/dt = y - 1."""
    y = _flame(p, t)[0]
    return [y, p["s0"] + t + 1 / y - 1 / p["y0"]]


def _riccati(p: dict[str, Any], t: Any) -> Sequence[Any]:
    s = t * t / 2
    return [t * mp.besselj(mpf(3) / 4, s) / mp.besselj(-mpf(1) / 4, s)]


def _tangent(p: dict[str, Any], t: Any) -> Sequence[Any]:
    return [mp.tan(t)]


def _prothero(p: dict[str, Any], t: Any) -> Sequence[Any]:
    return [mp.cos(t) + (p["y0"] - 1) * mp.exp(-p["k"] * t)]


def _decay_chain(p: dict[str, Any], t: Any) -> Sequence[Any]:
    """Bateman's solution."""
    rates, out = [p["k1"], p["k2"], p["k3"], p["k4"]], []
    for n in range(1, 5):
        terms = [mp.exp(-rates[i] * t) / mp.fprod(rates[j] - rates[i] for j in range(n) if j != i) for i in range(n)]
        out.append(p["A0"] * mp.fprod(rates[: n - 1]) * mp.fsum(terms))
    return out


def _reactor(p: dict[str, Any], t: Any) -> Sequence[Any]:
    """The temperature follows the conversion X, which leaves one integral for the time; turned round for X."""
    def seconds(end: Any) -> Any:  # over z = -ln(1 - X), so that the end of the reaction is no singular point
        return mp.quad(lambda z: mp.exp(p["Ta"] / (p["T0"] - p["rise"] * mp.expm1(-z))) / p["k0"], mp.linspace(0, end, 9))

    x = -mp.expm1(-mp.findroot(lambda z: seconds(z) - t, (mpf("0.01"), mpf(5)), solver="ridder", tol=1e-50))
    return [p["c0"] * (1 - x), p["T0"] + p["rise"] * x]


def _friction(p: dict[str, Any], t: Any) -> Sequence[Any]:
    """Half swings about centres moved by d = mu g/w^2 against the motion, each smaller by 2 d."""
    w, d = mp.sqrt(p["k"] / p["m"]), p["mu"] * p["g"] * p["m"] / p["k"]
    half = int(mp.floor(t * w / mp.pi))
    side = (-1) ** half
    start = side * (p["x0"] - 2 * d * half)
    s = t - half * mp.pi / w
    return [side * d + (start - side * d) * mp.cos(w * s), -w * (start - side * d) * mp.sin(w * s)]


def _ball(p: dict[str, Any], t: Any) -> Sequence[Any]:
    """Free fall, the contact as a part of a harmonic motion, and the free flight after it."""
    g, w = p["g"], mp.sqrt(p["k"] / p["m"])
    speed = mp.sqrt(2 * g * p["y0"])
    s = t - speed / g - 2 * (mp.pi - mp.atan(speed * w / g)) / w
    if not 0 < s < 2 * speed / g:
        raise ValueError("The formula is for the flight after the first contact.")
    return [speed * s - g * s * s / 2, speed - g * s]


def _pulse(p: dict[str, Any], t: Any) -> Sequence[Any]:
    a, length = p["c"] / p["m"], p["off"] - p["on"]
    after, top = t - p["off"], p["F"] / p["c"]
    speed = top * -mp.expm1(-a * length)
    return [top * length - speed / a + speed * -mp.expm1(-a * after) / a, speed * mp.exp(-a * after)]


def _relay(p: dict[str, Any], t: Any) -> Sequence[Any]:
    """Two linear equations between the switchings; the times of those from the exact solution."""
    a = mp.matrix([[-p["G1"] / p["C1"], p["G1"] / p["C1"]], [p["G1"] / p["C2"], -(p["G1"] + p["G2"]) / p["C2"]]])
    trace, det = a[0, 0] + a[1, 1], a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
    root = mp.sqrt(trace * trace / 4 - det)
    rates = (trace / 2 + root, trace / 2 - root)

    def later(state: Any, on: bool, s: Any) -> Any:
        room = p["Ta"] + (p["P"] / p["G2"] if on else 0)
        rest = mp.matrix([room + (p["P"] / p["G1"] if on else 0), room])
        one = mp.eye(2)
        parts = ((a - rates[1] * one) * mp.exp(rates[0] * s) - (a - rates[0] * one) * mp.exp(rates[1] * s)) / (rates[0] - rates[1])
        return rest + parts * (state - rest)

    state, now, on, step = mp.matrix([p["H0"], p["T0"]]), mpf(0), True, mpf(2)
    while now < t:
        s = step
        while now + s < t and (later(state, on, s)[1] < p["Ts"]) == on:
            s += step
        if now + s >= t and (later(state, on, t - now)[1] < p["Ts"]) == on:
            return list(later(state, on, t - now))
        since, was = state, on
        s = mp.findroot(lambda u, since=since, was=was: later(since, was, u)[1] - p["Ts"], (max(s - step, step / 1000), s), solver="anderson", tol=1e-50)
        state, now, on = later(state, on, s), now + s, not on
    return list(state)


# --- The other equations in Python: m is math or mpmath, so that the same function serves both.

def _robertson(t: Any, y: Any, m: Any) -> Sequence[Any]:
    slow, back, fast = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] * y[1]
    return [back - slow, slow - back - fast, fast]


def _hires(t: Any, y: Any, m: Any) -> Sequence[Any]:
    joined = 280 * y[5] * y[7]
    return [-1.71 * y[0] + 0.43 * y[1] + 8.32 * y[2] + 0.0007, 1.71 * y[0] - 8.75 * y[1], -10.03 * y[2] + 0.43 * y[3] + 0.035 * y[4],
            8.32 * y[1] + 1.71 * y[2] - 1.12 * y[3], -1.745 * y[4] + 0.43 * (y[5] + y[6]),
            0.69 * (y[3] + y[6]) + 1.71 * y[4] - 0.43 * y[5] - joined, joined - 1.81 * y[6], 1.81 * y[6] - joined]


def _oregonator(t: Any, y: Any, m: Any) -> Sequence[Any]:
    return [77.27 * (y[1] + y[0] * (1 - 8.375e-6 * y[0] - y[1])), (y[2] - y[1] * (1 + y[0])) / 77.27, 0.161 * (y[0] - y[2])]


def _van_der_pol(t: Any, y: Any, m: Any) -> Sequence[Any]:
    return [y[1], 1000 * (1 - y[0] * y[0]) * y[1] - y[0]]


def _enzyme(t: Any, y: Any, m: Any) -> Sequence[Any]:
    binding = 1e8 * (1e-6 - y[1]) * y[0]
    return [100.0 * y[1] - binding, binding - (100.0 + 1000.0) * y[1], 1000.0 * y[1]]


def _rectifier(t: Any, y: Any, m: Any) -> Sequence[Any]:
    current = 1e-12 * (m.exp((10 * m.sin(100 * m.pi * t) - y[0]) / 0.05) - 1)
    return [(current - y[0] / 1000) / 1e-4]


def _arenstorf(t: Any, y: Any, m: Any) -> Sequence[Any]:
    # + 0 * t: with mpmath 1 - moon is then exact. Rounded to a double it moves the end of this orbit by 3e-11.
    moon = 0.012277471 + 0 * t
    earth = 1 - moon
    a, b = y[0] + moon, y[0] - earth
    d1, d2 = m.sqrt(a * a + y[1] * y[1]) ** 3, m.sqrt(b * b + y[1] * y[1]) ** 3
    return [y[2], y[3], y[0] + 2 * y[3] - earth * a / d1 - moon * b / d2, y[1] - 2 * y[2] - earth * y[1] / d1 - moon * y[1] / d2]


def _rocket(t: Any, y: Any, m: Any) -> Sequence[Any]:
    """On the boundary at 20 s the engine has stopped; the run up to 20 s only looks at times before it."""
    burning = t < 20
    mass = 50 - t if burning else 30
    area = m.pi * 0.16**2 / 4
    drag = 1.225 * m.exp(-y[0] / 8500) * 0.45 * area * y[1] * abs(y[1]) / 2
    return [y[1], ((2000 if burning else 0) - drag) / mass - 9.81]


def _burning(t: Any, y: Any, m: Any) -> Sequence[Any]:
    drag = 1.225 * m.exp(-y[0] / 8500) * 0.45 * (m.pi * 0.16**2 / 4) * y[1] * abs(y[1]) / 2
    return [y[1], (2000 - drag) / (50 - t) - 9.81]


def _lorenz(t: Any, y: Any, m: Any) -> Sequence[Any]:
    return [10 * (y[1] - y[0]), y[0] * (28 - y[2]) - y[1], y[0] * y[1] - 2.5 * y[2]]


def _henon_heiles(t: Any, y: Any, m: Any) -> Sequence[Any]:
    return [y[2], y[3], -y[0] * (1 + 2 * y[1]), y[1] * y[1] - y[1] - y[0] * y[0]]


def _duffing(t: Any, y: Any, m: Any) -> Sequence[Any]:
    return [y[1], y[0] * (1 - y[0] * y[0]) - 0.3 * y[1] + 0.5 * m.cos(1.2 * t)]


def _lotka_volterra(t: Any, y: Any, m: Any) -> Sequence[Any]:
    return [y[0] * (1.1 - 0.4 * y[1]), y[1] * (0.1 * y[0] - 0.4)]


def _epidemic(t: Any, y: Any, m: Any) -> Sequence[Any]:
    new, well = 0.4 * y[0] * y[1] / 1e6, 0.125 * y[1]
    return [-new, new - well, well]


def _baseball(t: Any, y: Any, m: Any) -> Sequence[Any]:
    speed = m.sqrt(y[2] * y[2] + y[3] * y[3])
    return [y[2], y[3], -0.005 * speed * y[2], -9.81 - 0.005 * speed * y[3]]


_DRAG = "0.5*rho0*exp(-h/H)*Cd*(pi*d**2/4)*v*abs(v)"
_ROCKET = {"rho0": 1.225, "H": 8500.0, "Cd": 0.45, "d": 0.16, "g": 9.81}
_LN2 = math.log(2)

# name: (expected values, largest values, digits), as `python tests/quality/solver_problems.py` prints them.
STORED: dict[str, tuple[tuple[float, ...], tuple[float, ...], int]] = {
    "logistic_growth": ((993.3395146071528,), (993.0,), 15),
    "draining_tank": ((0.0016879786852753288,), (2.0,), 15),
    "radiating_plate": ((377.2610201979661,), (900.0,), 15),
    "heated_rod": ((67.0900251502783, 54.706433967197135, 43.31018885406973, 33.24439423739995, 24.70402065529573, 17.7307560308527, 12.229530570541968, 7.998692004917573, 4.764260972617788, 2.2101759462318413), (67.1, 54.7, 43.3, 33.2, 24.7, 17.7, 12.2, 8.0, 4.76, 2.21), 15),
    "baseball": ((103.90069219538664, 9.213209703837013, 19.830149873431065, -16.54332787125224), (104.0, 25.4, 35.0, 25.0), 15),
    "epidemic": ((77872.05225862654, 124416.02437962154, 797711.923361752), (1000000.0, 324000.0, 798000.0), 15),
    "picofarad_circuit": ((6.684258402952066e-12, -0.009267285349230305), (8.64e-12, 0.043), 15),
    "rocket_burn": ((6025.729900824866, 577.7440425565759), (6030.0, 578.0), 15),
    "beats": ((0.04044639717130845, 0.3873251242355133), (0.526, 4.98), 15),
    "airy": ((-0.04593392343795726, 1.3890908752607185), (0.536, 1.41), 15),
    "hundred_periods": ((-0.003090169943749071, -0.05975664329483194), (0.01, 0.0628), 15),
    "predator_prey": ((1.1701812989470963, 1.2502343883163387), (13.7, 6.16), 15),
    "kepler": ((0.4, -5.721661466671891e-14, 1.7880192083349656e-13, 2.0), (1.6, 0.8, 1.25, 2.0), 15),
    "arenstorf": ((0.993999999999974, -8.144028741446372e-14, -1.3267633341507213e-11, -2.001585106383129), (1.24, 1.14, 1.19, 2.0), 15),
    "large_pendulum": ((2.9250556756999293, 0.5116953847177389), (3.0, 6.25), 15),
    "free_top": ((-0.978985025974882, -0.20393214292249146, 0.7149895402365334), (1.0, 1.0, 1.0), 15),
    "henon_heiles": ((0.1345002694793667, 0.363313534339648, 0.3031946631379201, -0.16200358777859003), (0.463, 0.472, 0.49, 0.438), 15),
    "lorenz": ((-10.251446209896748, -7.062372981296864, 32.994229668044085), (19.5, 27.1, 48.1), 15),
    "duffing": ((1.066013154952479, 0.17278108128543743), (1.42, 0.808), 15),
    "dry_friction": ((0.02174032321321475, -0.5228758333404573), (0.2, 1.7), 15),
    "bouncing_ball": ((0.9628963818161898, -0.8532133313341733), (1.0, 4.43), 15),
    "short_pulse": ((21.613232280283167, 0.6773535439423714), (21.6, 5.0), 15),
    "rocket_flight": ((14577.025387554078, 97.49503430912301), (14600.0, 578.0), 15),
    "thermostat": ((33.29511174777925, 20.018916748767168), (54.4, 21.6), 15),
    "riccati": ((317.7224606757503,), (318.0,), 15),
    "tangent": ((1255.7655915007897,), (1260.0,), 15),
    "robertson": ((0.7158270687194581, 9.185534764559802e-06, 0.28416374574577863), (1.0, 3.65e-05, 0.284), 11),
    "robertson_long": ((0.038983377085495076, 1.6217683159102106e-07, 0.9610164607376738), (1.0, 3.65e-05, 0.961), 11),
    "hires": ((0.0007371312573325544, 0.00014424857263161604, 5.8887297409673454e-05, 0.001175651343283126, 0.0023863561988309613, 0.006238968252741655, 0.002849998395185501, 0.002850001604814483), (1.0, 0.132, 0.0196, 0.459, 0.186, 0.75, 0.00565, 0.0057), 11),
    "oregonator": ((1.0008148703185227, 1228.1785215498876, 132.05549428464786), (118000.0, 1770.0, 31300.0), 10),
    "van_der_pol_1000": ((1.7061677321704591, -0.0008928097010248229), (2.0, 1330.0), 11),
    "prothero_robinson": ((-0.8390715290764524,), (2.0,), 15),
    "radon_daughters": ((1.4786030615013654, 239551.56791990765, 268345.5368936416, 0.036925606161643), (1000000.0, 754000.0, 311000.0, 0.0428), 15),
    "enzyme": ((0.00012220452159531433, 9.174628299053127e-07, 0.0008768780155747793), (0.001, 9.89e-07, 0.000877), 9),
    "diode_rectifier": ((8.426789020735225,), (8.82,), 11),
    "flame_ball": ((1.0,), (1.0,), 15),
    "flame_front": ((1.0, 10001.0), (1.0, 10000.0), 15),
    "flame_ignition": ((0.6518735857118532,), (0.652,), 15),
    "adiabatic_reactor": ((641.1171133713304, 451.91621649715023), (2000.0, 452.0), 15),
}


def _problem(name: str, field: str, kind: str, rhs: dict[str, str], start: Sequence[float], end: float, parameters: dict[str, float] | None = None,
             *, obtained: str, **more: Any) -> Problem:
    values, largest, digits = STORED.get(name, ((), (), 0))
    return Problem(name, field, kind, rhs, dict(zip(rhs, map(float, start), strict=True)), (0.0, float(end)), dict(parameters or {}),
                   dict(zip(rhs, values, strict=False)), dict(zip(rhs, largest, strict=False)), digits, obtained, **more)


PROBLEMS: tuple[Problem, ...] = (
    _problem("logistic_growth", "biology", "smooth", {"N": "r*N*(1 - N/K)"}, [10], 12, {"r": 0.8, "K": 1000.0}, obtained=_CLOSED, closed=_logistic),
    _problem("draining_tank", "hydraulics", "smooth", {"h": "-Cd*a/A*sqrt(2*g*h)"}, [2], 500, {"Cd": 0.62, "a": 0.001, "A": 0.5, "g": 9.81},
             obtained=_CLOSED, closed=_tank),
    _problem("radiating_plate", "heat transfer", "smooth", {"T": "-k*(T**4 - S**4)"}, [900], 600, {"k": 1.2e-11, "S": 300.0},
             obtained="closed form for t(T), solved for T with 40 digits", closed=_plate),
    _problem("heated_rod", "heat conduction", "smooth",
             {f"T{i}": f"r*({'Tw' if i == 1 else f'T{i - 1}'} - 2*T{i}{'' if i == 10 else f' + T{i + 1}'})" for i in range(1, 11)},
             [0] * 10, 100, {"r": 0.121, "Tw": 80.0}, obtained=_CLOSED + " (sine modes of the ten nodes)", closed=_rod),
    _problem("baseball", "ballistics", "smooth", {"x": "vx", "y": "vy", "vx": "-k*sqrt(vx**2 + vy**2)*vx", "vy": "-g - k*sqrt(vx**2 + vy**2)*vy"},
             [0, 1, 35, 25], 4, {"k": 0.005, "g": 9.81}, obtained=_TAYLOR, plain=_baseball),
    _problem("epidemic", "epidemiology", "smooth", {"S": "-b*S*I/N", "I": "b*S*I/N - c*I", "R": "c*I"}, [999990, 10, 0], 60,
             {"b": 0.4, "c": 0.125, "N": 1e6}, obtained=_TAYLOR, plain=_epidemic),
    _problem("picofarad_circuit", "electronics", "smooth", {"Q": "I", "I": "(U - R*I - Q/C)/L"}, [0, 0], 1e-9,
             {"U": 5.0, "R": 20.0, "L": 1e-8, "C": 1e-12}, obtained=_CLOSED, closed=_rlc),
    _problem("rocket_burn", "rocketry", "non_autonomous", {"h": "v", "v": f"(F - {_DRAG})/(50 - 1.0*t) - g"}, [0, 0], 20, {"F": 2000.0, **_ROCKET},
             obtained=_TAYLOR, plain=_burning),
    _problem("beats", "vibration", "non_autonomous", {"x": "v", "v": "f*cos(w*t) - w0**2*x"}, [0, 0], 50, {"f": 5.0, "w": 9.0, "w0": 10.0},
             obtained=_CLOSED, closed=_beats),
    _problem("airy", "optics", "oscillating", {"y": "u", "u": "-t*y"}, [0.35502805388781724, 0.2588194037928068], 40,
             obtained=_CLOSED + " (Airy function)", closed=_airy),
    _problem("hundred_periods", "vibration", "oscillating", {"x": "v", "v": "-w**2*x"}, [0.01, 0], 100.3, {"w": 2 * math.pi},
             obtained=_CLOSED, closed=_oscillator, separable=True),
    _problem("predator_prey", "ecology", "oscillating", {"x": "x*(a - b*y)", "y": "y*(c*x - d)"}, [10, 5], 60, {"a": 1.1, "b": 0.4, "c": 0.1, "d": 0.4},
             obtained=_TAYLOR, plain=_lotka_volterra),
    _problem("kepler", "orbital mechanics", "conservative", {"x": "vx", "y": "vy", "vx": "-x/(x**2 + y**2)**1.5", "vy": "-y/(x**2 + y**2)**1.5"},
             [0.4, 0, 0, 2], 20 * math.pi, obtained=_CLOSED + " (Kepler's equation; e = 0.6, 10 periods)", closed=_kepler, separable=True),
    _problem("arenstorf", "orbital mechanics", "conservative",
             {"x": "vx", "y": "vy",
              "vx": "x + 2*vy - (1 - m)*(x + m)/((x + m)**2 + y**2)**1.5 - m*(x - 1 + m)/((x - 1 + m)**2 + y**2)**1.5",
              "vy": "y - 2*vx - (1 - m)*y/((x + m)**2 + y**2)**1.5 - m*y/((x - 1 + m)**2 + y**2)**1.5"},
             [0.994, 0, 0, -2.0015851063790825], 17.06521656015796, {"m": 0.012277471}, obtained=_TAYLOR + "; the orbit is closed", plain=_arenstorf),
    _problem("large_pendulum", "mechanics", "conservative", {"theta": "omega", "omega": "-g/L*sin(theta)"}, [3, 0], 10, {"g": 9.81, "L": 1.0},
             obtained=_CLOSED + " (elliptic functions)", closed=_pendulum, separable=True),
    _problem("free_top", "mechanics", "conservative", {"a": "b*c", "b": "-a*c", "c": "-m*a*b"}, [0, 1, 1], 50, {"m": 0.51},
             obtained=_CLOSED + " (elliptic functions)", closed=_top),
    _problem("henon_heiles", "astronomy", "chaotic", {"x": "u", "y": "v", "u": "-x - 2*x*y", "v": "-y - x**2 + y**2"}, [0, 0.1, 0.49, 0], 100,
             obtained=_TAYLOR, plain=_henon_heiles, separable=True),
    _problem("lorenz", "meteorology", "chaotic", {"x": "s*(y - x)", "y": "x*(r - z) - y", "z": "x*y - b*z"}, [1, 1, 1], 12,
             {"s": 10.0, "r": 28.0, "b": 2.5}, obtained=_TAYLOR, plain=_lorenz),
    _problem("duffing", "vibration", "chaotic", {"x": "v", "v": "x - x**3 - d*v + f*cos(w*t)"}, [1, 0], 50, {"d": 0.3, "f": 0.5, "w": 1.2},
             obtained=_TAYLOR, plain=_duffing),
    _problem("dry_friction", "mechanics", "switching", {"x": "v", "v": "-k/m*x - mu*g*sign(v)"}, [0.2, 0], 0.8,
             {"k": 200.0, "m": 2.0, "mu": 0.3, "g": 9.81}, obtained=_CLOSED + " (half swing by half swing)", closed=_friction),
    _problem("bouncing_ball", "mechanics", "switching", {"y": "v", "v": "-g - (k/m*y if y < 0 else 0)"}, [1, 0], 1,
             {"g": 9.81, "k": 5e4, "m": 0.5}, obtained=_CLOSED + " (flight, contact, flight)", closed=_ball),
    _problem("short_pulse", "mechanics", "switching", {"x": "v", "v": "((F if on < t < off else 0) - c*v)/m"}, [0, 0], 60,
             {"F": 1000.0, "on": 50.0, "off": 50.01, "c": 0.4, "m": 2.0}, obtained=_CLOSED, closed=_pulse),
    _problem("rocket_flight", "rocketry", "switching",
             {"h": "v", "v": f"((F if t < 20 else 0) - {_DRAG})/(50 - 1.0*t if t < 20 else 30) - g"}, [0, 0], 50, {"F": 2000.0, **_ROCKET},
             obtained=_TAYLOR + ", in two parts", plain=_rocket, breaks=(20.0,)),
    _problem("thermostat", "building services", "switching",
             {"H": "((P if T < Ts else 0) - G1*(H - T))/C1", "T": "(G1*(H - T) - G2*(T - Ta))/C2"}, [5, 5], 3600,
             {"P": 2000.0, "Ts": 20.0, "Ta": 5.0, "G1": 50.0, "G2": 40.0, "C1": 2e4, "C2": 1e5},
             obtained=_CLOSED + " between the switchings, their times solved for", closed=_relay),
    _problem("riccati", "control", "blow_up", {"y": "t**2 + y**2"}, [0], 2, obtained=_CLOSED + " (Bessel functions; pole at 2.00315)", closed=_riccati),
    _problem("tangent", "mathematics", "blow_up", {"y": "1 + y**2"}, [0], 1.57, obtained=_CLOSED + " (pole at pi/2)", closed=_tangent),
    _problem("robertson", "chemistry", "stiff", {"A": "-k1*A + k3*B*C", "B": "k1*A - k3*B*C - k2*B**2", "C": "k2*B**2"}, [1, 0, 0], 40,
             {"k1": 0.04, "k2": 3e7, "k3": 1e4}, obtained=_TWO, plain=_robertson),
    _problem("robertson_long", "chemistry", "stiff", {"A": "-k1*A + k3*B*C", "B": "k1*A - k3*B*C - k2*B**2", "C": "k2*B**2"}, [1, 0, 0], 4e4,
             {"k1": 0.04, "k2": 3e7, "k3": 1e4}, obtained=_TWO, plain=_robertson),
    _problem("hires", "plant physiology", "stiff",
             {"y1": "-1.71*y1 + 0.43*y2 + 8.32*y3 + 0.0007", "y2": "1.71*y1 - 8.75*y2", "y3": "-10.03*y3 + 0.43*y4 + 0.035*y5",
              "y4": "8.32*y2 + 1.71*y3 - 1.12*y4", "y5": "-1.745*y5 + 0.43*y6 + 0.43*y7",
              "y6": "-280*y6*y8 + 0.69*y4 + 1.71*y5 - 0.43*y6 + 0.69*y7", "y7": "280*y6*y8 - 1.81*y7", "y8": "-280*y6*y8 + 1.81*y7"},
             [1, 0, 0, 0, 0, 0, 0, 0.0057], 321.8122, obtained=_TWO, plain=_hires),
    _problem("oregonator", "chemistry", "stiff",
             {"x": "s*(y + x*(1 - q*x - y))", "y": "(z - (1 + x)*y)/s", "z": "w*(x - z)"}, [1, 2, 3], 360, {"s": 77.27, "q": 8.375e-6, "w": 0.161},
             obtained=_TWO, plain=_oregonator),
    _problem("van_der_pol_1000", "electronics", "stiff", {"x": "v", "v": "mu*(1 - x**2)*v - x"}, [2, 0], 2000, {"mu": 1000.0},
             obtained=_TWO, plain=_van_der_pol),
    _problem("prothero_robinson", "mathematics", "stiff", {"y": "-k*(y - cos(t)) - sin(t)"}, [2], 10, {"k": 1e5}, obtained=_CLOSED, closed=_prothero),
    _problem("radon_daughters", "nuclear physics", "stiff",
             {"A": "-k1*A", "B": "k1*A - k2*B", "C": "k2*B - k3*C", "D": "k3*C - k4*D"}, [1e6, 0, 0, 0], 3600,
             {"k1": _LN2 / 185.88, "k2": _LN2 / 1608, "k3": _LN2 / 1194, "k4": _LN2 / 1.643e-4}, obtained=_CLOSED + " (Bateman)", closed=_decay_chain),
    _problem("enzyme", "biochemistry", "stiff", {"S": "km*C - kf*(E0 - C)*S", "C": "kf*(E0 - C)*S - (km + kc)*C", "P": "kc*C"}, [1e-3, 0, 0], 0.9,
             {"kf": 1e8, "km": 100.0, "kc": 1000.0, "E0": 1e-6}, obtained=_TWO, plain=_enzyme),
    _problem("diode_rectifier", "electronics", "stiff", {"V": "(Is*(exp((U*sin(w*t) - V)/Vt) - 1) - V/R)/C"}, [0], 0.05,
             {"Is": 1e-12, "U": 10.0, "w": 100 * math.pi, "Vt": 0.05, "R": 1000.0, "C": 1e-4}, obtained=_TWO, plain=_rectifier),
    _problem("flame_ball", "combustion", "late_stiff", {"y": "y**2 - y**3"}, [1e-4], 2e4, obtained=_CLOSED + " (Lambert W)", closed=_flame),
    # The radius alone ends at 1 whenever the ignition was; the integral of it keeps an error of that time.
    _problem("flame_front", "combustion", "late_stiff", {"y": "y**2 - y**3", "s": "y"}, [1e-4, 0], 2e4, obtained=_CLOSED + " (Lambert W)",
             closed=_flame_front),
    _problem("flame_ignition", "combustion", "smooth", {"y": "y**2 - y**3"}, [1e-3], 1006, obtained=_CLOSED + " (Lambert W)", closed=_flame),
    _problem("adiabatic_reactor", "chemical engineering", "smooth",
             {"c": "-k0*exp(-Ta/T)*c", "T": "rise/c0*k0*exp(-Ta/T)*c"}, [2000, 350], 61.5,
             {"k0": 1e12, "Ta": 12000.0, "rise": 150.0, "c0": 2000.0}, obtained="closed form for t(X) (one integral), solved for X with 40 digits", closed=_reactor),
)


def problem_of(name: str) -> Problem:
    return next(p for p in PROBLEMS if p.name == name)


def errors(problem: Problem, values: Sequence[float]) -> dict[str, float]:
    """The relative error of each final value. A value that is nearly zero is measured against a hundredth of the largest value
    that the state had, for the zeros of an orbit have no relative error. Not finite counts as infinitely wrong."""
    out = {}
    for name, value in zip(problem.rhs, values, strict=True):
        right = problem.expected[name]
        off = abs(float(value) - right) / max(abs(right), _FLOOR * problem.largest[name])
        out[name] = off if math.isfinite(off) else math.inf
    return out


def error(problem: Problem, values: Sequence[float]) -> float:
    return max(errors(problem, values).values())


def text_function(problem: Problem) -> tuple[Callable[[float, np.ndarray], np.ndarray], list[float], bool]:
    """The equations as Tribos reads them from their text, the times at which they switch, and whether they can jump."""
    import sympy as sp

    from tribos.dynamis.engine import _build_ode_exprs, has_jumps
    from tribos.dynamis.limits import ARRAY_MODULES
    from tribos.dynamis.pieces import switch_times

    t, states, expressions = _build_ode_exprs(problem.rhs, list(problem.rhs), problem.parameters)
    function = sp.lambdify((t, states), expressions, modules=ARRAY_MODULES)
    # LSODA gives the time as a Python float, for which 1/0 is an exception, also in the branch of a condition that does not
    # count: a rocket of 50 kg - 1 kg/s * t if t < 20 fails at t = 50. The other methods give NumPy numbers, with inf there.
    return (lambda time, y: np.asarray(function(np.float64(time), y), dtype=float).ravel()), switch_times(expressions, t, problem.t_span), has_jumps(expressions)


# --- Calculating the references again.

def closed_values(problem: Problem, digits: int = 40) -> list[float]:
    """The closed form at the end of the run, from the same binary numbers that a solver is given."""
    if problem.closed is None:
        raise ValueError(f"{problem.name} has no closed form.")
    with mp.workdps(digits):
        given = {**{k: mpf(v) for k, v in problem.parameters.items()}, **{f"{k}0": mpf(v) for k, v in problem.initial_state.items()}}
        return [float(v) for v in problem.closed(given, mpf(problem.t_span[1]))]


def taylor_values(problem: Problem, digits: int) -> list[Any]:
    plain = problem.plain
    assert plain is not None
    with mp.workdps(digits):
        state, ends = [mpf(v) for v in problem.initial_state.values()], [problem.t_span[0], *problem.breaks, problem.t_span[1]]
        for start, end in zip(ends[:-1], ends[1:], strict=True):
            # The derivatives come from points after the start of each step. The last step may look past a switch, where the
            # equations of the part before it have to go on.
            here = _burning if problem.breaks and end == problem.breaks[0] else plain
            state = list(mp.odefun(lambda t, y, f=here: list(f(t, y, mpmath)), mpf(start), state)(mpf(end)))
        return state


def scipy_values(problem: Problem, method: str, rtol: float) -> tuple[np.ndarray, np.ndarray]:
    """The final values and the largest ones on the way, from the Python function or else from the text."""
    from scipy.integrate import solve_ivp

    from tribos.dynamis.pieces import inside

    plain, start = problem.plain, np.array(list(problem.initial_state.values()))
    function: Any = (lambda t, y: plain(t, y, math)) if plain else text_function(problem)[0]
    size = np.array([problem.largest.get(n, 0.0) or 1.0 for n in problem.rhs])
    breaks = problem.breaks if plain else text_function(problem)[1]  # DOP853 steps over a pulse that it is not told of
    largest, ends = np.abs(start), [problem.t_span[0], *breaks, problem.t_span[1]]
    for a, b in zip(ends[:-1], ends[1:], strict=True):
        here: Any = (lambda t, y: _burning(t, y, math)) if problem.breaks and b == problem.breaks[0] else function
        if not plain and breaks:  # both ends of a part on the part's own side of the switch, or the steps shrink to nothing
            here = inside(function, a, b, first=a == ends[0], last=b == ends[-1])
        run = solve_ivp(here, (a, b), start, method=method, rtol=rtol, atol=rtol * 1e-3 * size)
        if not run.success:
            raise RuntimeError(f"{problem.name} with {method}: {run.message}")
        start, largest = run.y[:, -1], np.maximum(largest, np.abs(run.y).max(axis=1))
    return start, largest


def shared_digits(problem: Problem, first: Sequence[Any], second: Sequence[Any], largest: Sequence[float]) -> int:
    apart = max(float(abs(a - b) / max(abs(a), _FLOOR * size)) for a, b, size in zip(first, second, largest, strict=True))
    return 15 if apart < 1e-15 else int(-math.log10(apart))


def recompute(problem: Problem) -> tuple[list[float], list[float], int, str]:
    """(expected values, largest values, digits, what a further method says)."""
    second = "Radau" if problem.stiff else "DOP853"
    other, largest = scipy_values(problem, second, 1e-13 if problem.plain else 1e-12)
    sizes = [float(f"{v:.3g}") for v in largest]
    if problem.closed is not None:
        values: Sequence[Any] = closed_values(problem)
        digits = min(15, shared_digits(problem, values, closed_values(problem, 50), sizes))
    elif not problem.stiff:
        values, more = taylor_values(problem, 20), taylor_values(problem, 25)
        digits, values = shared_digits(problem, values, more, sizes), more
    else:
        values = scipy_values(problem, "LSODA", 1e-13)[0]
        digits = shared_digits(problem, values, other, sizes)
        values = other
        return [float(v) for v in values], sizes, digits, f"LSODA and Radau share {digits} digits"
    return [float(v) for v in values], sizes, digits, f"{second} shares {shared_digits(problem, values, other, sizes)} digits"


def main(names: Sequence[str]) -> None:
    for problem in PROBLEMS:
        if names and problem.name not in names:
            continue
        begun = time.monotonic()
        try:
            values, largest, digits, note = recompute(problem)
        except Exception as exc:  # noqa: BLE001 - the others are still wanted
            print(f"# {problem.name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        if problem.expected:
            note += f"; the stored values are {error(problem, values):.1e} off"
        print(f'    "{problem.name}": ({tuple(values)!r}, {tuple(largest)!r}, {digits}),  # {note}; {time.monotonic() - begun:.1f} s', flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
    main(sys.argv[1:])
