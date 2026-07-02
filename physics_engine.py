"""
physics_engine.py - Universal Physics Solver
Handles: Oscillators, Pendulum, Projectile, Kinematics, Free Fall,
         Circular Motion, Optics, Electric Circuits, Waves, Thermodynamics,
         Work-Energy, and Electromagnetic Induction oscillators.
Output uses Unicode symbols (ω, ζ, τ, θ, π, λ, etc.) for proper rendering.
"""

import re
import math

# ─────────────────────────────────────────────────────────────
#  Helper utilities
# ─────────────────────────────────────────────────────────────

def _num(s):
    try:
        return float(s)
    except Exception:
        return None

def _find(pattern, text, group=1, flags=re.IGNORECASE):
    m = re.search(pattern, text, flags)
    return _num(m.group(group)) if m else None

def _fmt(val, prec=4):
    if val is None:
        return "?"
    if val == 0:
        return "0"
    if abs(val) >= 1e5 or (abs(val) < 1e-3 and abs(val) > 0):
        return f"{val:.3e}"
    return f"{val:.{prec}g}"


# ─────────────────────────────────────────────────────────────
#  Problem Classifiers
# ─────────────────────────────────────────────────────────────

PROBLEM_TYPES = {
    "oscillator":   ["spring", "oscillat", "mass-spring", "damped", "shm", "simple harmonic", "stiffness", "spring constant"],
    "pendulum":     ["pendulum", "bob", "string length", "simple pendulum"],
    "projectile":   ["projectile", "thrown", "launched", "angle", "range", "horizontal", "fired", "ball thrown"],
    "kinematics":   ["initial velocity", "final velocity", "distance travelled", "decelerat", "retardat", "brakes", "suvat", "displacement"],
    "gravity":      ["free fall", "dropped from", "falls from", "height", "fall under gravity"],
    "em_induction": ["magnetic field", "induction", "emf", "faraday", "strip", "conductor"],
    "circular":     ["circular motion", "centripetal", "rpm", "revolution", "angular velocity"],
    "optics":       ["lens", "mirror", "focal", "refraction", "snell", "refractive index", "image distance"],
    "thermo":       ["specific heat", "calorimetry", "thermal", "ideal gas", "temperature change"],
    "wave":         ["wavelength", "wave speed", "frequency of wave", "doppler", "sound wave"],
    "electric":     ["current", "voltage", "resistor", "ohm", "power dissipated", "circuit"],
    "work_energy":  ["work done", "kinetic energy", "potential energy", "joule"],
}

def classify_problem(text):
    text_lower = text.lower()
    scores = {}
    for ptype, keywords in PROBLEM_TYPES.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[ptype] = score
    if not scores:
        return "unknown"
    return max(scores, key=scores.get)


# ─────────────────────────────────────────────────────────────
#  Individual Solvers
# ─────────────────────────────────────────────────────────────

def solve_oscillator(text):
    """Damped / EM-induction oscillator solver."""

    # Parse mass
    grams = _find(r'([0-9.]+)\s*(?:grams|g)(?:\s|$|\b)', text)
    kg    = _find(r'([0-9.]+)\s*(?:kg|kilogram)', text)
    m = kg if kg else (grams / 1000.0 if grams else 1.0)

    # Parse stiffness
    k = _find(r'(?:spring\s*constant|stiffness|k\s*=)\s*(?:of\s*)?([0-9.]+)', text) or 1.0

    # Parse damping: direct, or derive from EM: c = B^2 L^2 / R
    c = _find(r'(?:damping\s*coefficient|c\s*=)\s*([0-9.]+)', text)
    if c is None:
        B = _find(r'(?:magnetic\s*field|B\s*=)\s*(?:of\s*)?([0-9.]+)', text)
        R = _find(r'(?:resistance|R\s*=)\s*([0-9.]+)', text)
        L_cm = _find(r'([0-9.]+)\s*cm\s*(?:long)?', text)
        L_m  = _find(r'([0-9.]+)\s*m\s*(?:long)?', text)
        L = (L_cm / 100.0) if L_cm else L_m
        if B and R and L:
            c = (B**2 * L**2) / R
        else:
            c = 0.0

    omega0 = math.sqrt(k / m)
    zeta   = c / (2.0 * math.sqrt(m * k)) if (c > 0 and m > 0 and k > 0) else 0.0

    lines = [f"Given: m = {_fmt(m)} kg, k = {_fmt(k)} N/m, c = {_fmt(c)} Ns/m"]
    if c > 0 and re.search(r'magnetic', text, re.IGNORECASE):
        B = _find(r'(?:magnetic\s*field|B\s*=)\s*(?:of\s*)?([0-9.]+)', text)
        R = _find(r'(?:resistance|R\s*=)\s*([0-9.]+)', text)
        L_cm = _find(r'([0-9.]+)\s*cm', text)
        L = L_cm / 100 if L_cm else None
        if B and L and R:
            lines.append(f"   (c = B² L² / R = {B}² x {L}² / {R} = {_fmt(c)} Ns/m)")
    lines.append("")

    if zeta < 1.0:
        omega_d = omega0 * math.sqrt(1.0 - zeta**2)
        f_d     = omega_d / (2.0 * math.pi)
        T       = 1.0 / f_d
        gamma   = c / (2.0 * m)
        tau     = (1.0 / gamma) if gamma > 0 else math.inf
        N       = f_d * tau    if gamma > 0 else math.inf
        Q       = math.sqrt(m * k) / c if c > 0 else math.inf

        lines += [
            f"ω₀ = √(k/m) = {_fmt(omega0)} rad/s",
            f"ζ = {_fmt(zeta, 6)}  (Underdamped)",
            f"ω_d = ω₀ × √(1 − ζ²) = {_fmt(omega_d)} rad/s",
            f"f = ω_d / 2π = {_fmt(f_d)} Hz",
            f"T = {_fmt(T)} s",
        ]
        if c > 0:
            lines += [
                f"τ (1/e decay) = 2m/c = {_fmt(tau)} s",
                f"Q = √(mk)/c = {_fmt(Q)}",
                f"",
                f"N = f × τ = {_fmt(f_d)} × {_fmt(tau)} = {_fmt(N)}",
                f"Answer: N ≈ {round(N)}",
            ]
    elif zeta == 1.0:
        lines += [f"ω₀ = {_fmt(omega0)} rad/s", "ζ = 1 → Critically Damped"]
    else:
        lines += [f"ω₀ = {_fmt(omega0)} rad/s", f"ζ = {_fmt(zeta)} → Overdamped"]

    return "\n".join(lines), "oscillator"


def solve_pendulum(text):
    L = _find(r'(?:length|L\s*=)\s*([0-9.]+)\s*(?:m\b|meter)', text)
    L_cm = _find(r'([0-9.]+)\s*cm', text)
    if L_cm and not L:
        L = L_cm / 100.0
    if not L:
        L = 1.0
    g = _find(r'g\s*=\s*([0-9.]+)', text) or 9.8

    T = 2.0 * math.pi * math.sqrt(L / g)
    f = 1.0 / T
    omega = 2.0 * math.pi * f

    lines = [
        f"Given: L = {_fmt(L)} m, g = {_fmt(g)} m/s²",
        f"",
        f"T = 2π × √(L/g) = {_fmt(T)} s",
        f"f = 1/T = {_fmt(f)} Hz",
        f"ω = 2π×f = {_fmt(omega)} rad/s",
    ]
    return "\n".join(lines), "pendulum"


def solve_projectile(text):
    u = _find(r'(?:speed|velocity|launched|thrown|fired)\s*(?:at|of|with)?\s*([0-9.]+)\s*(?:m/s)', text) or \
        _find(r'([0-9.]+)\s*m/s', text) or 10.0
    theta_deg = _find(r'(?:angle|at)\s*([0-9.]+)\s*(?:degree|deg)', text) or 45.0
    g = _find(r'g\s*=\s*([0-9.]+)', text) or 9.8

    theta = math.radians(theta_deg)
    ux = u * math.cos(theta)
    uy = u * math.sin(theta)
    T  = 2.0 * uy / g
    R  = ux * T
    H  = uy**2 / (2.0 * g)

    lines = [
        f"Given: u = {_fmt(u)} m/s, θ = {_fmt(theta_deg)}°, g = {_fmt(g)} m/s²",
        f"",
        f"uₓ = u cos(θ) = {_fmt(ux)} m/s",
        f"uᵧ = u sin(θ) = {_fmt(uy)} m/s",
        f"Time of flight T = 2uᵧ/g = {_fmt(T)} s",
        f"Range R = uₓ × T = {_fmt(R)} m",
        f"Max Height H = uᵧ² / 2g = {_fmt(H)} m",
    ]
    return "\n".join(lines), "projectile"


def solve_kinematics(text):
    u = (_find(r'(?:initial\s*(?:velocity|speed)|u\s*=)\s*([0-9.]+)', text) or
         _find(r'from\s+([0-9.]+)\s*m/s', text))
    v = (_find(r'(?:final\s*(?:velocity|speed)|v\s*=)\s*([0-9.]+)', text) or
         _find(r'(?:to|till)\s+([0-9.]+)\s*m/s', text))
    if v is None and re.search(r'(?:rest|stop)', text, re.IGNORECASE):
        v = 0.0
    a = _find(r'(?:acceleration|deceleration|retardation)\s*(?:of|=|is|at)?\s*([0-9.]+)', text)
    if re.search(r'deceler|retard|brakes', text, re.IGNORECASE) and a:
        a = -abs(a)
    t = _find(r'(?:time|t\s*=)\s*([0-9.]+)\s*(?:s\b|sec)', text)
    s = _find(r'(?:distance|displacement|s\s*=)\s*([0-9.]+)\s*m\b', text)

    lines = []
    if u is not None and a is not None and t is not None:
        v_c = u + a * t
        s_c = u * t + 0.5 * a * t**2
        lines += [f"v = u + at = {u} + {a}×{t} = {_fmt(v_c)} m/s",
                  f"s = ut + 0.5at² = {_fmt(s_c)} m"]
    elif u is not None and v is not None and a is not None:
        t_c = (v - u) / a if a != 0 else math.inf
        s_c = (v**2 - u**2) / (2.0 * a) if a != 0 else 0
        lines += [f"t = (v−u)/a = ({_fmt(v)}−{_fmt(u)})/{_fmt(a)} = {_fmt(t_c)} s",
                  f"s = (v²−u²)/2a = {_fmt(s_c)} m"]
    elif u is not None and v is not None and s is not None:
        a_c = (v**2 - u**2) / (2.0 * s) if s != 0 else 0
        lines += [f"a = (v²−u²)/2s = {_fmt(a_c)} m/s²"]
    else:
        lines.append("Could not identify enough SUVAT variables. Specify u, v, a, t or s.")
    return "\n".join(lines), "kinematics"


def solve_free_fall(text):
    h = (_find(r'(?:height|dropped?\s*from|falls?\s*from)\s*(?:of|from)?\s*([0-9.]+)\s*m\b', text) or
         _find(r'([0-9.]+)\s*m\s*(?:height|high|tall)', text) or 10.0)
    g = _find(r'g\s*=\s*([0-9.]+)', text) or 9.8

    t = math.sqrt(2.0 * h / g)
    v = math.sqrt(2.0 * g * h)

    lines = [
        f"Given: h = {_fmt(h)} m, g = {_fmt(g)} m/s²",
        f"",
        f"t = √(2h/g) = {_fmt(t)} s",
        f"v = √(2gh) = {_fmt(v)} m/s",
    ]
    return "\n".join(lines), "free_fall"


def solve_circular(text):
    r = _find(r'(?:radius|r\s*=)\s*([0-9.]+)\s*m\b', text)
    v = _find(r'(?:speed|velocity)\s*(?:of|=)?\s*([0-9.]+)\s*m/s', text)
    rpm = _find(r'([0-9.]+)\s*(?:rpm|rev/min|rps)', text)
    m = _find(r'([0-9.]+)\s*kg\b', text)

    lines = []
    if rpm and r:
        omega = rpm * 2.0 * math.pi / 60.0
        v_c = omega * r
        a   = omega**2 * r
        lines += [f"ω = 2π × rpm/60 = {_fmt(omega)} rad/s",
                  f"v = ωr = {_fmt(v_c)} m/s",
                  f"a (centripetal) = ω²r = {_fmt(a)} m/s²"]
        if m:
            lines.append(f"F = m×a = {_fmt(m*a)} N")
    elif v and r:
        omega = v / r
        a     = v**2 / r
        T_c   = 2.0 * math.pi * r / v
        lines += [f"ω = v/r = {_fmt(omega)} rad/s",
                  f"a = v²/r = {_fmt(a)} m/s²",
                  f"T = 2π×r/v = {_fmt(T_c)} s"]
        if m:
            lines.append(f"F = mv²/r = {_fmt(m*a)} N")
    else:
        lines.append("Provide radius and speed (or RPM) to solve circular motion.")
    return "\n".join(lines), "circular"


def solve_optics(text):
    f  = _find(r'(?:focal\s*length|f\s*=)\s*([0-9.]+)', text)
    u  = _find(r'(?:object\s*distance|u\s*=)\s*-?\s*([0-9.]+)', text)
    n1 = _find(r'(?:refractive\s*index|n\s*=)\s*([0-9.]+)', text)

    lines = []
    if f and u:
        u_s = -abs(u)
        v_c = 1.0 / (1.0/f + 1.0/u_s) if (1.0/f + 1.0/u_s) != 0 else math.inf
        mag = -v_c / u_s if u_s != 0 else 0
        lines += [
            f"Using 1/v − 1/u = 1/f (standard sign convention: u = {u_s} cm, f = {f} cm)",
            f"v = {_fmt(v_c)} cm",
            f"m (magnification) = −v/u = {_fmt(mag)}",
            "Real & inverted" if mag < 0 else "Virtual & erect",
        ]
    elif n1:
        ca = math.degrees(math.asin(1.0 / n1))
        lines += [f"Critical angle = sin⁻¹(1/n) = sin⁻¹(1/{n1}) = {_fmt(ca)}°"]
    else:
        lines.append("Provide focal length and object distance (or refractive index).")
    return "\n".join(lines), "optics"


def solve_electric(text):
    V = _find(r'(?:voltage|potential|emf|V\s*=)\s*([0-9.]+)\s*(?:V\b|volt)', text)
    I = _find(r'(?:current|I\s*=)\s*([0-9.]+)\s*(?:A\b|amp)', text)
    R = _find(r'(?:resistance|R\s*=)\s*([0-9.]+)\s*(?:ohm|Ohm)', text)

    lines = []
    if V and R:
        I_c = V / R
        P_c = V**2 / R
        lines += [f"I = V/R = {V}/{R} = {_fmt(I_c)} A",
                  f"P = V²/R = {_fmt(P_c)} W"]
    elif I and R:
        V_c = I * R
        P_c = I**2 * R
        lines += [f"V = IR = {I}×{R} = {_fmt(V_c)} V",
                  f"P = I²R = {_fmt(P_c)} W"]
    elif V and I:
        R_c = V / I
        P_c = V * I
        lines += [f"R = V/I = {V}/{I} = {_fmt(R_c)} Ω",
                  f"P = VI = {_fmt(P_c)} W"]
    else:
        lines.append("Provide any two of: Voltage (V), Current (I), Resistance (R).")
    return "\n".join(lines), "electric"


def solve_wave(text):
    lam = _find(r'(?:wavelength|lambda\s*=)\s*([0-9.e-]+)\s*(?:m\b|nm|cm)', text)
    f   = _find(r'(?:frequency|f\s*=)\s*([0-9.e]+)\s*(?:Hz|kHz|MHz|GHz)', text)
    v   = _find(r'(?:speed|v\s*=)\s*([0-9.e]+)\s*(?:m/s)', text)

    lines = []
    if lam and f:
        v_c = f * lam
        lines.append(f"v = f × λ = {f} × {lam} = {_fmt(v_c)} m/s")
    elif v and f:
        lam_c = v / f
        lines.append(f"λ = v/f = {v}/{f} = {_fmt(lam_c)} m")
    elif v and lam:
        f_c = v / lam
        lines.append(f"f = v/λ = {v}/{lam} = {_fmt(f_c)} Hz")
    else:
        lines.append("Provide any two of: wavelength, frequency, wave speed.")
    return "\n".join(lines), "wave"


def solve_thermo(text):
    m   = _find(r'([0-9.]+)\s*kg\b', text)
    c   = _find(r'(?:specific\s*heat|c\s*=)\s*([0-9.]+)', text)
    dT  = _find(r'(?:temperature\s*(?:change|rise|drop|difference)|delta\s*T|dT)\s*(?:of|=|by)?\s*([0-9.]+)', text)
    Q   = _find(r'(?:heat|Q\s*=)\s*([0-9.]+)\s*(?:J\b|kJ|joule)', text)

    lines = []
    if m and c and dT:
        Q_c = m * c * dT
        lines.append(f"Q = mcΔT = {m} × {c} × {dT} = {_fmt(Q_c)} J")
    elif Q and m and c:
        dT_c = Q / (m * c)
        lines.append(f"ΔT = Q/mc = {Q}/({m}×{c}) = {_fmt(dT_c)} K")
    elif Q and m and dT:
        c_c = Q / (m * dT)
        lines.append(f"c = Q/(mΔT) = {Q}/({m}×{dT}) = {_fmt(c_c)} J/(kg·K)")
    else:
        lines.append("Provide mass, specific heat capacity, and temperature change.")
    return "\n".join(lines), "thermo"


def solve_work_energy(text):
    m = _find(r'([0-9.]+)\s*kg\b', text)
    all_speeds = re.findall(r'([0-9.]+)\s*m/s', text)
    h = _find(r'(?:height|h\s*=)\s*([0-9.]+)\s*m\b', text)
    F = _find(r'(?:force|F\s*=)\s*([0-9.]+)\s*N\b', text)
    d = _find(r'(?:distance|d\s*=)\s*([0-9.]+)\s*m\b', text)
    g = 9.8

    lines = []
    if m and all_speeds:
        v = float(all_speeds[-1])
        KE = 0.5 * m * v**2
        lines.append(f"KE = 0.5mv² = 0.5 × {m} × {v}² = {_fmt(KE)} J")
    if m and h:
        PE = m * g * h
        lines.append(f"PE = mgh = {m} × {g} × {h} = {_fmt(PE)} J")
    if F and d:
        W = F * d
        lines.append(f"W = F·d = {F} × {d} = {_fmt(W)} J")
    if not lines:
        lines.append("Provide mass & speed (KE), or mass & height (PE), or force & distance (W).")
    return "\n".join(lines), "work_energy"


# ─────────────────────────────────────────────────────────────
#  Main Dispatcher
# ─────────────────────────────────────────────────────────────

SOLVER_MAP = {
    "oscillator":   solve_oscillator,
    "em_induction": solve_oscillator,
    "pendulum":     solve_pendulum,
    "projectile":   solve_projectile,
    "kinematics":   solve_kinematics,
    "gravity":      solve_free_fall,
    "circular":     solve_circular,
    "optics":       solve_optics,
    "electric":     solve_electric,
    "wave":         solve_wave,
    "thermo":       solve_thermo,
    "work_energy":  solve_work_energy,
}

def solve(text: str):
    """Auto-classify and solve any physics problem."""
    ptype = classify_problem(text)
    fn = SOLVER_MAP.get(ptype)
    if fn:
        return fn(text)

    return (
        "I can solve the following types of physics problems:\n\n"
        "→ Oscillators / SHM (spring-mass, damped, EM-induction oscillator)\n"
        "→ Simple Pendulum\n"
        "→ Projectile Motion\n"
        "→ Kinematics (SUVAT: v=u+at, etc.)\n"
        "→ Free Fall / Gravity\n"
        "→ Circular Motion\n"
        "→ Optics (lens formula, critical angle)\n"
        "→ Electric Circuits (Ohm's law, power)\n"
        "→ Waves (v = f × λ)\n"
        "→ Thermodynamics (Q = mcΔT)\n"
        "→ Work & Energy (KE, PE, Work)\n\n"
        "Please rephrase with clear numerical values.",
        "unknown"
    )
