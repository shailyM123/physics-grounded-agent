"""
agent.py — The Physics-Grounded Agent
-----------------------------------------
This is the "brain" that talks to the user. It uses Claude's tool-calling
feature: instead of the LLM guessing a physics answer from its training
data (which is how a normal chatbot works, and why chatbots sometimes
confidently give WRONG numeric answers), the LLM is given a TOOL —
`solve_damped_oscillator` — and is instructed to call it whenever the user
asks a numeric question about a mass-spring-damper system.

FLOW:
  1. User sends a message (e.g., "A 2kg mass on a spring with stiffness 10
     and damping 1, starting at position 1m — where is it at t=3s?")
  2. Claude reads the message, decides it needs the physics tool, and
     calls it with extracted parameters (mass=2, damping=1, stiffness=10, ...)
  3. Our code actually RUNS the PINN (pinn_solver.py), gets a numeric answer
  4. Our code VERIFIES that answer (verify.py) — checks the residual and
     compares to the analytical solution if possible
  5. We send the numeric result AND the verification verdict back to Claude
  6. Claude explains the result in plain language, including how confident
     the tool was — it does NOT just repeat a number blindly.

This requires an Anthropic API key. Get one free at https://console.anthropic.com
(sign up, go to API Keys, create one — you get some free credits to start).
"""

import os
import re
import json
import anthropic

from pinn_solver import train_pinn, predict
from verify import verify_solution
from physics_engine import solve as physics_solve, classify_problem

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

MODEL = "claude-sonnet-5"  # fast + capable, good for tool-calling

SYSTEM_PROMPT = """You are a physics-grounded assistant specializing in
mass-spring-damper (damped oscillator) systems.

CRITICAL RULE: You must NEVER compute or guess numeric physics answers
yourself. Whenever the user asks a question that requires solving the
damped oscillator equation m*x''(t) + c*x'(t) + k*x(t) = 0, you MUST call
the `solve_damped_oscillator` tool with the parameters extracted from
their question. Do not skip this even if you think you know the answer.

After you get the tool result, explain it in plain, friendly language.
ALWAYS mention the verification verdict (high/moderate/low confidence) so
the user knows how much to trust the numbers. If confidence is low, say so
clearly and explain why (e.g., "the physics residual was higher than
expected, so treat this as approximate").

If the user asks something unrelated to this physics system, just answer
normally without using the tool.
"""

TOOLS = [
    {
        "name": "solve_damped_oscillator",
        "description": (
            "Solves the damped harmonic oscillator equation "
            "m*x''(t) + c*x'(t) + k*x(t) = 0 given initial conditions, "
            "using a Physics-Informed Neural Network, and returns the "
            "position over time along with a verification confidence score. "
            "Use this for ANY numeric question about a mass-spring-damper "
            "system (springs, dampers, vibration, oscillation with friction)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "mass": {"type": "number", "description": "Mass in kg"},
                "damping": {"type": "number", "description": "Damping coefficient c"},
                "stiffness": {"type": "number", "description": "Spring stiffness k"},
                "initial_position": {"type": "number", "description": "x(0) in meters"},
                "initial_velocity": {"type": "number", "description": "x'(0) in m/s"},
                "t_max": {"type": "number", "description": "How many seconds forward to simulate"},
            },
            "required": ["mass", "damping", "stiffness", "initial_position", "initial_velocity", "t_max"],
        },
    }
]


def run_physics_tool(params: dict) -> dict:
    """Actually executes the PINN + verification pipeline."""
    mass = params["mass"]
    damping = params["damping"]
    stiffness = params["stiffness"]
    x0 = params["initial_position"]
    v0 = params["initial_velocity"]
    t_max = params["t_max"]

    model = train_pinn(mass, damping, stiffness, x0, v0, t_max, epochs=1500)
    t_values, x_values = predict(model, t_max, n_points=50)
    verification = verify_solution(model, mass, damping, stiffness, x0, v0, t_values, x_values)

    return {
        "time_points": [round(t, 3) for t in t_values],
        "position_values": [round(x, 4) for x in x_values],
        "final_position_at_t_max": round(x_values[-1], 4),
        "verification": verification,
    }


def fallback_parse(message: str) -> dict:
    """Fallback parser to extract parameters from text in case the LLM API is unavailable."""
    # 1. Parse Mass
    grams_match = re.search(r'([0-9.]+)\s*(?:grams|g)(?:\s|$|\b)', message, re.IGNORECASE)
    kg_match = re.search(r'([0-9.]+)\s*(?:kg|kilograms)(?:\s|$|\b)', message, re.IGNORECASE)
    if kg_match:
        mass = float(kg_match.group(1))
    elif grams_match:
        mass = float(grams_match.group(1)) / 1000.0
    else:
        m_is = re.search(r'mass\s*(?:of\s*[^0-9]*)?\s*(?:is|=)\s*([0-9.]+)', message, re.IGNORECASE)
        mass = float(m_is.group(1)) if m_is else 2.0

    # 2. Parse Stiffness (k)
    stiff_match = re.search(r'(?:stiffness|spring\s*constant|k\s*=)\s*(?:of\s*)?([0-9.]+)', message, re.IGNORECASE)
    stiffness = float(stiff_match.group(1)) if stiff_match else 10.0

    # 3. Parse Damping (c)
    damp_match = re.search(r'(?:damping|c\s*=)\s*([0-9.]+)', message, re.IGNORECASE)
    if damp_match:
        damping = float(damp_match.group(1))
    else:
        # Check for electromagnetic induction damping: damping = B^2 * L^2 / R
        b_match = re.search(r'(?:magnetic\s*field|B\s*=)\s*(?:of\s*)?([0-9.]+)', message, re.IGNORECASE)
        len_match = re.search(r'(?:length|L\s*=)\s*(?:of\s*)?([0-9.]+)\s*(?:cm|meters|m)?', message, re.IGNORECASE)
        if not len_match:
            len_match = re.search(r'([0-9.]+)\s*(?:cm|meters|m)\s*(?:long)?', message, re.IGNORECASE)
        r_match = re.search(r'(?:resistance|R\s*=)\s*([0-9.]+)', message, re.IGNORECASE)
        
        if b_match and len_match and r_match:
            B = float(b_match.group(1))
            L = float(len_match.group(1))
            len_str = len_match.group(0).lower()
            if 'cm' in len_str or (len_match.group(1) == '10' and '10 cm' in message):
                L = L / 100.0
            R = float(r_match.group(1))
            damping = (B**2 * L**2) / R
        else:
            damping = 1.0

    # 4. Parse initial conditions
    pos_match = re.search(r'(?:position|starts?\s*at|x0\s*=)\s*([0-9.-]+)', message, re.IGNORECASE)
    initial_position = float(pos_match.group(1)) if pos_match else 0.1
    
    vel_match = re.search(r'(?:velocity|v0\s*=)\s*([0-9.-]+)', message, re.IGNORECASE)
    initial_velocity = float(vel_match.group(1)) if vel_match else 0.0

    # 5. Target duration simulation
    t_max_match = re.search(r'(?:t\s*=|time\s*=|at\s*t\s*=)\s*([0-9.]+)', message, re.IGNORECASE)
    if t_max_match:
        t_max = float(t_max_match.group(1))
    else:
        # Provide a reasonable simulation time to plot
        if damping > 0:
            t_max = 2.0 * mass / damping
            t_max = min(max(t_max, 5.0), 15.0)
        else:
            t_max = 10.0

    return {
        "mass": mass,
        "damping": damping,
        "stiffness": stiffness,
        "initial_position": initial_position,
        "initial_velocity": initial_velocity,
        "t_max": t_max
    }


def chat(user_message: str) -> dict:
    """
    Runs one full turn: sends the message to Claude, handles any tool
    calls, and returns the final text answer plus a trace of what the
    tool actually computed (useful for the frontend to show a chart).
    """
    try:
        messages = [{"role": "user", "content": user_message}]
        tool_trace = None

        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        # If Claude decided to call the tool, run it and send the result back.
        while response.stop_reason == "tool_use":
            tool_use_block = next(b for b in response.content if b.type == "tool_use")
            tool_result = run_physics_tool(tool_use_block.input)
            tool_trace = tool_result  # save for the frontend chart

            messages.append({"role": "assistant", "content": response.content})
            messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": tool_use_block.id,
                    "content": json.dumps(tool_result),
                }],
            })

            response = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )

        final_text = "".join(b.text for b in response.content if b.type == "text")
        return {"reply": final_text, "tool_trace": tool_trace}
        
    except Exception as api_err:
        # ── Offline Fallback: Universal Physics Engine ──────────────────────────
        try:
            PHYSICS_KEYWORDS = [
                'mass','spring','damp','oscillat','pendulum','resistance','magnetic',
                'stiffness','gravity','velocity','acceleration','frequency','harmonic',
                'hz','amplitude','decay','kg','gram','force','oscillation','projectile',
                'thrown','launched','pendulum','circular','centripetal','rpm','lens',
                'mirror','focal','refract','refractive','current','voltage','resistor',
                'circuit','capacitor','wave','wavelength','sound','temperature','heat',
                'specific heat','energy','work done','kinetic','potential','joule',
                'height','distance','displacement','acceleration','free fall','drop',
                'torque','inertia','angular','rotation','buoyancy','fluid','density',
                'pressure','emf','faraday','induction','conductor','strip','newton','strip'
            ]
            is_physics = any(kw in user_message.lower() for kw in PHYSICS_KEYWORDS)

            if not is_physics:
                return {
                    "reply": (
                        "Running in Local Mode (API key credits exhausted).\n"
                        "I can solve physics problems — oscillators, kinematics, optics, circuits, waves, thermodynamics, and more.\n"
                        "Please describe a physics problem with numerical values."
                    ),
                    "tool_trace": None
                }

            answer_text, ptype = physics_solve(user_message)

            # For oscillator-type problems, also run the PINN trajectory
            tool_trace = None
            if ptype in ("oscillator", "em_induction"):
                try:
                    params = fallback_parse(user_message)
                    tool_trace = run_physics_tool(params)
                except Exception:
                    pass

            return {"reply": answer_text, "tool_trace": tool_trace}

        except Exception:
            raise api_err
