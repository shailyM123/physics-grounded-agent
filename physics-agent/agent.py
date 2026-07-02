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
import json
import anthropic

from pinn_solver import train_pinn, predict
from verify import verify_solution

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


def chat(user_message: str) -> dict:
    """
    Runs one full turn: sends the message to Claude, handles any tool
    calls, and returns the final text answer plus a trace of what the
    tool actually computed (useful for the frontend to show a chart).
    """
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
