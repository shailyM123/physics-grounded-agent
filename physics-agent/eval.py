"""
eval.py — Evaluation Harness
--------------------------------
Companies care a LOT about this in 2026: how do you PROVE your AI system
is actually better/more reliable, instead of just claiming it? This script
runs a fixed set of physics test cases through:
   (A) our tool-grounded agent (PINN + verification)
   (B) a plain LLM asked to solve the same problem with no tool, just its
       own "reasoning"
...and compares both against the real analytical solution, printing a
report. This is a genuinely resume-worthy artifact: an evaluation pipeline
with a quantified accuracy comparison, not just a demo.

Run it with:
    python eval.py
"""

import os
import json
import numpy as np
import anthropic

from pinn_solver import train_pinn, predict, analytical_solution
from verify import verify_solution

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# A small fixed test set — all underdamped so we have exact analytical answers.
TEST_CASES = [
    {"mass": 1.0, "damping": 0.5, "stiffness": 4.0, "initial_position": 1.0, "initial_velocity": 0.0, "t_max": 5.0},
    {"mass": 2.0, "damping": 1.0, "stiffness": 10.0, "initial_position": 0.5, "initial_velocity": 1.0, "t_max": 4.0},
    {"mass": 1.5, "damping": 0.3, "stiffness": 6.0, "initial_position": 2.0, "initial_velocity": -1.0, "t_max": 6.0},
]


def ask_plain_llm(case: dict) -> float:
    """Asks Claude to just directly guess the final position with no tool."""
    prompt = (
        f"A damped harmonic oscillator: mass={case['mass']}kg, "
        f"damping={case['damping']}, stiffness={case['stiffness']}, "
        f"initial position={case['initial_position']}m, "
        f"initial velocity={case['initial_velocity']}m/s. "
        f"What is the position x at t={case['t_max']}s? "
        f"Reply with ONLY a number, no words."
    )
    response = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=50,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    try:
        return float(text.split()[0])
    except (ValueError, IndexError):
        return float("nan")


def run_eval():
    results = []
    for i, case in enumerate(TEST_CASES):
        print(f"\nCase {i+1}: {case}")

        # --- Ground truth ---
        exact = analytical_solution(
            case["mass"], case["damping"], case["stiffness"],
            case["initial_position"], case["initial_velocity"], [case["t_max"]]
        )[0]

        # --- Our grounded agent (PINN) ---
        model = train_pinn(case["mass"], case["damping"], case["stiffness"],
                            case["initial_position"], case["initial_velocity"],
                            case["t_max"], epochs=1500)
        t_vals, x_vals = predict(model, case["t_max"], n_points=50)
        pinn_final = x_vals[-1]

        # --- Plain LLM guess (no tool) ---
        llm_guess = ask_plain_llm(case)

        pinn_error = abs(pinn_final - exact)
        llm_error = abs(llm_guess - exact) if llm_guess == llm_guess else float("nan")  # nan check

        results.append({
            "case": i + 1,
            "exact_answer": round(exact, 4),
            "pinn_agent_answer": round(pinn_final, 4),
            "pinn_agent_error": round(pinn_error, 4),
            "plain_llm_answer": round(llm_guess, 4) if llm_guess == llm_guess else "N/A",
            "plain_llm_error": round(llm_error, 4) if llm_error == llm_error else "N/A",
        })

    print("\n" + "=" * 70)
    print("EVALUATION REPORT")
    print("=" * 70)
    for r in results:
        print(json.dumps(r, indent=2))

    valid_pinn = [r["pinn_agent_error"] for r in results]
    valid_llm = [r["plain_llm_error"] for r in results if r["plain_llm_error"] != "N/A"]
    print("\nMean PINN-agent error:", round(np.mean(valid_pinn), 4))
    if valid_llm:
        print("Mean plain-LLM error:", round(np.mean(valid_llm), 4))


if __name__ == "__main__":
    run_eval()
