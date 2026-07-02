"""
app.py — Backend Server
----------------------------
Wraps agent.py in a web API, same queue+metrics pattern as before, so
multiple users hitting /chat at once don't collide with each other.
"""

import time
import queue
import threading
from statistics import mean

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent import chat as run_agent_chat

app = FastAPI(title="Physics-Grounded Agent")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ChatRequest(BaseModel):
    message: str


# ---- Metrics ----
metrics_lock = threading.Lock()
metrics = {"total_requests": 0, "latencies_ms": [], "tool_calls": 0}


# ---- Simple queue (same pattern as the ML serving project) ----
job_queue = queue.Queue()


def worker_loop():
    while True:
        message, result_holder, done_event = job_queue.get()
        try:
            start = time.perf_counter()
            result = run_agent_chat(message)
            latency_ms = (time.perf_counter() - start) * 1000

            with metrics_lock:
                metrics["total_requests"] += 1
                metrics["latencies_ms"].append(round(latency_ms, 2))
                metrics["latencies_ms"] = metrics["latencies_ms"][-100:]
                if result["tool_trace"]:
                    metrics["tool_calls"] += 1

            result_holder["result"] = result
        except Exception as e:
            result_holder["error"] = str(e)
        finally:
            done_event.set()
            job_queue.task_done()


threading.Thread(target=worker_loop, daemon=True).start()


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    result_holder = {}
    done_event = threading.Event()
    job_queue.put((req.message, result_holder, done_event))
    done_event.wait(timeout=60)

    if "error" in result_holder:
        raise HTTPException(status_code=500, detail=result_holder["error"])
    if "result" not in result_holder:
        raise HTTPException(status_code=504, detail="Request timed out.")

    return result_holder["result"]


@app.get("/metrics")
async def get_metrics():
    with metrics_lock:
        lat = metrics["latencies_ms"]
        return {
            "total_requests": metrics["total_requests"],
            "avg_latency_ms": round(mean(lat), 2) if lat else 0,
            "tool_calls_made": metrics["tool_calls"],
            "queue_size_right_now": job_queue.qsize(),
        }


@app.get("/health")
async def health():
    return {"status": "ok"}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")
