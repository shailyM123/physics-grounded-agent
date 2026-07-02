"""
app.py — Backend Server
----------------------------
Wraps agent.py in a web API, same queue+metrics pattern as before, so
multiple users hitting /chat at once don't collide with each other.
"""

import time
import queue
import threading
import logging
from statistics import mean

from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file before initializing agent client

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent import chat as run_agent_chat

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("physics-agent")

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
    logger.info("Worker loop started successfully.")
    while True:
        message, result_holder, done_event = job_queue.get()
        try:
            logger.info(f"Worker processing request message: '{message[:50]}...'")
            start = time.perf_counter()
            result = run_agent_chat(message)
            latency_ms = (time.perf_counter() - start) * 1000

            with metrics_lock:
                metrics["total_requests"] += 1
                metrics["latencies_ms"].append(round(latency_ms, 2))
                metrics["latencies_ms"] = metrics["latencies_ms"][-100:]
                if result.get("tool_trace"):
                    metrics["tool_calls"] += 1

            result_holder["result"] = result
            logger.info(f"Worker completed request in {latency_ms:.2f}ms. Tool calls: {1 if result.get('tool_trace') else 0}")
        except Exception as e:
            logger.error(f"Worker encountered an error: {e}", exc_info=True)
            result_holder["error"] = str(e)
        finally:
            done_event.set()
            job_queue.task_done()


threading.Thread(target=worker_loop, daemon=True).start()


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    logger.info(f"Received chat request: '{req.message[:50]}...'")
    result_holder = {}
    done_event = threading.Event()
    job_queue.put((req.message, result_holder, done_event))
    
    # Wait for completion
    wait_success = done_event.wait(timeout=60)
    if not wait_success:
        logger.warning("Request timed out in queue/worker execution.")
        raise HTTPException(status_code=504, detail="Request timed out.")

    if "error" in result_holder:
        logger.error(f"Error returned to client: {result_holder['error']}")
        raise HTTPException(status_code=500, detail=result_holder["error"])
    if "result" not in result_holder:
        logger.error("Missing result in result_holder without explicit error.")
        raise HTTPException(status_code=500, detail="Internal server error")

    return result_holder["result"]


@app.get("/metrics")
async def get_metrics():
    with metrics_lock:
        lat = metrics["latencies_ms"]
        avg_lat = round(mean(lat), 2) if lat else 0
        return {
            "total_requests": metrics["total_requests"],
            "avg_latency_ms": avg_lat,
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
