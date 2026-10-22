"""
app/ui/app.py
=============
FastAPI Application for AEXN AI.
Created by Abdullah Khan Suri.

Connects the preserved frontend UI directly to the unified AEXNEngine.
Provides:
- GET /
- GET /api/health
- POST /api/chat
- POST /api/chat/stream
- POST /api/v2/chat
- GET /api/capabilities
- Session & Image Generation routes
"""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import time
from typing import Dict, Any, List, Optional, Generator

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from axen.core.engine import AEXNEngine
from axen.image.adapter import image_adapter

logger = logging.getLogger("AEXN_App")
logging.basicConfig(level=logging.INFO)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
IMAGES_DIR = Path("outputs/images")
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# Central Singleton Engine Instance
engine = AEXNEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting AEXN AI Server...")
    yield
    logger.info("Shutting down AEXN AI Server.")


app = FastAPI(
    title="AEXN AI",
    version="2.0.0",
    description="Local Autonomous AI Assistant created by Abdullah Khan Suri",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")


# Request / Response Models
class ChatRequest(BaseModel):
    message: Optional[str] = None
    messages: Optional[List[Dict[str, Any]]] = None
    model: Optional[str] = "router"
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    source: str
    success: bool
    data: Optional[Dict[str, Any]] = None


# Session Memory Store (In-Memory)
_sessions: Dict[str, Dict[str, Any]] = {}


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = TEMPLATES_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    with open(index_file, "r", encoding="utf-8") as f:
        content = f.read()
    return HTMLResponse(content=content)


@app.get("/api/health")
async def health_check():
    """System health check endpoint."""
    param_count = engine.model.get_num_params() if engine.model else 29549568
    return {
        "status": "ok",
        "assistant": "AEXN AI",
        "creator": "Abdullah Khan Suri",
        "model_params": param_count,
        "vocab_size": 4096,
        "context_length": 256,
        "router": "active",
        "image_generation": image_adapter.is_available(),
    }


@app.get("/api/capabilities")
async def get_capabilities():
    """List assistant capabilities."""
    return {
        "assistant": "AEXN AI",
        "creator": "Abdullah Khan Suri",
        "autonomy_level": 2,
        "capabilities": [
            "conversation",
            "calculator",
            "image_generation",
            "coding_inspection",
            "document_processing",
            "web_research",
        ],
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """
    Standard synchronous chat endpoint.
    Supports either {"message": "Hello"} or {"messages": [...]}.
    """
    user_msg = req.message
    if not user_msg and req.messages:
        # Extract last user message
        for m in reversed(req.messages):
            if m.get("role") == "user":
                user_msg = m.get("content", "")
                break

    if not user_msg:
        user_msg = ""

    result = engine.chat(user_msg)
    return ChatResponse(
        answer=result.get("answer", ""),
        source=result.get("source", "deterministic"),
        success=result.get("success", True),
        data=result.get("data", {}),
    )


async def sse_event_generator(user_msg: str):
    """Generate Server-Sent Events matching app.js expectations."""
    # 1. Send stage event
    yield f"data: {json.dumps({'type': 'stage', 'data': 'Processing with AEXN AI'})}\n\n"
    await asyncio.sleep(0.01)

    result = engine.chat(user_msg)
    answer = result.get("answer", "")
    source = result.get("source", "deterministic")

    # 2. Stream tokens / words
    words = answer.split(" ")
    for i, w in enumerate(words):
        chunk = w + (" " if i < len(words) - 1 else "")
        yield f"data: {json.dumps({'type': 'token', 'data': chunk})}\n\n"
        await asyncio.sleep(0.01)

    # 3. Send done event
    done_payload = {
        "type": "done",
        "data": {
            "answer": answer,
            "response": answer,
        },
        "metadata": {
            "source": source,
            "success": result.get("success", True),
        },
    }
    yield f"data: {json.dumps(done_payload)}\n\n"


@app.post("/api/chat/stream")
@app.post("/api/v2/chat")
async def chat_stream_endpoint(req: ChatRequest):
    """
    Streaming chat endpoint returning Server-Sent Events (SSE).
    """
    user_msg = req.message
    if not user_msg and req.messages:
        for m in reversed(req.messages):
            if m.get("role") == "user":
                user_msg = m.get("content", "")
                break

    user_msg = user_msg or ""
    return StreamingResponse(
        sse_event_generator(user_msg),
        media_type="text/event-stream",
    )


# Session Endpoints to support app.js state
@app.post("/api/sessions/new")
async def create_session(data: Dict[str, Any] = None):
    session_id = f"sess_{int(time.time())}"
    title = (data or {}).get("title", "New Conversation")
    _sessions[session_id] = {"id": session_id, "title": title, "messages": []}
    return {"session_id": session_id, "session": _sessions[session_id]}


@app.get("/api/sessions")
async def list_sessions():
    return list(_sessions.values())


@app.post("/api/sessions/{session_id}/messages")
async def add_session_message(session_id: str, message: Dict[str, Any]):
    if session_id not in _sessions:
        _sessions[session_id] = {"id": session_id, "title": "Chat", "messages": []}
    _sessions[session_id]["messages"].append(message)
    return {"status": "ok"}


# Image Generation Endpoints
class ImageRequest(BaseModel):
    prompt: str
    preset: Optional[str] = "photorealistic"
    enhance: Optional[bool] = False


@app.post("/api/image/generate")
@app.post("/api/image")
async def generate_image_endpoint(req: ImageRequest):
    if not image_adapter.is_available():
        raise HTTPException(status_code=503, detail="Local diffusion image pipeline is currently unavailable.")
    try:
        res = image_adapter.generate(prompt=req.prompt, preset=req.preset, enhance=req.enhance)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
