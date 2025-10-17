from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
from pathlib import Path
import uuid, datetime as dt
import sqlite3

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "face_events.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS face_events (
        event_id TEXT PRIMARY KEY,
        ts TEXT,
        user_name TEXT,
        label_id INTEGER,
        confidence REAL,
        decision TEXT,
        source TEXT,
        frame INTEGER,
        device_id TEXT,
        notes TEXT,
        target_user TEXT,
        outcome TEXT
    )
    """)
    conn.commit()
    conn.close()

def insert_event(ev: dict):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO face_events (
            event_id, ts, user_name, label_id, confidence,
            decision, source, frame, device_id, notes,
            target_user, outcome
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        ev["event_id"], ev["ts"], ev["user_name"], ev["label_id"], ev["confidence"],
        ev["decision"], ev["source"], ev["frame"], ev["device_id"], ev.get("notes"),
        ev.get("target_user"), ev.get("outcome")
    ))
    conn.commit()
    conn.close()

def query_recent(limit: int = 200):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT event_id, ts, user_name, label_id, confidence, decision,
               source, frame, device_id, notes, target_user, outcome
        FROM face_events
        ORDER BY ts DESC
        LIMIT ?
    """, (limit,))
    rows = cur.fetchall()
    conn.close()
    cols = ["event_id","ts","user_name","label_id","confidence","decision",
            "source","frame","device_id","notes","target_user","outcome"]
    return [dict(zip(cols, r)) for r in rows]

class FaceEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    ts: str = Field(default_factory=lambda: dt.datetime.utcnow().isoformat() + "Z")
    user_name: str
    label_id: int
    confidence: float
    decision: str
    source: str
    frame: int
    device_id: str
    notes: str | None = None
    target_user: str | None = None
    outcome: str | None = None

app = FastAPI(title="Face Events API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

ws_clients: List[WebSocket] = []

@app.on_event("startup")
def _startup():
    init_db()

@app.post("/events")
async def post_event(ev: FaceEvent):
    data = ev.dict()
    insert_event(data)
    for ws in list(ws_clients):
        try:
            await ws.send_json(data)
        except Exception:
            try:
                ws_clients.remove(ws)
            except:
                pass
    return {"ok": True, "event_id": ev.event_id}

@app.get("/events/recent")
def recent(limit: int = 200):
    return {"items": query_recent(limit)}

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    ws_clients.append(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        if ws in ws_clients:
            ws_clients.remove(ws)