#!/usr/bin/env python3
"""
PitchPerfect Universal: API server + job runner.

Endpoints (match CONFIG.BACKEND_URL in index.html):
  GET  /maps/{song_id}.json          pitch map produced by pipeline.py
  GET  /audio/{song_id}.wav          instrumental stem
  POST /jobs                         queue a pipeline run   {song_id, title, artist, audio_path}
  GET  /jobs/{job_id}                job status
  GET  /api/spotify/search?q=        Spotify Web API search (client-credentials flow, secret stays here)
  GET  /api/genius/search?q=         Genius API search (metadata + lyrics page URL)
  GET  /api/licensed/track?isrc=     stub for a licensed karaoke partner (KaraFun / Stingray B2B)

Run:
  export SPOTIFY_CLIENT_ID=... SPOTIFY_CLIENT_SECRET=... GENIUS_ACCESS_TOKEN=...
  uvicorn server:app --port 8000
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

DATA = Path(os.environ.get("PP_DATA_DIR", "./data")).resolve()
PUBLIC_BASE = os.environ.get("PP_PUBLIC_BASE", "http://localhost:8000")
ALLOWED_ORIGINS = os.environ.get("PP_ALLOWED_ORIGINS", "*").split(",")
SAFE_ID = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")

app = FastAPI(title="PitchPerfect Universal API")
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])

executor = ThreadPoolExecutor(max_workers=int(os.environ.get("PP_WORKERS", "1")))
jobs: dict[str, dict] = {}


def _safe(song_id: str) -> str:
    if not SAFE_ID.match(song_id):
        raise HTTPException(400, "invalid song id")
    return song_id


# ------------------------------- static data ------------------------------- #
@app.get("/maps/{song_id}.json")
def get_map(song_id: str):
    path = DATA / "maps" / f"{_safe(song_id)}.json"
    if not path.exists():
        raise HTTPException(404, "pitch map not generated yet")
    return FileResponse(path, media_type="application/json")


@app.get("/audio/{song_id}.wav")
def get_audio(song_id: str):
    path = DATA / "audio" / f"{_safe(song_id)}.wav"
    if not path.exists():
        raise HTTPException(404, "instrumental not generated yet")
    return FileResponse(path, media_type="audio/wav")


# ---------------------------------- jobs ----------------------------------- #
class JobIn(BaseModel):
    song_id: str
    title: str = "Untitled"
    artist: str = ""
    audio_path: str            # path on the worker's disk to licensed source audio
    crepe: bool = False
    lyrics: bool = False


def _run_job(job_id: str, j: JobIn) -> None:
    jobs[job_id]["status"] = "running"
    cmd = [sys.executable, str(Path(__file__).with_name("pipeline.py")), j.audio_path,
           "--id", j.song_id, "--title", j.title, "--artist", j.artist,
           "--out", str(DATA), "--public-base", PUBLIC_BASE]
    if j.crepe:
        cmd.append("--crepe")
    if j.lyrics:
        cmd.append("--lyrics")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    jobs[job_id].update(status="done" if proc.returncode == 0 else "failed",
                        log=(proc.stdout + proc.stderr)[-4000:], finished=time.time())


@app.post("/jobs")
def create_job(j: JobIn):
    _safe(j.song_id)
    if not Path(j.audio_path).is_file():
        raise HTTPException(400, "audio_path not found on worker")
    job_id = uuid.uuid4().hex[:12]
    jobs[job_id] = {"id": job_id, "song_id": j.song_id, "status": "queued", "created": time.time()}
    executor.submit(_run_job, job_id, j)
    return jobs[job_id]


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "unknown job")
    return jobs[job_id]


# --------------------------------- Spotify --------------------------------- #
_spotify_token = {"value": None, "exp": 0.0}


async def spotify_token() -> str:
    if _spotify_token["value"] and time.time() < _spotify_token["exp"] - 30:
        return _spotify_token["value"]
    cid, secret = os.environ.get("SPOTIFY_CLIENT_ID"), os.environ.get("SPOTIFY_CLIENT_SECRET")
    if not cid or not secret:
        raise HTTPException(503, "Spotify credentials not configured")
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.post("https://accounts.spotify.com/api/token", data={"grant_type": "client_credentials"}, auth=(cid, secret))
        r.raise_for_status()
        tok = r.json()
    _spotify_token.update(value=tok["access_token"], exp=time.time() + tok.get("expires_in", 3600))
    return _spotify_token["value"]


@app.get("/api/spotify/search")
async def spotify_search(q: str = Query(..., min_length=1, max_length=200)):
    token = await spotify_token()
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.get("https://api.spotify.com/v1/search", params={"q": q, "type": "track", "limit": 8},
                        headers={"Authorization": f"Bearer {token}"})
    if r.status_code != 200:
        raise HTTPException(r.status_code, "Spotify search failed")
    return r.json()


# ---------------------------------- Genius --------------------------------- #
@app.get("/api/genius/search")
async def genius_search(q: str = Query(..., min_length=1, max_length=200)):
    token = os.environ.get("GENIUS_ACCESS_TOKEN")
    if not token:
        raise HTTPException(503, "Genius token not configured")
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.get("https://api.genius.com/search", params={"q": q}, headers={"Authorization": f"Bearer {token}"})
    if r.status_code != 200:
        raise HTTPException(r.status_code, "Genius search failed")
    return r.json()


# ------------------------ Licensed karaoke provider ------------------------ #
@app.get("/api/licensed/track")
async def licensed_track(isrc: str = Query(..., min_length=8, max_length=16)):
    """
    Plug in a B2B karaoke catalog here (KaraFun, Stingray Karaoke, etc.). Those partners
    issue credentials and endpoint specs under contract; map their response to:
        {"audioUrl": "<signed instrumental stream URL>", "pitchMap": {...optional, same schema...}}
    """
    if not os.environ.get("LICENSED_KARAOKE_API_KEY"):
        raise HTTPException(503, "licensed karaoke provider not configured")
    raise HTTPException(501, "implement the partner request for your contract here")
