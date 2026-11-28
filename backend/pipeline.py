#!/usr/bin/env python3
"""
PitchPerfect Universal: offline pre-processing worker.

Turns a licensed song recording into the two things the web app needs:
  1. an instrumental backing track  (Demucs vocal-stem removal)
  2. a pitch map JSON               (Basic Pitch notes, optionally refined with CREPE,
                                     optionally lyric-aligned with WhisperX)

Pipeline
--------
  input.mp3 ──► Demucs (htdemucs, --two-stems=vocals) ──► vocals.wav + no_vocals.wav
                                                            │             │
                          Basic Pitch (note events) ◄───────┘             └──► served as instrumental
                                   │
                    monophonic reduction + cleanup
                                   │
                   CREPE f0 refinement (optional, --crepe)
                                   │
              WhisperX word timestamps → syllables (optional, --lyrics)
                                   │
                               map.json  (schema matches the frontend's normalizeMap)

Usage
-----
  python pipeline.py song.mp3 --id preset-shape-of-you --title "Shape of You" \
      --artist "Ed Sheeran" --out ./data [--crepe] [--lyrics] [--device cuda]

Only process audio you have the rights to use.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


@dataclass
class Note:
    t: float          # start, seconds
    d: float          # duration, seconds
    m: int            # MIDI note number
    w: str = ""       # syllable / word
    line: int = 0     # lyric line index
    amp: float = 0.0  # detection confidence (dropped from output)


# --------------------------------------------------------------------------- #
# 1. Vocal separation (Demucs)
# --------------------------------------------------------------------------- #
def separate(audio: Path, workdir: Path, model: str = "htdemucs", device: str = "cpu") -> tuple[Path, Path]:
    """Run Demucs and return (vocals.wav, no_vocals.wav)."""
    cmd = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", model, "-d", device, "-o", str(workdir), str(audio)]
    print("[demucs]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    stem_dir = workdir / model / audio.stem
    vocals, inst = stem_dir / "vocals.wav", stem_dir / "no_vocals.wav"
    if not vocals.exists() or not inst.exists():
        raise FileNotFoundError(f"Demucs output not found in {stem_dir}")
    return vocals, inst


# --------------------------------------------------------------------------- #
# 2. Note transcription (Spotify Basic Pitch)
# --------------------------------------------------------------------------- #
def transcribe_basic_pitch(vocals: Path) -> list[Note]:
    from basic_pitch.inference import predict  # lazy import: heavy TF/ONNX dependency

    _, _, note_events = predict(
        str(vocals),
        onset_threshold=0.5,
        frame_threshold=0.3,
        minimum_note_length=80,       # ms
        minimum_frequency=70.0,
        maximum_frequency=1100.0,
        melodia_trick=True,
    )
    # note_events: (start_s, end_s, midi_pitch, amplitude, pitch_bends)
    return [Note(t=float(s), d=float(e - s), m=int(p), amp=float(a)) for s, e, p, a, *_ in note_events]


def to_monophonic(notes: list[Note]) -> list[Note]:
    """Lead vocals are monophonic; Basic Pitch can emit overlaps/harmonics. Keep the strongest note at each moment."""
    notes = sorted(notes, key=lambda n: (n.t, -n.amp))
    out: list[Note] = []
    for n in notes:
        if out and n.t < out[-1].t + out[-1].d:
            prev = out[-1]
            if n.amp > prev.amp * 1.15:              # clearly stronger: cut previous short
                prev.d = max(0.0, n.t - prev.t)
                if prev.d < 0.06:
                    out.pop()
                out.append(n)
            else:                                    # weaker overlap: trim the newcomer
                start = prev.t + prev.d
                n.d = n.t + n.d - start
                n.t = start
                if n.d >= 0.08:
                    out.append(n)
        else:
            out.append(n)
    return out


def cleanup(notes: list[Note], min_dur: float = 0.09, merge_gap: float = 0.04) -> list[Note]:
    """Drop blips and merge repeated pitches separated by tiny gaps (vibrato re-triggers)."""
    notes = [n for n in notes if n.d >= min_dur]
    merged: list[Note] = []
    for n in notes:
        if merged and n.m == merged[-1].m and n.t - (merged[-1].t + merged[-1].d) <= merge_gap:
            merged[-1].d = n.t + n.d - merged[-1].t
        else:
            merged.append(n)
    # fix octave errors: a single note an octave away from both neighbours is folded back
    for i in range(1, len(merged) - 1):
        a, b, c = merged[i - 1].m, merged[i].m, merged[i + 1].m
        for shift in (12, -12):
            if abs(b - shift - a) <= 3 and abs(b - shift - c) <= 3 and abs(b - a) > 7:
                merged[i].m = b - shift
    return merged


# --------------------------------------------------------------------------- #
# 3. Optional f0 refinement (CREPE)
# --------------------------------------------------------------------------- #
def refine_with_crepe(vocals: Path, notes: list[Note], step_ms: int = 10) -> list[Note]:
    """Re-estimate each note's pitch as the confidence-weighted median CREPE f0 inside the note."""
    import crepe
    import librosa

    audio, sr = librosa.load(str(vocals), sr=16000, mono=True)
    times, freq, conf, _ = crepe.predict(audio, sr, viterbi=True, step_size=step_ms, verbose=0)
    midi = 69 + 12 * np.log2(np.maximum(freq, 1e-6) / 440.0)
    for n in notes:
        mask = (times >= n.t + 0.03) & (times <= n.t + n.d - 0.02) & (conf > 0.6)
        if mask.sum() >= 3:
            m = midi[mask]
            order = np.argsort(m)
            cw = np.cumsum(conf[mask][order])
            med = m[order][np.searchsorted(cw, cw[-1] / 2)]
            n.m = int(round(float(med)))
    return notes


# --------------------------------------------------------------------------- #
# 4. Optional lyric alignment (WhisperX)
# --------------------------------------------------------------------------- #
def align_lyrics(vocals: Path, notes: list[Note], device: str = "cpu", language: str | None = None) -> list[Note]:
    """Transcribe + force-align words, then attach each word to the notes it overlaps.

    For licensed catalogs, replace the transcription step with the provider's lyric text
    and use whisperx.align() only for timing.
    """
    import whisperx

    audio = whisperx.load_audio(str(vocals))
    model = whisperx.load_model("large-v3", device, compute_type="float16" if device == "cuda" else "int8")
    result = model.transcribe(audio, language=language)
    align_model, meta = whisperx.load_align_model(language_code=result["language"], device=device)
    aligned = whisperx.align(result["segments"], align_model, meta, audio, device)

    words = []
    for li, seg in enumerate(aligned["segments"]):
        for w in seg.get("words", []):
            if "start" in w and "end" in w:
                words.append((float(w["start"]), float(w["end"]), w["word"].strip(), li))

    for n in notes:
        n.w, n.line = "", -1
    for start, end, text, li in words:
        covered = [n for n in notes if n.t < end and n.t + n.d > start]
        if not covered:
            continue
        covered[0].w, covered[0].line = text, li
        for extra in covered[1:]:          # melisma: held/continued syllable
            extra.w, extra.line = "~", li
    # notes without a word inherit the previous line so the lyric band stays coherent
    last = 0
    for n in notes:
        if n.line < 0:
            n.line = last
        last = n.line
    return notes


def assign_lines_by_gaps(notes: list[Note], gap: float = 1.0) -> list[Note]:
    line = 0
    for i, n in enumerate(notes):
        if i and n.t - (notes[i - 1].t + notes[i - 1].d) > gap:
            line += 1
        n.line = line
        n.w = n.w or "la"
    return notes


def estimate_bpm(inst: Path) -> float:
    try:
        import librosa
        y, sr = librosa.load(str(inst), sr=22050, mono=True, duration=90)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        return float(np.atleast_1d(tempo)[0])
    except Exception:
        return 100.0


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> Path:
    audio = Path(args.audio).resolve()
    out = Path(args.out).resolve()
    work = out / "work"
    (out / "maps").mkdir(parents=True, exist_ok=True)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    vocals, inst = separate(audio, work, args.model, args.device)
    inst_dest = out / "audio" / f"{args.id}.wav"
    shutil.copyfile(inst, inst_dest)

    notes = cleanup(to_monophonic(transcribe_basic_pitch(vocals)))
    print(f"[basic-pitch] {len(notes)} notes after cleanup")
    if args.crepe:
        notes = refine_with_crepe(vocals, notes)
        print("[crepe] pitches refined")
    if args.lyrics:
        notes = align_lyrics(vocals, notes, args.device, args.language)
        print("[whisperx] lyrics aligned")
    else:
        notes = assign_lines_by_gaps(notes)

    duration = max((n.t + n.d for n in notes), default=0.0) + 2.0
    try:
        import soundfile as sf
        duration = max(duration, sf.info(str(inst_dest)).duration)
    except Exception:
        pass

    pitch_map = {
        "id": args.id,
        "title": args.title,
        "artist": args.artist,
        "bpm": round(estimate_bpm(inst_dest), 1),
        "durationSec": round(duration, 2),
        "offsetMs": 0,
        "source": {"type": "audio", "url": f"{args.public_base.rstrip('/')}/audio/{args.id}.wav"},
        "notes": [
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(n).items() if k != "amp"}
            for n in notes
        ],
    }
    dest = out / "maps" / f"{args.id}.json"
    dest.write_text(json.dumps(pitch_map, ensure_ascii=False, indent=1))
    print(f"[done] {dest}  ({len(notes)} notes, {duration:.1f}s)")
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description="Build an instrumental + pitch map for PitchPerfect Universal")
    p.add_argument("audio", help="input song file (mp3/wav/flac) you have rights to")
    p.add_argument("--id", required=True, help="song id the frontend requests, e.g. preset-shape-of-you or spotify-<trackId>")
    p.add_argument("--title", default="Untitled")
    p.add_argument("--artist", default="")
    p.add_argument("--out", default="./data")
    p.add_argument("--public-base", default="http://localhost:8000", help="URL where server.py serves ./data")
    p.add_argument("--model", default="htdemucs")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--crepe", action="store_true", help="refine note pitches with CREPE")
    p.add_argument("--lyrics", action="store_true", help="align lyrics with WhisperX")
    p.add_argument("--language", default=None)
    run(p.parse_args())


if __name__ == "__main__":
    main()
