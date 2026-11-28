# PitchPerfect-Beta

This is a karaoke app that allows users to practice singing and receive a score on how close it is to the real song.

Real-time pitch-matching karaoke for any song: pick a track, load its instrumental and pitch map, and get scored as you sing.

```
PitchPerfect-Beta/
├── index.html            # the whole frontend (HTML + Tailwind + vanilla JS)
└── backend/
    ├── pipeline.py       # Demucs → Basic Pitch → (CREPE) → (WhisperX) → map.json
    ├── server.py         # FastAPI: serves maps/stems, runs jobs, proxies Spotify/Genius
    └── requirements.txt
```

## 1. Run the frontend (2 minutes)

The microphone API only works on `https://` or `http://localhost`, so serve the folder instead of double-clicking the file:

```bash
cd PitchPerfect-Beta
python3 -m http.server 5173      # or: npx serve .
# open http://localhost:5173
```

* **Simulation** mode works right away: press Play on the bundled original demo song *Neon Skyline*. Move the pitch-offset slider and switch octaves to see the green/yellow/red scoring and the octave-agnostic matching.
* **Live Mic** mode: click 🎤, allow microphone access, put on headphones, and sing.
* Space bar toggles play/pause.

## 2. Plug in your keys

Edit the `CONFIG` block near the top of the `<script>` in `index.html`:

| Key | What it enables | Where to get it |
|---|---|---|
| `YOUTUBE_DATA_API_KEY` | Finds a "karaoke instrumental" video for any searched song | Google Cloud Console → YouTube Data API v3 → API key (restrict by HTTP referrer) |
| `BACKEND_URL` | Pipeline pitch maps, Spotify search, Genius links, licensed-provider hook | Run `backend/server.py` (below) |
| `ENABLE_ITUNES_SEARCH` | Keyless catalog search (on by default) | n/a |

You don't need a key for YouTube playback through the IFrame Player API. Paste a video URL in **Custom song**.

Secret credentials never go in the HTML. They live as environment variables on the server:

```bash
export SPOTIFY_CLIENT_ID=...        # developer.spotify.com/dashboard
export SPOTIFY_CLIENT_SECRET=...
export GENIUS_ACCESS_TOKEN=...      # genius.com/api-clients
export LICENSED_KARAOKE_API_KEY=... # KaraFun / Stingray B2B (under contract)
```

## 3. Backend: AI pre-processing

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional: pip install crepe tensorflow ; pip install git+https://github.com/m-bain/whisperX.git

# Process one song (use audio you have rights to)
python pipeline.py ~/music/song.mp3 --id preset-shape-of-you \
    --title "Shape of You" --artist "Ed Sheeran" --out ./data --crepe --lyrics

uvicorn server:app --port 8000
```

Then set `BACKEND_URL: 'http://localhost:8000'` in `index.html`. Selecting that preset now loads `./data/maps/preset-shape-of-you.json` and plays the Demucs instrumental from `./data/audio/`.

How the pipeline works:

1. **Demucs** (`htdemucs`, `--two-stems=vocals`) splits the mix into `vocals.wav` and `no_vocals.wav`. The instrumental becomes the backing track.
2. **Basic Pitch** turns the isolated vocal into note events `(start, end, midi, amplitude)`.
3. **Cleanup**: reduces to one note at a time (the strongest), drops blips under 90 ms, merges re-triggered sustains, and folds isolated octave errors.
4. **CREPE** (`--crepe`, optional) re-estimates each note's pitch as the confidence-weighted median f0.
5. **WhisperX** (`--lyrics`, optional) aligns words to timestamps and attaches each word to the notes it overlaps. Extra notes under one word are marked `~` (melisma). For a licensed catalog, feed the provider's lyric text to `whisperx.align()` and skip transcription.
6. Writes `maps/<id>.json` in the schema below.

Batch jobs: `POST /jobs {"song_id","title","artist","audio_path"}`, then poll `GET /jobs/{id}`.

## Pitch map schema

```json
{
  "id": "preset-shape-of-you", "title": "…", "artist": "…",
  "bpm": 96, "durationSec": 233.4, "offsetMs": 0,
  "source": { "type": "audio", "url": "http://localhost:8000/audio/preset-shape-of-you.wav" },
  "notes": [ { "t": 12.48, "d": 0.31, "m": 61, "w": "Hel-", "line": 0 } ],
  "chords": [ { "t": 0, "d": 2.5, "root": 57, "q": "m" } ]
}
```

`source.type` can also be `"youtube"` with a `videoId`. A trailing `-` on a syllable joins it to the next one in the lyric display. `chords` is optional and only used by the synth backing.

## DSP notes

* **Detection**: YIN on a 2048-sample `AnalyserNode` window (~43 ms at 48 kHz), at 40 Hz. Clarity under 0.7, or RMS under the noise gate, counts as unvoiced.
* **Hz → MIDI**: `69 + 12·log2(Hz/440)`, kept continuous (cents preserved).
* **Smoothing**: a median of 3 frames removes single-frame octave glitches. Then EMA `y += α(x − y)` with a default α of 0.35, which snaps instead of gliding on jumps over 4 semitones. A 120 ms hangover bridges consonants.
* **Octave-agnostic**: `diff = ((user − target) mod 12 + 18) mod 12 − 6`, giving a range of −6 to +6 semitones. The trace is drawn in the target's octave.
* **Scoring**: Perfect when |diff| ≤ tolerance (±0.75 st by default). Drift when |diff| ≤ tolerance + 1 (counts half). Anything else is off. The first 80 ms of each note is not judged. Note points are weighted by duration, and a perfect run scores 10,000.
* **Latency compensation** (mic mode) shifts your voice back in time by the selected number of milliseconds so it lines up with the music.

## About the presets

Melodies and lyrics of commercial songs are copyrighted, so none are bundled. Presets carry metadata only. Until the pipeline has processed a song, or a licensed karaoke provider supplies it, a **practice map** is generated at the song's tempo. It is clearly labeled in the UI and is not the real melody. The demo song *Neon Skyline* is an original composition written for this app.
