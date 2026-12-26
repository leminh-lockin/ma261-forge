"""Resumable GPU transcription: one JSON per lecture, written atomically."""
import json, os, pathlib, subprocess, sys
import numpy as np
from faster_whisper import WhisperModel
RAW = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2])
model = None
for v in sorted(RAW.glob("*.mp4")):
    dst = OUT / f"{v.stem}.json"
    if dst.exists():
        continue
    model = model or WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", v, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    segs, _ = model.transcribe(audio, language="en", vad_filter=True, condition_on_previous_text=False,
        initial_prompt="Purdue multivariable calculus lecture: gradient, curl, divergence, flux, Green's theorem, Stokes' theorem.")
    rows = [dict(start=round(s.start, 2), end=round(s.end, 2), text=s.text.strip(), logprob=round(s.avg_logprob, 3)) for s in segs]
    tmp = dst.with_suffix(".tmp"); tmp.write_text(json.dumps(rows)); os.replace(tmp, dst)
    print(v.name, len(rows), "segments", flush=True)
