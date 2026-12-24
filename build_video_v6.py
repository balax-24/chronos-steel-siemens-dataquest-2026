"""Builds the narrated demo video: each rendered deck slide or dashboard view is one chapter.

Input frames (1920x1080 PNG) are rendered from the deck and the dashboard into results/_video_frames.
Narration is the deck's own speaker notes, so slides, notes and video cannot drift apart. Chapters render in parallel.
"""

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pptx import Presentation

from build_deck_v6 import OUT as DECK

FRAMES, TMP = Path("results/_video_frames"), Path("results/_video_build")
VIDEO = Path("results/IEDC_Summit_2026_Demo_Video.mp4")
VOICE = "en-US-AndrewNeural"


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


def duration(path):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]))


def speak(job):
    words, mp3 = job
    for attempt in range(3):
        if subprocess.run(["edge-tts", "--voice", VOICE, "--text", words, "--write-media", str(mp3)], capture_output=True).returncode == 0:
            return
        time.sleep(2)
    raise RuntimeError(f"speech synthesis failed for {mp3}")


def chapter(job):
    png, mp3, mp4 = job
    ffmpeg("-loop", 1, "-framerate", 25, "-t", f"{duration(mp3) + 0.8:.2f}", "-i", png, "-i", mp3, "-vf",
           "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:-1:-1:white,format=yuv420p",
           "-af", "apad", "-shortest", "-c:v", "libx264", "-preset", "veryfast", "-crf", 20, "-tune", "stillimage", "-threads", 3,
           "-c:a", "aac", "-b:a", "160k", "-ar", 48000, mp4)
    return mp4


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    slides = [(FRAMES / f"slide_{i:02d}.png", s.notes_slide.notes_text_frame.text)
              for i, s in enumerate(Presentation(DECK).slides, start=1)]
    demo = json.loads((FRAMES / "demo.json").read_text(encoding="utf-8"))
    chapters = slides[: demo["after_slide"]] + [(FRAMES / d["frame"], d["narration"]) for d in demo["views"]] + slides[demo["after_slide"]:]
    jobs = [(png, TMP / f"{i:02d}.mp3", TMP / f"{i:02d}.mp4") for i, (png, _) in enumerate(chapters)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(speak, [(words, j[1]) for (_, words), j in zip(chapters, jobs, strict=True)]))
        parts = list(pool.map(chapter, jobs))
    (TMP / "list.txt").write_text("".join(f"file '{p.name}'\n" for p in parts), encoding="utf-8")
    ffmpeg("-f", "concat", "-safe", 0, "-i", TMP / "list.txt", "-c", "copy", "-movflags", "+faststart", VIDEO)
    d = duration(VIDEO)
    print(f"{VIDEO}: {len(parts)} chapters, {d / 60:.2f} min, {VIDEO.stat().st_size / 2**20:.1f} MB")
    assert 300 < d < 900, "the contest requires 5 to 15 minutes"
    for f in TMP.iterdir():
        f.unlink()
    TMP.rmdir()


if __name__ == "__main__":
    main()
