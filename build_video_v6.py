"""Builds the narrated demo video: each rendered deck slide or dashboard view is one chapter.

Input frames (1920x1080 PNG) are rendered from the deck and the dashboard into results/_video_frames.
Narration is the deck's own speaker notes, recorded with an ElevenLabs voice into results/narration. The build stops if a
recording no longer matches its script, so slides, notes and video cannot drift apart. Chapters render in parallel.
Screen footage of RapidMiner Studio (build_rapidminer_footage.py) plays once and then holds its last frame.
"""

import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pptx import Presentation

from build_deck_v6 import OUT as DECK

FRAMES, TMP = Path("results/_video_frames"), Path("results/_video_build")
VIDEO = Path("results/IEDC_Summit_2026_Demo_Video.mp4")
NARRATION = Path("results/narration")
CLIPS = Path("results/rapidminer_footage")
# slide number after which the footage appears -> [(clip, narration)]
FOOTAGE = {
    6: [("run_00.mp4", "This is Siemens RapidMiner AI Studio, running process zero live, at normal speed. There's no Python here. It "
                       "reads the raw meter file, puts it in time order, builds the lags, and creates the label. Each green tick is an "
                       "operator that has finished. Then it trains gradient boosted trees and a random forest on January to August, and "
                       "scores the later months. The whole run takes under twenty seconds."),
        ("tree_00.mp4", "The model isn't a black box. This is the first of its trees. It asks about the highest recent load, then the "
                        "current usage, and how fast the load is changing."),
        ("table_00.mp4", "And here are the scored readings for November and December. Sorted by risk, the top rows include real peaks and "
                         "also false alarms. That's why we count both, and why every method gets the same alert budget.")],
    8: [("run_06.mp4", "Here's process six running in AI Studio, played five times faster. For each of the three learners it runs a blocked "
                       "cross validation and a shuffled one, and then scores the later months. It's slower, because it trains more than "
                       "thirty models. And the blocks matter, because two readings taken fifteen minutes apart are almost the same."),
        ("roc_blocked_06.mp4", "RapidMiner reports the blocked result for gradient boosting: an area under the curve of zero point nine four "
                               "two, with a small spread between folds."),
        ("roc_later_06.mp4", "And on November and December, zero point nine three four. The blocked estimate was close to what happened later. "
                             "The shuffled one, at zero point nine seven three, wasn't.")],
}


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


def duration(path):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]))


def script():
    """Every chapter in order: (name, picture or clip, words)."""
    demo = json.loads((FRAMES / "demo.json").read_text(encoding="utf-8"))
    chapters = []
    for n, slide in enumerate(Presentation(DECK).slides, start=1):
        chapters.append((FRAMES / f"slide_{n:02d}.png", slide.notes_slide.notes_text_frame.text))
        chapters += [(CLIPS / clip, words) for clip, words in FOOTAGE.get(n, [])]
        if n == demo["after_slide"]:
            chapters += [(FRAMES / d["frame"], d["narration"]) for d in demo["views"]]
    return [(picture.stem, picture, words) for picture, words in chapters]


def chapter(job):
    picture, mp3, mp4 = job
    seconds = f"{max(duration(mp3), duration(picture) if picture.suffix == '.mp4' else 0) + 0.8:.2f}"
    source = ["-i", picture] if picture.suffix == ".mp4" else ["-loop", 1, "-framerate", 2, "-i", picture]
    ffmpeg(*source, "-i", mp3, "-vf",
           "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:-1:-1:white,format=yuv420p,"
           "tpad=stop_mode=clone:stop=-1,fps=25",
           "-af", "apad", "-t", seconds, "-c:v", "libx264", "-preset", "veryfast", "-crf", 20, "-tune", "stillimage", "-threads", 3,
           "-c:a", "aac", "-b:a", "160k", "-ar", 48000, mp4)
    return mp4


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    chapters = script()
    recorded = json.loads((NARRATION / "script.json").read_text(encoding="utf-8"))["lines"]
    stale = [name for name, _, words in chapters if recorded.get(name) != words]
    assert not stale, f"record these lines again, their script changed: {stale}"
    jobs = [(picture, NARRATION / f"{name}.mp3", TMP / f"{i:02d}.mp4") for i, (name, picture, _) in enumerate(chapters)]
    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(chapter, jobs))
    (TMP / "list.txt").write_text("".join(f"file '{p.name}'\n" for p in parts), encoding="utf-8")
    ffmpeg("-f", "concat", "-safe", 0, "-i", TMP / "list.txt", "-c", "copy", "-movflags", "+faststart", VIDEO)
    d = duration(VIDEO)
    print(f"{VIDEO}: {len(parts)} chapters, {d / 60:.2f} min, {VIDEO.stat().st_size / 2**20:.1f} MB")
    assert 300 < d < 900, "the contest requires 5 to 15 minutes"
    shutil.rmtree(TMP)


if __name__ == "__main__":
    main()
