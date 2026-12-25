"""Turns captured RapidMiner Studio frames into the short clips used by build_video_v6.py.

Usage: python build_rapidminer_footage.py <capture folder>
Each capture folder holds f_0000.png ... and times.csv (frame, seconds). The window title bar is cropped away.
A clip that is played faster than real time says so on screen.
"""

import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path("results/rapidminer_footage")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FPS = 10
# clip name: (capture, first second, last second, speed)
CLIPS = {
    "run_00": ("cap00", 3.5, 22.0, 1),
    "tree_00": ("cap00", 33.5, 38.3, 1),
    "table_00": ("cap00b", 3.0, 15.5, 1),
    "run_06": ("cap06", 2.0, 108.5, 5),
    "roc_blocked_06": ("cap06", 139.0, 147.0, 1),
    "roc_later_06": ("cap06", 148.0, 156.0, 1),
}


def make(name, root, capture, start, stop, speed):
    folder = root / capture
    times = [float(line.split(",")[1]) for line in (folder / "times.csv").read_text(encoding="utf-8-sig").split()]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", str(OUT / f"{name}.mp4")],
                          stdin=subprocess.PIPE)
    font, last, data = ImageFont.truetype(FONT, 26), None, b""
    for k in range(int((stop - start) / speed * FPS)):
        t = start + k * speed / FPS
        i = max(j for j, s in enumerate(times) if s <= t or j == 0)
        if i != last:
            shot = Image.open(folder / f"f_{i:04d}.png").convert("RGB").crop((8, 31, 1928, 1208))
            page = Image.new("RGB", (1920, 1080), (230, 233, 233))
            shot = shot.resize((round(1920 * 1080 / 1177), 1080), Image.LANCZOS)
            page.paste(shot, ((1920 - shot.width) // 2, 0))
            if speed > 1:
                d = ImageDraw.Draw(page)
                d.rounded_rectangle((1370, 985, 1820, 1040), 8, fill=(20, 33, 43))
                d.text((1595, 1012), f"Played {speed:g} times faster", font=font, fill="white", anchor="mm")
            last, data = i, page.tobytes()
        ff.stdin.write(data)
    ff.stdin.close()
    assert ff.wait() == 0
    return f"{name}: {(stop - start) / speed:.1f} s"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(sys.argv[1])
    for name, spec in CLIPS.items():
        print(make(name, root, *spec))


if __name__ == "__main__":
    main()
