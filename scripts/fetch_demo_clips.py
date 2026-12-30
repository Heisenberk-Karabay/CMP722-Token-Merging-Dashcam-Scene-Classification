"""Fetch a handful of held-out BDD100K driving clips for the demo, without downloading the
1.9 TB video archive: the split zip (linxxx3/bdd100k_videos) is read through HTTP range
requests, so only the central directory and the chosen .mov files are transferred.

Clips are picked from the test split (official val), one per salient condition, and
re-encoded to short 640x360 mp4s in app/examples/.

Usage:
    python scripts/fetch_demo_clips.py
"""
import io
import json
import subprocess
import time
import urllib.request
import zipfile
from bisect import bisect_right
from pathlib import Path

import pandas as pd

REPO = "https://huggingface.co/datasets/linxxx3/bdd100k_videos/resolve/main/bdd100k_videos/"
API = "https://huggingface.co/api/datasets/linxxx3/bdd100k_videos/tree/main/bdd100k_videos"
WANT = [  # (filters on test labels, output tag)
    ({"weather": "rainy", "timeofday": "night"}, "rainy_night"),
    ({"weather": "snowy", "timeofday": "daytime"}, "snowy_day"),
    ({"scene": "tunnel"}, "tunnel"),
    ({"scene": "highway", "timeofday": "dawn/dusk"}, "highway_dusk"),
    ({"weather": "foggy"}, "foggy"),
    ({"weather": "clear", "scene": "city street", "timeofday": "daytime"}, "city_clear_day"),
]


class RemoteParts(io.RawIOBase):
    """Seekable read-only view of the concatenation of several HTTP files."""

    def __init__(self, urls, sizes):
        self.urls, self.sizes = urls, sizes
        self.starts = [0]
        for s in sizes:
            self.starts.append(self.starts[-1] + s)
        self.total, self.pos = self.starts[-1], 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: off, io.SEEK_CUR: self.pos + off, io.SEEK_END: self.total + off}[whence]
        return self.pos

    def _get(self, part, a, b, tries=6):
        for k in range(tries):
            try:
                req = urllib.request.Request(self.urls[part], headers={"Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) == b - a + 1:
                    return data
            except OSError as e:
                print(f"  retry {k + 1}: {e}", flush=True)
            time.sleep(2 ** k)
        raise IOError(f"range {a}-{b} of part {part} failed")

    def readinto(self, buf):
        n = min(len(buf), self.total - self.pos)
        if n <= 0:
            return 0
        out, pos = bytearray(), self.pos
        while len(out) < n:
            part = bisect_right(self.starts, pos) - 1
            local = pos - self.starts[part]
            take = min(n - len(out), self.sizes[part] - local, 16 << 20)
            out += self._get(part, local, local + take - 1)
            pos += take
        buf[:n] = out
        self.pos += n
        return n


def main():
    out_raw, out_mp4 = Path("data/demo_clips"), Path("app/examples")
    out_raw.mkdir(parents=True, exist_ok=True)
    out_mp4.mkdir(parents=True, exist_ok=True)
    listing = json.loads(urllib.request.urlopen(API, timeout=60).read())
    parts = sorted((f for f in listing if ".zip.part-" in f["path"] and not f["path"].endswith("sha256")),
                   key=lambda f: f["path"])
    raw = RemoteParts([REPO + Path(f["path"]).name for f in parts], [f["size"] for f in parts])
    z = zipfile.ZipFile(io.BufferedReader(raw, buffer_size=8 << 20))
    by_stem = {Path(i.filename).stem: i for i in z.infolist() if "/val/" in i.filename}
    print(f"[clips] archive {raw.total / 1e12:.2f} TB, {len(by_stem)} val videos indexed")

    df = pd.read_csv("data/labels.csv")
    test = df[df.split == "test"].copy()
    test["stem"] = test["name"].str.replace(".jpg", "", regex=False)
    test = test[test["stem"].isin(by_stem)]
    manifest = []
    for filt, tag in WANT:
        sub = test
        for k, v in filt.items():
            sub = sub[sub[k] == v]
        if sub.empty:
            continue
        row = sub.sample(1, random_state=0).iloc[0]
        info = by_stem[row["stem"]]
        dst = out_raw / f"{tag}_{row['stem']}.mov"
        if not dst.exists():
            print(f"[clips] {tag}: {info.filename} ({info.file_size / 1e6:.0f} MB)", flush=True)
            with z.open(info) as src, open(dst, "wb") as f:
                while chunk := src.read(8 << 20):
                    f.write(chunk)
        mp4 = out_mp4 / f"{tag}.mp4"
        if not mp4.exists():
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "2", "-t", "15", "-i", str(dst),
                            "-vf", "scale=640:360", "-an", "-c:v", "libx264", "-crf", "26", str(mp4)], check=True)
        manifest.append({"tag": tag, "video": row["stem"], "weather": row["weather"], "scene": row["scene"],
                         "timeofday": row["timeofday"], "mp4": str(mp4)})
    (out_mp4 / "clips.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


def copy_example_images(n_per=1, seed=3):
    """A few held-out test frames for the demo's image tab, one per salient condition."""
    import shutil
    df = pd.read_csv("data/labels.csv")
    test = df[df.split == "test"]
    out = Path("app/examples/images")
    out.mkdir(parents=True, exist_ok=True)
    for filt, tag in WANT + [({"scene": "gas stations"}, "gas_station"), ({"scene": "parking lot"}, "parking_lot")]:
        sub = test
        for k, v in filt.items():
            sub = sub[sub[k] == v]
        for _, row in sub.sample(n_per, random_state=seed).iterrows():
            shutil.copy(Path("data/cache/s432/val") / row["name"], out / f"{tag}.jpg")


if __name__ == "__main__":
    main()
    copy_example_images()
