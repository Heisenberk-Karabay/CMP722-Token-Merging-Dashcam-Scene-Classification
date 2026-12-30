"""Download BDD100K images and image-level condition tags from Hugging Face mirrors.

Images: the official ``bdd100k_images_100k.zip`` (mirrored at Xing1210/bdd100k).
Tags:   weather / scene / time-of-day as published in the official
        ``bdd100k_labels_images_{train,val}.json``, mirrored one attribute per repo by
        dronefreak/BDD100K-{Weather,Scenario,Period}-Classification (metadata.jsonl only;
        we do not download their duplicated images).

Both are redistributed under the BDD100K data license (educational / research use).
The Hugging Face token is read from the HF_TOKEN environment variable, never stored here.

Usage:
    python scripts/download_data.py --root data
"""
import argparse
import os
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

IMAGES_REPO = "Xing1210/bdd100k"
IMAGES_FILE = "bdd100k_images_100k.zip"
TAG_REPOS = {
    "weather": "dronefreak/BDD100K-Weather-Classification",
    "scene": "dronefreak/BDD100K-Scenario-Classification",
    "timeofday": "dronefreak/BDD100K-Period-Classification",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--skip-images", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")

    for head, repo in TAG_REPOS.items():
        out = raw / "tags" / head
        snapshot_download(repo, repo_type="dataset", local_dir=out, token=token,
                          allow_patterns=["*metadata.jsonl", "README.md"])
        n = len(list(out.rglob("metadata.jsonl")))
        print(f"[tags] {head}: {n} metadata.jsonl shards -> {out}")

    if args.skip_images:
        return
    zpath = raw / IMAGES_FILE
    if not zpath.exists():
        hf_hub_download(IMAGES_REPO, IMAGES_FILE, repo_type="dataset", local_dir=raw, token=token)
    img_dir = raw / "images"
    if not (img_dir / "100k" / "val").exists():
        print(f"[images] extracting {zpath} ...")
        with zipfile.ZipFile(zpath) as z:
            members = [m for m in z.namelist() if not m.startswith("100k/test/")]
            z.extractall(img_dir, members=members)
    for split in ("train", "val"):
        print(f"[images] {split}: {len(list((img_dir / '100k' / split).glob('*.jpg')))} jpg")


if __name__ == "__main__":
    main()
