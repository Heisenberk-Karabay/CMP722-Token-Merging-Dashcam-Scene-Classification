"""Build the label table, a leakage-free stratified split and resized image caches.

* Official BDD100K ``val`` (10k) becomes our held-out **test** set.
* A class-stratified ~10% of official ``train`` becomes **val** (early stopping, tuning).
  Images sharing a recording-session prefix (the part of the file name before ``-``) are
  kept on the same side, so near-duplicate frames from one drive cannot leak across splits.
  The official split is itself group-disjoint in this sense (we verify and report it).
* Images are resized once to 16:9 caches (455x256 for 224 px runs, 768x432 for 384 px runs),
  which makes JPEG decoding during training ~8x cheaper than reading 1280x720 originals.

Usage:
    python scripts/prepare_data.py --root data
"""
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcr.labels import CLASSES, HEADS, UNDEFINED  # noqa: E402

CACHE_SIZES = {"s256": (455, 256), "s432": (768, 432)}


def read_tags(tag_root: Path) -> pd.DataFrame:
    rows = {}
    for head in HEADS:
        for f in sorted((tag_root / head).rglob("metadata.jsonl")):
            split = "train" if "train" in f.parts else "val"
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                row = rows.setdefault(r["file_name"], {"name": r["file_name"], "official_split": split})
                row[head] = r["label"]
    df = pd.DataFrame(rows.values()).sort_values("name").reset_index(drop=True)
    df["group"] = df["name"].str.split("-").str[0]
    return df


def rarest_label_key(df: pd.DataFrame) -> pd.Series:
    """Stratification key: each image is keyed by its globally rarest (defined) tag."""
    freq = {}
    for head in HEADS:
        freq.update({(head, c): n for c, n in df[head].value_counts().items()})
    keys = []
    for _, r in df[list(HEADS)].iterrows():
        cands = [(freq[(h, r[h])], f"{h}={r[h]}") for h in HEADS if r[h] != UNDEFINED]
        keys.append(min(cands)[1] if cands else "all-undefined")
    return pd.Series(keys, index=df.index)


def make_split(df: pd.DataFrame, n_folds: int, seed: int) -> pd.DataFrame:
    df = df.copy()
    df["split"] = np.where(df["official_split"] == "val", "test", "train")
    # the few official-train frames whose session also appears in official val are dropped
    test_groups = set(df.loc[df["split"] == "test", "group"])
    df.loc[(df["split"] == "train") & df["group"].isin(test_groups), "split"] = "excluded"
    tr = df.index[df["split"] == "train"]
    y = rarest_label_key(df.loc[tr])
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    _, val_idx = next(sgkf.split(np.zeros(len(tr)), y.values, groups=df.loc[tr, "group"].values))
    df.loc[tr[val_idx], "split"] = "val"
    return df


def _resize_one(args):
    src, dsts = args
    with Image.open(src) as im:
        im.draft("RGB", (im.width // 2, im.height // 2))  # fast DCT-domain downscale for JPEG
        im = im.convert("RGB")
        for dst, size in dsts:
            if not dst.exists():
                im.resize(size, Image.BICUBIC, reducing_gap=2.0).save(dst, quality=93)
    return 1


def build_caches(df: pd.DataFrame, img_root: Path, out_root: Path, workers: int):
    jobs = []
    for name, split in zip(df["name"], df["official_split"]):
        dsts = []
        for key, size in CACHE_SIZES.items():
            d = out_root / key / split
            d.mkdir(parents=True, exist_ok=True)
            dsts.append((d / name, size))
        if not all(p.exists() for p, _ in dsts):
            jobs.append((img_root / "100k" / split / name, dsts))
    print(f"[cache] {len(jobs)} images to resize")
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            for i, _ in enumerate(ex.map(_resize_one, jobs, chunksize=64)):
                if i % 10000 == 0:
                    print(f"[cache] {i}/{len(jobs)}", flush=True)


def report(df: pd.DataFrame) -> dict:
    out = {"n": df["split"].value_counts().to_dict(), "groups": {}, "per_class": {}}
    for s in ("train", "val", "test"):
        out["groups"][s] = int(df.loc[df["split"] == s, "group"].nunique())
    used = df[df["split"] != "excluded"]
    g = used.groupby("group")["split"].nunique()
    out["groups_spanning_splits"] = int((g > 1).sum())
    out["excluded_train_images_sharing_a_test_session"] = int((df["split"] == "excluded").sum())
    for head in HEADS:
        tab = pd.crosstab(df[head], df["split"]).reindex(CLASSES[head] + [UNDEFINED]).fillna(0).astype(int)
        out["per_class"][head] = tab[["train", "val", "test"]].to_dict(orient="index")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    root = Path(args.root)

    df = read_tags(root / "raw" / "tags")
    for head in HEADS:
        unknown = set(df[head]) - set(CLASSES[head]) - {UNDEFINED}
        assert not unknown, f"unexpected {head} labels: {unknown}"
    df = make_split(df, args.folds, args.seed)
    df[["name", "official_split", "split", "group", *HEADS]].to_csv(root / "labels.csv", index=False)
    stats = report(df)
    (root / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] for k in ("n", "groups", "groups_spanning_splits",
                                            "excluded_train_images_sharing_a_test_session")}, indent=2))
    for head in HEADS:
        print(pd.DataFrame(stats["per_class"][head]).T)

    build_caches(df, root / "raw" / "images", root / "cache", args.workers)
    print(Counter(p.parent.parent.name for p in (root / "cache").rglob("*.jpg")))


if __name__ == "__main__":
    main()
