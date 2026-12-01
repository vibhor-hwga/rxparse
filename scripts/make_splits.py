"""Write a fixed, seeded split of the raw images: a labeled test subset and the rest.

The real images are only used for evaluation (the transformer trains on synthetic text),
so the split is: `test` (labeled, never used for tuning) and `dev` (unlabeled, free to look at
while writing rules).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from rxparse.config import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    settings = load_settings()
    raw_dir = settings.paths.raw_dir
    images = sorted(p.name for p in raw_dir.glob("*.jpg"))
    digest = {n: hashlib.md5((raw_dir / n).read_bytes()).hexdigest() for n in images}

    rng = random.Random(args.seed)
    sample = sorted(rng.sample(images, args.test_size), key=_num)
    # Byte-identical duplicates: keep one copy in test, none in dev (no leakage, no double count).
    test, seen = [], set()
    for name in sample:
        if digest[name] not in seen:
            test.append(name)
            seen.add(digest[name])
    dev = [n for n in sorted(images, key=_num) if n not in test and digest[n] not in seen]
    dropped = sorted(set(images) - set(test) - set(dev), key=_num)

    out = settings.paths.annotations_dir / "splits.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"seed": args.seed, "test": test, "dev": dev, "duplicates_dropped": dropped}
    out.write_text(json.dumps(payload, indent=2))
    print(f"{len(test)} test / {len(dev)} dev / {len(dropped)} duplicates dropped -> {out}")


def _num(name: str) -> int:
    return int(Path(name).stem)


if __name__ == "__main__":
    main()
