"""Publish the demo to a Hugging Face Docker Space.

Only the files the Docker build needs are uploaded: code, configs, the drug lexicon and the
synthetic sample images. Nothing under data/ except the lexicon, no models, no .env.

One-time setup (you do these, not the script):
1. Log in:  hf auth login   (a token with write access, from huggingface.co/settings/tokens)
2. After the first upload, in the Space's Settings -> Variables and secrets, add a *secret*
   named GEMINI_API_KEY. Without it the Space runs EasyOCR + rules and the bot is off.

    python -m scripts.deploy_space --space <your-username>/prescription-reader
    python -m scripts.deploy_space --space <your-username>/prescription-reader --dry-run
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ALLOW = [
    "Dockerfile",
    ".dockerignore",
    "requirements*.txt",
    "pyproject.toml",
    "LICENSE",
    "rxparse/*.py",  # fnmatch: * also matches "/", so this covers subpackages
    "api/*.py",
    "app/static/*",
    "configs/*.yaml",
    "scripts/*.py",
    "data/lexicon/drugs.txt",
    "samples/*.png",
]
IGNORE = ["**/__pycache__/**", "**/*.pyc"]

SPACE_HEADER = """---
title: Prescription Reader
emoji: 💊
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Prescription image to structured JSON, plus a cited query bot
---

"""


def files_to_upload() -> list[Path]:
    from fnmatch import fnmatch

    out = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if any(fnmatch(rel, pat) for pat in IGNORE):
            continue
        if any(fnmatch(rel, pat) for pat in ALLOW):
            out.append(path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--space", required=True, help="<username>/<space-name>")
    parser.add_argument("--private", action="store_true", help="Create the Space as private")
    parser.add_argument("--dry-run", action="store_true", help="List the files and stop")
    args = parser.parse_args()

    files = files_to_upload()
    print(f"{len(files)} files:")
    for f in files:
        print("  ", f.relative_to(ROOT).as_posix())
    if args.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.whoami()  # fails early with a clear message if you're not logged in
    api.create_repo(
        args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True
    )
    api.upload_folder(
        repo_id=args.space,
        repo_type="space",
        folder_path=ROOT,
        allow_patterns=ALLOW,
        ignore_patterns=IGNORE,
        commit_message="Deploy Prescription Reader",
    )
    readme = SPACE_HEADER + (ROOT / "README.md").read_text(encoding="utf-8")
    api.upload_file(
        path_or_fileobj=readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.space,
        repo_type="space",
        commit_message="Space README",
    )
    url = f"https://huggingface.co/spaces/{args.space}"
    print(f"-> {url}")
    print("Next: add the GEMINI_API_KEY secret in the Space settings if you haven't yet.")


if __name__ == "__main__":
    main()
