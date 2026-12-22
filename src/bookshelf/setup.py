"""Download the model files named in settings.toml and check each one."""

import hashlib
import shutil
from pathlib import Path

import httpx

SOURCE = "https://huggingface.co/{repo}/resolve/{revision}/{file}"
MODELS_DIR = "models"
CHUNK = 1 << 20
STEP_PERCENT = 10


def folder(root: Path, name: str) -> Path:
    return root / MODELS_DIR / name


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, target: Path, expected: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response, partial.open("wb") as out:
        response.raise_for_status()
        size, done, shown = int(response.headers.get("Content-Length", 0)), 0, 0
        print(f"  {target.name}: {size / 1e6:,.0f} MB", flush=True)
        for chunk in response.iter_bytes(CHUNK):
            out.write(chunk)
            done += len(chunk)
            if size and done * 100 // size >= shown + STEP_PERCENT:
                shown = done * 100 // size // STEP_PERCENT * STEP_PERCENT
                print(f"    {shown}%", flush=True)
    if checksum(partial) != expected:
        partial.unlink()
        raise SystemExit(f"{target.name} does not match its expected checksum, so it was not kept.")
    partial.rename(target)


def setup(settings: dict, root: Path, names: list[str]) -> None:
    known = settings["models"] | settings["outliners"]
    if unknown := set(names) - set(known):
        raise SystemExit(f"Unknown model: {', '.join(unknown)}. Choose from: {', '.join(known)}")
    for name in names or [n for n, m in known.items() if m["required"]]:
        model = known[name]
        print(f"{name} (from {model['repo']}, {model['licence']})")
        for file, expected in model["files"].items():
            target = folder(root, name) / file
            if target.exists() and checksum(target) == expected:
                print(f"  {file}: already here")
            else:
                fetch(SOURCE.format(repo=model["repo"], revision=model["revision"], file=file), target, expected)
    if not shutil.which(settings["runner"]["command"]):
        print(f"\nStill needed: {settings['runner']['command']}, which reads the spines. See README.md.")
