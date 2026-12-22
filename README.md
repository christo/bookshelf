# Bookshelf

Local test bench for one question: which books are in these shelf photos, where, when, and how sure are we?
The full specification is in [SPEC.md](SPEC.md). Milestone 1 is built.

## Run

Needs `uv` and `llama-server` (`brew install uv llama.cpp`), and the model files named in `settings.toml`.

    uv sync
    uv run bookshelf

Tests: `uv run pytest`

## Use from a phone

The app only listens on this laptop. To reach it privately from your own devices, sign in to Tailscale on both, then:

    tailscale serve --bg 8765

This gives an https address, which the browser needs before it will share your location.
Do not use `tailscale funnel`: that is public, and the app has no login.
Undo with `tailscale serve reset`.

## What leaves the laptop

Text read from spines, and ISBNs, go to Open Library. Photos never do. Turn lookups off in `settings.toml`.

## Where things are

| | |
| --- | --- |
| `settings.toml` | models, limits, lookup |
| `data/originals` | photos as uploaded, stored by hash |
| `data/bookshelf.sqlite` | everything else; evidence is append-only |
| `src/bookshelf/belief.py` | how evidence becomes probability |
| `src/bookshelf/pipeline.py` | find, read, identify |
