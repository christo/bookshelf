# Bookshelf

Local test bench for one question: which books are in these shelf photos, where, when, and how sure are we?
Magazines and other publications count as books; each issue is its own.
The full specification is in [SPEC.md](SPEC.md). Milestone 1 is built, and overlapping photos of a shelf are joined (part of milestone 5).

## Install on a new computer

Built and used on an Apple Silicon Mac. Linux should work but is untested.

1. Install [uv](https://docs.astral.sh/uv/) and [llama.cpp](https://github.com/ggml-org/llama.cpp): `brew install uv llama.cpp`
2. `git clone` this repository and `cd` into it
3. `uv sync` installs Python and the libraries
4. `uv run bookshelf setup` downloads the models (about 3.8 GB). `uv run bookshelf setup qwen3.5-9b` adds a slower, better one that rereads unsure books
5. `uv run bookshelf`, then open http://127.0.0.1:8765

| What | Where it comes from | In git? |
| --- | --- | --- |
| Code, tests, `settings.toml`, `uv.lock` | this repository | yes |
| `.venv/`: Python libraries, at the exact versions in `uv.lock` | `uv sync` | no |
| `models/`: model files, pinned and checked by sha256 | `uv run bookshelf setup` | no |
| `llama-server`, which runs the reading model | Homebrew, or your system's equivalent | no |
| `settings.local.toml`: settings for this computer only | you, optional | no |
| `data/`: your photos, database and corrections | created as you use the app | no |

`data/` exists only on your computer. **Back it up yourself**: to move to another computer, stop the app and copy that folder.

Tests: `uv run pytest` (no models needed).

## Use from a phone

By default only this computer can open the app. To allow the same Wi-Fi, create `settings.local.toml`:

    [server]
    host = "0.0.0.0"

Restart, then open `http://<computer-name>.local:8765`. There is no login, so anyone on that network can see and edit
everything. A firewall such as Little Snitch may need to allow incoming connections to Python.

Away from home, or to let the browser share your location (it needs https), sign in to Tailscale on both devices, then:

    tailscale serve --bg 8765

Do not use `tailscale funnel`: that is public, and the app has no login. Undo with `tailscale serve reset`.

## What leaves the laptop

Text read from spines, and ISBNs, go to Open Library. Photos never do. Turn lookups off in `settings.toml`.

A photo's coordinates go to OpenStreetMap only when you tap “Suggest names from the map” or “Show on map”.

Google Books can fill gaps in Open Library. It is off until you add an API key to `settings.local.toml`, which git
ignores. It then also receives text and ISBNs that Open Library could not match:

```toml
[google_books]
api_key = "..."
```

## Where things are

| | |
| --- | --- |
| `settings.toml` | models, limits, lookup |
| `src/bookshelf/outline.py` | traces each book in a photo |
| `src/bookshelf/overlaps.py` | lines up photos of the same shelf |
| `src/bookshelf/copies.py` | decides which books in different photos are the same copy |
| `src/bookshelf/history.py` | keeps every time and place a photo has had, and where each came from |
| `src/bookshelf/places.py` | suggests place names |
| `src/bookshelf/work.py` | lets new photos go ahead of background work |
| `data/originals` | photos as uploaded, stored by hash |
| `data/bookshelf.sqlite` | everything else; evidence is append-only |
| `src/bookshelf/belief.py` | how evidence becomes probability |
| `src/bookshelf/pipeline.py` | outline, match with other photos, read, identify |

## Licence

[MIT](LICENSE). The downloaded models have their own licences, listed in `settings.toml`. Book data comes from
[Open Library](https://openlibrary.org).
