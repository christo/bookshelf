import tomllib
from pathlib import Path

import uvicorn

from .web import create_app

SETTINGS_FILE = "settings.toml"


def load_settings(root: Path) -> dict:
    return tomllib.loads((root / SETTINGS_FILE).read_text())


def main() -> None:
    root = Path.cwd()
    if not (root / SETTINGS_FILE).exists():
        raise SystemExit(f"Run this from the folder that holds {SETTINGS_FILE}")
    settings = load_settings(root)
    server = settings["server"]
    print(f"Bookshelf: http://{server['host']}:{server['port']}")
    uvicorn.run(create_app(settings, root), host=server["host"], port=server["port"], log_level="warning")


if __name__ == "__main__":
    main()
