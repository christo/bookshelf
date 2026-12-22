import sys
from pathlib import Path

import uvicorn

from .settings import SHARED_FILE, load_settings
from .setup import setup
from .web import create_app

USAGE = "Usage: bookshelf            start the app\n       bookshelf setup [model ...]   download models"


def main() -> None:
    root, arguments = Path.cwd(), sys.argv[1:]
    if not (root / SHARED_FILE).exists():
        raise SystemExit(f"Run this from the folder that holds {SHARED_FILE}")
    settings = load_settings(root)
    if arguments[:1] == ["setup"]:
        setup(settings, root, arguments[1:])
    elif arguments:
        raise SystemExit(USAGE)
    else:
        server = settings["server"]
        print(f"Bookshelf: http://{server['host']}:{server['port']}")
        uvicorn.run(create_app(settings, root), host=server["host"], port=server["port"], log_level="warning")


if __name__ == "__main__":
    main()
