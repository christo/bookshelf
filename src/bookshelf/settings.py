import tomllib
from pathlib import Path

SHARED_FILE = "settings.toml"
LOCAL_FILE = "settings.local.toml"


def merge(base: dict, override: dict) -> dict:
    return base | {k: merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
                   for k, v in override.items()}


def load_settings(root: Path, local: bool = True) -> dict:
    settings = tomllib.loads((root / SHARED_FILE).read_text())
    override = root / LOCAL_FILE
    return merge(settings, tomllib.loads(override.read_text())) if local and override.exists() else settings
