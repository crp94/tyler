"""Packaged ingest configurations (``tyler ingest --data-config <name>``)."""

from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent


def resolve(name_or_path) -> Path:
    """A TOML path, or the name of a packaged config (e.g. ``isimip3b_country51``)."""
    p = Path(name_or_path)
    if p.is_file():
        return p
    packaged = CONFIG_DIR / (p.name if p.suffix == ".toml" else f"{p.name}.toml")
    return packaged if packaged.is_file() else p


def is_packaged(path) -> bool:
    return Path(path).resolve().parent == CONFIG_DIR
