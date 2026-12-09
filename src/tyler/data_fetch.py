"""Download the TYLER data record (``tyler fetch-data``).

The archived dataset (country indicator stores, GMT library and raw country
tables) is described by a pinned registry (``registry.json`` in this package):
one entry per downloadable item with its URL, size and sha256. Every file is
verified before it is unpacked into the TYLER data directory
(:func:`tyler.paths.data_dir`)::

    <data dir>/gmt/                    item "gmt"
    <data dir>/stores/area/country/    item "area"       (+ dense cube built locally)
    <data dir>/stores/popstatic/...    item "popstatic"
    <data dir>/raw/*.csv               item "raw"

Only the standard library is used (``urllib``, ``hashlib``, ``tarfile``,
``gzip``). A different registry (e.g. a local mirror) can be given with
``--registry`` or ``$TYLER_DATA_REGISTRY``; its URLs may be ``https://`` or
``file://``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import shutil
import sys
import tarfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigurationError, DataError
from .paths import data_dir as _default_data_dir

__all__ = ["ITEMS", "Registry", "load_registry", "fetch", "main_args"]

logger = logging.getLogger(__name__)

REGISTRY_FILE = Path(__file__).resolve().parent / "registry.json"
ENV_REGISTRY = "TYLER_DATA_REGISTRY"

#: Downloadable items, in the order ``--what all`` fetches them.
ITEMS = ("gmt", "area", "popstatic", "raw")
_CHUNK = 1 << 20


@dataclass(frozen=True)
class RegistryFile:
    name: str
    url: str
    sha256: str
    size: int


@dataclass(frozen=True)
class Registry:
    """Parsed registry: record metadata plus the files of each item."""

    record: dict
    items: dict[str, tuple[RegistryFile, ...]]
    source: str

    def files(self, item: str) -> tuple[RegistryFile, ...]:
        if item not in self.items:
            raise ConfigurationError(f"item {item!r} not in the data registry ({sorted(self.items)})")
        return self.items[item]


def load_registry(path: Path | str | None = None) -> Registry:
    """Read the registry (``path``, ``$TYLER_DATA_REGISTRY`` or the packaged one)."""
    src = path or os.environ.get(ENV_REGISTRY) or REGISTRY_FILE
    src = Path(src)
    try:
        raw = json.loads(src.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"cannot read data registry {src}: {exc}") from exc
    base = raw.get("base_url") or ""
    items: dict[str, tuple[RegistryFile, ...]] = {}
    for item, files in (raw.get("items") or {}).items():
        recs = []
        for f in files:
            url = f.get("url") or (base + f["name"] if base else "")
            if url and not urllib.parse.urlparse(url).scheme:  # relative to the registry file
                url = (src.parent / url).resolve().as_uri()
            recs.append(RegistryFile(name=str(f["name"]), url=url, sha256=str(f.get("sha256") or ""),
                                     size=int(f.get("size") or 0)))
        items[item] = tuple(recs)
    return Registry(record=dict(raw.get("record") or {}), items=items, source=str(src))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(f: RegistryFile, dest: Path, *, quiet: bool = False) -> Path:
    """Download ``f`` to ``dest`` (atomic; skipped when a verified copy exists)."""
    if not f.url or not f.sha256:
        raise DataError(
            f"{f.name}: the data registry has no URL/sha256 for this file yet "
            "(the archived data record is not published in this version of the package). "
            "Pass --registry pointing at a registry with download URLs."
        )
    if dest.is_file() and _sha256(dest) == f.sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    if not quiet:
        size = f"{f.size / 1e6:.0f} MB" if f.size else "unknown size"
        print(f"downloading {f.name} ({size})", file=sys.stderr)
    req = urllib.request.Request(f.url, headers={"User-Agent": "tyler-emulator"})
    done = 0
    try:
        with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:  # noqa: S310 - URL from the registry
            while chunk := resp.read(_CHUNK):
                out.write(chunk)
                done += len(chunk)
                if not quiet and f.size and sys.stderr.isatty():
                    print(f"\r  {100 * done / f.size:5.1f} %", end="", file=sys.stderr)
        if not quiet and f.size and sys.stderr.isatty():
            print(file=sys.stderr)
        got = _sha256(tmp)
        if got != f.sha256:
            raise DataError(f"{f.name}: sha256 mismatch (expected {f.sha256}, got {got}); download corrupted")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def _safe_extract(archive: Path, target: Path) -> None:
    """Extract a tar archive refusing absolute paths, ``..`` and links outside ``target``."""
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        for m in members:
            dest = (root / m.name).resolve()
            if not dest.is_relative_to(root) or m.issym() or m.islnk() or m.isdev():
                raise DataError(f"{archive.name}: refusing unsafe archive member {m.name!r}")
        if sys.version_info >= (3, 12) or hasattr(tarfile, "data_filter"):
            tar.extractall(root, members=members, filter="data")
        else:  # pragma: no cover - members were checked above
            tar.extractall(root, members=members)


def _install(item: str, files: tuple[RegistryFile, ...], root: Path, downloads: Path, *,
             build_mmap: bool, quiet: bool) -> Path:
    if item == "raw":
        target = root / "raw"
        target.mkdir(parents=True, exist_ok=True)
        for f in files:
            archive = _download(f, downloads / f.name, quiet=quiet)
            out = target / (f.name[:-3] if f.name.endswith(".gz") else f.name)
            if f.name.endswith(".gz"):
                tmp = out.with_name(f".{out.name}.part")
                with gzip.open(archive, "rb") as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, _CHUNK)
                os.replace(tmp, out)
            else:
                shutil.copy2(archive, out)
        return target
    target = root / ("gmt" if item == "gmt" else Path("stores") / item)
    for f in files:
        archive = _download(f, downloads / f.name, quiet=quiet)
        _safe_extract(archive, target)
    if item != "gmt" and build_mmap:
        from .io.gdl import IndicatorStore

        store = IndicatorStore.open(target, "country", backend="parquet")
        if not quiet:
            print(f"building the dense lookup cube for {item} (about 1 GB, one-off)", file=sys.stderr)
        store.build_mmap(overwrite=True)
    return target


def fetch(what: str | list[str] = "all", *, dest: Path | str | None = None,
          registry: Path | str | None = None, build_mmap: bool = True,
          keep_downloads: bool = False, quiet: bool = False) -> dict[str, Path]:
    """Download and unpack ``what`` (an item of :data:`ITEMS`, a list, or ``"all"``).

    Returns ``{item: installed directory}``. Downloads are verified against
    the registry sha256 and, unless ``keep_downloads``, removed after unpacking.
    """
    reg = load_registry(registry)
    items = list(ITEMS) if what == "all" else ([what] if isinstance(what, str) else list(what))
    unknown = [i for i in items if i not in ITEMS]
    if unknown:
        raise ConfigurationError(f"unknown data item(s) {unknown}; choose from {ITEMS} or 'all'")
    root = _default_data_dir(dest)
    root.mkdir(parents=True, exist_ok=True)
    downloads = root / "downloads"
    out: dict[str, Path] = {}
    for item in items:
        out[item] = _install(item, reg.files(item), root, downloads, build_mmap=build_mmap, quiet=quiet)
        logger.info("%s -> %s", item, out[item])
    if not keep_downloads and downloads.is_dir():
        shutil.rmtree(downloads, ignore_errors=True)
    return out


def main_args(p) -> None:
    """Add the ``fetch-data`` options to an argparse (sub)parser."""
    p.add_argument("--what", nargs="+", default=["gmt", "area"],
                   help=f"Items to fetch: {', '.join(ITEMS)} or 'all' (default: gmt area)")
    p.add_argument("--dest", type=Path, default=None,
                   help="TYLER data directory (default: $TYLER_DATA_DIR or ~/.cache/tyler)")
    p.add_argument("--registry", type=Path, default=None,
                   help="Registry JSON with download URLs (default: the one shipped with the package)")
    p.add_argument("--no-mmap", action="store_true",
                   help="Do not build the dense lookup cube after fetching a store (lookups then read parquet)")
    p.add_argument("--keep-downloads", action="store_true", help="Keep the downloaded archives")

