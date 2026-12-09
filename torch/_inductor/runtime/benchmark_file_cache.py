from __future__ import annotations

import base64
import contextlib
import contextvars
import functools
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any


log: logging.Logger = logging.getLogger(__name__)
MAX_BUNDLE_BYTES = 16 * 1024 * 1024
MAX_ENTRY_BYTES = 256 * 1024
MAX_ENTRIES = 20000
SCHEMA = 1
_PATH = re.compile(r"[a-z0-9]{2}/[a-z0-9]{32,128}\.(best_config|kernel_perf)")
_MARKER = ".benchmark_file_cache.json"
SPILL_REJECTIONS = "spill_rejections"
ASSERTION_FALLBACKS = "assertion_fallbacks"
_FEATURES: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "benchmark_cache_features", default=frozenset()
)


@contextlib.contextmanager
def scoped_features(features: frozenset[str]) -> Iterator[None]:
    token = _FEATURES.set(features)
    try:
        yield
    finally:
        _FEATURES.reset(token)


def feature_enabled(name: str) -> bool:
    return name in _FEATURES.get()


def encode(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def validate_path(path: str) -> None:
    if not _PATH.fullmatch(path):
        raise ValueError(f"unsafe benchmark path: {path}")


def _finite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite winner field")
    if isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, list):
        for item in value:
            _finite(item)


def _parse_performance(data: bytes, *, portable: bool = False) -> tuple[float, ...]:
    values = tuple(float(item) for item in data.split())
    if portable and (
        len(values) not in (1, 2)
        or not all(math.isfinite(value) for value in values)
        # A single fused timing can be negative after subtracting clone overhead.
        or (len(values) == 2 and min(values) < 0)
    ):
        raise ValueError("invalid performance measurement")
    return values


def validate_payload(path: str, data: bytes) -> None:
    validate_path(path)
    if not data or len(data) > MAX_ENTRY_BYTES:
        raise ValueError("benchmark entry size")
    if path.endswith(".kernel_perf"):
        _parse_performance(data, portable=True)
    else:
        winner = json.loads(data)
        if not isinstance(winner, dict) or not isinstance(
            winner.get("configs_hash"), str
        ):
            raise ValueError("missing winner candidate identity")
        for key in ("num_warps", "num_stages"):
            if type(winner.get(key)) is not int or winner[key] < 1:
                raise ValueError(f"invalid winner {key}")
        if winner.get("time_taken_ms", 0) < 0:
            raise ValueError("failed winner measurement")
        _finite(winner)


def make_bundle(
    root: Path, compatibility: dict[str, Any]
) -> tuple[bytes, dict[str, str]]:
    entries: dict[str, Any] = {}
    rejected: dict[str, str] = {}
    marker = root / _MARKER
    imported = _imported_entries(marker) if marker.is_file() else {}
    for folder, directories, files in os.walk(root, followlinks=False):
        directories[:] = [d for d in directories if not (Path(folder) / d).is_symlink()]
        for filename in sorted(files):
            if not filename.endswith((".best_config", ".kernel_perf")):
                continue
            path = Path(folder) / filename
            relative = path.relative_to(root).as_posix()
            try:
                if path.is_symlink() or path.stat().st_size > MAX_ENTRY_BYTES:
                    raise ValueError("symlink or oversized entry")
                data = path.read_bytes()
                validate_payload(relative, data)
                entry = {
                    "sha256": digest(data),
                    "payload": base64.b64encode(data).decode(),
                }
                if filename.endswith(".kernel_perf"):
                    module = path.with_suffix(".py")
                    if module.is_symlink():
                        raise ValueError("symlink module")
                    previous = imported.get(relative)
                    if previous and previous["sha256"] == entry["sha256"]:
                        entry["module_sha256"] = previous["module_sha256"]
                        if (
                            module.exists()
                            and digest(module.read_bytes()) != entry["module_sha256"]
                        ):
                            raise ValueError("changed source for imported performance")
                    else:
                        entry["module_sha256"] = digest(module.read_bytes())
                entries[relative] = entry
            except (OSError, ValueError, TypeError, RecursionError) as error:
                rejected[relative] = str(error)
    if len(entries) > MAX_ENTRIES:
        raise ValueError("too many benchmark entries")
    data = encode(
        {"schema": SCHEMA, "compatibility": compatibility, "entries": entries}
    )
    if len(data) > MAX_BUNDLE_BYTES:
        raise ValueError("benchmark bundle size")
    return data, rejected


def validate_bundle(data: bytes, compatibility: dict[str, Any]) -> dict[str, Any]:
    if len(data) > MAX_BUNDLE_BYTES:
        raise ValueError("benchmark bundle size")
    bundle = json.loads(data)
    if not isinstance(bundle, dict):
        raise ValueError("invalid benchmark bundle")
    if bundle.get("schema") != SCHEMA or bundle.get("compatibility") != compatibility:
        raise ValueError("incompatible benchmark bundle")
    entries = bundle.get("entries")
    if not isinstance(entries, dict) or len(entries) > MAX_ENTRIES:
        raise ValueError("invalid benchmark entries")
    for path, entry in entries.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("payload"), str):
            raise ValueError("invalid benchmark entry")
        payload = base64.b64decode(entry["payload"], validate=True)
        validate_payload(path, payload)
        if digest(payload) != entry["sha256"]:
            raise ValueError(f"benchmark digest mismatch: {path}")
        if path.endswith(".kernel_perf") and not re.fullmatch(
            "[0-9a-f]{64}", entry.get("module_sha256", "")
        ):
            raise ValueError("missing performance source identity")
    return entries


def restore_bundle(data: bytes, root: Path, compatibility: dict[str, Any]) -> int:
    entries = validate_bundle(data, compatibility)
    if root.is_symlink():
        raise ValueError("symlink benchmark root")
    root = root.resolve()
    for relative in entries:
        path = root / relative
        if path.parent.is_symlink() or path.is_symlink() or path.exists():
            raise ValueError(f"benchmark destination is occupied: {relative}")
    for relative, entry in entries.items():
        atomic_write(root / relative, base64.b64decode(entry["payload"], validate=True))
    return len(entries)


def begin_recording(root: Path, entries: dict[str, Any]) -> None:
    identities = {
        path: {key: entry[key] for key in ("sha256", "module_sha256") if key in entry}
        for path, entry in entries.items()
    }
    atomic_write(root / _MARKER, encode(identities))


@functools.lru_cache(maxsize=1)
def _read_marker(
    marker: Path, _version: tuple[int, int, int]
) -> dict[str, dict[str, str]]:
    return json.loads(marker.read_bytes())


def _imported_entries(marker: Path) -> dict[str, dict[str, str]]:
    stat = marker.stat()
    return _read_marker(marker, (stat.st_dev, stat.st_ino, stat.st_mtime_ns))


def _record(
    path: str, outcome: str, reason: str = "", *, imported: bool | None = None
) -> None:
    root = Path(path).parent.parent
    marker = root / _MARKER
    if imported is None and not marker.is_file():
        return
    try:
        relative = Path(path).relative_to(root).as_posix()
        event: dict[str, Any] = {
            "path": relative,
            "outcome": outcome,
            "reason": reason,
            "timestamp_ns": time.monotonic_ns(),
        }
        if outcome == "winner_accepted":
            entry = _imported_entries(marker).get(relative)
            imported = bool(
                entry
                and not _written(path).exists()
                and digest(Path(path).read_bytes()) == entry["sha256"]
            )
        if imported is not None:
            event["imported"] = imported
        data = encode(event) + b"\n"
        descriptor = os.open(
            root / f".benchmark_events_{os.getpid()}.jsonl",
            os.O_CREAT | os.O_APPEND | os.O_WRONLY,
            0o600,
        )
        try:
            os.write(descriptor, data)
        finally:
            os.close(descriptor)
    except (OSError, ValueError, TypeError, KeyError) as error:
        log.warning("Benchmark cache observation failed: %s", error)


def record_winner(path: str, accepted: bool, reason: str) -> None:
    _record(path, "winner_accepted" if accepted else "winner_rejected", reason)


def record_performance_rejection(path: str, reason: str, *, reused: bool = False) -> None:
    outcome = (
        "performance_rejection_reused" if reused else "performance_benchmark_rejected"
    )
    _record(path, outcome, reason)


def record_write(path: str) -> None:
    if (Path(path).parent.parent / _MARKER).is_file():
        try:
            _written(path).touch()
        except OSError as error:
            log.warning("Benchmark write observation failed: %s", error)
    _record(path, "write")


def _written(path: str) -> Path:
    return Path(path).with_name("." + Path(path).name + ".written")


def load_performance(
    path: str, count: int, bypass: bool = False
) -> tuple[float, ...] | None:
    file = Path(path)
    root = file.parent.parent
    marker = root / _MARKER
    if bypass:
        _record(path, "performance_bypass", "launcher_population")
        return None
    if not marker.is_file():
        if not os.path.exists(path):
            return None
        data = file.read_text()
        if count == 1:
            return (float(data),)
        return tuple(float(item) for item in data.split())
    try:
        data = file.read_bytes()
        relative = file.relative_to(root).as_posix()
        entry = _imported_entries(marker).get(relative)
        imported = False
        if entry and not _written(path).exists():
            if digest(data) != entry["sha256"]:
                raise ValueError("imported performance digest mismatch")
            if digest(file.with_suffix(".py").read_bytes()) != entry["module_sha256"]:
                raise ValueError("performance source/candidate/input mismatch")
            imported = True
        values = _parse_performance(data, portable=imported)
        if len(values) != count:
            raise ValueError("performance arity mismatch")
        _record(path, "performance_accepted", imported=imported)
        return values
    except FileNotFoundError:
        _record(path, "performance_miss", "missing")
    except (OSError, ValueError, KeyError, TypeError) as error:
        _record(path, "performance_rejected", str(error))
    return None


def read_events(root: Path) -> list[dict[str, Any]]:
    events = []
    for path in root.iterdir():
        if path.name.startswith(".benchmark_events_") and path.suffix == ".jsonl":
            events.extend(json.loads(line) for line in path.read_bytes().splitlines())
    return sorted(events, key=lambda event: event["timestamp_ns"])
