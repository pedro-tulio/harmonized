"""Publish native and adaptive state together at a control-cycle boundary."""

from contextlib import chdir
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
from tempfile import NamedTemporaryFile, mkdtemp


_CYCLE_PATTERN = "cycle-" + "[0-9]" * 12


def file_digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def latest_checkpoint(rep_dir):
    root = Path(rep_dir) / "checkpoints"
    return max(root.glob(_CYCLE_PATTERN), default=None)


def load_checkpoint_manifest(directory):
    with (directory / "manifest.json").open() as stream:
        return json.load(stream)


def publish_checkpoint(loop, metadata, save_state, retain):
    root = Path("checkpoints").resolve()
    root.mkdir(exist_ok=True)
    sync_directory(root.parent)
    staging = Path(mkdtemp(prefix=".pending-", dir=root))
    try:
        with chdir(staging):
            save_state()
            hashes = {}
            for path in Path(".").iterdir():
                hashes[path.name] = file_digest(path)
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
            with open("manifest.json", "w") as stream:
                json.dump({**metadata, "schema": 1, "cycle": loop, "sha256": hashes},
                          stream, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
        sync_directory(staging)
        staging.rename(root / f"cycle-{loop:012d}")
        sync_directory(root)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    for old in sorted(root.glob(_CYCLE_PATTERN), reverse=True)[retain:]:
        shutil.rmtree(old)


def verify_checkpoint(directory):
    manifest = load_checkpoint_manifest(directory)
    if manifest["schema"] != 1 or set(manifest["sha256"]) != {
        path.name for path in directory.iterdir() if path.name != "manifest.json"
    }:
        raise ValueError("Incomplete or unsupported pyAdMD checkpoint bundle")
    for name, expected in manifest["sha256"].items():
        if file_digest(directory / name) != expected:
            raise ValueError(f"Checkpoint integrity check failed for {name}")
    return manifest


def journal_offsets(journals):
    """Flush append-only replica journals and record the committed byte lengths."""
    offsets = {}
    for name in journals:
        path = Path(name)
        if path.exists():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
                offsets[name] = os.fstat(stream.fileno()).st_size
    return offsets


def restore_journals(journals, offsets):
    """Discard uncommitted suffixes before any append-mode reporter is opened.

    For older checkpoints, journal specifications provide the saved cycle (or
    step), its column index, and whether the data is comma-separated.
    """
    for name, (boundary, column, comma_separated) in journals.items():
        path = Path(name)
        if offsets is None:
            if not path.exists():
                continue
            with path.open("rb") as stream:
                length = 0
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    if length or line.lstrip()[:1].isdigit():
                        try:
                            fields = (next(csv.reader([line.decode()])) if comma_separated
                                      else line.split())
                            if int(fields[column]) > boundary:
                                break
                        except (IndexError, ValueError):
                            break
                    length += len(line)
        else:
            length = offsets.get(name, 0)
            if not path.exists() and not length:
                continue
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if type(length) is not int or not 0 <= length <= info.st_size:
                raise ValueError(f"Invalid committed journal length for {path}: {length}")
            if length == 0:
                path.unlink()
                sync_directory(path.parent)
                continue
            if length == info.st_size:
                continue
            # Publish a complete prefix atomically so an interrupted repair
            # can be retried from the same checkpoint.
            with NamedTemporaryFile(dir=path.parent, delete=False) as target:
                temporary = Path(target.name)
                try:
                    remaining = length
                    while remaining:
                        chunk = stream.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            raise ValueError(f"Journal changed during restore: {path}")
                        target.write(chunk)
                        remaining -= len(chunk)
                    os.fchmod(target.fileno(), stat.S_IMODE(info.st_mode))
                    target.flush()
                    os.fsync(target.fileno())
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
            sync_directory(path.parent)
