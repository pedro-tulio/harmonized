"""DCD-file introspection helpers used for crash recovery / restart bookkeeping."""

import glob
import json
import os
import shutil
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

from MDAnalysis.coordinates.DCD import DCDReader

from pyadmd.io.checkpoints import latest_checkpoint, load_checkpoint_manifest, sync_directory


def _count_dcd_frames(dcd_path: str) -> int:
    """
    Return the number of frames stored in a DCD file by reading its binary
    header directly — no topology required, immune to atom-count mismatches.

    DCD CORD header layout (CHARMM / OpenMM convention, little-endian):
      bytes  0- 3 : block length (int32)  = 84
      bytes  4- 7 : magic string 'CORD'
      bytes  8-11 : NSET  — total number of frames (int32)

    Args:
        dcd_path (str): Path to the DCD trajectory file.

    Returns:
        int: Number of frames recorded in the DCD header, or 0 on any error.
    """
    try:
        with open(dcd_path, 'rb') as fh:
            fh.read(4)          # block length (84)
            magic = fh.read(4)  # 'CORD'
            if magic not in (b'CORD', b'VELD'):
                return 0
            n_frames = struct.unpack('<i', fh.read(4))[0]
        return max(0, n_frames)
    except Exception:
        return 0


def find_last_completed_cycle(rep_dir: str) -> int:
    """
    Find the last completed cycle in a replica directory.

    Managed runs use the latest published native/adaptive bundle. For old
    runs only, fall back to the correction JSON or the original DCD cadence.

    Args:
        rep_dir (str): Path to replica directory to scan.

    Returns:
        int: Highest completed cycle number, or 0 if none can be determined.
    """
    bundle = latest_checkpoint(rep_dir)
    if bundle is not None:
        return int(load_checkpoint_manifest(bundle)["cycle"])
    if (Path(rep_dir) / ".managed-trajectories").exists():
        return 0

    # Legacy correction state
    cs_path = os.path.join(rep_dir, "correction_state.json")
    if os.path.exists(cs_path):
        try:
            with open(cs_path) as fh:
                cs = json.load(fh)
            cycle = int(cs.get('cycle', 0))
            if cycle > 0:
                return cycle
        except Exception:
            pass

    # Secondary: count DCD frames by reading the binary header directly.
    dcd_files = glob.glob(f"{rep_dir}/rep*.dcd")
    if dcd_files:
        dcd_files.sort(key=os.path.getmtime, reverse=True)
        n_frames = _count_dcd_frames(dcd_files[0])
        if n_frames > 0:
            return n_frames   # 1 DCD frame per cycle (DCDReporter period = n_steps steps)

    return 0


class CommittedDCDPath(str):
    """DCD segment path carrying the number of frames sealed by a checkpoint."""

    def __new__(cls, path, frames):
        result = super().__new__(cls, path)
        result.frames = frames
        return result

    def __getnewargs__(self):
        return str(self), self.frames


def replica_dcd_segments(rep_dir, rep, kind="full"):
    """Return (path, valid frames, cycle interval) for the committed sequence."""
    bundle = latest_checkpoint(rep_dir)
    if bundle is not None:
        return [(Path(rep_dir) / segment["file"], segment["frames"], segment["interval_cycles"])
                for segment in load_checkpoint_manifest(bundle)["trajectories"]
                if segment["kind"] == kind]
    if kind != "full" or (Path(rep_dir) / ".managed-trajectories").exists():
        return []
    path = Path(rep_dir) / f"rep{rep}.dcd"
    return [(path, _count_dcd_frames(path), 1)] if path.is_file() else []


def replica_dcd_inputs(rep_dir, rep):
    """MDAnalysis chain inputs, omitting speculative frames past a checkpoint."""
    # Use an explicit reader class for each segment, including in a mixed chain.
    return [(CommittedDCDPath(path, frames), CommittedDCDReader)
            for path, frames, _ in replica_dcd_segments(rep_dir, rep) if frames]


class CommittedDCDReader(DCDReader):
    format = "PYADMD_COMMITTED_DCD"

    def __init__(self, filename, **kwargs):
        self._committed_frames = filename.frames
        super().__init__(filename, **kwargs)
        if super().n_frames < self._committed_frames:
            raise ValueError(f"{filename} has fewer frames than the checkpoint manifest")

    @property
    def n_frames(self):
        return self._committed_frames


def clean_dcd_prefix(path, frames):
    """Return the original OpenMM DCD or atomically publish a standalone prefix."""
    path = Path(path)
    with path.open("rb") as source:
        def read_int():
            data = source.read(4)
            if len(data) != 4:
                raise ValueError(f"Incomplete OpenMM DCD header: {path}")
            return struct.unpack("<i", data)[0]

        if read_int() != 84 or source.read(4) != b"CORD":
            raise ValueError(f"Unsupported OpenMM DCD header: {path}")
        count, first, stride, last = (read_int() for _ in range(4))
        source.seek(40)
        fixed = read_int()
        source.seek(48)
        periodic = read_int()
        source.seek(88)
        if fixed != 0 or read_int() != 84:
            raise ValueError(f"Unsupported fixed-atom or malformed OpenMM DCD: {path}")
        title_size = read_int()
        if title_size < 4 or (title_size - 4) % 80:
            raise ValueError(f"Invalid OpenMM DCD title record: {path}")
        source.seek(title_size, os.SEEK_CUR)
        if read_int() != title_size or read_int() != 4:
            raise ValueError(f"Invalid OpenMM DCD atom record: {path}")
        atoms = read_int()
        if atoms < 1 or read_int() != 4:
            raise ValueError(f"Invalid OpenMM DCD atom count: {path}")
        frame_size = 3 * (8 + 4 * atoms) + (56 if periodic else 0)
        end = source.tell() + frames * frame_size
        source.seek(0, os.SEEK_END)
        size = source.tell()
        if frames < 1 or size < end:
            raise ValueError(f"OpenMM DCD lacks its committed prefix: {path}")
        source.seek(end - 4)
        if read_int() != 4 * atoms:
            raise ValueError(f"OpenMM DCD has an incomplete committed frame: {path}")
        expected_last = first + (frames - 1) * stride
        if size == end and count == frames and last == expected_last:
            return path

        target_dir = path.parent / "validated-dcd"
        target_dir.mkdir(exist_ok=True)
        sync_directory(path.parent)
        target = target_dir / f"{path.stem}.frames-{frames}.dcd"
        temp = NamedTemporaryFile(dir=target_dir, prefix=".pending-", delete=False)
        try:
            with temp:
                source.seek(0)
                remaining = end
                while remaining:
                    chunk = source.read(min(remaining, shutil.COPY_BUFSIZE))
                    if not chunk:
                        raise ValueError(f"OpenMM DCD changed while copying: {path}")
                    temp.write(chunk)
                    remaining -= len(chunk)
                temp.seek(8)
                temp.write(struct.pack("<i", frames))
                temp.seek(20)
                temp.write(struct.pack("<i", expected_last))
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp.name, target)
            sync_directory(target_dir)
        finally:
            Path(temp.name).unlink(missing_ok=True)
        return target
