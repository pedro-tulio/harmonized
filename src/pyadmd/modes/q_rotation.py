"""Event-driven tracking of an excitation direction in the MD axes."""

from dataclasses import dataclass, field

import numpy as np

from pyadmd.modes.subspace import kabsch_rotation


DEFAULT_Q_ROTATION_THRESHOLD = 5.


def validate_q_rotation_options(args) -> float | None:
    """Resolve the active threshold from either CLI or saved parameters."""
    threshold = getattr(args, "q_rotation_threshold", None)
    # The opt-in prototype stored zero even when the user supplied no flag.
    if threshold == 0. and not hasattr(args, "no_q_rotation_tracking"):
        threshold = None
    adaptive = (
        getattr(args, "recalc", False)
        and getattr(args, "recalc_method", "random") == "harmonized"
        and not getattr(args, "fixed", False)
    )
    rigid = (getattr(args, "rigid_q_only", False)
             and getattr(args, "fixed", False) and not getattr(args, "recalc", False))
    supported = (
        (adaptive or rigid) and not getattr(args, "no_correc", False)
        and str(getattr(args, "model", "")).upper() in ("CA", "HEAVY")
    )
    if getattr(args, "no_q_rotation_tracking", False):
        if threshold is not None:
            raise ValueError("--q-rotation-threshold conflicts with --no-q-rotation-tracking")
        return None
    if threshold is not None:
        if not supported:
            raise ValueError("--q-rotation-threshold requires adaptive harmonized ENM recalculation or explicit rigid Q tracking")
        if not np.isfinite(threshold) or not 0. < threshold < 180.:
            raise ValueError(
                "--q-rotation-threshold must be in (0, 180) degrees; "
                "use --no-q-rotation-tracking to disable tracking"
            )
        return float(threshold)
    return DEFAULT_Q_ROTATION_THRESHOLD if supported else None


@dataclass
class QRotationTracker:
    """Fixed anchor geometry and signed direction for the current excitation."""

    reference_ang: np.ndarray
    q_reference: np.ndarray
    applied: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self):
        # A reference must determine a unique rotation before any motion.
        kabsch_rotation(self.reference_ang, self.reference_ang)

    @classmethod
    def from_frame(cls, anchors_ang: np.ndarray, q_md: np.ndarray) -> "QRotationTracker":
        centered = anchors_ang - anchors_ang.mean(axis=0)
        return cls(centered, q_md.copy())

    def measure(self, anchors_ang: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Return reference-to-MD rotation, angle since last update, and RMSD in Å."""
        current = kabsch_rotation(anchors_ang, self.reference_ang).T
        relative = self.applied.T @ current
        antisymmetric = relative - relative.T
        sine = np.linalg.norm(antisymmetric[[2, 0, 1], [1, 2, 0]])
        angle = float(np.degrees(np.arctan2(sine, np.trace(relative) - 1.)))
        residual = (anchors_ang - anchors_ang.mean(axis=0)) @ current.T - self.reference_ang
        rmsd = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        return current, angle, rmsd
