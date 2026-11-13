"""Normal-mode subspace harmonization and transport of the excitation direction."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import numpy as np


@dataclass
class SubspaceResult:
    """
    Container for the outputs of ``harmonize_and_transport``.

    Attributes:
        q_new (np.ndarray): Final excitation direction Q_final, shape
            (n_atoms, 3), unit norm.
        harmonized_modes (np.ndarray): Harmonized m-dimensional basis V_harm,
            shape (m, n_atoms, 3), orthonormal. Expressed in the frame of the
            old coordinates (``old_coords``), i.e. after the Kabsch rotation
            of the new modes.
        singular_values (np.ndarray): Singular values of the overlap matrix
            U^T V, shape (m,), clipped to [0, 1] and sorted in descending
            order. They are the cosines of the principal angles.
        principal_angles_deg (np.ndarray): Principal angles between the old
            active subspace and the matched subspace, shape (m,), in degrees.
        omega (float): Global overlap indicator, the mean of the squared
            singular values.
        rotation (np.ndarray): Kabsch rotation matrix R, shape (3, 3), that
            superposes the new coordinates onto the old ones (applied as
            ``new_modes @ R``).
        matching_coefficients (np.ndarray): Coefficients of the M search modes
            in each of the m matched directions (the block R_m of the right
            singular vectors), shape (M, m).
    """
    q_new: np.ndarray
    harmonized_modes: np.ndarray
    singular_values: np.ndarray
    principal_angles_deg: np.ndarray
    omega: float
    rotation: np.ndarray
    matching_coefficients: np.ndarray


def _orthonormal_columns(modes: np.ndarray) -> np.ndarray:
    """
    Return an orthonormal column basis spanning a set of mode vectors.

    Each mode is flattened (atom-major: x, y, z per atom) into a column and
    the columns are orthonormalized by reduced QR decomposition.

    Args:
        modes (np.ndarray): Mode vectors, shape (k, n_atoms, 3).

    Returns:
        np.ndarray: Orthonormal basis, shape (3 * n_atoms, k), spanning the
            same subspace as ``modes``.

    Raises:
        ValueError: If ``modes`` does not have shape (k, n_atoms, 3).
    """
    modes = np.asarray(modes, dtype=float)
    if modes.ndim != 3 or modes.shape[2] != 3:
        raise ValueError("modes must have shape (k, n_atoms, 3)")
    a = modes.reshape(modes.shape[0], -1).T
    q, _ = np.linalg.qr(a, mode="reduced")
    return q


def kabsch_rotation(mobile: np.ndarray,
                    reference: np.ndarray,
                    weights: np.ndarray | None = None) -> np.ndarray:
    """
    Compute the weighted Kabsch rotation superposing a structure onto a reference.

    Both structures are centered on their weighted centers; the optimal
    proper rotation is obtained from the SVD of their weighted covariance
    matrix. Rotation only: the translation is not returned.

    Args:
        mobile (np.ndarray): Mobile coordinates, shape (n_atoms, 3).
        reference (np.ndarray): Reference coordinates, shape (n_atoms, 3).
        weights (np.ndarray, optional): Per-atom weights (e.g. atomic masses),
            shape (n_atoms,), non-negative with a positive sum. Defaults to
            uniform weights.

    Returns:
        np.ndarray: Rotation matrix R, shape (3, 3), with determinant +1, such
            that ``(mobile - com_mobile) @ R`` best matches
            ``reference - com_reference``. The same R rotates any vector
            attached to the mobile structure (e.g. normal mode vectors) into
            the reference frame.

    Raises:
        ValueError: If the coordinate arrays differ in shape or are not
            (n_atoms, 3), or if ``weights`` has a wrong length, negative
            entries, or a non-positive sum.
    """
    mobile = np.asarray(mobile, dtype=float)
    reference = np.asarray(reference, dtype=float)

    if mobile.shape != reference.shape or mobile.ndim != 2 or mobile.shape[1] != 3:
        raise ValueError("mobile/reference must both have shape (n_atoms, 3)")

    if weights is None:
        weights = np.ones(mobile.shape[0], dtype=float)

    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or len(weights) != mobile.shape[0]:
        raise ValueError("weights must contain one value per selected atom")
    if np.any(weights < 0.0) or weights.sum() <= 0.0:
        raise ValueError("weights must be non-negative and have a positive sum")

    weights = weights / weights.sum()

    cm = np.sum(mobile * weights[:, None], axis=0)
    cr = np.sum(reference * weights[:, None], axis=0)

    x = mobile - cm
    y = reference - cr

    cov = (x * weights[:, None]).T @ y
    u, _, vt = np.linalg.svd(cov)

    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt

    return r


def harmonize_and_transport(old_modes: np.ndarray,
                            new_modes: np.ndarray,
                            q_old: np.ndarray,
                            old_coords: np.ndarray,
                            new_coords: np.ndarray,
                            masses: np.ndarray | None = None,
                            alpha: float = 1.0) -> SubspaceResult:
    """
    Track an old active subspace inside a new search subspace and transport Q.

    ``old_modes`` defines the active subspace U_m (dimension m) and
    ``new_modes`` the new ENM search subspace V_M (dimension M >= m), both in
    the same mass-weighted coordinate space and on the same atoms. The method:

      1. Superposes the new structure onto the old one (mass-weighted Kabsch)
         and rotates the new modes into the old frame.
      2. Orthonormalizes both bases by QR and forms the m x M overlap matrix
         S = U^T V, decomposed by thin SVD (S = L Sigma R^T). The singular
         values are the cosines of the principal angles.
      3. Selects the best m-dimensional part of V_M, V_match = V R_m, and
         orients it by Procrustes harmonization, V_harm = V_match L^T. The
         selected subspace is unchanged: span(V_harm) = span(V_match).
      4. Projects Q onto span(V_harm) and renormalizes (Q_harm), choosing the
         sign for continuity with Q.
      5. Mixes, Q_final = norm[(1 - alpha) Q + alpha Q_harm].

    Args:
        old_modes (np.ndarray): Old active subspace U_m, shape (m, n_atoms, 3).
        new_modes (np.ndarray): New search subspace V_M, shape
            (M, n_atoms, 3), with the same atoms and atom order as
            ``old_modes``.
        q_old (np.ndarray): Current excitation direction to transport (the
            corrected direction Q_corr), shape (n_atoms, 3). Normalized
            internally.
        old_coords (np.ndarray): Structure the old modes refer to, shape
            (n_atoms, 3), in Å.
        new_coords (np.ndarray): Structure the new modes were computed on,
            shape (n_atoms, 3), in Å.
        masses (np.ndarray, optional): Per-atom masses used to weight the
            Kabsch superposition, shape (n_atoms,), in amu. Defaults to
            uniform weights.
        alpha (float): Mixing factor in [0, 1]. 0 keeps Q, 1 uses entirely the
            transported direction Q_harm. Default: 1.0.

    Returns:
        SubspaceResult: Final direction, harmonized basis and diagnostics
            (singular values, principal angles, Omega, rotation, matching
            coefficients). See ``SubspaceResult``.

    Raises:
        ValueError: If the arrays have inconsistent shapes or atoms, if
            M < m, if ``alpha`` is outside [0, 1], or if ``q_old`` has zero
            norm.
        RuntimeError: If the projection of Q onto the harmonized subspace is
            numerically zero (insufficient overlap with the search subspace).

    Note:
        The harmonized basis is returned in the frame of ``old_coords``, not
        in the frame of ``new_coords``. The projection of Q can reduce its
        norm when part of Q lies outside the harmonized subspace; Q_harm is
        renormalized, so with ``alpha=1`` that component is discarded.
    """
    old_modes = np.asarray(old_modes, dtype=float)
    new_modes = np.asarray(new_modes, dtype=float)
    q_old = np.asarray(q_old, dtype=float)
    old_coords = np.asarray(old_coords, dtype=float)
    new_coords = np.asarray(new_coords, dtype=float)

    if old_modes.ndim != 3 or old_modes.shape[-1] != 3:
        raise ValueError("old_modes must have shape (m, n_atoms, 3)")
    if new_modes.ndim != 3 or new_modes.shape[-1] != 3:
        raise ValueError("new_modes must have shape (M, n_atoms, 3)")
    if old_modes.shape[1:] != new_modes.shape[1:]:
        raise ValueError(
            "old_modes and new_modes must contain the same atoms in the same order"
        )

    m = old_modes.shape[0]
    M = new_modes.shape[0]

    if M < m:
        raise ValueError(f"search subspace must satisfy M >= m; got M={M}, m={m}")
    if q_old.shape != old_modes.shape[1:]:
        raise ValueError("q_old must have shape (n_atoms, 3)")
    if old_coords.shape != q_old.shape or new_coords.shape != q_old.shape:
        raise ValueError("old_coords/new_coords must have shape (n_atoms, 3)")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    r = kabsch_rotation(new_coords, old_coords, masses)
    new_modes_rot = new_modes @ r

    u = _orthonormal_columns(old_modes)   # (3N, m)
    v = _orthonormal_columns(new_modes_rot)  # (3N, M)

    s = u.T @ v                           # (m, M)

    l, sigma, rt = np.linalg.svd(s, full_matrices=False)
    r_m = rt.T                            # (M, m)

    v_match = v @ r_m                     # (3N, m)
    v_harm = v_match @ l.T                # (3N, m)

    q0 = q_old.reshape(-1)
    q0_norm = np.linalg.norm(q0)
    if q0_norm < 1e-14:
        raise ValueError("q_old has zero norm")
    q0 /= q0_norm

    q_transport = v_harm @ (v_harm.T @ q0)
    nt = np.linalg.norm(q_transport)
    if nt < 1e-12:
        raise RuntimeError(
            "transported Q is nearly zero: search subspace has insufficient overlap"
        )
    q_transport /= nt

    if np.dot(q_transport, q0) < 0.0:
        q_transport *= -1.0

    q_mix = (1.0 - alpha) * q0 + alpha * q_transport
    nq = np.linalg.norm(q_mix)
    if nq < 1e-12:
        q_mix = q_transport
        nq = 1.0

    q_new = (q_mix / nq).reshape(q_old.shape)

    sigma_clip = np.clip(sigma, 0.0, 1.0)
    angles = np.degrees(np.arccos(sigma_clip))
    omega = float(np.mean(sigma_clip ** 2))

    modes_harm = v_harm.T.reshape((m,) + old_modes.shape[1:])

    return SubspaceResult(
        q_new=q_new,
        harmonized_modes=modes_harm,
        singular_values=sigma_clip,
        principal_angles_deg=angles,
        omega=omega,
        rotation=r,
        matching_coefficients=r_m.copy(),
    )


# Optional beta diversification, integrated with alpha harmonization.
@dataclass
class DiversityResult:
    """Beta-path diagnostics. ``transport`` Q and basis use the current frame.

    This frame convention differs from the standalone historical transport;
    its principal angles, overlap and alignment rotation retain their meanings.
    """
    transport: SubspaceResult
    reservoir_modes: np.ndarray
    excluded: np.ndarray
    selected: np.ndarray
    coefficients: np.ndarray
    projections: np.ndarray
    transverse: np.ndarray
    stiffness: np.ndarray
    scores: np.ndarray
    overlap_active: np.ndarray
    reservoir_coefficients: np.ndarray
    reservoir_singular_values: np.ndarray
    mixture_stiffness: float
    mixture_cross_term: float
    cosine_continuity: float
    deviation_deg: float
    modal_coefficients: np.ndarray
    modal_participation: float
    collectivity: float


def validate_diversity(alpha: float, beta: float, active: list[int],
                       search: list[int], beta_count: int = 3) -> None:
    """Fail early for invalid optional configurations, including saved runs."""
    if not np.isfinite(beta) or beta < 0:
        raise ValueError("--subspace-beta must be finite and non-negative")
    if isinstance(beta_count, bool) or not isinstance(beta_count, Integral) or beta_count < 1:
        raise ValueError("--subspace-beta-count must be a positive integer")
    if beta == 0:
        return
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("--subspace-alpha must be finite and between 0 and 1")
    if not active or len(set(active)) != len(active):
        raise ValueError("diversification requires a nonempty list of distinct active modes")
    if len(set(search)) != len(search):
        raise ValueError("diversification requires distinct search modes")
    required = len(active) + beta_count
    if len(search) < required:
        raise ValueError(f"diversification requires at least {required} search modes "
                         f"({len(active)} active + {beta_count} beta); got {len(search)}. "
                         "Expand --subspace-search-modes or reduce -nm or --subspace-beta-count.")
    if not set(active).issubset(search) or min(search) < 7:
        raise ValueError("search modes must contain the active modes and exclude modes 1-6")


def _basis(modes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(modes, dtype=float)
    if a.ndim != 3 or a.shape[2] != 3 or not np.isfinite(a).all():
        raise ValueError("basis must be finite with shape (k, n_atoms, 3)")
    a = a.reshape(a.shape[0], -1).T
    if a.shape[1] > a.shape[0] or np.linalg.matrix_rank(a) != a.shape[1]:
        raise ValueError("basis must have full column rank")
    return np.linalg.qr(a, mode="reduced")


def _rank(values: np.ndarray, candidates: np.ndarray, count: int) -> np.ndarray:
    # Relative 1e-12 ties retain the persistent reservoir order, not SVD signs.
    scale = max(float(np.max(np.abs(values[candidates]))), 1e-300)
    rounded = np.round(values[candidates] / scale, 12)
    return candidates[np.lexsort((candidates, -rounded))[:count]]


def harmonize_with_diversity(old_modes: np.ndarray, new_modes: np.ndarray,
                            q_current: np.ndarray, old_coords: np.ndarray,
                            new_coords: np.ndarray, masses: np.ndarray,
                            alpha: float, beta: float,
                            old_reservoir: np.ndarray,
                            modal_stiffness: np.ndarray,
                            beta_count: int = 3) -> DiversityResult:
    """Add beta_count soft transverse directions to the alpha direction.

    A separate full reservoir is transported by square Procrustes. The m
    directions with the largest overlap with the m-dimensional active alpha
    subspace are excluded. The beta_count largest remaining scores
    are combined with equal absolute coefficients; signs give nonnegative
    projection on Qc. Near-zero projections retain the transported sign.

    ``modal_stiffness`` is E.T @ D @ E for the actual new input basis E,
    not a diagonal approximation after QR. Returned bases and Q are rotated
    back into the current MD frame. beta=0 must use the legacy function
    directly (the runner does so) and needs no reservoir or spectrum.
    """
    m, n, _ = np.shape(old_modes)
    M = len(new_modes)
    validate_diversity(alpha, beta, list(range(7, 7 + m)),
                       list(range(7, 7 + M)), beta_count)
    if beta == 0:
        raise ValueError("beta=0 uses harmonize_and_transport directly")
    if np.shape(old_reservoir) != np.shape(new_modes):
        raise ValueError("old and new reservoirs must have identical dimensions")
    if np.shape(q_current) != (n, 3) or not np.isfinite(q_current).all():
        raise ValueError("Q must be finite with shape (n_atoms, 3)")
    masses = np.asarray(masses, dtype=float)
    if masses.shape != (n,) or not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("masses must be finite and positive, one per atom")
    _basis(old_modes)
    q = np.asarray(q_current, dtype=float).copy()
    norm = np.linalg.norm(q)
    if norm < 1e-14:
        raise ValueError("Q has zero norm")
    r = kabsch_rotation(new_coords, old_coords, masses)
    q_old = (q / norm) @ r
    active = harmonize_and_transport(old_modes, new_modes, q_old.copy(),
                                    old_coords, new_coords, masses, alpha)
    qc = active.q_new.ravel()
    v, triangular = _basis(np.asarray(new_modes) @ r)
    a, _ = _basis(old_reservoir)
    left, sigma, right_t = np.linalg.svd(a.T @ v, full_matrices=False)
    orientation = right_t.T @ left.T
    w = v @ orientation
    # E C = W, including the full QR transformation of the new eigenbasis.
    c = np.linalg.solve(triangular, orientation)
    K = np.asarray(modal_stiffness, dtype=float)
    if K.shape != (M, M) or not np.isfinite(K).all():
        raise ValueError("modal stiffness must be a finite M by M matrix")
    if not np.allclose(K, K.T, atol=1e-12, rtol=1e-10):
        raise ValueError("modal stiffness must be symmetric")
    # Reject rigid/unstable/nearly-null internal modes before inverse weighting.
    eigenvalues = np.linalg.eigvalsh(K)
    if eigenvalues[-1] <= 0 or eigenvalues[0] <= 1e-8 * eigenvalues[-1]:
        raise ValueError("reservoir contains unstable or near-zero stiffness (relative threshold 1e-8)")
    g = c.T @ K @ c
    stiffness = np.diag(g).copy()
    reference = float(eigenvalues[0])
    projection = w.T @ qc
    transverse = np.sqrt(np.maximum(0, 1 - np.clip(projection, -1, 1) ** 2))
    scores = transverse * np.sqrt(reference / stiffness)
    h = active.harmonized_modes.reshape(m, -1).T
    overlap = np.sum((h.T @ w) ** 2, axis=0)
    all_ix = np.arange(M)
    excluded = _rank(overlap, all_ix, m)
    candidates = np.setdiff1d(all_ix, excluded)
    selected = _rank(scores, candidates, beta_count)
    if np.any(scores[selected] <= 1e-12):
        raise ValueError(f"fewer than {beta_count} meaningful transverse candidates: "
                         f"found {np.count_nonzero(scores[candidates] > 1e-12)} after excluding "
                         f"{m} active-associated directions from {M} reservoir modes. "
                         "Use a larger reservoir or fewer beta directions in a fresh run.")
    b = np.ones(beta_count) / np.sqrt(beta_count)
    b[projection[selected] < -1e-12] *= -1
    S = w[:, selected] @ b  # Whole vectors, never a normalized residual.
    if not np.isclose(np.linalg.norm(S), 1, atol=1e-10):
        raise RuntimeError("reservoir lost orthonormality")
    raw = qc + beta * S if beta <= 1 else qc / beta + S
    q_new_old = raw / np.linalg.norm(raw)
    cosine = float(np.clip(q_new_old @ qc, -1, 1))
    if cosine <= 0:
        raise RuntimeError("diversification reversed the continuity direction")
    small_g = g[np.ix_(selected, selected)]
    mixture_stiffness = float(b @ small_g @ b)
    diagonal_part = float(np.sum(b ** 2 * np.diag(small_g)))
    q_new = q_new_old.reshape(n, 3) @ r.T
    active.q_new = q_new
    active.harmonized_modes = active.harmonized_modes @ r.T
    modal_coefficients = np.linalg.solve(triangular, v.T @ q_new_old)
    power = modal_coefficients ** 2
    participation = float(power.sum() ** 2 / np.sum(power ** 2)) if power.sum() else 0.0
    # Atomic collectivity in displacement coordinates (remove sqrt(m)).
    displacement = q_new / np.sqrt(np.asarray(masses))[:, None]
    atom_power = np.sum(displacement ** 2, axis=1)
    atom_power /= atom_power.sum()
    positive = atom_power > 0
    collectivity = float(np.exp(-np.sum(atom_power[positive] * np.log(atom_power[positive]))) / n)
    return DiversityResult(
        active, w.T.reshape(M, n, 3) @ r.T, excluded, selected, b,
        projection, transverse, stiffness, scores, overlap, c,
        np.clip(sigma, 0, 1), mixture_stiffness,
        mixture_stiffness - diagonal_part, cosine,
        float(np.degrees(np.arccos(cosine))), modal_coefficients,
        participation, collectivity,
    )
