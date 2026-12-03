"""Physical labels and excitation eligibility for ordered ENM spectra."""

import numpy as np


MODE_NUMBERING = "physical_one_based_full_spectrum_v1"
GLOBAL_MODE_COUNT = 6
# Native OpenMM ENM eigenvalues are in ps⁻².
ANGULAR_PS_TO_WAVENUMBER = 1.0 / (2 * np.pi * 0.0299792458)


def zero_eigenvalue_tolerance(eigenvalues: np.ndarray) -> float:
    # The native Hessian adds a 1e-8 diagonal before mass weighting.
    # The absolute floor covers that shift for ENM particle masses >= 1 Da.
    return max(1e-8, 1e-10 * float(np.max(np.abs(eigenvalues), initial=0.0)))


def excitation_mask(eigenvalues: np.ndarray) -> np.ndarray:
    """Flag stable internal modes while retaining every spectral column."""
    eligible = eigenvalues > zero_eigenvalue_tolerance(eigenvalues)
    eligible[:GLOBAL_MODE_COUNT] = False
    return eligible


def excitation_columns(numbers: list[int], eigenvalues: np.ndarray) -> np.ndarray:
    """Resolve physical labels to columns and reject unavailable or unusable modes."""
    labels = np.asarray(numbers, dtype=int)
    if np.any(labels < 1) or np.any(labels > len(eigenvalues)):
        raise ValueError(f"Physical mode numbers must be in 1..{len(eigenvalues)}; got {labels.tolist()}")
    columns = labels - 1
    invalid = ~excitation_mask(eigenvalues)[columns]
    if invalid.any():
        raise ValueError(
            "Modes unavailable for excitation (global, unstable, or near zero): "
            + ", ".join(f"{k} (eigenvalue {value:.8g})"
                        for k, value in zip(labels[invalid], eigenvalues[columns[invalid]]))
        )
    return columns
