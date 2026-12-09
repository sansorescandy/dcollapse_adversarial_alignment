"""
Spectral Geometry Metrics and Diagnostic Taxonomy (Section 3, Algorithms 1–3).

Implements:
    - Algorithm 1: Effective Rank (erank) via eigenspectrum Shannon entropy [Roy & Vetterli, 2007]
    - Algorithm 2: Discriminative Ratio (DR) via Fisher scatter traces [Fisher, 1936]
    - Equation (6)–(7): Feature Flattening Index (FFI) harmonic mean
    - Algorithm 3 & Table 2: Four-class diagnostic taxonomy (FULL_FLATTENING,
      DIMENSIONAL_COLLAPSE, SEPARABILITY_LOSS, NONE) with threshold tau = 0.01
"""

from typing import Dict, Optional, Union
import numpy as np


def _to_numpy(arr: Union[np.ndarray, "torch.Tensor"]) -> np.ndarray:
    """Safely converts torch.Tensor or array-like inputs to float64 NumPy arrays."""
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy().astype(np.float64)
    return np.asarray(arr, dtype=np.float64)


def compute_effective_rank(Z: np.ndarray, eig_tol: float = 1e-10) -> float:
    """
    Algorithm 1: Computes the effective rank erank(Z) in [1, d].

    Args:
        Z: Representation matrix of shape (N, d).
        eig_tol: Threshold to discard numerical zero eigenvalues (default: 1e-10).

    Returns:
        Effective rank scalar in [1.0, d].
    """
    Z_np = _to_numpy(Z)
    if Z_np.ndim != 2:
        raise ValueError(f"Expected 2D matrix Z of shape (N, d), got shape {Z_np.shape}")

    n_samples, dim = Z_np.shape
    if n_samples <= 1:
        return 1.0

    # Step 1: Center columns
    z_mean = np.mean(Z_np, axis=0, keepdims=True)
    Z_c = Z_np - z_mean

    # Steps 2–8: Compute eigenvalues stably depending on N < d vs N >= d
    if n_samples < dim:
        _, s, _ = np.linalg.svd(Z_c / np.sqrt(n_samples), full_matrices=False)
        eigenvalues = s ** 2
    else:
        cov = (Z_c.T @ Z_c) / float(n_samples)
        eigenvalues = np.linalg.eigvalsh(cov)

    # Steps 9–11: Filter numerical zeros
    pos_eigs = eigenvalues[eigenvalues > eig_tol]
    if pos_eigs.size == 0:
        return 1.0

    # Steps 12–14: Shannon entropy of normalized spectrum
    p = pos_eigs / np.sum(pos_eigs)
    entropy = -np.sum(p * np.log(p))
    return float(np.exp(entropy))


def compute_discriminative_ratio(
    Z: np.ndarray,
    labels: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """
    Algorithm 2: Computes the Fisher-criterion Discriminative Ratio DR = tr(S_B) / (tr(S_W) + eps).

    Args:
        Z: Source representation matrix of shape (N_s, d).
        labels: Ground-truth integer class labels of shape (N_s,).
        eps: Numerical stability constant (default: 1e-8).

    Returns:
        Non-negative Discriminative Ratio scalar.
    """
    Z_np = _to_numpy(Z)
    y_np = _to_numpy(labels).astype(np.int64).ravel()

    if Z_np.shape[0] != y_np.shape[0]:
        raise ValueError(
            f"Sample count mismatch: Z has {Z_np.shape[0]} rows, labels has {y_np.shape[0]}."
        )

    n_samples = Z_np.shape[0]
    if n_samples == 0:
        return 0.0

    global_mean = np.mean(Z_np, axis=0)
    tr_w = 0.0
    tr_b = 0.0

    for cls in np.unique(y_np):
        Z_c = Z_np[y_np == cls]
        n_c = Z_c.shape[0]
        if n_c == 0:
            continue
        class_mean = np.mean(Z_c, axis=0)

        # Within-class scatter trace contribution: (1 / N_s) * ||Z_c - 1 mu_c^T||_F^2
        diff_w = Z_c - class_mean
        tr_w += np.sum(diff_w ** 2) / float(n_samples)

        # Between-class scatter trace contribution: (n_c / N_s) * ||mu_c - mu||_2^2
        diff_b = class_mean - global_mean
        tr_b += (float(n_c) / float(n_samples)) * np.sum(diff_b ** 2)

    return float(tr_b / (tr_w + eps))


def compute_ffi(
    Z: np.ndarray,
    labels: np.ndarray,
    d: Optional[int] = None,
    eps: float = 1e-8,
    eig_tol: float = 1e-10,
) -> Dict[str, float]:
    """
    Equations (6)–(7): Computes erank, DR, normalized components, and harmonic-mean FFI.

    Args:
        Z: Source representation matrix of shape (N_s, d).
        labels: Ground-truth source labels of shape (N_s,).
        d: Ambient bottleneck dimension (inferred from Z.shape[1] if None).
        eps: Numerical constant for DR.
        eig_tol: Eigenvalue tolerance for erank.

    Returns:
        Dictionary containing 'erank', 'dr', 'erank_norm', 'dr_norm', and 'ffi'.
    """
    Z_np = _to_numpy(Z)
    dim = int(d) if d is not None else int(Z_np.shape[1])

    erank = compute_effective_rank(Z_np, eig_tol=eig_tol)
    dr = compute_discriminative_ratio(Z_np, labels, eps=eps)

    erank_norm = erank / float(dim)
    dr_norm = dr / (1.0 + dr)

    denom = erank_norm + dr_norm
    ffi = (2.0 * erank_norm * dr_norm / denom) if denom > 0.0 else 0.0

    return {
        "erank": float(erank),
        "dr": float(dr),
        "erank_norm": float(erank_norm),
        "dr_norm": float(dr_norm),
        "ffi": float(ffi),
    }


def diagnose_feature_flattening(
    Z0_src: np.ndarray,
    Z0_tgt: Optional[np.ndarray],
    Z_star_src: np.ndarray,
    Z_star_tgt: Optional[np.ndarray],
    y_src: np.ndarray,
    tau: float = 0.01,
) -> Dict[str, Union[bool, str, float]]:
    """
    Algorithm 3 & Table 2: Formal diagnosis of adversarial feature flattening.

    Evaluates signed deltas (adapted theta* minus Source-Only baseline theta_0):
        Delta_FFI       = FFI_* - FFI_0
        Delta_erank_bar = erank_bar_* - erank_bar_0
        Delta_DR_tilde  = DR_tilde_* - DR_tilde_0

    Taxonomy (Table 2):
        - FULL_FLATTENING      : Delta_erank_bar < -tau and Delta_DR_tilde < -tau
        - DIMENSIONAL_COLLAPSE : Delta_erank_bar < -tau and Delta_DR_tilde >= -tau
        - SEPARABILITY_LOSS    : Delta_erank_bar >= -tau and Delta_DR_tilde < -tau
        - NONE                 : Delta_erank_bar >= -tau and Delta_DR_tilde >= -tau

    Args:
        Z0_src: Source-Only baseline features on source domain (N_s, d).
        Z0_tgt: Source-Only baseline features on target domain (N_t, d) for centroid gap.
        Z_star_src: Adapted model features on source domain (N_s, d).
        Z_star_tgt: Adapted model features on target domain (N_t, d) for centroid gap.
        y_src: Source ground-truth labels (N_s,).
        tau: Relative degradation threshold (default: 0.01).

    Returns:
        Dictionary with detection flag, root-cause class, signed deltas, and centroid gaps.
    """
    Z0_s = _to_numpy(Z0_src)
    Zs_s = _to_numpy(Z_star_src)
    dim = Z0_s.shape[1]

    r0 = compute_ffi(Z0_s, y_src, d=dim)
    r_star = compute_ffi(Zs_s, y_src, d=dim)

    delta_ffi = r_star["ffi"] - r0["ffi"]
    delta_erank_norm = r_star["erank_norm"] - r0["erank_norm"]
    delta_dr_norm = r_star["dr_norm"] - r0["dr_norm"]

    if delta_erank_norm < -tau and delta_dr_norm < -tau:
        cause = "FULL_FLATTENING"
    elif delta_erank_norm < -tau:
        cause = "DIMENSIONAL_COLLAPSE"
    elif delta_dr_norm < -tau:
        cause = "SEPARABILITY_LOSS"
    else:
        cause = "NONE"

    # Centroid-based domain discrepancy proxy d_hat(f_theta) = ||z_bar^s - z_bar^t||_2
    if Z0_tgt is not None and Z_star_tgt is not None:
        Z0_t = _to_numpy(Z0_tgt)
        Zs_t = _to_numpy(Z_star_tgt)
        delta_0 = float(np.linalg.norm(np.mean(Z0_s, axis=0) - np.mean(Z0_t, axis=0)))
        delta_star = float(np.linalg.norm(np.mean(Zs_s, axis=0) - np.mean(Zs_t, axis=0)))
        detected = bool((delta_star < delta_0) and (cause != "NONE"))
    else:
        delta_0 = float("nan")
        delta_star = float("nan")
        detected = bool(cause != "NONE")

    return {
        "detected": detected,
        "cause": cause,
        "delta_ffi": float(delta_ffi),
        "delta_erank_norm": float(delta_erank_norm),
        "delta_dr_norm": float(delta_dr_norm),
        "delta_0": delta_0,
        "delta_star": delta_star,
        "src_ffi_0": r0["ffi"],
        "src_ffi_star": r_star["ffi"],
        "src_erank_0": r0["erank"],
        "src_erank_star": r_star["erank"],
        "src_dr_0": r0["dr"],
        "src_dr_star": r_star["dr"],
    }
