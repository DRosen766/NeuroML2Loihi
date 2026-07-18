"""PyTorch-based spike train distance metrics.

Provides GPU-compatible implementations of:
- Victor-Purpura (VP) distance  -- standard two-operand DP recurrence
- Van Rossum (VR) distance       -- analytic exp-kernel formula

All functions accept spike train data as plain NumPy arrays (one array of
spike times in seconds per neuron) and return plain NumPy arrays, so no
neo or quantities dependencies are required in the hot path.

Device selection
----------------
Pass a :class:`torch.device` (``"cpu"``, ``"cuda"``, ``"mps"``) to any
public function.  Falls back to CPU automatically when the requested device
is unavailable.  No worker processes, thread pools or external parallelism
is used -- only in-process PyTorch tensor operations.

Mathematical definitions
------------------------
Victor-Purpura (VP) distance
    The minimum cost of converting spike train *A* into spike train *B*
    using:
    * insert / delete a spike -- cost 1
    * shift a spike by ``dt`` -- cost ``q * dt``  (q in Hz)

    Implemented via the standard (i, j) DP table, iterated over
    anti-diagonals so all *reference-train* dimensions are processed in one
    batched tensor operation per diagonal step.

Van Rossum (VR) distance
    D_VR(A, B) = sqrt(K(A,A) + K(B,B) - 2*K(A,B))

    where  K(X, Y) = sum_{p in X, q in Y}  exp(-abs(t_p - t_q) / tau)

    This matches the Elephant normalisation: D_VR = 1 when comparing an
    empty train against a single-spike train.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Type alias: each element is a 1-D float64 array of sorted spike times in
# seconds.  Empty trains are represented by zero-length arrays.
SpikeTrainList = list[np.ndarray]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def get_dtype(device: torch.device) -> torch.dtype:
    """Return the compute dtype for a device (float32 on MPS, else float64)."""
    return torch.float64 if device != torch.device("mps") else torch.float32


def _resolve_device(device: torch.device | None) -> torch.device:
    """Return a usable device, falling back to CPU if needed."""
    if device is None:
        logger.warning(
            "No device specified; defaulting to CPU. "
            "Spike comparison may be slow on CPU for large networks."
        )
        return torch.device("cpu")

    if device.type == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available; falling back to CPU.")
        return torch.device("cpu")
    if device.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        logger.warning("MPS requested but not available; falling back to CPU.")
        return torch.device("cpu")
    logger.info(f"Using device: {device}")
    return device


def _trains_to_padded(
    trains: SpikeTrainList,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert spike time arrays to a padded float tensor + mask + lengths.

    Args:
        trains: List of N 1-D float arrays of spike times in seconds.
        device: Target torch device.

    Returns:
        padded: (N, max_spikes) float tensor of spike times in seconds.
                Padding positions contain 0.0.
        mask:   (N, max_spikes) bool tensor, True for valid (non-padded) spikes.
        lens:   (N,) int64 tensor of actual spike counts.
    """
    N = len(trains)
    raw_lens = [len(t) for t in trains]
    max_len = max(raw_lens) if raw_lens and max(raw_lens) > 0 else 0

    # Always allocate at least 1 column so tensor shapes are valid even when
    # every train is empty.
    cols = max(max_len, 1)
    padded = torch.zeros((N, cols), dtype=get_dtype(device), device=device)
    mask = torch.zeros((N, cols), dtype=torch.bool, device=device)
    lens = torch.tensor(raw_lens, dtype=torch.int64, device=device)

    for k, train in enumerate(trains):
        n = raw_lens[k]
        if n > 0:
            times = torch.as_tensor(
                np.asarray(train, dtype=np.float32),
                device=device,
            )
            padded[k, :n] = times
            mask[k, :n] = True

    return padded, mask, lens


# ---------------------------------------------------------------------------
# Victor-Purpura distance
# ---------------------------------------------------------------------------


def vp_distance_matrix(
    trains_a: SpikeTrainList,
    trains_b: SpikeTrainList,
    cost: float,
    device: torch.device | None = None,
) -> np.ndarray:
    """Compute the Victor-Purpura cross-distance matrix using PyTorch.

    For each pair ``(k, l)`` computes the VP distance between
    ``trains_a[k]`` and ``trains_b[l]`` using the standard DP recurrence,
    batched over all reference trains simultaneously.

    The inner DP iterates over anti-diagonals (``d = i + j = const``), where
    every element on the same diagonal is independent, so a single batch
    tensor operation handles all ``(i, j)`` pairs with the same diagonal and
    all ``N_b`` reference trains at once.

    Args:
        trains_a: ``N_a`` spike trains, each a 1-D float64 array of sorted
            spike times in seconds.
        trains_b: ``N_b`` spike trains, same format as ``trains_a``.
        cost: Cost factor ``q`` in Hz for spike shifts.
        device: PyTorch device.  Defaults to CPU.

    Returns:
        NumPy float64 array of shape ``(N_a, N_b)``.
    """
    device = _resolve_device(device)
    N_a, N_b = len(trains_a), len(trains_b)

    if N_a == 0 or N_b == 0:
        return np.zeros(
            (N_a, N_b),
            dtype=np.float32 if device == torch.device("mps") else np.float64,
        )

    A, _mask_a, lens_a = _trains_to_padded(trains_a, device)
    B, _mask_b, lens_b = _trains_to_padded(trains_b, device)
    max_b = B.shape[1]

    result = torch.zeros((N_a, N_b), dtype=get_dtype(device), device=device)

    for k in range(N_a):
        n_k = int(lens_a[k].item())

        # --- trivial empty-train cases ---
        if n_k == 0:
            result[k] = lens_b.to(dtype=get_dtype(device))
            continue

        # max_b > 0 is guaranteed since B always has at least 1 column, but
        # the actual lengths may all be 0.
        a_k = A[k, :n_k]  # (n_k,)

        # DP table: dp[l, i, j] = VP dist(first-i-spikes-of-a_k, first-j-spikes-of-B[l])
        dp = torch.zeros(
            (N_b, n_k + 1, max_b + 1), dtype=get_dtype(device), device=device
        )

        # Boundary conditions
        # dp[:, 0, j] = j  (insert j spikes)
        j_init = torch.arange(max_b + 1, dtype=get_dtype(device), device=device)
        dp[:, 0, :] = j_init.unsqueeze(0)  # broadcast over N_b
        # dp[:, i, 0] = i  (delete i spikes)
        i_init = torch.arange(n_k + 1, dtype=get_dtype(device), device=device)
        dp[:, :, 0] = i_init.unsqueeze(0)  # broadcast over N_b

        # Precompute shift costs for all (l, i, j):  (N_b, n_k, max_b)
        # a_k:  (n_k,)         -> (1, n_k, 1)
        # B:    (N_b, max_b)   -> (N_b, 1, max_b)
        shift_costs = cost * torch.abs(
            a_k[None, :, None] - B[:, None, :]
        )  # (N_b, n_k, max_b)

        # Anti-diagonal iteration: d = i + j.
        # On diagonal d, valid inner cells have i in [i_lo, i_hi], j = d - i.
        # Cells on the same diagonal are mutually independent.
        for d in range(2, n_k + max_b + 1):
            # i >= 1, j = d - i >= 1  →  i <= d - 1
            # i <= n_k, j <= max_b    →  i >= d - max_b
            i_lo = max(1, d - max_b)
            i_hi = min(n_k, d - 1)
            if i_lo > i_hi:
                continue

            i_vals = torch.arange(i_lo, i_hi + 1, dtype=torch.long, device=device)
            j_vals = d - i_vals  # guaranteed in [1, max_b]

            # Gather DP predecessors: shapes all (N_b, D)
            delete = dp[:, i_vals - 1, j_vals] + 1.0
            insert = dp[:, i_vals, j_vals - 1] + 1.0
            shift = (
                dp[:, i_vals - 1, j_vals - 1] + shift_costs[:, i_vals - 1, j_vals - 1]
            )

            # Assign new values back (advanced-index write, no conflicts on diagonal)
            dp[:, i_vals, j_vals] = torch.minimum(torch.minimum(delete, insert), shift)

        # Extract dp[l, n_k, lens_b[l]] for each reference train l.
        result[k] = dp[:, n_k, :].gather(1, lens_b.unsqueeze(1)).squeeze(1)

    return result.cpu().numpy()


# ---------------------------------------------------------------------------
# Van Rossum distance
# ---------------------------------------------------------------------------


def van_rossum_distance_matrix(
    trains_a: SpikeTrainList,
    trains_b: SpikeTrainList,
    tau: float,
    device: torch.device | None = None,
) -> np.ndarray:
    """Compute the Van Rossum cross-distance matrix using PyTorch.

    Uses the analytic formula:

        D_VR(A, B) = sqrt(K(A,A) + K(B,B) - 2 * K(A,B))

    where  K(X, Y) = sum_{p in X, q in Y} exp(-abs(t_p - t_q) / tau).

    This matches the Elephant normalisation (distance 1.0 between an empty
    train and a single-spike train).

    Args:
        trains_a: ``N_a`` spike trains, each a 1-D float64 array of sorted
            spike times in seconds.
        trains_b: ``N_b`` spike trains, same format as ``trains_a``.
        tau: Exponential time constant in seconds.
        device: PyTorch device.  Defaults to CPU.

    Returns:
        NumPy float64 array of shape ``(N_a, N_b)``.
    """
    device = _resolve_device(device)
    N_a, N_b = len(trains_a), len(trains_b)

    if N_a == 0 or N_b == 0:
        return np.zeros(
            (N_a, N_b),
            dtype=np.float32 if device == torch.device("mps") else np.float64,
        )

    A, mask_a, lens_a = _trains_to_padded(trains_a, device)
    B, mask_b, lens_b = _trains_to_padded(trains_b, device)

    # --- K(A[k], A[k]) for each k -- vectorised over all k at once ---
    # diff_AA[k, i, j] = |A[k,i] - A[k,j]|;  shape (N_a, max_a, max_a)
    diff_AA = torch.abs(A[:, :, None] - A[:, None, :])
    # mask_AA: True only for valid spike pairs
    mask_AA = mask_a[:, :, None] & mask_a[:, None, :]
    K_AA = (torch.exp(-diff_AA / tau) * mask_AA.to(dtype=get_dtype(device))).sum(
        (-2, -1)
    )  # (N_a,)

    # --- K(B[l], B[l]) for each l -- vectorised over all l at once ---
    diff_BB = torch.abs(B[:, :, None] - B[:, None, :])
    mask_BB = mask_b[:, :, None] & mask_b[:, None, :]
    K_BB = (torch.exp(-diff_BB / tau) * mask_BB.to(dtype=get_dtype(device))).sum(
        (-2, -1)
    )  # (N_b,)

    # --- K(A[k], B[l]) for all pairs -- loop over k, vectorised over l ---
    # Memory per k-step: (n_k * N_b * max_b) float64 elements -- manageable.
    K_AB = torch.zeros((N_a, N_b), dtype=get_dtype(device), device=device)
    for k in range(N_a):
        n_k = int(lens_a[k].item())
        if n_k == 0:
            continue  # K_AB[k, :] stays 0
        a_k = A[k, :n_k]  # (n_k,)

        # diff[i, l, j] = |a_k[i] - B[l, j]|;  shape (n_k, N_b, max_b)
        diff = torch.abs(a_k[:, None, None] - B[None, :, :])
        kern = torch.exp(-diff / tau) * mask_b[None, :, :].to(
            dtype=get_dtype(device)
        )  # (n_k, N_b, max_b)
        K_AB[k] = kern.sum((0, 2))  # sum over n_k and max_b axes → (N_b,)

    # --- Assemble pairwise distances ---
    # vr_sq[k, l] = K_AA[k] + K_BB[l] - 2 * K_AB[k, l]
    vr_sq = K_AA[:, None] + K_BB[None, :] - 2.0 * K_AB  # (N_a, N_b)
    vr_sq = torch.clamp(vr_sq, min=0.0)  # numerical guard: K(A,A)+K(B,B)-2K(A,B) >= 0
    # by Cauchy-Schwarz, but floating-point errors can give tiny negatives

    return torch.sqrt(vr_sq).cpu().numpy()
