import os
import sys
import warnings
from collections.abc import Callable
import h5py
import numpy as np
from pyscf import __config__, gto
from pyscf.lib import logger, param
from pyscf.gto.basis import _format_basis_name
from pyscf.data.elements import MASSES, ELEMENTS_PROTON, _atom_symbol
import jax
import jax.numpy as jnp
from jax.scipy.signal import fftconvolve
from jax.sharding import Mesh, NamedSharding, PartitionSpec
# from jax import lax


def stop_file_found(fname_stop):
    """Check for a soft-stop file, removing it if present.

    The VMC and AFQMC drivers call this at the end of every
    production block, with ``fname_stop = <prefix>.STOP``.  Creating
    that file (e.g. ``touch <prefix>.STOP``) stops the run cleanly
    after the current block, as in QMCPACK.  The file is deleted on
    detection so that it does not stop a restarted run.  The check
    is one ``stat`` call, sub-microsecond on a local filesystem.

    Args:
        fname_stop: Path of the stop file, or ``None`` to disable
            the check.

    Returns:
        ``True`` if the file existed (it has now been removed).
    """
    if not fname_stop or not os.path.exists(fname_stop):
        return False
    try:
        os.remove(fname_stop)
    except FileNotFoundError:
        pass
    return True


def equilibration_length(x, tail=0.5, bounces=2):
    """Deterministic estimate of a time series' equilibration length.

    A robust band ``median ± ~1 sigma`` is estimated from the last
    ``tail`` fraction of the series (assumed equilibrated), then the
    series is scanned from the start, counting how many times it
    crosses into that band.  The returned cutoff is the midpoint of
    the final bounce interval — i.e. the block index at which the
    series has settled.

    This is a deterministic adaptation of the common
    ``equilibration_length`` heuristic: the optional random placement
    within the bounce interval (useful only when the detector is
    applied across an ensemble, so the choice averages out) is dropped
    in favour of the midpoint, since a post-processing routine emits a
    single cutoff and must be reproducible.

    Parameters
    ----------
    x : array_like, shape (N,)
        One-dimensional series (e.g. per-block mean local energies).
    tail : float, optional
        Fraction of the series, taken from the end, used to estimate
        the equilibrated band.  Default ``0.5``.
    bounces : int, optional
        Number of band re-entries to require before declaring
        equilibration.  Default ``2``.

    Returns
    -------
    int
        Estimated equilibration length (number of leading samples to
        discard).  ``0`` if the series is too short (< 10 tail
        samples) or already starts inside the band.
    """
    x = np.asarray(x)
    bounces = max(1, bounces)
    eqlen = 0
    nx = len(x)
    xt = x[int((1.0 - tail) * nx + 0.5):]
    nxt = len(xt)
    if nxt < 10:
        return eqlen
    xs = np.sort(xt)
    mean = xs[int(0.5 * (nxt - 1) + 0.5)]
    sigma = (
        np.abs(xs[int((0.5 - 0.341) * nxt + 0.5)] - mean)
        + np.abs(xs[int((0.5 + 0.341) * nxt + 0.5)] - mean)
    ) / 2
    crossings = bounces * [0, 0]
    if np.abs(x[0] - mean) > sigma:
        s = -np.sign(x[0] - mean)
        ncrossings = 0
        for i in range(nx):
            dist = s * (x[i] - mean)
            if dist > sigma and dist < 5 * sigma:
                crossings[ncrossings] = i
                s *= -1
                ncrossings += 1
                if ncrossings == 2 * bounces:
                    break
        bounce = crossings[-2:]
        bounce[1] = max(bounce[1], bounce[0])
        eqlen = (bounce[0] + bounce[1]) // 2
    return int(eqlen)


@jax.jit
def do_binning_analysis(a):
    """Compute mean, standard error, standard deviation, and autocorrelation length.

    Estimates the statistical error of a correlated time series using the
    integrated autocorrelation time (binning / blocking analysis).  The
    autocorrelation function is computed via FFT convolution for efficiency.

    Parameters
    ----------
    a : jnp.ndarray, shape (N,)
        One-dimensional array of sequential Monte Carlo samples (e.g.
        local-energy values from a VMC run).

    Returns
    -------
    xbar : jnp.ndarray, scalar
        Sample mean.
    serr : jnp.ndarray, scalar
        Standard error of the mean, corrected for autocorrelation:
        ``serr = std(a) * sqrt(kappa / N)`` where *kappa* is the integrated
        autocorrelation time.
    sdev : jnp.ndarray, scalar
        Uncorrected sample standard deviation.
    kappa : jnp.ndarray, scalar
        Integrated autocorrelation time (dimensionless).  Values close to
        1.0 indicate nearly uncorrelated samples.
    """
    num_steps = a.shape[0]
    xbar = jnp.mean(a)
    sdev = jnp.std(a)
    # ac = jnp.correlate(a-xbar, a-xbar, mode='full')
    x = a - xbar
    ac = fftconvolve(x, x[::-1], mode="full")
    ac /= ac[ac.shape[0]//2]

    def compute_kappa(ac):
        """
        kappa = 1.0
        for i1 in range(int(len(ac) >> 1) + 1, int(len(ac))):
            if ac[i1] < 0:
                break
            else:
                kappa += (2.0*ac[i1])
        serr = s*(kappa/num_steps)**(0.5)
        """
        kappa_init = 1.0
        N = ac.shape[0]
        start = (N >> 1) + 1

        def cond_func(carry):
            i, kappa = carry
            return jnp.logical_and(i < N, ac[i] >= 0)

        def body_func(carry):
            i, kappa = carry
            return (i+1, kappa + 2.0*ac[i])
        _, kappa = jax.lax.while_loop(
            cond_func, body_func, (start, kappa_init)
        )
        return kappa

    kappa = compute_kappa(ac)
    serr = sdev*(kappa/num_steps)**(0.5)
    return (xbar, serr, sdev, kappa)


@jax.jit
def do_binning_analysis_grds(grd_tot_ls):
    # grd_tot_ls.shape == (samples, num_walkers, num_nuc, xyz)
    return jax.vmap(      # walker axis
                jax.vmap(     # nuclear axis
                    jax.vmap(     # xyz axis
                        do_binning_analysis,
                        in_axes=1, out_axes=(0, 0, 0, 0)
                    ),
                    in_axes=1, out_axes=(0, 0, 0, 0)
                ),
                in_axes=1, out_axes=(0, 0, 0, 0)
    )(grd_tot_ls)


def batched_binning_analysis(x, batch_size=100):
    n_walkers = x.shape[1]      # (samples, walkers)
    results = []
    for i in range(0, n_walkers, batch_size):
        x_chunk = x[:, i:i+batch_size]
        xbar, serr, s, kappa = jax.vmap(
            do_binning_analysis, in_axes=1, out_axes=(0, 0, 0, 0)
            )(x_chunk)
        results.append((xbar, serr, s, kappa))

    xbar_all = jnp.concatenate([r[0] for r in results])
    serr_all = jnp.concatenate([r[1] for r in results])
    s_all = jnp.concatenate([r[2] for r in results])
    kappa_all = jnp.concatenate([r[3] for r in results])

    return xbar_all, serr_all, s_all, kappa_all


# A sample covariance of K correlated estimators needs many more
# bins than states to be reliable; with fewer than this many bins
# per state the off-diagonal entries are too noisy to trust, so
# blue_combine_states falls back to the inverse-variance estimator.
MIN_BINS_PER_STATE = 5

# Two block series whose largest difference is below this fraction of
# their standard deviation carry the same information (e.g. a PGCS
# state that is an exact symmetry of the local energy, Rz180 of a
# diatomic); blue_combine_states merges them, so that Sigma is not
# singular, and splits their weight equally.
BLUE_DUP_RTOL = 1e-6

# Smallest eigenvalue of the correlation matrix of the merged states,
# relative to its largest, for blue_combine_states to invert Sigma;
# below it the inverse-variance combine is used.
BLUE_CORR_EIG_RTOL = 1e-8


def blue_bin_size(n_blocks, kappa_max, n_states=1):
    """Bin size :func:`blue_combine_states` uses for a block series.

    ``ceil(2 kappa_max)`` blocks, so that successive bin means are
    approximately decorrelated, reduced to ``n_blocks // (n_states +
    1)`` (at least 1) when that would leave fewer than ``n_states +
    1`` bins.
    """
    bin_size = max(1, int(np.ceil(2.0 * float(kappa_max))))
    if n_blocks // bin_size < n_states + 1:
        bin_size = max(1, n_blocks // (n_states + 1))
    return bin_size


def binned_block_error(series):
    """Standard error of the mean of block series, binned like BLUE.

    Each column of *series* (shape ``(T,)`` or ``(T, M)``, one row per
    block) is binned exactly as :func:`blue_combine_states` bins a
    single state: its integrated autocorrelation time ``kappa`` from
    :func:`do_binning_analysis` sets the bin size
    (:func:`blue_bin_size`), and the error is the standard deviation
    of the ``N_b`` bin means over ``sqrt(N_b)``; the remainder
    ``T mod bin_size`` blocks are dropped.  This captures correlation
    between blocks, which an error formed within each block cannot.

    Returns
    -------
    err : np.ndarray, shape ``(M,)`` (or scalar for a 1-D series)
        ``inf`` where fewer than two bins exist (``T < 2``).
    bin_size : np.ndarray of int, same shape
    """
    a = np.asarray(series, dtype=np.float64)
    one_d = a.ndim == 1
    a = a.reshape(a.shape[0], -1)
    T, M = a.shape
    bins = np.ones(M, dtype=int)
    if T >= 2:
        kappa = block_kappas(a)
        for m in range(M):
            bins[m] = blue_bin_size(T, kappa[m])
    err = binned_error_at(a, bins)
    if one_d:
        return err[0], bins[0]
    return err, bins


def block_kappas(series, nan_to=1.0):
    """Integrated autocorrelation time of each column of *series*.

    *series* has shape ``(T,)`` or ``(T, M)``; returns an ``(M,)``
    array from :func:`do_binning_analysis`, with a non-finite value
    (e.g. from a constant column) replaced by *nan_to*, or kept when
    *nan_to* is ``None``.
    """
    a = np.asarray(series, dtype=np.float64)
    a = a.reshape(a.shape[0], -1)
    kappa = np.asarray(jax.vmap(
        do_binning_analysis, in_axes=1, out_axes=(0, 0, 0, 0),
    )(jnp.asarray(a))[3], dtype=np.float64)
    if nan_to is None:
        return kappa
    return np.where(np.isfinite(kappa), kappa, nan_to)


def fft_block_error(series, kappa=None, fallback_bin_size=None):
    """Standard error of the mean of block series from kappa.

    For each column of *series* (shape ``(T,)`` or ``(T, M)``),
    ``std * sqrt(kappa / T)`` with the integrated autocorrelation
    time ``kappa`` (*kappa*, one per column, or
    :func:`do_binning_analysis` on the column), as
    :func:`do_binning_analysis` forms its ``serr``.  A constant column
    has zero error.  Where kappa is not finite the error falls back,
    with a warning, to :func:`binned_error_at` at *fallback_bin_size*
    (default ``blue_bin_size(T, 1)``).  ``inf`` for ``T < 2``.
    Returns an ``(M,)`` array, or a scalar for a 1-D series.

    These are the variances :func:`blue_combine_states` puts on the
    diagonal of Σ, so per-state errors reported with this function
    are consistent with the combined one.
    """
    a = np.asarray(series, dtype=np.float64)
    one_d = a.ndim == 1
    a = a.reshape(a.shape[0], -1)
    T, M = a.shape
    if T < 2:
        err = np.full(M, np.inf)
        return err[0] if one_d else err
    if kappa is None:
        kappa = block_kappas(a, nan_to=None)
    kappa = np.array(np.broadcast_to(
        np.asarray(kappa, dtype=np.float64), (M,)))
    sd = a.std(axis=0)
    with np.errstate(invalid='ignore'):
        err = sd * np.sqrt(kappa / T)
    err = np.where(sd == 0.0, 0.0, err)
    bad = (sd > 0.0) & ~(np.isfinite(kappa) & np.isfinite(err))
    if np.any(bad):
        b = (blue_bin_size(T, 1.0) if fallback_bin_size is None
             else fallback_bin_size)
        b = np.broadcast_to(np.asarray(b, dtype=int), (M,))
        err[bad] = binned_error_at(a[:, bad], b[bad])
        warnings.warn(
            f"fft_block_error: no finite autocorrelation time for"
            f" {int(bad.sum())} of {M} series; their errors are"
            " binned instead.",
            stacklevel=2,
        )
    return err[0] if one_d else err


def binned_error_at(series, bin_size):
    """Standard error of the mean of block series at a given bin size.

    Each column of *series* (shape ``(T,)`` or ``(T, M)``) is cut into
    ``N_b = T // b`` bins of ``b`` blocks (*bin_size*, an int or one
    per column), the remainder dropped, and the error is the standard
    deviation of the bin means over ``sqrt(N_b)``: the diagonal of the
    covariance :func:`blue_combine_states` forms at that bin size.
    ``inf`` where fewer than two bins exist.  Returns an ``(M,)``
    array.
    """
    a = np.asarray(series, dtype=np.float64)
    a = a.reshape(a.shape[0], -1)
    T, M = a.shape
    b_all = np.broadcast_to(np.asarray(bin_size, dtype=int), (M,))
    err = np.full(M, np.inf)
    for m in range(M):
        b = max(1, int(b_all[m]))
        n_b = T // b
        if n_b >= 2:
            means = a[:n_b * b, m].reshape(n_b, b).mean(axis=1)
            err[m] = np.std(means, ddof=1) / np.sqrt(n_b)
    return err


def blue_common_bin_size(series_per_label, labels, kappa_per_label=None):
    """The bin size of :func:`blue_combine_states` for *labels*.

    ``blue_bin_size(T, max_k kappa_k, K)``, with the kappas from
    *kappa_per_label* or :func:`block_kappas` (a non-finite kappa
    counts as 1).  It is the bin size of the correlations in Σ; the
    variances come from :func:`fft_block_error`.
    """
    T = len(np.asarray(series_per_label[labels[0]]))
    if kappa_per_label is None:
        kappas = [float(block_kappas(series_per_label[lbl])[0])
                  for lbl in labels]
    else:
        kappas = [float(kappa_per_label[lbl]) for lbl in labels]
    finite = [k for k in kappas if np.isfinite(k)]
    return blue_bin_size(T, max(finite, default=1.0), len(labels))


def blue_combine_states(
    series_per_label, labels, kappa_per_label=None,
):
    """Combine independent block-mean time series via BLUE.

    Builds the K×K covariance matrix Σ of the per-label
    mean estimators as ``Σ = D^½ C D^½``.  The variances
    ``D_kk = s_k²`` are the autocorrelation-time errors of
    :func:`fft_block_error` (``s_k = std_k sqrt(κ_k / T)``).
    The correlations ``C`` come from bin-mean
    cross-covariance: block series are partitioned into
    bins of size ``b = ceil(2 · max_k κ_k)``, the sample
    covariance of the (N_b, K) bin-mean matrix, normalized
    to unit diagonal, captures the cross-series
    correlations at matched block index.  Binning at that
    size underestimates each variance (by ~25% for an AR(1)
    series) but not, to the same order, the correlations,
    which is why the variances come from κ.  The Best
    Linear Unbiased Estimator under the unit-sum linear
    constraint is then ``w = Σ⁻¹ 1 / (1ᵀ Σ⁻¹ 1)``,
    ``μ = wᵀ Ê``, ``Var(μ) = wᵀ Σ w = 1 / (1ᵀ Σ⁻¹ 1)``.
    The full BLUE is used only
    when Σ is positive definite *and* there are enough bins to
    estimate its off-diagonals (``N_b ≥ MIN_BINS_PER_STATE·K``).
    With too few bins the BLUE weights become noise-driven
    leverage and the variance is under-reported, so the combine
    falls back to the inverse-variance (diagonal-Σ) estimator;
    a (near-)degenerate covariance with non-positive variances
    falls back to an equal-weight average.  Every fallback warns.

    States whose block series coincide to :data:`BLUE_DUP_RTOL` of
    their standard deviation (an exact symmetry of the local
    energy) make Σ singular; they are merged into one before the
    solve, with a warning, and share its weight equally, so that
    identical states give the error of one of them.  Σ is also
    treated as singular, and the inverse-variance combine (with the
    κ variances) used, when the smallest eigenvalue of ``C`` is below
    :data:`BLUE_CORR_EIG_RTOL` times the largest.  The bin size is
    :func:`blue_common_bin_size`; :func:`fft_block_error` with the
    same κ gives per-state errors consistent with the combined one.

    Parameters
    ----------
    series_per_label : dict
        Maps each label to a 1-D array-like of length
        ``T`` (per-block scalar estimates of a common
        expectation).
    labels : list
        Ordered labels selecting which series to
        combine.  The output ``weights`` is in this
        order.
    kappa_per_label : dict, optional
        Per-label integrated autocorrelation time, setting
        the variances and the bin size.  When ``None`` each
        κ is computed internally via
        :func:`do_binning_analysis`.  A non-finite κ counts
        as 1 for the bin size, and its variance is binned
        (with a warning; see :func:`fft_block_error`).

    Returns
    -------
    mean : float
        BLUE-combined mean.
    err : float
        Standard error of the BLUE mean.
    neff : float
        Effective sample count relative to the first
        listed label's per-block sample variance,
        matching the ``N_eff = σ²/Var(mean)``
        convention of :func:`do_binning_analysis`.
    weights : np.ndarray, shape (K,)
        BLUE weights in the order of ``labels``; may
        include negative entries when series are
        strongly cross-correlated.
    bin_size : int
        Bin size of the correlations ``C``.
    """
    K = len(labels)
    E = np.column_stack(
        [np.asarray(series_per_label[lbl], dtype=np.float64)
         for lbl in labels]
    )  # (T, K)
    T = E.shape[0]

    if kappa_per_label is None:
        kappas = block_kappas(E, nan_to=None)
    else:
        kappas = np.array(
            [float(kappa_per_label[lbl]) for lbl in labels])
    finite = kappas[np.isfinite(kappas)]
    kappa_max = float(finite.max()) if finite.size else 1.0

    # With too few bins for a (K×K) covariance the bin size
    # falls back to the smallest viable one.
    bin_size = blue_bin_size(T, kappa_max, K)
    N_b = T // bin_size

    truncated = E[:N_b * bin_size]
    bin_means = truncated.reshape(
        N_b, bin_size, K,
    ).mean(axis=1)  # (N_b, K)

    state_means = E.mean(axis=0)
    ones = np.ones(K)

    if N_b < 2:
        # Fewer than two bins: no covariance can be formed.
        # Combine with equal weights; no usable error bar.
        warnings.warn(
            f"blue_combine_states: only N_b={N_b} bin(s) for "
            f"K={K} states; cannot estimate a covariance. "
            "Falling back to an equal-weight average with no "
            "usable error bar.",
            stacklevel=2,
        )
        w = ones / K
        mean = float(w @ state_means)
        return mean, float('inf'), 0.0, w, bin_size

    # Per-state standard errors from kappa: the diagonal of Σ.
    s_err = fft_block_error(E, kappa=kappas, fallback_bin_size=bin_size)

    # Merge states whose series duplicate an earlier one's.
    sd = E.std(axis=0)
    group_of = list(range(K))
    reps = []
    for j in range(K):
        for i in reps:
            diff = float(np.max(np.abs(E[:, j] - E[:, i])))
            if diff <= BLUE_DUP_RTOL * max(sd[i], sd[j]) \
                    or diff == 0.0:
                group_of[j] = i
                break
        else:
            reps.append(j)
    if len(reps) < K:
        dups = [f"{labels[j]!r} = {labels[group_of[j]]!r}"
                for j in range(K) if group_of[j] != j]
        warnings.warn(
            "blue_combine_states: states with identical block"
            f" series ({', '.join(dups)}) are merged and share"
            " one weight; they add no information.",
            stacklevel=2,
        )
    K_all = K
    bin_means = bin_means[:, reps]
    state_means = state_means[reps]
    s_err = s_err[reps]
    K = len(reps)
    ones = np.ones(K)

    centered = bin_means - bin_means.mean(
        axis=0, keepdims=True,
    )
    S = centered.T @ centered / (N_b - 1)  # (K, K)
    # Correlations of the binned means, then Σ = D^½ C D^½ with
    # the κ variances (see the docstring).
    d_b = np.sqrt(np.clip(np.diag(S), 0.0, None))
    dd = np.outer(d_b, d_b)
    with np.errstate(divide='ignore', invalid='ignore'):
        Corr = np.where(dd > 0.0, S / dd, 0.0)
    np.fill_diagonal(Corr, 1.0)
    Sigma = np.outer(s_err, s_err) * Corr  # covariance of the means

    # Minimum-variance (BLUE) weights solve ``Σ w ∝ 1`` and need
    # a positive-definite Σ.  PD alone is not enough, though:
    # estimating the K×K off-diagonal covariance reliably needs
    # many more bins than states.  With too few bins the BLUE
    # weights become noise-driven leverage (large ± values) and
    # the variance is badly under-reported — the failure mode
    # that lets the combine drift outside the range of the
    # inputs.  So the full BLUE is used only when Σ is PD *and*
    # ``N_b >= MIN_BINS_PER_STATE * K``.  Otherwise fall back to
    # the inverse-variance (diagonal-Σ) combine, whose convex
    # weights need only the per-state variances; or, if even
    # those are unusable, to an equal-weight average.  Every
    # fallback warns so the degradation is visible.
    diag = np.diag(Sigma)
    is_pd = False
    ill_conditioned = False
    try:
        np.linalg.cholesky(Sigma)  # succeeds iff Σ is PD
        # PD to round-off is not enough: a near-singular Σ (states
        # almost linearly dependent) gives huge opposite weights.
        d = np.sqrt(diag)
        eig = np.linalg.eigvalsh(Sigma / np.outer(d, d))
        ill_conditioned = not eig[0] > BLUE_CORR_EIG_RTOL * eig[-1]
        if not ill_conditioned:
            sol = np.linalg.solve(Sigma, ones)
            inv_sum = float(ones @ sol)
            is_pd = np.isfinite(inv_sum) and inv_sum > 0.0
    except np.linalg.LinAlgError:
        pass

    enough_bins = N_b >= MIN_BINS_PER_STATE * K

    if is_pd and enough_bins:
        w = sol / inv_sum
        var_mu = 1.0 / inv_sum
    elif np.all(diag > 0.0):
        if is_pd:
            warnings.warn(
                f"blue_combine_states: only N_b={N_b} bins for "
                f"K={K} states (< MIN_BINS_PER_STATE="
                f"{MIN_BINS_PER_STATE} per state); the "
                "off-diagonal covariance is unreliable, so "
                "falling back to the inverse-variance combine.",
                stacklevel=2,
            )
        elif ill_conditioned:
            warnings.warn(
                "blue_combine_states: covariance is near-singular"
                " (min / max correlation eigenvalue <"
                f" {BLUE_CORR_EIG_RTOL:g}); falling back to the"
                " inverse-variance combine.",
                stacklevel=2,
            )
        else:
            warnings.warn(
                "blue_combine_states: covariance is not positive "
                "definite; falling back to the inverse-variance "
                "combine.",
                stacklevel=2,
            )
        w = 1.0 / diag
        w = w / w.sum()
        var_mu = max(float(w @ Sigma @ w), 0.0)
    else:
        warnings.warn(
            "blue_combine_states: degenerate covariance "
            "(non-positive variances); falling back to an "
            "equal-weight average.",
            stacklevel=2,
        )
        w = ones / K
        var_mu = max(float(w @ Sigma @ w), 0.0)

    mean = float(w @ state_means)
    err = float(np.sqrt(max(var_mu, 0.0)))

    # Each merged group's weight is shared equally by its members.
    w_all = np.zeros(K_all)
    for g, j in enumerate(reps):
        members = [m for m in range(K_all) if group_of[m] == j]
        w_all[members] = w[g] / len(members)
    w = w_all

    ref_var = float(np.var(E[:, 0], ddof=1))
    neff = (
        ref_var / var_mu
        if var_mu > 0 else float('inf')
    )
    return mean, err, neff, w, bin_size


# Kish ESS/N below which a PGCS secondary state's correlated-sampling
# weights are dominated by few samples; the default ``ess_min`` of
# select_cs_states, and the level below which it always warns.
CS_ESS_MIN = 0.1


def select_cs_states(h5file, states, block_nums, ess_min=CS_ESS_MIN):
    """Choose the PGCS states that enter the BLUE combination.

    The decision depends on the sampling weights alone, never on an
    observable, so that energy and force post-processing
    (:func:`OmegaQMC.observables.energy.postproc_h5_pgcs`,
    :func:`OmegaQMC.observables.force.postproc_h5_pgcs`) given the
    same file and blocks combine the same states.  For each secondary
    state the weights ``w = psi^2(T R) / psi^2(R)`` stored as
    ``fragment_weights/<label>/<block>`` are streamed block by block
    over *block_nums*, and the global Kish effective-sample-size ratio

    ``ESS/N = (sum w)^2 / (N sum w^2)``

    is formed over all steps, walkers and blocks (from the per-group
    sums ``sum_w``, ``sum_w2``, ``max_w`` and ``n`` in a file of the
    grouped layout, see :mod:`OmegaQMC.grd_store`).  A state with
    ``ESS/N < ess_min`` is dropped; the reference state ``None`` is
    always kept.  A state whose weights sum to zero in any analysed
    block (all its samples there screened, so that the block ratio
    ``sum w X / sum w`` is ``nan``) is always dropped.  Warns, and
    never raises, for every state that is dropped or has ``ESS/N <``
    :data:`CS_ESS_MIN`, and once for a file written with the earlier
    PGCS fallback (no screening attributes: screened samples were
    given ``R`` and weight 1, so the image statistics include
    reference samples; see :mod:`OmegaQMC.grd_store`).

    Parameters
    ----------
    h5file : h5py.File or str
        Open gradient file, or its path.
    states : list
        State labels, ``None`` for the reference.
    block_nums : iterable of int
        Blocks to analyse (after the equilibration cutoff).
    ess_min : float or None, optional
        Smallest ESS/N kept.  ``0`` or ``None`` keeps every state.
        Default :data:`CS_ESS_MIN`.

    Returns
    -------
    kept : list
        The states of *states* that are kept, in their order.
    stats : dict
        Maps each secondary state to a dict with ``n`` (number of
        weights), ``ess`` (ESS/N), ``mean_w`` and ``max_frac``
        (``max w / sum w``); the ESS and ratios are ``nan`` when the
        weights sum to zero, and such a state is dropped whenever
        dropping is enabled.  Also ``n_screened`` (samples of weight
        0; ``None`` when the file does not record it), ``screened``
        (their fraction, or ``nan``), ``zero_blocks`` (analysed
        blocks whose weights sum to zero), ``n_blocks`` and
        ``screen`` (:func:`OmegaQMC.grd_store.pgcs_screen_info` of the
        file).
    """
    if isinstance(h5file, (str, os.PathLike)):
        with h5py.File(h5file, 'r') as f:
            return select_cs_states(f, states, block_nums, ess_min)
    from .grd_store import (GroupedReader, grd_storage_of,
                            pgcs_screen_info)
    block_nums = list(block_nums)
    drop = ess_min is not None and ess_min > 0
    kept, stats = [], {}
    sec = [label for label in states if label is not None]
    # n, sum w, sum w^2, max w, n_screened (None: unknown), zero blocks
    acc = {label: [0, 0.0, 0.0, 0.0, 0, 0] for label in sec}
    screen = pgcs_screen_info(h5file)

    def fold(a, n, sw, sw2, wmax, nscr):
        a[0] += n
        a[1] += sw
        a[2] += sw2
        a[3] = max(a[3], wmax)
        a[4] = None if (a[4] is None or nscr is None) else a[4] + nscr
        a[5] += int(not sw > 0.0)

    if grd_storage_of(h5file) == 'grouped':
        rd = GroupedReader(h5file)
        for b in block_nums:
            for label in sec:
                g = rd.scalars(b, label)
                ns = g['n_screened']
                fold(acc[label], int(g['n'].sum()),
                     float(g['sum_w'].sum()), float(g['sum_w2'].sum()),
                     float(g['max_w'].max()),
                     None if ns is None or (ns < 0).any()
                     else int(ns.sum()))
    else:
        for label in sec:
            grp = h5file['fragment_weights'][label]
            for b in block_nums:
                w = np.asarray(grp[f'{b}'][()],
                               dtype=np.float64).ravel()
                fold(acc[label], w.size, float(w.sum()),
                     float(np.square(w).sum()), float(w.max()),
                     int((w == 0.0).sum()))
    if sec and screen is None:
        warnings.warn(
            "this gradient file was written with the earlier PGCS"
            " fallback (no pgcs_screen_rule attribute): image samples"
            " with psi^2(TR)/psi^2(R) <= 1e-4 were replaced by R with"
            " weight 1, so the image estimates, ESS/N and mean w"
            " include reference samples",
            stacklevel=3)
    elif (sec and block_nums
          and screen['first_block'] > min(block_nums)):
        warnings.warn(
            "this gradient file was restarted with the zero-weight PGCS"
            f" screen at block {screen['first_block']}; the analysed"
            " blocks before it used the earlier fallback (weight 1 at"
            " R), so their image samples include reference samples",
            stacklevel=3)
    for label in states:
        if label is None:
            kept.append(label)
            continue
        n, sw, sw2, wmax, nscr, nzero = acc[label]
        if n > 0 and sw > 0.0:
            ess = sw * sw / (n * sw2)
            mean_w, max_frac = sw / n, wmax / sw
        else:
            ess = mean_w = max_frac = float('nan')
        stats[label] = {
            'n': n, 'ess': ess, 'mean_w': mean_w, 'max_frac': max_frac,
            'n_screened': nscr,
            'screened': (nscr / n if nscr is not None and n > 0
                         else float('nan')),
            'zero_blocks': nzero, 'n_blocks': len(block_nums),
            'screen': screen,
        }
        if nzero:
            warnings.warn(
                f"PGCS state {label}: its weights sum to zero in"
                f" {nzero} of {len(block_nums)} analysed blocks (all"
                " samples screened), whose block ratios are undefined;"
                " dropped from the BLUE combination.",
                stacklevel=3,
            )
            continue
        dropped = drop and not ess >= ess_min
        if not dropped:
            kept.append(label)
        if dropped or not ess >= CS_ESS_MIN:
            fate = (
                "dropped from the BLUE combination" if dropped
                else "kept in the BLUE combination, but its estimates"
                " and error bars are unreliable"
            )
            warnings.warn(
                f"PGCS state {label}: Kish ESS/N = {ess:.3g}"
                f" (ess_min = {ess_min}); its correlated-sampling"
                f" weights are dominated by few samples; {fate}.",
                stacklevel=3,
            )
    return kept, stats


def cs_selection_lines(states, kept, stats, ess_min=CS_ESS_MIN):
    """Log lines reporting :func:`select_cs_states`' decision.

    Energy and force post-processing print the same lines, so their
    logs can be checked against each other: one ESS/N line per
    secondary state, then one ``BLUE:`` line naming the dropped
    states (comma-separated labels joined by ``", "``).
    """
    lines = ["PGCS state selection (Kish ESS/N of fragment_weights):"]
    sec = [label for label in states if label is not None]
    screen = stats[sec[0]].get('screen', None) if sec else None
    if sec and screen is None:
        lines.append(
            "  screening: earlier fallback (file without"
            " pgcs_screen_rule): samples with psi^2(TR)/psi^2(R) <= 1e-4"
            " were given R and weight 1, so the image statistics"
            " below include reference samples")
    elif sec:
        lines.append(
            "  screening: weight 0 where psi^2(TR)/psi^2(R) <="
            f" {screen['threshold']:g} (rule {screen['rule']},"
            f" from block {screen['first_block']})")
    zero = []
    for label in sec:
        s = stats[label]
        tag = "kept" if label in kept else "dropped"
        if s.get('zero_blocks', 0):
            zero.append(label)
            tag += (f" (sum w = 0 in {s['zero_blocks']} of"
                    f" {s['n_blocks']} blocks)")
        scr = s.get('screened', float('nan'))
        scr_txt = (f", screened {100.0 * scr:.4g}%" if scr == scr
                   else ", screened n/a")
        lines.append(
            f"  {label:<24s} ESS/N = {s['ess']:.4g}"
            f"  (mean w = {s['mean_w']:.6g},"
            f" max w / sum w = {s['max_frac']:.3e}, N = {s['n']}"
            f"{scr_txt})  {tag}"
        )
    dropped = [s for s in states if s not in kept and s not in zero]
    if zero:
        lines.append(
            "BLUE: dropped states " + ", ".join(zero)
            + " (sum w = 0 in some blocks)")
    if ess_min is None or ess_min <= 0:
        lines.append("BLUE: state dropping disabled (ess_min = "
                     f"{ess_min})")
    elif dropped:
        lines.append(
            "BLUE: dropped states "
            + ", ".join(dropped) + f" (ESS/N < {ess_min})"
        )
    else:
        lines.append(f"BLUE: no states dropped (ESS/N >= {ess_min})")
    if kept == [None] and len(states) > 1:
        lines.append("BLUE: reference state only")
    return lines


def batched_binning_analysis_grds(grd_tot_ls, batch_size=100, weights=None):
    # grd_tot_ls.shape == (num_steps_per_block, num_walkers, num_nuc, xyz)
    n_walkers = grd_tot_ls.shape[1]
    results = []
    for i in range(0, n_walkers, batch_size):
        sub = grd_tot_ls[:, i:i+batch_size]
        xbar, serr, s, kappa = do_binning_analysis_grds(sub)
        results.append((xbar, serr, s, kappa))
    xbar_all = jnp.concatenate([r[0] for r in results], axis=0)
    serr_all = jnp.concatenate([r[1] for r in results], axis=0)
    s_all = jnp.concatenate([r[2] for r in results], axis=0)
    kappa_all = jnp.concatenate([r[3] for r in results], axis=0)

    if weights is not None:
        # Weighted mean per walker: (S, W, N, 3) weighted by (S, W)
        w_sum = weights.sum(axis=0)                       # (W,)
        xbar_all = jnp.einsum('sw,swnk->wnk', weights, grd_tot_ls) \
            / w_sum[:, None, None]

    return xbar_all, serr_all, s_all, kappa_all


def compute_center_of_mass(coords: np.ndarray, symbols: list[str],
                           ignore_hydrogen_mass: bool = False) \
        -> np.ndarray:
    """
    Calculate the center of mass for a set of atomic coordinates.

    Args:
        coords: Atomic coordinates (N, 3)
        symbols: List of element symbols (e.g., ['O', 'H', 'H'])

    Returns:
        Center of mass coordinates (3,)
    """
    if len(coords) != len(symbols):
        raise ValueError("Number of coordinates and symbols must match")

    total_mass = 0.0
    weighted_coords = np.zeros(3)

    # TODO: np.average(coords, axis=0, weights=masses) 형식으로 단순화
    for coord, symbol in zip(coords, symbols):
        # Get atomic number from element symbol
        if symbol not in ELEMENTS_PROTON:
            raise ValueError(f"Unknown element symbol: {symbol}")

        atomic_number = ELEMENTS_PROTON[symbol]
        mass = 0 \
            if atomic_number == 1 and ignore_hydrogen_mass \
            else MASSES[atomic_number]

        total_mass += mass
        weighted_coords += mass * coord

    return weighted_coords / total_mass


def parse_molecular_inspheres(mol: gto.Mole):
    assert hasattr(mol, "ignore_hydrogen_mass")

    if isinstance(mol._atom, str):
        if mol._atom.endswith(".xyz"):
            with open(mol._atom, 'r') as f:
                Z = f.readlines()
            if "molecule:I:1" not in Z[1]:
                warnings.warn("Line 2 of {} should have a properties "
                              "block indicating a column with molecular "
                              "fragment indices e.g. "
                              "'Properties=species:S:1:pos:R:3:molecule:I:1'"
                              .format(mol._atom))
            Z = list(filter(lambda x: x.strip() != "", Z[2:]))
        else:
            Z = mol._atom.strip().split('\n')
    else:
        Z = []
        for a in mol._atom:
            assert len(a) == 3
            Z.append(f"{a[0]} {a[1][0]} {a[1][1]} {a[1][2]} {a[2]}")
    # natm = len(Z)

    Y = []
    mol.map_nuc_frag = []
    for line in Z:
        z = line.strip().split()
        if len(z) >= 5:
            m = int(z[4])
            z = [z[0], float(z[1]), float(z[2]), float(z[3]), m]
        elif len(z) == 4:
            m = 0
            z = [z[0], float(z[1]), float(z[2]), float(z[3]), m]
        else:
            m = 0
            z = [z[0], 0, 0, 0, m]
        mol.map_nuc_frag.append(m)
        Y.append(z)

    mol.map_frag_ctr = dict[int, np.array]()
    for k in set(mol.map_nuc_frag):
        symbols = []
        X = []
        for y in Y:
            if y[4] == k:
                symbols.append(y[0])
                X.append(y[1:4])
        mol.map_frag_ctr[k] = compute_center_of_mass(np.array(X), symbols)

    seed_points = list(mol.map_frag_ctr.values())

    # Compute Voronoi in-radii (half-distance to nearest neighbor)
    mol.inradii = dict[int, float]()
    if len(seed_points) <= 1:
        # Single fragment: no Voronoi boundaries, return infinite radius
        mol.inradii[0] = mol.inradii[1] = np.inf
    else:
        seed_array = np.array(seed_points)
        # Compute pairwise distances
        diff = seed_array[:, np.newaxis, :] - seed_array[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(diff, axis=-1)
        # Set diagonal to inf to exclude self-distances
        np.fill_diagonal(dist_matrix, np.inf)
        # In-radius is half the distance to nearest neighbor
        min_distances = dist_matrix.min(axis=1)

        for i, r in zip(mol.map_frag_ctr.keys(),
                        (min_distances / 2.0).tolist()):
            mol.inradii[i] = r


def _parse_default_basis(basis, uniq_atoms):
    if isinstance(basis, (str, tuple, list)):
        # default basis for all atoms
        _basis = {a: basis for a in uniq_atoms}
    elif 'default' in basis:
        default_basis = basis['default']
        _basis = {a: default_basis for a in uniq_atoms}
        _basis.update(basis)
        del _basis['default']
    else:
        _basis = basis
    return _basis


def _length_in_au(unit):
    '''Converts the input unit string into its length in A.U.'''
    if isinstance(unit, str):
        if gto.is_au(unit):
            unit = 1.
        else:
            unit = 1/param.BOHR
    else:
        unit = 1./unit
    return unit


def get_shell(z):
    """Number of (partially) occupied shells for *z*.

    Ported from ``deepqmc/hamil.py``.

    Args:
        z: Number of electrons (integer).

    Returns:
        Shell count ``n`` such that the first *n*
        shells can hold at least *z* electrons.
    """
    from itertools import count as _count
    max_elec = 0
    for n in _count():
        if z <= max_elec:
            break
        max_elec += 2 * (1 + n) ** 2
    return n


class Mole_custom(gto.Mole):
    # Default symmetrization level; overridden by
    # callers such as
    # :func:`OmegaQMC.vmc_gto.generate_molecular_orbitals`.
    # Downstream helpers (e.g.
    # :func:`OmegaQMC.symm.operations.populate_fragment_symmops`,
    # :func:`OmegaQMC.symm.fragments.build_frag_symmops`)
    # may consult this to decide how strictly to trust
    # detected point-group operations.
    symmetrization_level = 1

    def format_atom(self, atoms, origin=0, axes=None,
                    unit=getattr(__config__, 'UNIT', 'Ang')):
        def str2atm(line):
            dat = line.split()
            try:
                coords = [float(x) for x in dat[1:4]]
            except ValueError:
                if gto.DISABLE_EVAL:
                    raise ValueError('Failed to parse geometry %s' % line)
                else:
                    coords = list(eval(','.join(dat[1:4])))

            if len(dat) >= 5:
                frag = int(dat[4])
            else:
                frag = 0

            if len(coords) != 3:
                raise ValueError('Coordinates error in %s' % line)
            return [_atom_symbol(dat[0]), coords, frag]

        if isinstance(atoms, str):
            # The input atoms points to a geometry file
            if os.path.isfile(atoms):
                try:
                    atoms = gto.fromfile(atoms)
                except ValueError:
                    sys.stderr.write('\nFailed to parse geometry file  %s\n\n'
                                     % atoms)
                    raise

            atoms = atoms.replace(';', '\n').replace(',', ' ') \
                .replace('\t', ' ')
            fmt_atoms = []
            for dat in atoms.split('\n'):
                dat = dat.strip()
                if dat and dat[0] != '#':
                    fmt_atoms.append(dat)

            if len(fmt_atoms[0].split()) < 4:
                fmt_atoms = gto.from_zmatrix('\n'.join(fmt_atoms))
            else:
                fmt_atoms = [str2atm(line) for line in fmt_atoms]
        else:
            fmt_atoms = []
            for atom in atoms:
                if isinstance(atom, str):
                    if atom.lstrip()[0] != '#':
                        fmt_atoms.append(str2atm(atom.replace(',', ' ')))
                else:
                    frag = int(atom[4]) if len(atom) >= 5 \
                        else int(atom[2]) if len(atom) == 3 \
                        else 0

                    if isinstance(atom[1], (int, float)):
                        fmt_atoms.append([_atom_symbol(atom[0]), atom[1:4],
                                          frag])
                    else:
                        fmt_atoms.append([_atom_symbol(atom[0]), atom[1],
                                          frag])

        if len(fmt_atoms) == 0:
            return []

        if axes is None:
            axes = np.eye(3)

        unit = _length_in_au(unit)
        c = np.array([a[1] for a in fmt_atoms], dtype=np.double)
        c = np.einsum('ix,kx->ki', axes * unit, c - origin)
        z = [a[0] for a in fmt_atoms]
        f = [a[2] for a in fmt_atoms]
        return list(zip(z, c.tolist(), f))

    def check_sanity(self):
        if isinstance(self.ecp, str):
            return self

        if isinstance(self.basis, str) and not self.ecp:
            elements = [x[0] for x in self._atom]
            ecp, ecp_atoms = gto.bse_predefined_ecp(self.basis, elements)
            if ecp_atoms:
                logger.warn(self, 'ECP not specified. '
                            f'The basis set {self.basis} include an ECP. '
                            f'Recommended ECP: {ecp}.')
        elif isinstance(self.basis, dict) and isinstance(self.ecp, dict):
            _basis = self.basis
            if 'default' in _basis:
                uniq_atoms = {a[0] for a in self._atom}
                basis = _parse_default_basis(_basis, uniq_atoms)
            else:
                basis = _basis
            for element, basname in basis.items():
                if isinstance(basname, str) and not self.ecp.get(element):
                    ecp, ecp_atoms = gto.bse_predefined_ecp(basname, element)
                    if ecp_atoms:
                        logger.warn(self, f'ECP for {element} not specified. '
                                    f'The basis set {basname} include an ECP. '
                                    f'Recommended ECP: {ecp}.')
            basis = None
        return self

    def set_geom_(self, atoms_or_coords, unit=None, symmetry=None,
                  inplace=True):
        if inplace:
            mol = self
        else:
            mol = self.copy(deep=False)
            mol._env = mol._env.copy()

        if unit is None:
            _unit = mol.unit
        else:
            _unit = _length_in_au(unit)
            if _unit != _length_in_au(self.unit):
                logger.warn(mol, 'Mole.unit (%s) is changed to %s',
                            self.unit, unit)
                mol.unit = unit

        if symmetry is None:
            symmetry = mol.symmetry

        if isinstance(atoms_or_coords, np.ndarray):
            mol.atom = [[a[0], b, a[2]]
                        for a, b in zip(mol._atom, atoms_or_coords.tolist())]
        else:
            mol.atom = atoms_or_coords

        if isinstance(atoms_or_coords, np.ndarray) and not symmetry:
            _unit = _length_in_au(mol.unit)
            mol._atom = list(zip([x[0] for x in mol._atom],
                                 (atoms_or_coords * _unit).tolist()))
            ptr = mol._atm[:, gto.PTR_COORD]
            mol._env[ptr+0] = _unit * atoms_or_coords[:, 0]
            mol._env[ptr+1] = _unit * atoms_or_coords[:, 1]
            mol._env[ptr+2] = _unit * atoms_or_coords[:, 2]
            # reset nuclear energy
            mol.enuc = None
        else:
            mol.symmetry = symmetry
            mol.build(False, False)

        if mol.verbose >= logger.INFO:
            logger.info(mol, 'New geometry')
            for ia, atom in enumerate(mol._atom):
                coorda = tuple([x * param.BOHR for x in atom[1]])
                coordb = tuple(atom[1])
                coords = coorda + coordb
                logger.info(mol, ' %3d %-4s %16.12f %16.12f %16.12f AA  '
                            '%16.12f %16.12f %16.12f Bohr',
                            ia+1, mol.atom_symbol(ia), *coords)
        return mol

    def dumps(self):
        import numpy as np

        def _json_safe(d):
            out = {}
            for k, v in d.items():
                if isinstance(v, np.ndarray):
                    out[str(k)] = v.tolist()
                elif isinstance(v, float) and np.isinf(v):
                    out[str(k)] = None
                else:
                    out[str(k)] = v
            return out

        saved = {}
        for attr in ('map_frag_ctr', 'inradii', 'map_frag_symmops'):
            d = getattr(self, attr, None)
            if isinstance(d, dict):
                saved[attr] = d
                setattr(self, attr, _json_safe(d))
        try:
            return super().dumps()
        finally:
            for attr, d in saved.items():
                setattr(self, attr, d)

    def loads_(self, molstr):
        import numpy as np
        super().loads_(molstr)
        if hasattr(self, 'map_frag_ctr') and isinstance(self.map_frag_ctr, dict):
            self.map_frag_ctr = {
                int(k): np.array(v) for k, v in self.map_frag_ctr.items()
            }
        if hasattr(self, 'inradii') and isinstance(self.inradii, dict):
            self.inradii = {
                int(k): (np.inf if v is None else float(v))
                for k, v in self.inradii.items()
            }
        if hasattr(self, 'map_frag_symmops') \
                and isinstance(self.map_frag_symmops, dict):
            self.map_frag_symmops = {
                int(k): v for k, v in self.map_frag_symmops.items()
            }
        return self

    # The base Mole binds the pickle/copy protocol to the
    # module-level dumps/loads_ (``__getstate__ = dumps``), so
    # copy/deepcopy/pickle bypass the dumps/loads_ overrides
    # above and hit the base serializer, which warns "drops
    # attribute ..." on the fragment dicts and fails to restore
    # them.  Route the protocol through the overrides instead.
    def __getstate__(self):
        return self.dumps()

    def __setstate__(self, molstr):
        self.loads_(molstr)

    # ----- NN-compatible properties -----

    @property
    def n_up(self):
        """Number of spin-up electrons."""
        return self.nelec[0]

    @property
    def n_down(self):
        """Number of spin-down electrons."""
        return self.nelec[1]

    @property
    def charges(self):
        """Nuclear charges as a JAX array."""
        return jnp.asarray(
            self.atom_charges(),
            dtype=jnp.float64,
        )

    @property
    def coords(self):
        """Nuclear coordinates (Bohr), JAX array."""
        return jnp.asarray(
            self.atom_coords(),
            dtype=jnp.float64,
        )

    @property
    def mol_shells(self):
        """Occupied shell counts per nucleus."""
        return [
            get_shell(int(z))
            for z in self.atom_charges()
        ]

    @property
    def mol_ecp_shells(self):
        """ECP shell indices per nucleus."""
        return [0] * self.natm

    @classmethod
    def from_arrays(
        cls, charges, coords,
        n_up=None, n_down=None,
        spin=0, charge=0,
        unit='Bohr',
    ):
        """Build from arrays of charges and coords.

        Parameters
        ----------
        charges : array-like, shape ``(natom,)``
            Nuclear charges (atomic numbers).
        coords : array-like, shape ``(natom, 3)``
            Nuclear coordinates.
        n_up, n_down : int, optional
            Electron counts.  When both are given,
            *spin* and *charge* are inferred from
            them (overriding the explicit values).
        spin : int
            Total spin 2S (default 0).
        charge : int
            Molecular charge (default 0).
        unit : str
            Coordinate unit (default ``'Bohr'``).

        Returns
        -------
        Mole_custom
            A built molecule instance.
        """
        import numpy as np
        from pyscf.data.elements import ELEMENTS
        charges_np = np.asarray(
            charges, dtype=int,
        )
        coords_np = np.asarray(
            coords, dtype=float,
        )
        if n_up is not None and n_down is not None:
            spin = n_up - n_down
            charge = (
                int(charges_np.sum())
                - n_up - n_down
            )
        atom_list = [
            (ELEMENTS[int(z)], c.tolist())
            for z, c in zip(
                charges_np, coords_np,
            )
        ]
        mol = cls()
        mol.build(
            atom=atom_list,
            spin=spin,
            charge=charge,
            unit=unit,
        )
        return mol


def compute_torque(mol, grd):
    coords = jnp.array(mol.atom_coords())
    masses = jnp.array(mol.atom_mass_list())
    # Center of mass
    ref = jnp.average(coords, axis=0, weights=masses)
    # Compute torque
    r = coords - ref
    torque = jnp.sum(jnp.cross(r, -grd), axis=0)

    return torque


def compute_torque_with_error(mol, grd, grd_err):
    coords = jnp.array(mol.atom_coords())
    masses = jnp.array(mol.atom_mass_list())
    # Center of mass
    ref = jnp.average(coords, axis=0, weights=masses)
    # Compute torque
    r = coords - ref
    torque = jnp.sum(jnp.cross(r, -grd), axis=0)
    # Compute torque errors (components treated as independent;
    # postproc_h5_pgcs takes the error of the total torque from its
    # own series instead)
    x, y, z = r.T
    dFx, dFy, dFz = grd_err.T
    dtau_sq = jnp.stack([
        (y * dFz)**2 + (z * dFy)**2,
        (z * dFx)**2 + (x * dFz)**2,
        (x * dFy)**2 + (y * dFx)**2,
    ])
    dtau_sq = jnp.sum(dtau_sq, axis=1)
    dtau = jnp.sqrt(dtau_sq)

    return torque, dtau


def compute_energy_with_error(chkfile):
    with h5py.File(chkfile, 'r') as f:
        dict_grd_samples = {}

        for key, val in f.items():
            if key in ["E_w"]:
                dict_grd_samples[key] = jnp.array(val[:])

        walkers_energies = dict_grd_samples["E_w"]
        xbar, serr, s, kappa = batched_binning_analysis(walkers_energies)

        e_mean = jnp.array(xbar).mean()
        e_err = jnp.linalg.norm(serr) / len(serr)

    return e_mean, e_err


def format_basis_name(basisname: str | dict):
    """Return a filesystem-safe representation of a basis-set name.

    Delegates to PySCF's internal ``_format_basis_name`` and additionally
    replaces ``*`` characters (which appear in names like ``6-31G**``) with
    the letter ``s`` so that the result can be used safely in file names.

    Parameters
    ----------
    basisname : str or dict
        Basis-set name (e.g. ``"aug-cc-pVTZ"``, ``"6-31G**"``) or an
        element-keyed dict of basis names.  When a dict is supplied the
        longest string value is formatted; if no string values are present
        the literal string ``"gen"`` is returned.

    Returns
    -------
    str
        Formatted basis name suitable for use in file-name prefixes.

    Examples
    --------
    >>> format_basis_name("6-31G**")
    '631gss'
    >>> format_basis_name({"O": "aug-cc-pVTZ", "H": "cc-pVDZ"})
    'augccpvtz'
    """
    if isinstance(basisname, dict):
        # Get all string values and find the longest one
        string_values = [v for v in basisname.values() if isinstance(v, str)]
        if string_values:
            return _format_basis_name(max(string_values,
                                          key=len)).replace('*', 's')
        else:
            return "gen"
    else:
        return _format_basis_name(basisname).replace('*', 's')


def _make_sharding(num_walkers: int):
    """Return (walkers_sharding, walker_keys_sharding) or (None, None)."""
    devices = jax.devices()
    n = len(devices)
    if n == 1:
        return None, None
    assert num_walkers % n == 0, (
        f"num_walkers ({num_walkers}) must be divisible by device count ({n})")
    mesh = Mesh(np.array(devices), ('w',))
    ws  = NamedSharding(mesh, PartitionSpec('w', None, None))  # (w, nelec, 3)
    wks = NamedSharding(mesh, PartitionSpec('w',))             # (w,) typed keys
    return ws, wks


def _autotune_prod_walkers(prod_batch, nelec, free_mb, mem_frac=0.75):
    """Estimate walker count a batched production kernel fits.

    Compiles *prod_batch* for a single-walker input and reads
    ``alias_size + temp_size`` from JAX's memory analysis to
    estimate bytes per walker.  Falls back to 0.5 MB/walker
    when AOT analysis is unavailable.  Informational only — the
    caller prints the result and does not mutate driver state.

    Parameters
    ----------
    prod_batch : callable
        ``(n_walkers, nelec, 3) -> ...`` — typically the driver's
        batched local-energy evaluator (already vmapped + jit).
        Both ``_VMCDriverGTO`` and ``_VMCDriverNN`` pass their
        ``_local_energy_batch`` closure.
    nelec : int
        Number of electrons.
    free_mb : float or None
        Free GPU memory in MiB; ``None`` assumes 4096.
    mem_frac : float
        Fraction of free memory to target (default 0.75).

    Returns
    -------
    (int, float)
        ``(n_rec, bytes_per_walker)`` — recommended walker count
        at *mem_frac* of free GPU memory, and the per-walker
        byte estimate that produced it.
    """
    bytes_per_walker = None
    try:
        probe = jnp.zeros((1, nelec, 3))
        compiled = jax.jit(prod_batch).lower(probe).compile()
        analysis = compiled.memory_analysis()
        bytes_per_walker = (analysis.alias_size_in_bytes
                            + analysis.temp_size_in_bytes)
    except Exception:
        pass

    if not bytes_per_walker:
        bytes_per_walker = 0.5e6  # 0.5 MB fallback

    free_bytes = (free_mb or 4096.0) * 1e6 * mem_frac
    n_rec = int(free_bytes / bytes_per_walker)
    return max(10, n_rec), bytes_per_walker


def laplacian_linearize(
    f: Callable[[jax.Array], jax.Array],
) -> Callable[
    [jax.Array], tuple[jax.Array, jax.Array]
]:
    """O(N) Laplacian via ``jax.linearize`` + ``fori_loop``.

    Given a scalar function *f* of a flat coordinate vector,
    returns a function that computes ``(nabla^2 f, grad f)``.

    This is more efficient than the full Hessian approach
    ``jax.hessian`` which scales as O(N^2).

    Args:
        f: Scalar function of a 1-D coordinate array.

    Returns:
        Function ``(x) -> (laplacian, gradient)``.
    """
    def lap(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        n_coord = len(x)
        grad_f = jax.grad(f)
        df, grad_f_jvp = jax.linearize(grad_f, x)
        eye = jnp.eye(n_coord)
        d2f = (
            lambda i, val: val + grad_f_jvp(eye[i])[i]
        )
        d2f_sum = jax.lax.fori_loop(
            0, n_coord, d2f, 0.0,
        )
        return d2f_sum, df
    return lap
