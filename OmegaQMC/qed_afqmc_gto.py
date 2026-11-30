"""
Phaseless QED-AFQMC (Quantum Electrodynamics Auxiliary-Field QMC).

Extends the standard AFQMC to include coupling to a quantized cavity
photon mode via the Pauli-Fierz Hamiltonian in the dipole gauge.

Reference: arXiv:2410.18838 (Weber et al., 2025)

The integral preparation routine has moved to its canonical location:

* :func:`OmegaQMC.integrals.qed.prepare_qed_integrals`

Energy estimators and Green's functions shared with the plain AFQMC
driver are in:

* :mod:`OmegaQMC.observables.energy`
* :mod:`OmegaQMC.observables.greens`

Uses JAX + PySCF.
"""

import time

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm
from functools import partial

from OmegaQMC.utils import do_binning_analysis, stop_file_found
from OmegaQMC.observables.energy import (
    local_energy_1body,
    local_energy_2body,
    local_energy_multidet,
)
from OmegaQMC.observables.greens import (
    greens_function,
    greens_function_force_bias,
    greens_function_overlap,
    greens_function_multidet,
)
# th5: chunked variants for the multi-det QED path. These pull the
# per-det Green's functions in det_chunk_size slices to keep peak
# einsum intermediates bounded (~ chunk * nwalkers * nbasis^2)
# instead of the full ndet * nwalkers * nbasis^2.
from OmegaQMC.observables.greens_th4 import (
    greens_function_multidet as greens_function_multidet_chunked,
    greens_function_multidet_overlap_only,
    greens_function_multidet_chunked_full,
)
from OmegaQMC.observables.energy_th4 import (
    local_energy_multidet_shnew_chunked,
    qed_local_energy_multidet_walker_chunked,
)
from OmegaQMC.integrals.cholesky import (
    chunked_cholesky,
    half_rotate_cholesky,
    half_rotate_cholesky_multidet,
    DiskChol,
    _iter_chol_g_chunks,
)
from OmegaQMC.integrals.qed import (
    prepare_qed_integrals,
)
from OmegaQMC.afqmc_gto import (
    _apply_exp_vhs,
    _apply_exp_vhs_from_chol,
    orthogonalize_walkers,
    _update_weights_phaseless,
    _make_afqmc_sharding,
    WEIGHT_CLIP_FRACTION,
    FBBOUND_DEFAULT,
)


# ===================================================================
# Walker management
# ===================================================================

class QEDWalkers:
    """AFQMC walkers augmented with a photon coordinate q.

    Each walker carries (phia, phib, q) plus importance sampling metadata.
    """

    def __init__(self, trial_up, trial_dn, nwalkers, nbasis, nup, ndown,
                 q0=0.0):
        self.nwalkers = nwalkers
        self.nbasis = nbasis
        self.nup = nup
        self.ndown = ndown

        self.phia = jnp.tile(trial_up[None, :, :], (nwalkers, 1, 1))
        self.phib = jnp.tile(trial_dn[None, :, :], (nwalkers, 1, 1))
        self.weights = jnp.ones(nwalkers)
        self.overlap = jnp.ones(nwalkers, dtype=jnp.complex128)
        self.e_hybrid = jnp.zeros(nwalkers, dtype=jnp.complex128)
        self.log_detR = jnp.zeros(nwalkers)
        self.log_shift = jnp.zeros(nwalkers)

        # Photon displacement coordinate for each walker
        self.q = jnp.full(nwalkers, q0)


@jax.jit
def population_control_comb_qed(weights, phia, phib, q, rng_key,
                                e_hybrid=None):
    """Comb population control that also resamples the photon coordinate.

    Pure JAX so the gather stays on device — the previous numpy
    implementation forced a full GPU↔CPU round-trip of the
    walker matrices on every population-control step.

    Args:
        weights: shape (nwalkers,).
        phia: shape (nwalkers, nbasis, nup).
        phib: shape (nwalkers, nbasis, ndown).
        q: photon coordinate, shape (nwalkers,).
        rng_key: JAX random key.
        e_hybrid: Optional per-walker hybrid energy, shape (nwalkers,),
            resampled with the same indices as the walkers.

    Returns:
        weights_new, phia_new, phib_new, q_new, plus e_hybrid_new
        when ``e_hybrid`` is given.
    """
    nwalkers = weights.shape[0]
    total_weight = jnp.sum(weights)

    scale = total_weight / nwalkers
    weights_scaled = weights / scale

    cumsum = jnp.cumsum(weights_scaled)
    r = jax.random.uniform(rng_key)
    teeth = jnp.arange(nwalkers, dtype=cumsum.dtype) + r

    new_indices = jnp.searchsorted(cumsum, teeth)
    new_indices = jnp.clip(new_indices, 0, nwalkers - 1)

    phia_new = phia[new_indices]
    phib_new = phib[new_indices]
    q_new = q[new_indices]
    weights_new = jnp.ones(nwalkers, dtype=weights.dtype)

    if e_hybrid is not None:
        return (weights_new, phia_new, phib_new, q_new,
                e_hybrid[new_indices])
    return weights_new, phia_new, phib_new, q_new


# ===================================================================
# Estimators
# ===================================================================

@partial(jax.jit, static_argnames=[])
def qed_local_energy(h1e, Ga, Gb, Ghalfa, Ghalfb,
                     rchol_a, rchol_b, enuc,
                     q, dip_mo, omega, s, q0):
    """Compute QED-AFQMC local energy for all walkers.

    E_loc = E_1body + E_ep + E_2body + E_photon

    Args:
        h1e: bare one-body Hamiltonian (nbasis, nbasis).
        Ga, Gb: Green's functions (nwalkers, nbasis, nbasis).
        Ghalfa, Ghalfb: half-rotated GFs.
        rchol_a, rchol_b: half-rotated augmented Cholesky.
        enuc: nuclear repulsion energy.
        q: photon coordinate per walker (nwalkers,).
        dip_mo: dipole matrix in MO basis (nbasis, nbasis).
        omega: photon frequency.
        s: photon trial squeeze parameter.
        q0: photon trial displacement.

    Returns:
        e_tot, e_1b, e_2b, e_ph: per walker, shape (nwalkers,).
    """
    # Electronic one-body (q-independent part)
    e_1b_0 = local_energy_1body(h1e, Ga, Gb, enuc)

    # Electron-photon coupling: √Ω * q * Tr(d @ (Ga + Gb))
    tr_dip_a = jnp.einsum('pq,wqp->w', dip_mo, Ga)
    tr_dip_b = jnp.einsum('pq,wqp->w', dip_mo, Gb)
    e_ep = jnp.sqrt(omega) * q * (tr_dip_a + tr_dip_b)

    # Electronic two-body (includes DSE via augmented Cholesky)
    e_coul, e_exch = local_energy_2body(Ghalfa, Ghalfb, rchol_a, rchol_b)
    e_2b = e_coul - e_exch

    # Photon energy: E_ph = Ω/2 * (s - s²(q-q₀)² + q² - 1)
    # Derived from <f|H_ph|phi>/(<f|phi>) with Gaussian trial f(q)
    e_ph = omega / 2.0 * (s - s**2 * (q - q0)**2 + q**2 - 1.0)

    e_1b = e_1b_0 + e_ep
    e_tot = e_1b + e_2b + e_ph

    return e_tot, e_1b, e_2b, e_ph


# ===================================================================
# Propagation
# ===================================================================

def build_qed_propagator(h1e_mod_0, chol_qed, trial_up, trial_dn, dt,
                         chol_chunk_g=None, G_charge=None):
    """Build the q-independent part of the one-body propagator.

    The q-dependent contribution (√Ω * q * dip_mo) is applied dynamically
    via Taylor expansion during propagation. ``chol_qed`` may be either
    in‑memory (array) or a :class:`DiskChol`; in the latter case
    mf_shift and vhs_mf are accumulated in g‑chunks so the full
    augmented Cholesky tensor never lives in device memory.

    Args:
        h1e_mod_0: q-independent modified one-body Hamiltonian
            (nbasis, nbasis).
        chol_qed: augmented Cholesky vectors (naux+1, nbasis, nbasis).
        trial_up, trial_dn: trial orbitals.
        dt: imaginary time step.
        chol_chunk_g: g‑axis slab size for streaming. None uses the
            DiskChol's own chunk_g, or no chunking for arrays.
        G_charge: optional precomputed charge density (nbasis, nbasis) used
            for the mean-field subtraction. Defaults to the single-trial
            density ``trial_up trial_up† + trial_dn trial_dn†``; pass the
            CI-weighted density for a multi-determinant trial.

    Returns:
        dict with 'expH1_0', 'mf_shift', 'dt'.
    """
    if G_charge is None:
        G_trial_a = trial_up @ trial_up.T.conj()
        G_trial_b = trial_dn @ trial_dn.T.conj()
        G_charge = G_trial_a + G_trial_b

    naux = chol_qed.shape[0]
    nbasis = chol_qed.shape[1]

    # mf_shift[g] = 1j * sum_{p,q} chol_qed[g,p,q] * G_charge[q,p]
    mf_shift = jnp.zeros(naux, dtype=jnp.complex128)
    for g0, g1, chunk in _iter_chol_g_chunks(chol_qed, chol_chunk_g):
        chunk_j = jnp.asarray(chunk)
        contrib = 1j * jnp.einsum('gpq,qp->g', chunk_j, G_charge)
        mf_shift = mf_shift.at[g0:g1].set(contrib)

    # vhs_mf[p,q] = 1j * sum_g mf_shift[g] * chol_qed[g,p,q]
    vhs_mf = jnp.zeros((nbasis, nbasis), dtype=jnp.complex128)
    for g0, g1, chunk in _iter_chol_g_chunks(chol_qed, chol_chunk_g):
        chunk_j = jnp.asarray(chunk)
        vhs_mf = vhs_mf + 1j * jnp.einsum(
            'g,gpq->pq', mf_shift[g0:g1], chunk_j)

    H1_shifted_0 = h1e_mod_0 - vhs_mf
    expH1_0 = expm(-0.5 * dt * H1_shifted_0)

    return {
        'expH1_0': expH1_0,
        'mf_shift': mf_shift,
        'dt': dt,
    }


def propagate_photon(q, omega, dt, s, q0, rng_key):
    """Propagate photon coordinate by a half-step using exact HO kernel.

    The trial photon wavefunction is Gaussian:
        f(q) = (s/π)^{1/4} exp(-s(q - q₀)²/2)

    The exact harmonic oscillator propagator is used with importance
    sampling guided by the trial wavefunction.

    Args:
        q: photon coordinate per walker, shape (nwalkers,).
        omega: photon frequency.
        dt: FULL time step (this function applies a half-step).
        s: squeeze parameter.
        q0: coherent state displacement.
        rng_key: JAX random key.

    Returns:
        q_new: updated photon coordinate (nwalkers,).
        log_weight_ph: log of photon weight factor (nwalkers,).
        rng_key: consumed key.
    """
    delta = omega * dt / 2.0  # half-step parameter

    cosh_d = jnp.cosh(delta)
    tanh_d = jnp.tanh(delta)

    # Drift from trial wavefunction: ∂_q log f(q) = -s*(q - q0)
    drift = -s * (q - q0)

    # Proposal distribution: q' ~ N(mean, variance)
    q_mean = q / cosh_d + tanh_d * drift
    sigma = jnp.sqrt(tanh_d)

    rng_key, subkey = jax.random.split(rng_key)
    eta = jax.random.normal(subkey, shape=q.shape)
    q_new = q_mean + sigma * eta

    # Weight update (log scale) from importance sampling correction
    # log(f(q_new)/f(q))
    log_trial_ratio = -s / 2.0 * ((q_new - q0)**2 - (q - q0)**2)

    # Correction from the importance-sampled kernel (Eq. 16-17)
    correction = (q / cosh_d - q_new) * drift
    additional = -tanh_d / 2.0 * (-(drift**2) + q**2) + delta / 2.0

    log_weight_ph = (log_trial_ratio + correction + additional
                     - 0.5 * jnp.log(cosh_d))

    return q_new, log_weight_ph, rng_key


def _apply_exp_vhs_photon(coeff, mat, phia, phib, nmax, chunk_size):
    """Apply exp(coeff[w] * mat) to phia/phib in walker chunks.

    Caps peak memory of the photon‑coupling VHS at
    ``(chunk_size, nbasis, nbasis)`` instead of the full ``nwalkers``.
    """
    nw = phia.shape[0]
    if chunk_size is None or chunk_size >= nw:
        VHS = coeff[:, None, None] * mat[None, :, :]
        return _apply_exp_vhs(VHS, phia, nmax), _apply_exp_vhs(VHS, phib, nmax)

    a_chunks, b_chunks = [], []
    for start in range(0, nw, chunk_size):
        end = min(start + chunk_size, nw)
        VHS_c = coeff[start:end, None, None] * mat[None, :, :]
        a_chunks.append(_apply_exp_vhs(VHS_c, phia[start:end], nmax))
        b_chunks.append(_apply_exp_vhs(VHS_c, phib[start:end], nmax))
    return (jnp.concatenate(a_chunks, axis=0),
            jnp.concatenate(b_chunks, axis=0))


def propagate_qed_walkers(phia, phib, q, weights, overlap, e_hybrid,
                          propagator, chol_qed, rchol_a, rchol_b,
                          trial_up, trial_dn, eshift, rng_key,
                          dip_mo, omega, s, q0,
                          fbbound=None, exp_nmax=6,
                          walker_chunk_size=None, chol_chunk_g=None):
    """Propagate QED-AFQMC walkers by one time step.

    Suzuki-Trotter decomposition:
        e^{-dt H} ≈ e^{-dt/2 H_ph} · e^{-dt/2 H_1(q)} · e^{-dt H_2}
                     · e^{-dt/2 H_1(q)} · e^{-dt/2 H_ph}

    Args:
        phia, phib: walker orbitals.
        q: photon coordinate (nwalkers,).
        weights, overlap, e_hybrid: walker metadata.
        propagator: dict from build_qed_propagator.
        chol_qed: augmented Cholesky (naux+1, nbasis, nbasis).
        rchol_a, rchol_b: half-rotated augmented Cholesky.
        trial_up, trial_dn: trial orbitals.
        eshift: energy shift.
        rng_key: JAX random key.
        dip_mo: dipole matrix (nbasis, nbasis).
        omega: photon frequency.
        s, q0: photon trial parameters.
        fbbound: force bias bound.
        exp_nmax: Taylor order for two-body exponential.

    Returns:
        phia, phib, q, weights, overlap, e_hybrid, rng_key.
    """
    dt = propagator['dt']
    expH1_0 = propagator['expH1_0']
    mf_shift = propagator['mf_shift']
    nwalkers = phia.shape[0]
    naux = chol_qed.shape[0]

    if fbbound is None:
        fbbound = FBBOUND_DEFAULT

    # 0. Compute Green's function (for force bias)
    # (specialized: only Ghalf + overlap needed)
    Ghalfa, Ghalfb, ovlp = greens_function_force_bias(
        phia, phib, trial_up, trial_dn)

    # 1. First photon half-step
    q, log_wt_ph1, rng_key = propagate_photon(q, omega, dt, s, q0, rng_key)

    # 2. First half one-body: exp(-dt/2 * (H1_0 + √Ω*q*dip))
    #    Split: apply q-dependent Taylor first, then q-independent matrix
    coeff_1 = -0.5 * dt * jnp.sqrt(omega) * q  # (nwalkers,)
    phia, phib = _apply_exp_vhs_photon(
        coeff_1, dip_mo, phia, phib, 4, walker_chunk_size)
    phia = jnp.einsum('pq,wqn->wpn', expH1_0, phia)
    phib = jnp.einsum('pq,wqn->wpn', expH1_0, phib)

    # 3. Two-body propagation (same as standard AFQMC, with naux+1 fields)
    # Force bias
    vbias_a = jnp.einsum('giq,wiq->gw', rchol_a, Ghalfa)
    vbias_b = jnp.einsum('giq,wiq->gw', rchol_b, Ghalfb)
    vbias = vbias_a + vbias_b

    xbar = -jnp.sqrt(dt) * (1j * vbias - mf_shift[:, None])
    xbar = xbar.T  # (nwalkers, naux+1)

    # Bound force bias
    xbar_abs = jnp.abs(xbar)
    xbar = jnp.where(xbar_abs > fbbound, xbar * fbbound / xbar_abs, xbar)

    # Sample auxiliary fields
    rng_key, subkey = jax.random.split(rng_key)
    xi = jax.random.normal(subkey, shape=(nwalkers, naux))
    xshifted = xi - xbar

    # Weight correction factors
    cmf = -jnp.sqrt(dt) * jnp.einsum('wg,g->w', xshifted, mf_shift)
    cfb = (jnp.sum(xi * xbar, axis=1)
           - 0.5 * jnp.sum(xbar * xbar, axis=1))

    # Construct and apply VHS (chunked over walkers and g)
    phia, phib = _apply_exp_vhs_from_chol(
        xshifted, chol_qed, phia, phib, dt, exp_nmax,
        walker_chunk_size, chol_chunk_g)

    # 4. Second half one-body (reverse order for symmetric Trotter)
    phia = jnp.einsum('pq,wqn->wpn', expH1_0, phia)
    phib = jnp.einsum('pq,wqn->wpn', expH1_0, phib)
    coeff_2 = -0.5 * dt * jnp.sqrt(omega) * q  # use current q
    phia, phib = _apply_exp_vhs_photon(
        coeff_2, dip_mo, phia, phib, 4, walker_chunk_size)

    # 5. Second photon half-step
    q, log_wt_ph2, rng_key = propagate_photon(q, omega, dt, s, q0, rng_key)

    # 6. Weight update
    # Electronic part: phaseless approximation
    ovlp_new = greens_function_overlap(
        phia, phib, trial_up, trial_dn)
    weights_new, e_hybrid_new = _update_weights_phaseless(
        weights, ovlp, ovlp_new, cfb, cmf, e_hybrid, eshift, dt)

    # Photon part: multiply by exp(log_wt_ph1 + log_wt_ph2)
    ph_weight = jnp.exp(jnp.clip(log_wt_ph1 + log_wt_ph2, -10.0, 10.0))
    weights_new = weights_new * ph_weight

    return phia, phib, q, weights_new, ovlp_new, e_hybrid_new, rng_key


def qed_local_energy_multidet(h1e, Ga, Gb, Ghalfa_all, Ghalfb_all,
                              rchols_a, rchols_b, ci_coeffs,
                              ovlp_a_all, ovlp_b_all, enuc,
                              q, dip_mo, omega, s, q0,
                              det_chunk_size=None):
    """QED-AFQMC local energy for a multi-determinant trial.

    Multi-determinant analogue of :func:`qed_local_energy`. The electronic
    one- and two-body pieces use the CI-weighted mixed estimator
    (:func:`OmegaQMC.observables.energy.local_energy_multidet`); the
    electron-photon coupling uses the CI-aggregated Green's function; the
    photon term is the Gaussian-trial expression, identical to the
    single-determinant case.

    Returns:
        e_tot, e_1b, e_2b, e_ph: per walker, shape (nwalkers,).
    """
    if det_chunk_size is not None:
        e_elec, e_1b_elec, e_2b = local_energy_multidet_shnew_chunked(
            h1e, Ga, Gb, Ghalfa_all, Ghalfb_all,
            rchols_a, rchols_b, ci_coeffs,
            ovlp_a_all, ovlp_b_all, enuc,
            det_chunk_size=det_chunk_size)
    else:
        e_elec, e_1b_elec, e_2b = local_energy_multidet(
            h1e, Ga, Gb, Ghalfa_all, Ghalfb_all,
            rchols_a, rchols_b, ci_coeffs,
            ovlp_a_all, ovlp_b_all, enuc)

    # Electron-photon coupling: √Ω * q * Tr(d @ (Ga + Gb)) (aggregate GF)
    tr_dip_a = jnp.einsum('pq,wqp->w', dip_mo, Ga)
    tr_dip_b = jnp.einsum('pq,wqp->w', dip_mo, Gb)
    e_ep = jnp.sqrt(omega) * q * (tr_dip_a + tr_dip_b)

    # Photon energy (Gaussian trial), same as single-determinant case.
    e_ph = omega / 2.0 * (s - s**2 * (q - q0)**2 + q**2 - 1.0)

    e_1b = e_1b_elec + e_ep
    e_tot = e_elec + e_ep + e_ph
    return e_tot, e_1b, e_2b, e_ph


def propagate_qed_walkers_multidet(phia, phib, q, weights, overlap, e_hybrid,
                                   propagator, chol_qed, rchols_a, rchols_b,
                                   trials_up, trials_dn, ci_coeffs,
                                   eshift, rng_key, dip_mo, omega, s, q0,
                                   fbbound=None, exp_nmax=6,
                                   walker_chunk_size=None, chol_chunk_g=None,
                                   det_chunk_size=5):
    """Propagate QED-AFQMC walkers one step with a multi-determinant trial.

    Multi-determinant analogue of :func:`propagate_qed_walkers`. The photon
    half-steps and the photon-coupling one-body exponential are identical
    (walker-side, trial-independent); only the electronic force bias and the
    overlaps use the multi-determinant Green's function. The force bias is
    built from the CI-aggregated Green's function contracted with the
    augmented Cholesky tensor (streamed over g), exactly as in the non-QED
    multi-determinant propagator.

    Returns:
        phia, phib, q, weights, overlap, e_hybrid, rng_key.
    """
    dt = propagator['dt']
    expH1_0 = propagator['expH1_0']
    mf_shift = propagator['mf_shift']
    nwalkers = phia.shape[0]
    naux = chol_qed.shape[0]

    if fbbound is None:
        fbbound = FBBOUND_DEFAULT

    # 0. Multi-det Green's function (aggregate G for force bias; overlap)
    #    th5: chunked variant — peak working set scales with
    #    det_chunk_size, not ndet.
    Ga, Gb, ovlp = greens_function_multidet_chunked(
        phia, phib, trials_up, trials_dn, ci_coeffs,
        det_chunk_size=det_chunk_size)

    # 1. First photon half-step
    q, log_wt_ph1, rng_key = propagate_photon(q, omega, dt, s, q0, rng_key)

    # 2. First half one-body: photon coupling (Taylor) + q-independent matrix
    coeff_1 = -0.5 * dt * jnp.sqrt(omega) * q
    phia, phib = _apply_exp_vhs_photon(
        coeff_1, dip_mo, phia, phib, 4, walker_chunk_size)
    phia = jnp.einsum('pq,wqn->wpn', expH1_0, phia)
    phib = jnp.einsum('pq,wqn->wpn', expH1_0, phib)

    # 3. Two-body propagation: force bias from aggregate multi-det GF
    #    (streamed over the auxiliary axis g, like the non-QED multidet path).
    vbias_a_chunks, vbias_b_chunks = [], []
    for g0, g1, chunk in _iter_chol_g_chunks(chol_qed, chol_chunk_g):
        chunk_j = jnp.asarray(chunk)
        vbias_a_chunks.append(jnp.einsum('gpq,wqp->gw', chunk_j, Ga))
        vbias_b_chunks.append(jnp.einsum('gpq,wqp->gw', chunk_j, Gb))
    vbias = (jnp.concatenate(vbias_a_chunks, axis=0)
             + jnp.concatenate(vbias_b_chunks, axis=0))

    xbar = -jnp.sqrt(dt) * (1j * vbias - mf_shift[:, None])
    xbar = xbar.T  # (nwalkers, naux+1)
    xbar_abs = jnp.abs(xbar)
    xbar = jnp.where(xbar_abs > fbbound, xbar * fbbound / xbar_abs, xbar)

    rng_key, subkey = jax.random.split(rng_key)
    xi = jax.random.normal(subkey, shape=(nwalkers, naux))
    xshifted = xi - xbar

    cmf = -jnp.sqrt(dt) * jnp.einsum('wg,g->w', xshifted, mf_shift)
    cfb = (jnp.sum(xi * xbar, axis=1)
           - 0.5 * jnp.sum(xbar * xbar, axis=1))

    phia, phib = _apply_exp_vhs_from_chol(
        xshifted, chol_qed, phia, phib, dt, exp_nmax,
        walker_chunk_size, chol_chunk_g)

    # 4. Second half one-body (reverse order for symmetric Trotter)
    phia = jnp.einsum('pq,wqn->wpn', expH1_0, phia)
    phib = jnp.einsum('pq,wqn->wpn', expH1_0, phib)
    coeff_2 = -0.5 * dt * jnp.sqrt(omega) * q
    phia, phib = _apply_exp_vhs_photon(
        coeff_2, dip_mo, phia, phib, 4, walker_chunk_size)

    # 5. Second photon half-step
    q, log_wt_ph2, rng_key = propagate_photon(q, omega, dt, s, q0, rng_key)

    # 6. Weight update (electronic phaseless + photon importance weight)
    #    th5: only the new overlap is needed here — use the
    #    th4 overlap-only kernel.
    ovlp_new = greens_function_multidet_overlap_only(
        phia, phib, trials_up, trials_dn, ci_coeffs,
        det_chunk_size=det_chunk_size)
    weights_new, e_hybrid_new = _update_weights_phaseless(
        weights, ovlp, ovlp_new, cfb, cmf, e_hybrid, eshift, dt)
    ph_weight = jnp.exp(jnp.clip(log_wt_ph1 + log_wt_ph2, -10.0, 10.0))
    weights_new = weights_new * ph_weight

    return phia, phib, q, weights_new, ovlp_new, e_hybrid_new, rng_key


# ===================================================================
# Driver
# ===================================================================

class _QEDAFQMCDriverGTO:
    """Phaseless QED-AFQMC driver for cavity QED problems.

    Implements the dipole gauge Pauli-Fierz Hamiltonian coupled to
    a single photon mode (frequency omega, coupling vector lambda*epsilon).
    """

    def __init__(self, mf, omega, coupling_vec, dt=0.005, chol_cut=1e-5,
                 s=1.0, q0='auto', verbose=True,
                 chol_h5_path=None, chol_chunk_g=128,
                 use_qed_hf=True, proper_dse=True, trial=None,
                 det_chunk_size=5, fname_stop="qed_afqmc.STOP"):
        """Prepare QED integrals and build the propagator.

        The trial wavefunction is a product ``|Φ_el⟩ ⊗ f(q)`` (Eq. 19 of
        arXiv:2410.18838), where ``f(q) = (s/π)^{1/4} exp(-s(q-q₀)²/2)`` is
        the photon Gaussian.  Two choices make QED-AFQMC reproduce QED-FCI:

        * the electronic reference ``|Φ_el⟩`` is the cavity-relaxed
          **QED-Hartree-Fock** determinant (``use_qed_hf=True``) rather than
          plain RHF, and
        * the photon trial is the dipole-gauge coherent state, i.e. centred
          at ``q₀ = -⟨D⟩/√Ω`` (``q0='auto'``) instead of the origin.

        Together with the proper-DSE integrals (see ``proper_dse``), these
        reduce the phaseless bias to the sub-mHa level reported in the paper.

        Args:
            mf: PySCF mean-field object (must have run kernel()).
            omega: Photon frequency in Hartree.
            coupling_vec: Light-matter coupling vector (3,). Direction gives
                polarization ε, magnitude gives coupling strength λ.
            dt: Imaginary time step.
            chol_cut: Cholesky decomposition threshold.
            s: Photon trial squeeze parameter (default 1.0 for dipole gauge).
            q0: Photon trial displacement.  ``'auto'`` (default) sets the
                dipole-gauge coherent-state value ``q₀ = -⟨D⟩/√Ω`` from the
                reference determinant's dipole; pass a float to override.
            verbose: Print progress.
            chol_h5_path: If set, the augmented MO‑basis Cholesky tensor
                is stored in this HDF5 file (dataset ``chol_mo``) and
                streamed in g‑chunks during the run. Default None keeps
                ``chol_qed`` in RAM.
            chol_chunk_g: Slab size along the auxiliary axis for disk
                reads. Default 128.
            use_qed_hf: If True (default), run QED-Hartree-Fock and use its
                cavity-relaxed orbitals for the electronic trial and the
                integral MO basis.  Falls back to ``mf.mo_coeff`` for
                open-shell systems or zero coupling.
            proper_dse: If True (default), use the exact (quadrupole) form of
                the dipole self-energy so the Hamiltonian matches QED-FCI in
                any basis.  See :func:`prepare_qed_integrals`.
            trial: Multi-determinant QED-CASSCF trial dict from
                :func:`OmegaQMC.addons.qed_casscf.to_afqmc_trial`, or None
                (default) for the single-determinant QED-HF trial.  When
                given, the integral MO basis is taken from the trial's
                cavity-relaxed CASSCF orbitals (``trial['mo_coeff']``), the
                electronic trial is the CI expansion, and the photon trial
                is the coherent state centred at ``trial['q0']`` (used when
                ``q0='auto'``).
            fname_stop: Soft-stop file, normally ``<prefix>.STOP``
                from the factory.  Once it is created, the run stops
                at the end of the current production block and the
                file is removed.  None disables the check.
        """
        self.mf = mf
        self.dt = dt
        self.omega = float(omega)
        self.s = float(s)
        self.verbose = verbose
        self.fname_stop = fname_stop
        self.chol_chunk_g = chol_chunk_g
        self.multidet = trial is not None
        self.det_chunk_size = int(det_chunk_size)

        # A QED-AFQMC trial must be cavity-aware: built from QED-CASSCF
        # (DSE-relaxed orbitals + cavity-dressed CI + coherent-state photon
        # displacement). A bare HF/CASSCF trial omits the dipole self-energy
        # orbital relaxation and the q0 = -<D>/sqrt(Omega) displacement, so it
        # is unphysical for the Pauli-Fierz Hamiltonian — reject it.
        if self.multidet and not trial.get('cavity', False):
            raise ValueError(
                "QED-AFQMC requires a cavity-aware trial. The supplied trial "
                "is not marked 'cavity'; build it with "
                "OmegaQMC.addons.qed_casscf.to_afqmc_trial(run_qed_casscf(...)). "
                "A bare (non-QED) HF/CASSCF trial omits the dipole "
                "self-energy orbital relaxation and the coherent-state photon "
                "displacement, so it is unphysical for the Pauli-Fierz "
                "Hamiltonian.")
        
        if verbose:
            print("Preparing QED-AFQMC integrals...")
            t0 = time.time()

        # Cavity-relaxed (QED-HF) reference orbitals, when requested and
        # applicable.  For open-shell systems or zero coupling we keep the
        # supplied mean-field orbitals (QED-HF reduces to RHF at λ=0).
        mol = mf.mol
        lam = float(jnp.linalg.norm(jnp.asarray(coupling_vec, dtype=float)))
        mo_coeff = None
        self.e_qed_hf = None
        self.use_qed_hf = bool(use_qed_hf)
        if (use_qed_hf and lam > 0.0
                and mol.nelec[0] == mol.nelec[1]):
            from OmegaQMC.addons.qed_hf import run_qed_hf
            qedhf = run_qed_hf(mol, omega, tuple(float(c) for c in coupling_vec))
            mo_coeff = np.asarray(qedhf['C'])
            self.e_qed_hf = float(qedhf['E_qed_hf'])
            if verbose:
                print(f"  Using QED-HF reference: E_QED-HF = "
                      f"{self.e_qed_hf:.10f}")
        elif use_qed_hf and lam > 0.0 and verbose:
            print("  QED-HF reference unavailable (open shell); "
                  "using mf.mo_coeff")

        # A multi-determinant trial supplies its own (cavity-relaxed CASSCF)
        # orbitals; use them for the integral MO basis.  The QED-HF run above
        # is still used only for the reported reference energy ``e_qed_hf``.
        if self.multidet:
            mo_coeff = np.asarray(trial['mo_coeff'])
            if verbose:
                print(f"  Multi-det QED-CASSCF trial: "
                      f"{int(trial['ndet'])} determinants")

        integrals = prepare_qed_integrals(
            mf, omega, coupling_vec, chol_cut=chol_cut,
            chol_h5_path=chol_h5_path, chol_chunk_g=chol_chunk_g,
            mo_coeff=mo_coeff, proper_dse=proper_dse)
        self.h1e = integrals['h1e']
        self.h1e_mod_0 = integrals['h1e_mod_0']
        self.chol_qed = integrals['chol_qed']
        self.dip_mo = integrals['dip_mo']
        self.enuc = integrals['enuc']
        self.nbasis = integrals['nbasis']
        self.nup = integrals['nup']
        self.ndown = integrals['ndown']
        self.mo_coeff = integrals['mo_coeff']
        self.naux = self.chol_qed.shape[0]  # naux_coulomb + 1 (DSE)

        # Photon trial displacement.  In the dipole gauge the photon relaxes
        # to the coherent state that minimises √Ω q ⟨D⟩ + (Ω/2) q², i.e.
        # q₀ = -⟨D⟩/√Ω, where ⟨D⟩ = Tr[d (Ga+Gb)] is the reference dipole
        # (sum of occupied diagonal dipole elements for the identity trial).
        if isinstance(q0, str) and q0 == 'auto':
            if self.multidet:
                # Multi-det trial carries its own coherent-state displacement
                # -⟨D̂⟩/√Ω computed from the full CASSCF electronic dipole.
                self.q0 = float(trial['q0'])
            else:
                dip_diag = jnp.diag(self.dip_mo)
                d_exp = float(jnp.sum(dip_diag[:self.nup])
                              + jnp.sum(dip_diag[:self.ndown]))
                self.q0 = (-d_exp / np.sqrt(self.omega)
                           if self.omega > 0 else 0.0)
        else:
            self.q0 = float(q0)
        q0 = self.q0

        if verbose:
            print(f"  nbasis={self.nbasis}, nup={self.nup}, "
                  f"ndown={self.ndown}, naux={self.naux} (incl. DSE)")
            print(f"  omega={self.omega:.4f} Ha, "
                  f"||coupling_vec||={float(jnp.linalg.norm(jnp.array(coupling_vec))):.6f}")
            print(f"  Integral preparation took {time.time()-t0:.2f} s")
            if isinstance(self.chol_qed, DiskChol):
                print(f"  chol_qed stored on disk: {self.chol_qed.path} "
                      f"(chunk_g={self.chol_chunk_g})")

        # Trial wavefunction: (HF or multi-det CASSCF) electronic part
        # tensored with the Gaussian photon trial f(q).
        if self.multidet:
            self.ci_coeffs = jnp.asarray(trial['ci_coeffs'])

            # Build stacked trial matrices from occupation indices, in the
            # CASSCF MO basis (= the integral MO basis here).
            eye = jnp.eye(self.nbasis)
            self.trials_up = eye[:, jnp.asarray(trial['occ_up'])].transpose(
                1, 0, 2)
            self.trials_dn = eye[:, jnp.asarray(trial['occ_dn'])].transpose(
                1, 0, 2)

            # Dominant determinant seeds the walkers.
            self.trial_up = self.trials_up[0]
            self.trial_dn = self.trials_dn[0]

            # Per-det half-rotated augmented Cholesky.
            self.rchols_a, self.rchols_b = half_rotate_cholesky_multidet(
                self.chol_qed, self.trials_up, self.trials_dn,
                chunk_g=chol_chunk_g)

            # CI-weighted charge density for the propagator mean-field shift.
            ci_abs2 = jnp.abs(self.ci_coeffs) ** 2
            ci_abs2 = ci_abs2 / jnp.sum(ci_abs2)
            G_charge = jnp.einsum(
                'd,dpi,dqi->pq', ci_abs2,
                self.trials_up, self.trials_up.conj())
            G_charge = G_charge + jnp.einsum(
                'd,dpi,dqi->pq', ci_abs2,
                self.trials_dn, self.trials_dn.conj())

            if verbose:
                print(f"  rchols_a shape: {self.rchols_a.shape}, "
                      f"rchols_b shape: {self.rchols_b.shape}")

            self.propagator = build_qed_propagator(
                self.h1e_mod_0, self.chol_qed,
                self.trial_up, self.trial_dn, dt,
                chol_chunk_g=chol_chunk_g, G_charge=G_charge)
        else:
            self.trial_up = jnp.eye(self.nbasis, self.nup)
            self.trial_dn = jnp.eye(self.nbasis, self.ndown)

            # Half-rotate augmented Cholesky
            self.rchol_a, self.rchol_b = half_rotate_cholesky(
                self.chol_qed, self.trial_up, self.trial_dn,
                chunk_g=chol_chunk_g)

            if verbose:
                print(f"  rchol_a shape: {self.rchol_a.shape}, "
                      f"rchol_b shape: {self.rchol_b.shape}")

            # Build propagator (q-independent part)
            self.propagator = build_qed_propagator(
                self.h1e_mod_0, self.chol_qed,
                self.trial_up, self.trial_dn, dt,
                chol_chunk_g=chol_chunk_g)

        if verbose:
            print(f"  E_HF = {float(mf.e_tot):.10f}")
            print(f"  dt = {dt}, s = {s}, q0 = {q0}")

    def __call__(self, rng_key=None, num_walkers=100, num_blocks=100,
                 num_steps_per_block=25, stabilize_freq=5,
                 pop_control_freq=5, num_blocks_equil=10,
                 walker_chunk_size=None):
        """Run the QED-AFQMC simulation.

        Args:
            rng_key: JAX random key. If None, uses key(42).
            num_walkers: Number of walkers.
            num_blocks: Number of measurement blocks.
            num_steps_per_block: MC steps per block.
            stabilize_freq: QR reorthogonalization frequency.
            pop_control_freq: Population control frequency.
            num_blocks_equil: Number of equilibration blocks.
            walker_chunk_size: If not None, build/apply both the
                two‑body VHS and the photon‑coupling VHS_q in chunks of
                this many walkers. Caps peak memory of the
                ``(nwalkers, nbasis, nbasis)`` VHS tensors.

        Returns:
            dict with energy statistics and photon observables, and
            'stop_reason': 'num_blocks', or 'stop_file' if the
            soft-stop file ``fname_stop`` ended the run early.
        """
        if rng_key is None:
            rng_key = jax.random.key(42)

        verbose = self.verbose
        if verbose:
            print(f"  num_walkers = {num_walkers}")

        # Initialize walkers
        walkers = QEDWalkers(self.trial_up, self.trial_dn,
                             num_walkers, self.nbasis,
                             self.nup, self.ndown, q0=self.q0)
        phia = walkers.phia
        phib = walkers.phib
        q = walkers.q
        weights = walkers.weights
        overlap = walkers.overlap
        e_hybrid = jnp.zeros(num_walkers, dtype=jnp.complex128)

        phi_sharding, scalar_sharding = _make_afqmc_sharding(num_walkers)
        if phi_sharding is not None:
            phia = jax.device_put(phia, phi_sharding)
            phib = jax.device_put(phib, phi_sharding)
            weights = jax.device_put(weights, scalar_sharding)
            overlap = jax.device_put(overlap, scalar_sharding)
            e_hybrid = jax.device_put(e_hybrid, scalar_sharding)
            q = jax.device_put(q, scalar_sharding)
        if verbose and phi_sharding is not None:
            print(f"  Sharding {num_walkers} walkers across "
                  f"{len(jax.devices())} devices")

        # Main QMC loop
        total_blocks = num_blocks_equil + num_blocks
        energy_blocks = []
        q_mean_blocks = []
        e_ph_blocks = []
        eshift = 0.0
        step_count = 0

        if verbose:
            print(f"\nStarting QED-AFQMC: {num_blocks_equil} eqlb + "
                  f"{num_blocks} prod blocks")
            print(f"  {num_steps_per_block} steps/block, "
                  f"stabilize every {stabilize_freq} steps")
            print("-" * 109)
            print(f"{'Block':>6} {'E_total':>16} {'E_shift':>16} "
                  f"{'<q>':>10} {'E_ph':>12} {'W_sum':>10} "
                  f"{'weight_block':>16} {'Δt_block':>16}")
            print("-" * 109)

        # Wall time between successive block records.
        t_prev = time.perf_counter()
        stop_reason = 'num_blocks'
        for iblock in range(total_blocks):
            # On-device accumulators — reduces per-step
            # GPU↔CPU sync to one per block.
            acc_weight = jnp.zeros((), dtype=jnp.float64)
            acc_ehybrid = jnp.zeros((), dtype=jnp.float64)

            for istep in range(num_steps_per_block):
                step_count += 1

                # QR reorthogonalization
                if step_count % stabilize_freq == 0:
                    phia, phib, log_detR, _ = orthogonalize_walkers(
                        phia, phib)
                    overlap = overlap / jnp.exp(log_detR)

                # Propagate one step (QED)
                rng_key, step_key = jax.random.split(rng_key)
                if self.multidet:
                    phia, phib, q, weights, overlap, e_hybrid, _ = \
                        propagate_qed_walkers_multidet(
                            phia, phib, q, weights, overlap, e_hybrid,
                            self.propagator, self.chol_qed,
                            self.rchols_a, self.rchols_b,
                            self.trials_up, self.trials_dn, self.ci_coeffs,
                            eshift, step_key,
                            self.dip_mo, self.omega, self.s, self.q0,
                            walker_chunk_size=walker_chunk_size,
                            chol_chunk_g=self.chol_chunk_g,
                            det_chunk_size=self.det_chunk_size)
                else:
                    phia, phib, q, weights, overlap, e_hybrid, _ = \
                        propagate_qed_walkers(
                            phia, phib, q, weights, overlap, e_hybrid,
                            self.propagator, self.chol_qed,
                            self.rchol_a, self.rchol_b,
                            self.trial_up, self.trial_dn, eshift, step_key,
                            self.dip_mo, self.omega, self.s, self.q0,
                            walker_chunk_size=walker_chunk_size,
                            chol_chunk_g=self.chol_chunk_g)

                # Clip weights (skip step 1)
                if step_count > 1:
                    total_weight = jnp.sum(jnp.abs(weights))
                    wbound = total_weight * WEIGHT_CLIP_FRACTION
                    weights = jnp.clip(weights, 0.0, wbound)

                # Population control (QED: also resamples q)
                if step_count % pop_control_freq == 0:
                    rng_key, pc_key = jax.random.split(rng_key)
                    weights, phia, phib, q, e_hybrid = \
                        population_control_comb_qed(
                            weights, phia, phib, q, pc_key,
                            e_hybrid=e_hybrid)
                    if phi_sharding is not None:
                        phia = jax.device_put(phia, phi_sharding)
                        phib = jax.device_put(phib, phi_sharding)
                        weights = jax.device_put(weights, scalar_sharding)
                        q = jax.device_put(q, scalar_sharding)
                        e_hybrid = jax.device_put(e_hybrid, scalar_sharding)

                # Accumulate for eshift on-device — single
                # host sync at end of block instead of per step.
                w_abs = jnp.abs(weights)
                acc_weight = acc_weight + jnp.sum(w_abs)
                acc_ehybrid = acc_ehybrid + jnp.sum(
                    w_abs * e_hybrid.real)

            # End of block: compute energy
            if self.multidet:
                Ga, Gb, Ghalfa_all, Ghalfb_all, _, ovlp_a_all, ovlp_b_all = \
                    greens_function_multidet_chunked_full(
                        phia, phib, self.trials_up, self.trials_dn,
                        self.ci_coeffs,
                        det_chunk_size=self.det_chunk_size)
                e_tot, e_1b, e_2b, e_ph = \
                    qed_local_energy_multidet_walker_chunked(
                        qed_local_energy_multidet,
                        self.h1e, Ga, Gb, Ghalfa_all, Ghalfb_all,
                        self.rchols_a, self.rchols_b, self.ci_coeffs,
                        ovlp_a_all, ovlp_b_all, self.enuc,
                        q, self.dip_mo, self.omega, self.s, self.q0,
                        det_chunk_size=self.det_chunk_size,
                        walker_chunk_size=walker_chunk_size)
            else:
                Ga, Gb, Ghalfa, Ghalfb, _ = greens_function(
                    phia, phib, self.trial_up, self.trial_dn)

                e_tot, e_1b, e_2b, e_ph = qed_local_energy(
                    self.h1e, Ga, Gb, Ghalfa, Ghalfb,
                    self.rchol_a, self.rchol_b, self.enuc,
                    q, self.dip_mo, self.omega, self.s, self.q0)

            w = jnp.abs(weights)
            w_sum = jnp.sum(w)
            e_block = float(jnp.sum(w * e_tot.real) / w_sum)
            # Effective number of samples behind the weighted block
            # energy: the Kish size (sum w)^2 / sum w^2 of the walker
            # weights (num_walkers when all weights are equal).
            weight_block = w_sum * w_sum / jnp.sum(w * w)
            energy_blocks.append(e_block)

            # Photon observables
            q_mean = float(jnp.sum(w * q) / w_sum)
            q_mean_blocks.append(q_mean)
            e_ph_block = float(jnp.sum(w * e_ph.real) / w_sum)
            e_ph_blocks.append(e_ph_block)

            # Update energy shift — single host sync per block.
            acc_weight_h = float(acc_weight)
            if acc_weight_h > 1e-10:
                eshift = float(acc_ehybrid) / acc_weight_h

            if verbose:
                is_eqlb = iblock < num_blocks_equil
                phase = "EQ" if is_eqlb else "  "
                t_now = time.perf_counter()
                print(f"{phase}{iblock:4d} {e_block:16.10f} "
                      f"{float(eshift):16.10f} "
                      f"{q_mean:10.4f} {e_ph_block:12.6f} "
                      f"{float(w_sum):10.4f} "
                      f"{float(weight_block):>16.8e} "
                      f"{t_now - t_prev:>16.6f}")
                t_prev = t_now

            # Soft stop: fname_stop ends the run after this
            # production block.
            if (iblock >= num_blocks_equil
                    and stop_file_found(self.fname_stop)
                    and iblock < total_blocks - 1):
                stop_reason = 'stop_file'
                if verbose:
                    print(f"Found {self.fname_stop}: stopping after "
                          f"block {iblock}")
                break

        # Analyze results
        energy_blocks = np.array(energy_blocks)
        prod_energies = energy_blocks[num_blocks_equil:]

        e_mean, e_err, e_std, kappa = do_binning_analysis(
            jnp.array(prod_energies))

        q_mean_prod = np.array(q_mean_blocks[num_blocks_equil:])
        e_ph_prod = np.array(e_ph_blocks[num_blocks_equil:])

        # Reference energy for the correlation energy: the QED-HF energy
        # when a cavity-relaxed reference was used, else plain HF.
        e_ref = self.e_qed_hf if self.e_qed_hf is not None \
            else float(self.mf.e_tot)

        if verbose:
            print("-" * 109)
            print(f"E_HF       = {float(self.mf.e_tot):.10f}")
            if self.e_qed_hf is not None:
                print(f"E_QED-HF   = {float(self.e_qed_hf):.10f}")
            print(f"E_QED-AFQMC = {float(e_mean):.10f} +/- "
                  f"{float(e_err):.10f}")
            print(f"E_corr     = {float(e_mean) - e_ref:.10f}")
            print(f"<q>        = {float(np.mean(q_mean_prod)):.6f}")
            print(f"E_photon   = {float(np.mean(e_ph_prod)):.6f}")
            print(f"kappa      = {float(kappa):.2f}")

        return {
            'energy_blocks': energy_blocks,
            'energy_mean': float(e_mean),
            'energy_err': float(e_err),
            'energy_std': float(e_std),
            'kappa': float(kappa),
            'ehf': float(self.mf.e_tot),
            'e_qed_hf': self.e_qed_hf,
            'q0': float(self.q0),
            'q_mean': float(np.mean(q_mean_prod)),
            'e_photon_mean': float(np.mean(e_ph_prod)),
            'q_mean_blocks': np.array(q_mean_blocks),
            'e_ph_blocks': np.array(e_ph_blocks),
            'stop_reason': stop_reason,
        }

    def close(self):
        """Release the disk‑backed Cholesky HDF5 file, if any."""
        if isinstance(self.chol_qed, DiskChol):
            self.chol_qed.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def get_qed_afqmc_func(mf, omega, coupling_vec, dt=0.005, chol_cut=1e-5,
                       s=1.0, q0='auto', verbose=True,
                       chol_h5_path=None, chol_chunk_g=128,
                       use_qed_hf=True, proper_dse=True, trial=None,
                       det_chunk_size=5, prefix='qed_afqmc'):
    """Create a reusable QED-AFQMC driver.

    By default the driver uses the cavity-relaxed QED-Hartree-Fock
    determinant as the electronic trial, the exact (quadrupole) dipole
    self-energy, and the dipole-gauge coherent-state photon displacement
    ``q₀ = -⟨D⟩/√Ω``.  With these defaults QED-AFQMC reproduces QED-FCI to
    within the (sub-mHa) phaseless bias.

    Args:
        mf: PySCF mean-field object (must have run kernel()).
        omega: Photon frequency in Hartree.
        coupling_vec: Light-matter coupling vector (3,). Direction gives
            polarization ε, magnitude gives coupling strength λ.
        dt: Imaginary time step (default 0.005).
        chol_cut: Cholesky decomposition threshold.
        s: Photon trial squeeze parameter (1.0 for dipole gauge).
        q0: Photon trial displacement.  ``'auto'`` (default) uses the
            coherent-state value ``-⟨D⟩/√Ω``; pass a float to override.
        verbose: Print progress.
        chol_h5_path: If set, augmented MO‑basis Cholesky lives in this
            HDF5 file and is streamed in g‑chunks during the run.
        chol_chunk_g: Slab size along the auxiliary axis for disk reads.
        use_qed_hf: If True (default), use QED-HF cavity-relaxed orbitals
            for the electronic trial / integral basis.
        proper_dse: If True (default), use the exact (quadrupole) DSE so the
            Hamiltonian matches QED-FCI in any basis.
        trial: Multi-determinant QED-CASSCF trial dict from
            :func:`OmegaQMC.addons.qed_casscf.to_afqmc_trial`, or None
            (default) for the single-determinant QED-HF trial.
        prefix: Stem of the soft-stop file ``<prefix>.STOP``.  Once
            it is created, the run stops at the end of the current
            production block and the file is removed.  Default
            ``"qed_afqmc"``.

    Returns:
        _QEDAFQMCDriverGTO instance (callable).
    """
    fname_stop = prefix + ".STOP"
    return _QEDAFQMCDriverGTO(mf, omega, coupling_vec, dt=dt,
                              chol_cut=chol_cut, s=s, q0=q0,
                              verbose=verbose,
                              chol_h5_path=chol_h5_path,
                              chol_chunk_g=chol_chunk_g,
                              use_qed_hf=use_qed_hf,
                              proper_dse=proper_dse, trial=trial,
                              det_chunk_size=det_chunk_size,
                              fname_stop=fname_stop)
