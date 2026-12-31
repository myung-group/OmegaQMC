"""Nuclear force gradient computation, storage, and
PGCS post-processing.

:func:`vmc_gto_gradients` / :func:`vmc_nn_gradients_zvzb`
build JIT-compiled callables that evaluate the
decomposed per-walker gradient components
(Hellmann-Feynman, kinetic, :math:`\\log|\\psi|`) for
GTO and NN trial wavefunctions respectively.

Estimators, selected by the drivers' ``force_warp`` argument:

* GTO, ``'swct'`` (default): space-warp coordinate
  transformation (SWCT), with ``gr_scheme`` weights.
* NN, ``'swct'``: SWCT with distance weights, differentiating the
  local energy along the warp (Qian, Fu, Ren and Chen, J. Chem.
  Phys. 157, 164104 (2022), Eq. 14);
  :func:`vmc_nn_gradients_swct`.
* GTO or NN, ``'fast_warp'``: the same space warp with every
  kinetic-energy derivative removed by Hermiticity (Qian, Li and
  Chen, Faraday Discuss. 254, 529 (2024));
  :func:`vmc_nn_gradients_fast_warp` for NN trials.
* NN, ``None`` (default): the no-warp ZVZB estimator
  :func:`vmc_nn_gradients_zvzb`.

All write the same three components, so storage and
post-processing do not depend on the choice.

:func:`save_gto_gradients` / :func:`save_nn_gradients`
accumulate and write per-block gradient data
(reference + optional symmetry-related secondary
configurations) to HDF5 using a shared schema.

:func:`postproc_h5_pgcs` reads either HDF5 file and
applies Point Group Correlated Sampling (PGCS) to
obtain symmetry-averaged nuclear force estimates.
"""

import sys

import ast
import os
import re
import warnings
from datetime import datetime

import jax
import h5py
import numpy as np
import jax.numpy as jnp
from pyscf.data.nist import BOHR          # Angstrom per Bohr

from ..grd_store import (
    DEFAULT_GRD_NUM_GROUPS,
    PGCS_SCREEN_THRESHOLD,
    GroupedReader,
    file_block_nums,
    file_combo_labels,
    old_fallback_lines,
    grd_storage_of,
    write_block,
)
from ..utils import (
    CS_ESS_MIN,
    MIN_BINS_PER_STATE,
    block_kappas,
    blue_bin_size,
    blue_combine_states,
    fft_block_error,
    compute_torque_with_error,
    cs_selection_lines,
    equilibration_length,
    select_cs_states,
)

# Screen of the PGCS secondary-state samples (see _screen_image).
PSI2_RATIO_THRESHOLD = PGCS_SCREEN_THRESHOLD


def _screen_image(log_psi_trans, log_psi_orig, batch_trans, batch_orig):
    """Weights of one batch of PGCS images, with the zero-weight screen.

    Returns ``(batch, weight)``: the image ``T R`` with weight
    ``psi^2(T R) / psi^2(R)`` where that ratio is finite and above
    :data:`PSI2_RATIO_THRESHOLD`, else ``R`` with weight 0.  Taking
    ``R`` keeps a pathological image (an electron on a nucleus) from
    putting inf or nan into the force terms, and weight 0 removes the
    sample from every estimate ``sum w X / sum w``.  The screen drops
    at most a fraction :data:`PSI2_RATIO_THRESHOLD` of the probability
    mass (the region where ``psi^2(T R) <= t psi^2(R)`` has mass at
    most ``t``).  An earlier version gave screened samples weight 1
    at ``R``, mixing reference samples into the image estimates.
    """
    psi2_ratio = jnp.exp(2.0 * (log_psi_trans - log_psi_orig))
    safe = jnp.isfinite(psi2_ratio) & (psi2_ratio > PSI2_RATIO_THRESHOLD)
    batch = jnp.where(safe[:, None, None], batch_trans, batch_orig)
    return batch, jnp.where(safe, psi2_ratio, 0.0)


def _weighted_block_energy(w, e_loc):
    """``sum w E_L / sum w`` of one block; ``nan`` if ``sum w = 0``."""
    sw = float(jnp.sum(w))
    if not sw > 0.0:
        return float('nan')
    return float(jnp.sum(w * e_loc)) / sw

# Space-warp choices for the nuclear-force estimators.  ``None`` is no
# warp (the no-SWCT estimator, NN only); ``'swct'`` differentiates
# every local-energy term along the space-warp coordinate
# transformation; ``'fast_warp'`` keeps the same warp but
# removes all derivatives of the kinetic energy by Hermiticity
# (Qian, Li and Chen, Faraday Discuss. 254, 529 (2024), SI Eq. 19).
FORCE_WARPS_GTO = ('swct', 'fast_warp')
FORCE_WARPS_NN = (None, 'swct', 'fast_warp')


# ---------------------------------------------------------------------
# Space-warp helpers shared by the GTO and NN estimators
# ---------------------------------------------------------------------
def _warp_weights_distance_vg(elec_crds, nuc_crds, eps):
    """Distance-based space-warp weights and their gradients.

    ``w[e, n] = d_en^-4 / sum_m d_em^-4`` (Filippi-Umrigar
    ``f(r) = r^-4``) and ``diag_grad[e, n, K] = dw[e, n] / dr[e, K]``.
    Each electron's weights depend only on its own coordinate, so
    this electron-diagonal gradient is the whole Jacobian.
    """
    diff = elec_crds[:, None, :] - nuc_crds[None, :, :]
    d2 = jnp.sum(diff * diff, axis=-1)
    d = jnp.sqrt(d2)
    d_safe = jnp.where(d < eps, eps, d)
    # g[e,n] = d^{-4}
    g = d_safe ** (-4.0)
    G = jnp.sum(g, axis=-1, keepdims=True)
    w = g / G
    # ∂g[e,n]/∂r[e,K] = −4 d^{-5} ê_K = −4 g · diff_K / d²
    # The inactive ``d < eps`` clamp zeroes the gradient
    # at coincident e–n positions (matches the original
    # scheme's behavior under autodiff of the clamp).
    active = (d >= eps)
    inv_d2 = jnp.where(active, 1.0 / (d_safe * d_safe), 0.0)
    dg = -4.0 * g[..., None] * diff * inv_d2[..., None]
    dG = jnp.sum(dg, axis=1, keepdims=True)
    diag_grad = (dg - w[..., None] * dG) / G[..., None]
    return w, diag_grad


def _warp_weight_laplacian(weights_vg, elec_crds):
    """Electron Laplacian ``lap[e, n] = nabla_e^2 w[e, n]``.

    *weights_vg* maps ``elec_crds`` ``(n_e, 3)`` to
    ``(w, diag_grad)`` as :func:`_warp_weights_distance_vg` does.
    Because ``w[e]`` depends only on electron ``e``, one ``jax.jvp``
    with tangent ``e_K`` on *every* electron at once gives
    ``d/dr[e, K]`` of ``diag_grad[e]`` with no cross-electron
    mixing; three of them give the Laplacian.
    """
    def _diag_grad(x):
        return weights_vg(x)[1]

    lap = 0.0
    for k in range(3):
        tangent = jnp.zeros_like(elec_crds).at[:, k].set(1.0)
        _, d_dg = jax.jvp(_diag_grad, (elec_crds,), (tangent,))
        lap = lap + d_dg[..., k]
    return lap


def _logpsi_grad_hessian_blocks(logpsi_of_flat, elec_crds):
    """Electron gradient and same-electron Hessian blocks of ln|psi|.

    Returns ``g`` ``(n_e, 3)`` and ``hblk`` ``(n_e, 3, 3)`` with
    ``hblk[i, a, b] = d^2 ln|psi| / dr[i, a] dr[i, b]``, taken from
    the full ``3 n_e x 3 n_e`` Hessian (``jax.jacfwd`` over
    ``jax.grad``, i.e. ``3 n_e`` Hessian-vector products).  The
    electron order is that of *elec_crds*, which must match the
    space-warp weights.
    """
    n_e = elec_crds.shape[0]

    def _grad_with_aux(x):
        gx = jax.grad(logpsi_of_flat)(x)
        return gx, gx

    hess, g_flat = jax.jacfwd(_grad_with_aux, has_aux=True)(
        elec_crds.reshape(-1),
    )
    h4 = hess.reshape(n_e, 3, n_e, 3)
    idx = jnp.arange(n_e)
    return g_flat.reshape(n_e, 3), h4[idx, :, idx, :]


def _fast_warp_terms(w, dw, lap_w, g, hblk):
    """Kinetic-free warp terms of the fast-warp estimator.

    With ``w``, ``dw`` and ``lap_w`` the space-warp weights, their
    electron gradients and Laplacians, ``g = nabla ln|psi|`` and
    ``hblk`` its same-electron Hessian blocks, returns

    * ``grd_warp[n, k] = sum_i [ 1/2 lap_w[i, n] g[i, k]
      + sum_a dw[i, n, a] (hblk[i, a, k] + g[i, a] g[i, k]) ]``,
      i.e. ``1/2 (nabla_i^2 w) d_ik psi / psi
      + (nabla_i w) . (nabla_i d_ik psi) / psi``; and
    * ``p_warp[n, k] = sum_i [ w[i, n] g[i, k]
      + 1/2 dw[i, n, k] ]``, the warp part of the Pulay vector
      ``P`` (add the explicit ``d ln|psi| / dR``).

    Both have shape ``(n_nuc, 3)``.  These are the terms of SI Eq.
    19 of Qian, Li and Chen (2024) that replace SWCT's
    ``sum_i w d_ri E_kin``, written for a real trial wavefunction.
    """
    d2psi = hblk + g[:, :, None] * g[:, None, :]
    grd_warp = (
        0.5 * jnp.einsum('in,ik->nk', lap_w, g)
        + jnp.einsum('ina,iak->nk', dw, d2psi)
    )
    p_warp = (
        jnp.einsum('in,ik->nk', w, g)
        + 0.5 * jnp.sum(dw, axis=0)
    )
    return grd_warp, p_warp


def vmc_gto_gradients(
    local_energy_ee,
    local_energy_en,
    local_energy_ke,
    log_trial_wavefunction,
    nuc_crds,
    params_corr,
    get_psi_mo_partition_vg,
    eps,
    gr_scheme,
    mo_relax=False,
    local_energy_ke_C=None,
    log_trial_wavefunction_C=None,
    C0=None,
    mo1s=None,
    num_nuc=None,
    force_warp='swct',
):
    """Build a JIT-compiled nuclear-gradient batch function.

    Constructs all intermediate gradient closures
    (Hellmann-Feynman, kinetic, Pulay, and optional
    MO-relaxation corrections) and returns a single
    JIT-compiled callable that evaluates them for a
    batch of walker positions.

    Parameters
    ----------
    local_energy_ee : callable
        Electron-electron energy ``(elec_crds) -> float``.
    local_energy_en : callable
        Electron-nuclear energy
        ``(elec_crds, nuc_crds) -> float``.
    local_energy_ke : callable
        Kinetic energy
        ``(elec_crds, nuc_crds, params) -> float``.
    log_trial_wavefunction : callable
        Log trial wavefunction
        ``(elec_crds, nuc_crds, params) -> float``.
    nuc_crds : jnp.ndarray
        Nuclear coordinates, shape ``(natom, 3)``.
    params_corr : pytree
        Jastrow / correlation parameters.
    get_psi_mo_partition_vg : callable
        Partitioned MO value+gradient evaluator
        ``(elec_crds, nuc_crds) -> (mo_val_s, mo_grad_s)``
        with shapes ``(n_nuc, n_e, n_mo)`` and
        ``(n_nuc, n_e, n_mo, 3)``.  Used by redistribution
        scheme 1 to compute closed-form value and
        electron-diagonal gradient of the SWCT weights.
    eps : float
        Machine epsilon for the coordinate dtype.
    gr_scheme : str
        ``'scheme1'`` (MO-based) or ``'scheme2'``
        (distance-based) space-warping redistribution.
    mo_relax : bool, optional
        Enable the orbital-response correction: CPHF, or the
        orbital and CI response of a multi-determinant trial.
        Default ``False``.
    local_energy_ke_C : callable, optional
        KE as a function of MO coefficients (for CPHF).
    log_trial_wavefunction_C : callable, optional
        log|ψ| as a function of MO coefficients.
    C0 : jnp.ndarray or dict, optional
        Reference MO coefficient matrix.  For a
        multi-determinant trial, the dict of the MO (``'mo'``)
        and CI (``'ci'``) coefficients.
    mo1s : jnp.ndarray, optional
        Orbital response tensors from CPHF,
        shape ``(natom, 3, nao, nocc)``.  For a dict *C0*, a
        dict of arrays with the leading axes ``(natom, 3)``.
    num_nuc : int, optional
        Number of nuclei (required when *mo_relax*
        is ``True``).
    force_warp : {'swct', 'fast_warp'}, optional
        ``'swct'`` (default) is the space-warp coordinate
        transformation estimator: every local-energy term
        is differentiated as ``d/dR + sum_e w[e] d/dr_e``.
        ``'fast_warp'`` keeps the same warp (and the same
        *gr_scheme* weights) but replaces the kinetic
        term by the kinetic-free warp terms of
        :func:`_fast_warp_terms`, so no derivative of the
        kinetic energy (third derivatives of ψ) is taken;
        with *mo_relax* the MO-response kinetic term is
        dropped for the same reason, while the
        MO-response ``log|ψ|`` term stays in the Pulay
        vector.  ``grd_ee``, ``grd_en`` and ``grd_logpsi``
        are identical in both.

    Returns
    -------
    callable
        ``(batch_samples) -> (grd_ee, grd_en,
        grd_ke, grd_logpsi)`` where each component
        has shape ``(batch, natom, 3)``.
    """
    # --- Space-warping redistribution: closed-form value and
    # electron-diagonal gradient.
    #
    # Both schemes return ``(w, diag_grad)`` where
    #   w[e, n]              = SWCT weight (Σ_n w[e,n] = 1 ∀ e)
    #   diag_grad[e, n, K]   = ∂w[e,n] / ∂r[e,K]
    # The downstream code only ever consumes the per-electron
    # diagonal of the rescale Jacobian (see the
    # ``'benK->bnK'`` einsum in ``_vmc_gradient_batch``), so
    # off-diagonal entries are never built — that's the v6
    # memory win.  Off-diagonal entries are zero anyway by
    # chain rule (each electron's weight depends only on its
    # own coordinate), so this is exact, not an approximation.
    @jax.jit
    def _redistribute_scheme1_vg(elec_crds):
        mo_val_s, mo_grad_s = get_psi_mo_partition_vg(
            elec_crds, nuc_crds,
        )
        # Per-atom MO densities and totals.
        q = jnp.einsum('nem,nem->en', mo_val_s, mo_val_s)
        Q = jnp.sum(q, axis=-1, keepdims=True)
        w = q / Q
        # ∂q[e,n] / ∂r[e,K] = 2 Σ_o φ^n_{e,o} ∂φ^n_{e,o}/∂r_{e,K}
        dq = 2.0 * jnp.einsum(
            'nem,nemx->enx', mo_val_s, mo_grad_s,
        )
        # ∂Q[e]/∂r[e,K] = Σ_n ∂q[e,n]/∂r[e,K]
        dQ = jnp.sum(dq, axis=1, keepdims=True)
        # Quotient rule: ∂(q/Q) = (∂q − w · ∂Q) / Q
        diag_grad = (dq - w[..., None] * dQ) / Q[..., None]
        return w, diag_grad

    @jax.jit
    def _redistribute_scheme2_vg(elec_crds):
        return _warp_weights_distance_vg(elec_crds, nuc_crds, eps)

    rescale_value_and_diag_grad_fn = (
        _redistribute_scheme2_vg
        if 'scheme2' in gr_scheme
        else _redistribute_scheme1_vg
    )

    if force_warp not in FORCE_WARPS_GTO:
        raise ValueError(
            f"force_warp must be one of {FORCE_WARPS_GTO} for GTO "
            f"trials, got {force_warp!r}"
        )
    fast_warp = (force_warp == 'fast_warp')

    @jax.jit
    def _grd_ke_fast_warp(e_pos):
        """Fast-warp replacement of the SWCT kinetic term."""
        def _logpsi_flat(x):
            return log_trial_wavefunction(
                x.reshape(e_pos.shape), nuc_crds, params_corr,
            )
        g, hblk = _logpsi_grad_hessian_blocks(_logpsi_flat, e_pos)
        w, dw = rescale_value_and_diag_grad_fn(e_pos)
        lap_w = _warp_weight_laplacian(
            rescale_value_and_diag_grad_fn, e_pos,
        )
        grd_warp, _ = _fast_warp_terms(w, dw, lap_w, g, hblk)
        return grd_warp

    # --- Per-walker gradient functions ---
    @jax.jit
    def _grad_fn_ee(e_pos):
        return jax.grad(local_energy_ee)(e_pos)

    @jax.jit
    def _grad_fn_en(e_pos):
        return jax.grad(
            local_energy_en, argnums=(0, 1),
        )(e_pos, nuc_crds)

    @jax.jit
    def _grad_fn_ke(e_pos):
        return jax.grad(
            local_energy_ke, argnums=(0, 1),
        )(e_pos, nuc_crds, params_corr)

    @jax.jit
    def _grad_fn_logpsi(e_pos):
        return jax.grad(
            log_trial_wavefunction, argnums=(0, 1),
        )(e_pos, nuc_crds, params_corr)

    if mo_relax and isinstance(C0, dict):
        # Many coefficients but few outputs: one reverse-mode
        # gradient, contracted with the response.
        def _contract_response(g):
            return sum(jnp.tensordot(mo1s[k], g[k], axes=g[k].ndim)
                       for k in C0)

        @jax.jit
        def _grad_fn_ke_mo(e_pos):
            """dE_ke/dC · dC/dR, orbital and CI coefficients."""
            return _contract_response(jax.grad(
                local_energy_ke_C, argnums=3,
            )(e_pos, nuc_crds, params_corr, C0))

        @jax.jit
        def _grad_fn_logpsi_mo(e_pos):
            """dlog|ψ|/dC · dC/dR, orbital and CI coefficients."""
            return _contract_response(jax.grad(
                log_trial_wavefunction_C, argnums=3,
            )(e_pos, nuc_crds, params_corr, C0))

    elif mo_relax:
        @jax.jit
        def _grad_fn_ke_mo(e_pos):
            """dE_ke/dC · dC/dR via JVP."""
            def ke_of_C(C):
                return local_energy_ke_C(
                    e_pos, nuc_crds, params_corr, C,
                )
            results = jnp.zeros((num_nuc, 3))
            for ia in range(num_nuc):
                for K in range(3):
                    _, dke = jax.jvp(
                        ke_of_C,
                        (C0,), (mo1s[ia, K],),
                    )
                    results = results.at[ia, K].set(dke)
            return results

        @jax.jit
        def _grad_fn_logpsi_mo(e_pos):
            """dlog|ψ|/dC · dC/dR via JVP."""
            def logpsi_of_C(C):
                return log_trial_wavefunction_C(
                    e_pos, nuc_crds, params_corr, C,
                )
            results = jnp.zeros((num_nuc, 3))
            for ia in range(num_nuc):
                for K in range(3):
                    _, dlp = jax.jvp(
                        logpsi_of_C,
                        (C0,), (mo1s[ia, K],),
                    )
                    results = results.at[ia, K].set(dlp)
            return results

    # --- Batched gradient function ---
    @jax.jit
    def _vmc_gradient_batch(batch_samples):
        grd_ee_elc = jax.vmap(
            _grad_fn_ee,
        )(batch_samples)
        grd_en_elc, grd_en_nuc = jax.vmap(
            _grad_fn_en,
        )(batch_samples)
        if not fast_warp:
            grd_ke_elc, grd_ke_nuc = jax.vmap(
                _grad_fn_ke,
            )(batch_samples)
        grd_logpsi_elc, grd_logpsi_nuc = jax.vmap(
            _grad_fn_logpsi,
        )(batch_samples)

        rescale, diag_rescale_elc = jax.vmap(
            rescale_value_and_diag_grad_fn,
        )(batch_samples)
        novel_correction = 0.5 * jnp.einsum(
            'benK->bnK', diag_rescale_elc,
        )

        grd_ee = jnp.einsum(
            'beK,ben->bnK', grd_ee_elc, rescale,
        )
        grd_en = grd_en_nuc + jnp.einsum(
            'beK,ben->bnK', grd_en_elc, rescale,
        )
        if fast_warp:
            grd_ke = jax.vmap(_grd_ke_fast_warp)(batch_samples)
        else:
            grd_ke = grd_ke_nuc + jnp.einsum(
                'beK,ben->bnK', grd_ke_elc, rescale,
            )

        grd_logpsi = grd_logpsi_nuc + jnp.einsum(
            'beK,ben->bnK',
            grd_logpsi_elc, rescale,
        )
        grd_logpsi += novel_correction

        if mo_relax:
            # Fast-warp drops the MO-response kinetic term (see
            # *force_warp*); the SWCT order of operations is kept.
            if not fast_warp:
                grd_ke_mo_batch = jax.vmap(
                    _grad_fn_ke_mo,
                )(batch_samples)
            grd_logpsi_mo_batch = jax.vmap(
                _grad_fn_logpsi_mo,
            )(batch_samples)

            if not fast_warp:
                grd_ke = grd_ke + grd_ke_mo_batch
            grd_logpsi = grd_logpsi + grd_logpsi_mo_batch

        return grd_ee, grd_en, grd_ke, grd_logpsi

    return _vmc_gradient_batch


def _build_param_response_fns(
    log_trial_wavefunction,
    local_energy_ke,
    local_energy_en,
    nuc_crds,
    params_corr,
):
    """Build per-walker Jastrow parameter-response
    derivative functions for the ZVZB2 estimator.

    Returns a JIT-compiled batch function and the
    number of flattened Jastrow parameters.

    The returned callable evaluates, for each walker:

    - ``O_flat``: :math:`\\partial\\log|\\psi|/
      \\partial p_i` (flattened Jastrow param grad)
    - ``dEL_dp_flat``: :math:`\\partial E_L/
      \\partial p_i` (flattened; only KE contributes)
    - ``dEL_dR_nuc``: nuclear-only
      :math:`\\partial E_L/\\partial R` (no SWCT)
    - ``dlogpsi_dR_nuc``: nuclear-only
      :math:`\\partial\\log|\\psi|/\\partial R`
      (no SWCT)

    Parameters
    ----------
    log_trial_wavefunction : callable
        ``(elec_crds, nuc_crds, params) -> float``
    local_energy_ke : callable
        ``(elec_crds, nuc_crds, params) -> float``
    local_energy_en : callable
        ``(elec_crds, nuc_crds) -> float``
    nuc_crds : jnp.ndarray
        Nuclear coordinates, shape ``(natom, 3)``.
    params_corr : pytree
        Jastrow / correlation parameters.

    Returns
    -------
    param_response_batch : callable
        ``(walkers) -> (O_flat, dEL_dp_flat,
        dEL_dR_nuc, dlogpsi_dR_nuc)``
        where shapes are ``(batch, n_flat)``,
        ``(batch, n_flat)``,
        ``(batch, natom, 3)``,
        ``(batch, natom, 3)``.
    n_flat : int
        Number of flattened Jastrow parameters.
    """
    from jax.flatten_util import ravel_pytree

    flat_p, _ = ravel_pytree(params_corr)
    n_flat = flat_p.shape[0]

    def _single_walker(e_pos):
        # dlog|psi|/dp_i
        O_tree = jax.grad(
            log_trial_wavefunction, argnums=2,
        )(e_pos, nuc_crds, params_corr)
        O_flat, _ = ravel_pytree(O_tree)

        # dE_L/dp_i (only KE depends on params)
        dEL_tree = jax.grad(
            local_energy_ke, argnums=2,
        )(e_pos, nuc_crds, params_corr)
        dEL_flat, _ = ravel_pytree(dEL_tree)

        # Nuclear-only dE_L/dR (no SWCT)
        dEL_dR = jax.grad(
            local_energy_ke, argnums=1,
        )(e_pos, nuc_crds, params_corr)
        dEL_dR = dEL_dR + jax.grad(
            local_energy_en, argnums=1,
        )(e_pos, nuc_crds)

        # Nuclear-only dlog|psi|/dR (no SWCT)
        dlogpsi_dR = jax.grad(
            log_trial_wavefunction, argnums=1,
        )(e_pos, nuc_crds, params_corr)

        return (
            O_flat, dEL_flat,
            dEL_dR, dlogpsi_dR,
        )

    @jax.jit
    def param_response_batch(walkers):
        return jax.vmap(_single_walker)(walkers)

    return param_response_batch, n_flat


def vmc_nn_gradients_zvzb(
    log_psi,
    nuc_crds,
    charges,
    nelec,
    params,
    lap_grad=None,
    nuc_grad=None,
):
    """Build a JIT-compiled ZVZB gradient batch function.

    Implements the zero-variance zero-bias (ZVZB)
    nuclear force estimator of Assaraf & Caffarel
    :cite:`Assaraf2003`, but returns the
    *negated* force decomposed into the same three
    per-walker components produced by
    :func:`vmc_gto_gradients`, so that both backends
    feed the same downstream postprocessing
    (:func:`postproc_h5_pgcs`).

    Per-walker decomposition (no E-dependence):

    * ``grd_ee_en = -F_en``: bare nuclear-electron
      Coulomb-potential gradient (the ee piece is
      identically zero — V_ee has no nuclear
      coordinate dependence — and is folded in only
      to keep the GTO-side group name).
    * ``grd_ke = (KE_dpsi - KE_psi) * grad_lp``: ZV
      kinetic correction.  Uses the identity
      :math:`\\log|\\partial\\psi/\\partial R_{ia,k}|
      = \\log|\\psi| + \\log|h_{ia,k}|` with
      :math:`h = \\partial\\log|\\psi|/\\partial R`
      (product rule), so the same autodiff-Laplacian
      machinery is reused for every ``(ia, k)``.
    * ``grd_logpsi = grad_lp``: nuclear gradient of
      :math:`\\log|\\psi|`; consumed downstream as
      the Pulay/ZB coefficient
      :math:`2(E_L - \\bar E)\\,\\nabla_R\\log|\\psi|`.

    The nuclear-nuclear gradient is stored separately
    by the driver (``grd_nn``) and added in the
    postprocessing sum.

    Parameters
    ----------
    log_psi : callable
        ``(elec_crds, nuc_crds, params) -> float``.
        Log absolute value of the NN trial
        wavefunction for a single walker.
    nuc_crds : jnp.ndarray
        Nuclear coordinates, shape ``(natom, 3)``.
    charges : jnp.ndarray
        Nuclear charges, shape ``(natom,)``.
    nelec : int
        Total number of electrons.
    params : pytree
        NN wavefunction parameters (NNX State).
    lap_grad : callable, optional
        ``(elec_crds, nuc_crds, params) -> (lap_x, grad_x)``
        returning the electron-coord Laplacian and gradient
        of ``log|ψ|`` for a single walker.  If supplied and
        carrying ``lap_grad.use_vgl == True`` (as produced by
        the analytic-VGL path of :func:`make_nn_log_psi`), the
        per-``(ia, k)`` ``fori_loop`` over
        ``ke_dpsi - ke_psi`` is replaced by a single
        ``jax.jacfwd``-over-nuclei pass on
        :math:`(\\nabla_x\\log|\\psi|, \\Delta_x\\log|\\psi|)`,
        using the identity (derived from
        :math:`q = \\log|\\psi| + \\log|h_{ia,k}|` with
        :math:`h = \\nabla_R\\log|\\psi|`)

        .. math::
           \\mathrm{grd\\_ke}_{ia,k}
           = -\\tfrac{1}{2}\\,\\Delta_x h_{ia,k}
             - \\nabla_x\\log|\\psi|\\cdot\\nabla_x h_{ia,k},

        in which the :math:`1/h_{ia,k}` factor cancels
        against the outer :math:`\\nabla_R\\log|\\psi|` factor
        in :math:`(\\mathrm{KE}_{d\\psi}-\\mathrm{KE}_\\psi)\\,
        \\nabla_R\\log|\\psi|`.  When omitted or with
        ``use_vgl == False``, the original
        ``laplacian``-per-component path is used.
    nuc_grad : callable, optional
        ``(elec_crds, nuc_crds, params) -> (log_psi, dlogpsi_dR)``
        giving :math:`\\nabla_R\\log|\\psi|` for a single walker
        without automatic differentiation, e.g. the
        ``nuclear_grad`` attribute of the hand-written PsiFormer
        backward pass
        (:func:`~OmegaQMC.psi.nn.backward_psiformer.make_psiformer_backward`).
        Used for ``grd_logpsi``; when omitted it is
        ``jax.grad(log_psi, argnums=1)``.

    Returns
    -------
    callable
        ``(batch_walkers) -> (grd_ee_en, grd_ke,
        grd_logpsi)`` where *batch_walkers* has shape
        ``(batch, nelec, 3)`` and each output has
        shape ``(batch, natom, 3)``.
    """
    from ..psi.nn.physics import laplacian

    use_vgl = bool(getattr(lap_grad, 'use_vgl', False))

    n_nuc = len(charges)
    charges_elec = -jnp.ones(nelec)

    # --- Coulomb force utility ---
    def _coulomb_force(
        r1, r2, c1, c2, remove_self=False,
    ):
        """Pairwise Coulomb force on particles in r1.

        ``F_i = sum_j c_i c_j (r_i - r_j)/|r_i-r_j|^3``
        """
        diffs = r1[:, None] - r2[None]
        norms = jnp.linalg.norm(
            diffs, axis=-1, keepdims=True,
        )
        force = (
            (c1[:, None] * c2[None])[..., None]
            * diffs
            / norms ** 3
        )
        if remove_self:
            n = len(r1)
            mask = ~jnp.eye(n, dtype=bool)
            force = force * mask[..., None]
        return force.sum(-2)

    # --- Nuclear-electron HF force (single walker) ---
    @jax.jit
    def _force_en_bare(elec_crds):
        return _coulomb_force(
            nuc_crds, elec_crds,
            charges, charges_elec, False,
        )

    # --- Grad of log|psi| w.r.t. nuclear coords ---
    @jax.jit
    def _grad_nuc_log_psi(elec_crds):
        if nuc_grad is not None:
            return nuc_grad(elec_crds, nuc_crds, params)[1]
        return jax.grad(
            log_psi, argnums=1,
        )(elec_crds, nuc_crds, params)

    # --- Kinetic energy of psi (single walker) ---
    @jax.jit
    def _ke_psi(elec_crds):
        def _log_psi_flat(r_flat):
            r = r_flat.reshape(nelec, 3)
            return log_psi(r, nuc_crds, params)
        r_flat = elec_crds.reshape(-1)
        lap_fn = laplacian(_log_psi_flat)
        lap_val, grad_val = lap_fn(r_flat)
        return -0.5 * (
            lap_val + jnp.dot(grad_val, grad_val)
        )

    # --- KE of dpsi/dR_{ij} for one (i,j) ---
    def _ke_dpsi_component(elec_crds, ia, k):
        r"""KE of `\partial\psi/\partial R_{ia,k}`.

        Uses the identity
        `\log|\partial\psi/\partial R_{ia,k}|`
        `= \log|\psi| + \log|h_{ia,k}|`
        where `h = \partial\log|\psi|/\partial R`.
        """
        def _log_abs_dpsi(r_flat):
            r = r_flat.reshape(nelec, 3)
            lp = log_psi(r, nuc_crds, params)
            h = jax.grad(
                log_psi, argnums=1,
            )(r, nuc_crds, params)[ia, k]
            return lp + jnp.log(jnp.abs(h))
        r_flat = elec_crds.reshape(-1)
        lap_fn = laplacian(_log_abs_dpsi)
        lap_val, grad_val = lap_fn(r_flat)
        return -0.5 * (
            lap_val + jnp.dot(grad_val, grad_val)
        )

    # --- VGL-based ZV kinetic correction ---
    # Replaces the ``ke_dpsi - ke_psi`` fori_loop with a
    # single ``jax.jacfwd`` over nuclear coordinates on the
    # ``(grad_x_lp, lap_x_lp)`` pair returned by ``lap_grad``.
    # The mixed Hessian/Laplacian-of-grad identity above lets
    # the per-(ia, k) Laplacian be computed once for all
    # nuclear components.
    if use_vgl:
        def _grd_ke_vgl(elec_crds):
            def _lap_grad_of_R(R):
                return lap_grad(elec_crds, R, params)
            (lap_x_lp,
             grad_x_lp) = lap_grad(elec_crds, nuc_crds, params)
            (lap_x_h,
             grad_x_h) = jax.jacfwd(_lap_grad_of_R)(nuc_crds)
            # lap_x_h shape (n_nuc, 3); grad_x_h shape
            # (D, n_nuc, 3); grad_x_lp shape (D,).
            return -0.5 * lap_x_h - jnp.einsum(
                'd,dab->ab', grad_x_lp, grad_x_h,
            )

    # --- Decomposed ZVZB gradient (single walker) ---
    @jax.jit
    def _grd_zvzb(elec_crds):
        f_en = _force_en_bare(elec_crds)
        grad_lp = _grad_nuc_log_psi(elec_crds)

        if use_vgl:
            # VGL fast path: compute the ZV kinetic
            # correction directly from
            # ``(∇_x lp, ∇_x h, Δ_x h)`` (h = ∇_R lp).
            grd_ke = _grd_ke_vgl(elec_crds)
        else:
            ke_psi = _ke_psi(elec_crds)

            # KE of dpsi/dR_{ia,k} for all (ia, k)
            def body_fn(idx, val):
                ia = idx // 3
                k = idx % 3
                ke_d = _ke_dpsi_component(
                    elec_crds, ia, k,
                )
                return val.at[ia, k].set(ke_d)

            ke_dpsi_all = jax.lax.fori_loop(
                0, n_nuc * 3, body_fn,
                jnp.zeros((n_nuc, 3)),
            )
            # ZV kinetic correction (gradient sign)
            grd_ke = (ke_dpsi_all - ke_psi) * grad_lp

        # gradient = -force; bare HF: grd_ee_en = -f_en
        # (V_ee has no R-dependence, so the ee piece
        # is identically zero)
        grd_ee_en = -f_en
        # Pulay/ZB coefficient: stored bare, multiplied
        # by 2*(E_L - <E>) downstream
        grd_logpsi = grad_lp
        return grd_ee_en, grd_ke, grd_logpsi

    # --- Batched version ---
    @jax.jit
    def _grd_zvzb_batch(batch_walkers):
        return jax.vmap(_grd_zvzb)(batch_walkers)

    return _grd_zvzb_batch


def vmc_nn_gradients_fast_warp(
    log_psi,
    nuc_crds,
    charges,
    nelec,
    params,
    eps=None,
):
    """Build a JIT-compiled fast-warp gradient batch function.

    Implements the fast-warp force estimator of Qian, Li and Chen
    (Faraday Discuss. 254, 529 (2024), SI Eq. 19) for a real NN
    trial wavefunction.  It applies the space-warp coordinate
    transformation of SWCT, with distance weights
    ``w[i, n] ~ |r_i - R_n|^-4``, but uses the Hermiticity of the
    Hamiltonian to remove every derivative of the kinetic energy.
    Only the gradient and same-electron Hessian blocks of
    ``log|ψ|`` and the nuclear gradient of ``log|ψ|`` are needed,
    so there is no forward Laplacian and no differentiation of it
    with respect to nuclear coordinates, unlike
    :func:`vmc_nn_gradients_zvzb`.  That also removes the kinetic
    term's dependence on the learned ``d psi / dR``, the main
    source of variance for NN trials.

    The per-walker *negated* force is returned decomposed like
    :func:`vmc_nn_gradients_zvzb`, so :func:`save_nn_gradients`
    and :func:`postproc_h5_pgcs` apply unchanged:

    * ``grd_ee_en = dV/dR + sum_i w[i] dV/dr_i`` with
      ``V = V_en + V_ee``; with the warp, ``V_ee`` contributes
      although it has no explicit nuclear dependence;
    * ``grd_ke``: the kinetic-free warp terms of
      :func:`_fast_warp_terms`;
    * ``grd_logpsi = P = d log|ψ|/dR + sum_i (w[i] d log|ψ|/dr_i
      + 1/2 dw[i]/dr_i)``, multiplied by ``2 (E_L - <E>)``
      downstream exactly as in the no-warp estimator.

    Parameters
    ----------
    log_psi : callable
        ``(elec_crds, nuc_crds, params) -> float``.
    nuc_crds : jnp.ndarray
        Nuclear coordinates, shape ``(natom, 3)``.
    charges : jnp.ndarray
        Nuclear charges, shape ``(natom,)``.
    nelec : int
        Total number of electrons.
    params : pytree
        NN wavefunction parameters.
    eps : float, optional
        Distance clamp of the warp weights; defaults to the machine
        epsilon of *nuc_crds*.

    Returns
    -------
    callable
        ``(batch_walkers) -> (grd_ee_en, grd_ke, grd_logpsi)``
        with *batch_walkers* ``(batch, nelec, 3)`` and each output
        ``(batch, natom, 3)``.
    """
    if eps is None:
        eps = float(jnp.finfo(jnp.asarray(nuc_crds).dtype).eps)
    i_e, j_e = jnp.triu_indices(nelec, k=1)

    def _v_pot(elec_crds, R):
        """``V_en + V_ee`` for one walker."""
        d_en = jnp.linalg.norm(
            elec_crds[:, None, :] - R[None, :, :], axis=-1,
        )
        v_en = -jnp.sum(charges[None, :] / d_en)
        if nelec > 1:
            d_ee = jnp.linalg.norm(
                elec_crds[i_e] - elec_crds[j_e], axis=-1,
            )
            return v_en + jnp.sum(1.0 / d_ee)
        return v_en

    def _weights_vg(elec_crds):
        return _warp_weights_distance_vg(elec_crds, nuc_crds, eps)

    @jax.jit
    def _grd_fast_warp(elec_crds):
        dv_dr, dv_dR = jax.grad(_v_pot, argnums=(0, 1))(
            elec_crds, nuc_crds,
        )
        dlp_dR = jax.grad(log_psi, argnums=1)(
            elec_crds, nuc_crds, params,
        )

        def _logpsi_flat(x):
            return log_psi(x.reshape(nelec, 3), nuc_crds, params)

        g, hblk = _logpsi_grad_hessian_blocks(_logpsi_flat, elec_crds)
        w, dw = _weights_vg(elec_crds)
        lap_w = _warp_weight_laplacian(_weights_vg, elec_crds)
        grd_warp, p_warp = _fast_warp_terms(w, dw, lap_w, g, hblk)

        grd_ee_en = dv_dR + jnp.einsum('ik,in->nk', dv_dr, w)
        return grd_ee_en, grd_warp, dlp_dR + p_warp

    @jax.jit
    def _grd_fast_warp_batch(batch_walkers):
        return jax.vmap(_grd_fast_warp)(batch_walkers)

    return _grd_fast_warp_batch


def vmc_nn_gradients_swct(
    log_psi,
    nuc_crds,
    charges,
    nelec,
    params,
    lap_grad=None,
    eps=None,
):
    """Build a JIT-compiled SWCT gradient batch function.

    Implements the space-warp coordinate transformation (SWCT)
    force estimator of Filippi and Umrigar :cite:`Filippi2000` in
    the form used for FermiNet-VMC by Qian, Fu, Ren and Chen,
    J. Chem. Phys. 157, 164104 (2022), Eq. 14:

    .. math::
       F_A = -\\frac{d E_L}{d R_A}
             + 2 (\\bar E - E_L)
               \\frac{d}{d R_A} \\log\\left(|J|^{1/2} \\psi\\right),

    where ``d/dR_A = d/dR_A + sum_i w_A(r_i) d/dr_i`` is the
    total derivative along the warp ``r_i -> r_i + dR_A
    w_A(r_i)``, with ``w_A(r) = |r - R_A|^-4 / sum_B |r - R_B|^-4``.
    Unlike :func:`vmc_nn_gradients_fast_warp`, the local kinetic
    energy is differentiated along the warp directly (third
    derivatives of ``log|psi|``).  Both estimate the same force; they
    differ sample by sample.

    The warped derivative of ``T_L = -1/2 (nabla^2 log|psi| +
    |nabla log|psi||^2)`` is one forward-mode directional derivative
    per ``(nucleus, component)``: the tangent moves nucleus ``A``
    by ``e_k`` and every electron ``i`` by ``w_A(r_i) e_k``.  The
    ``3 * natom`` tangents share one primal Laplacian evaluation
    (``jax.vmap`` over ``jax.jvp``).

    The per-walker *negated* force is returned decomposed like the
    other NN estimators, so :func:`save_nn_gradients` and
    :func:`postproc_h5_pgcs` apply unchanged:

    * ``grd_ee_en = dV/dR + sum_i w[i] dV/dr_i`` with
      ``V = V_en + V_ee`` (the warped potential term; ``V_nn`` is
      added downstream from ``grd_nn``);
    * ``grd_ke = dT_L/dR + sum_i w[i] dT_L/dr_i``;
    * ``grd_logpsi = P = d log|psi|/dR + sum_i (w[i] d log|psi|/dr_i
      + 1/2 dw[i]/dr_i)``, the warped derivative of
      ``log(|J|^{1/2} psi)``, multiplied by ``2 (E_L - <E>)``
      downstream.

    In the paper's terms, ``grd_ee_en + grd_ke + grd_nn`` is minus
    the SWCT Hellmann-Feynman (HFM-Bare + HFM-Warp) term and the
    ``grd_logpsi`` part is the SWCT-Pulay term.  Because the warp
    weights sum to one over nuclei, the sum over nuclei of every
    component vanishes per sample (translation invariance).

    Parameters
    ----------
    log_psi : callable
        ``(elec_crds, nuc_crds, params) -> float``.
    nuc_crds : jnp.ndarray
        Nuclear coordinates, shape ``(natom, 3)``.
    charges : jnp.ndarray
        Nuclear charges, shape ``(natom,)``.
    nelec : int
        Total number of electrons.
    params : pytree
        NN wavefunction parameters.
    lap_grad : callable, optional
        ``(elec_crds, nuc_crds, params) -> (lap, grad_flat)`` for
        ``log|psi|``, as returned by
        :func:`~OmegaQMC.psi.nn.adapter.make_nn_log_psi`; it must be
        differentiable in forward mode with respect to both
        coordinate arguments.  Only ``lap`` and ``|grad|^2`` are
        used, so the electron order of ``grad_flat`` does not
        matter.  When omitted, the linearize-based Laplacian of
        *log_psi* is used.
    eps : float, optional
        Distance clamp of the warp weights; defaults to the machine
        epsilon of *nuc_crds*.

    Returns
    -------
    callable
        ``(batch_walkers) -> (grd_ee_en, grd_ke, grd_logpsi)``
        with *batch_walkers* ``(batch, nelec, 3)`` and each output
        ``(batch, natom, 3)``.
    """
    from ..psi.nn.physics import laplacian

    nuc_crds = jnp.asarray(nuc_crds)
    if eps is None:
        eps = float(jnp.finfo(nuc_crds.dtype).eps)
    n_nuc = nuc_crds.shape[0]
    i_e, j_e = jnp.triu_indices(nelec, k=1)

    if lap_grad is None:
        def lap_grad(elec_crds, R, p):
            def f_flat(x):
                return log_psi(x.reshape(nelec, 3), R, p)
            return laplacian(f_flat)(elec_crds.reshape(-1))

    def _t_loc(elec_crds, R):
        """Local kinetic energy ``-1/2 nabla^2 psi / psi``."""
        lap, g = lap_grad(elec_crds, R, params)
        return -0.5 * (lap + jnp.dot(g, g))

    def _v_pot(elec_crds, R):
        """``V_en + V_ee`` for one walker."""
        d_en = jnp.linalg.norm(
            elec_crds[:, None, :] - R[None, :, :], axis=-1,
        )
        v_en = -jnp.sum(charges[None, :] / d_en)
        if nelec > 1:
            d_ee = jnp.linalg.norm(
                elec_crds[i_e] - elec_crds[j_e], axis=-1,
            )
            return v_en + jnp.sum(1.0 / d_ee)
        return v_en

    # Nuclear part of the tangent basis, row ``3 n + k`` moving
    # nucleus n along e_k.
    eye3 = jnp.eye(3, dtype=nuc_crds.dtype)
    dR_basis = (
        jnp.eye(n_nuc, dtype=nuc_crds.dtype)[:, None, :, None]
        * eye3[None, :, None, :]
    ).reshape(3 * n_nuc, n_nuc, 3)

    @jax.jit
    def _grd_swct(elec_crds):
        dv_dr, dv_dR = jax.grad(_v_pot, argnums=(0, 1))(
            elec_crds, nuc_crds,
        )
        g, dlp_dR = jax.grad(log_psi, argnums=(0, 1))(
            elec_crds, nuc_crds, params,
        )
        w, dw = _warp_weights_distance_vg(elec_crds, nuc_crds, eps)

        # Electron part of the tangent basis: row ``3 n + k`` moves
        # electron i by w[i, n] e_k.
        dr_basis = (
            w.T[:, None, :, None] * eye3[None, :, None, :]
        ).reshape(3 * n_nuc, nelec, 3).astype(elec_crds.dtype)

        def _warped_dt(dr, dR):
            return jax.jvp(
                _t_loc, (elec_crds, nuc_crds), (dr, dR),
            )[1]

        grd_ke = jax.vmap(_warped_dt)(dr_basis, dR_basis).reshape(
            n_nuc, 3,
        )
        grd_ee_en = dv_dR + jnp.einsum('ik,in->nk', dv_dr, w)
        p_tot = (
            dlp_dR
            + jnp.einsum('in,ik->nk', w, g)
            + 0.5 * jnp.sum(dw, axis=0)
        )
        return grd_ee_en, grd_ke, p_tot

    @jax.jit
    def _grd_swct_batch(batch_walkers):
        return jax.vmap(_grd_swct)(batch_walkers)

    return _grd_swct_batch


def _write_grouped_and_energies(ofname_grd, block_cnt, num_groups,
                                local_energies, ref_terms,
                                single_frag_combos, combo_grd_ee_en,
                                combo_grd_ke, combo_grd_logpsi,
                                combo_weights, combo_E_local):
    """Grouped-layout write of one block (see :mod:`OmegaQMC.grd_store`).

    Returns the per-combo weighted-mean block energies, as the
    samples-layout writers do.
    """
    combo_terms = {
        label: (
            jnp.vstack(combo_grd_ee_en[label]),
            jnp.vstack(combo_grd_ke[label]),
            jnp.vstack(combo_grd_logpsi[label]),
            jnp.concatenate(combo_weights[label]),
            jnp.concatenate(combo_E_local[label]),
        )
        for _, _, label in single_frag_combos
    }
    with h5py.File(ofname_grd, 'a') as f:
        write_block(f, block_cnt, num_groups, local_energies,
                    ref_terms, combo_terms)
    return {
        label: _weighted_block_energy(t[3], t[4])
        for label, t in combo_terms.items()
    }


def save_nn_gradients(
    block_cnt,
    sampled_walkers,
    local_energies,
    batch_size,
    num_batches,
    single_frag_combos,
    ofname_grd,
    nn_gradient_batch,
    log_psi_batch=None,
    local_energy_batch=None,
    apply_single_frag_symmop=None,
    grd_storage='samples',
    grd_num_groups=DEFAULT_GRD_NUM_GROUPS,
):
    """Save per-block NN ZVZB gradient data.

    Evaluates the decomposed ZVZB gradient
    components built by
    :func:`vmc_nn_gradients_zvzb` on batches of walker
    positions and writes them to the gradient HDF5
    file using the same schema as
    :func:`save_gto_gradients`, so that
    :func:`postproc_h5_pgcs` works on either backend.

    HDF5 layout (per block ``<blk>``):

    * ``grd_ee_en/<blk>``, ``grd_ke/<blk>``,
      ``grd_logpsi/<blk>``: per-walker gradient
      components, shape ``(num_samples, natom, 3)``.
    * ``local_energies/<blk>``: local energies, shape
      ``(num_steps_per_block, num_walkers)`` so the
      downstream postproc can recover the (steps,
      walkers) layout.
    * ``grd_ee_en/<label>/<blk>``,
      ``grd_ke/<label>/<blk>``,
      ``grd_logpsi/<label>/<blk>``,
      ``local_energies/<label>/<blk>``,
      ``fragment_weights/<label>/<blk>``: per-combo
      secondary data, written when
      *single_frag_combos* is non-empty.

    Block-level restart logic deletes any existing
    datasets at ``<blk>`` before writing.  That is the
    samples layout (*grd_storage* ``'samples'``, the default
    here); ``'grouped'`` writes per-(walker group, state) sums
    instead, in *grd_num_groups* groups (see
    :mod:`OmegaQMC.grd_store`).

    Parameters
    ----------
    block_cnt : int
        Current production-block index.
    sampled_walkers : jnp.ndarray
        Walker positions, shape
        ``(num_samples, nelec, 3)`` where
        ``num_samples == num_steps_per_block *
        num_walkers``.
    local_energies : jnp.ndarray
        Local energies, shape
        ``(num_steps_per_block, num_walkers)``.
    batch_size : int
        Number of walkers per gradient batch.
    num_batches : int
        Number of batches.
    single_frag_combos : iterable
        Sequence of ``(frag_pos, op, label)`` tuples
        describing fragment symmetry operations.
        Empty for the current NN driver.
    ofname_grd : str
        Path to the gradient HDF5 file.
    nn_gradient_batch : callable
        JIT-compiled ``(walkers) -> (grd_ee_en,
        grd_ke, grd_logpsi)`` with each output shape
        ``(batch, natom, 3)``.
    log_psi_batch, local_energy_batch, apply_single_frag_symmop :
        callable, optional Required only when *single_frag_combos* is
        non-empty (combo screening + secondary evaluation).

    Returns
    -------
    dict
        Per-combo weighted-mean block energies, or
        empty dict if *single_frag_combos* is empty.
    """
    num_samples = sampled_walkers.shape[0]
    has_combos = bool(single_frag_combos)
    if has_combos:
        from ..symm.operations import (
            symmetry_operations_map,
        )
        if (
            apply_single_frag_symmop is None
            or log_psi_batch is None
            or local_energy_batch is None
        ):
            raise ValueError(
                "single_frag_combos requires "
                "apply_single_frag_symmop, "
                "log_psi_batch, and "
                "local_energy_batch."
            )

    # Reference accumulators
    w_grd_ee_en = []
    w_grd_ke = []
    w_grd_logpsi = []

    # Per-combo accumulators
    combo_grd_ee_en = {
        label: [] for _, _, label in single_frag_combos
    }
    combo_grd_ke = {
        label: [] for _, _, label in single_frag_combos
    }
    combo_grd_logpsi = {
        label: [] for _, _, label in single_frag_combos
    }
    combo_weights = {
        label: [] for _, _, label in single_frag_combos
    }
    combo_E_local = {
        label: [] for _, _, label in single_frag_combos
    }

    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, num_samples)
        batch_w = sampled_walkers[start:end]

        g_ee_en, g_ke, g_lp = nn_gradient_batch(batch_w)
        w_grd_ee_en.append(g_ee_en)
        w_grd_ke.append(g_ke)
        w_grd_logpsi.append(g_lp)

        if has_combos:
            log_psi_orig = log_psi_batch(batch_w)
            for frag_pos, op, label in single_frag_combos:
                batch_trans = apply_single_frag_symmop(
                    batch_w, frag_pos,
                    symmetry_operations_map[op],
                )
                batch_trans, weight = _screen_image(
                    log_psi_batch(batch_trans), log_psi_orig,
                    batch_trans, batch_w,
                )

                g_ee_en_t, g_ke_t, g_lp_t = (
                    nn_gradient_batch(batch_trans)
                )
                combo_grd_ee_en[label].append(g_ee_en_t)
                combo_grd_ke[label].append(g_ke_t)
                combo_grd_logpsi[label].append(g_lp_t)
                combo_weights[label].append(weight)

                E_trans = local_energy_batch(batch_trans)
                combo_E_local[label].append(E_trans)

    w_grd_ee_en = jnp.vstack(w_grd_ee_en)
    w_grd_ke = jnp.vstack(w_grd_ke)
    w_grd_logpsi = jnp.vstack(w_grd_logpsi)

    if grd_storage == 'grouped':
        return _write_grouped_and_energies(
            ofname_grd, block_cnt, grd_num_groups, local_energies,
            (w_grd_ee_en, w_grd_ke, w_grd_logpsi),
            single_frag_combos, combo_grd_ee_en, combo_grd_ke,
            combo_grd_logpsi, combo_weights, combo_E_local,
        )

    with h5py.File(ofname_grd, 'a') as f:
        block_cnt_str = f'{block_cnt}'

        grp_names = [
            'grd_ee_en', 'grd_ke',
            'grd_logpsi', 'local_energies',
        ]
        if has_combos:
            grp_names.append('fragment_weights')
        for k in grp_names:
            if k not in f.keys():
                f.create_group(k)

        # Restart cleanup
        if block_cnt_str in f['grd_ee_en'].keys():
            del f['grd_ee_en'][block_cnt_str]
            del f['grd_ke'][block_cnt_str]
            del f['grd_logpsi'][block_cnt_str]
            del f['local_energies'][block_cnt_str]
            for _, _, label in single_frag_combos:
                if (
                    label in f['grd_ee_en']
                    and block_cnt_str
                    in f['grd_ee_en'][label]
                ):
                    del f['grd_ee_en'][label][
                        block_cnt_str
                    ]
                    del f['grd_ke'][label][block_cnt_str]
                    del f['grd_logpsi'][label][
                        block_cnt_str
                    ]
                    del f['fragment_weights'][label][
                        block_cnt_str
                    ]
                if (
                    label in f['local_energies']
                    and block_cnt_str
                    in f['local_energies'][label]
                ):
                    del f['local_energies'][label][
                        block_cnt_str
                    ]

        # A. Reference gradients
        f['grd_ee_en'].create_dataset(
            block_cnt_str, data=w_grd_ee_en,
        )
        f['grd_ke'].create_dataset(
            block_cnt_str, data=w_grd_ke,
        )
        f['grd_logpsi'].create_dataset(
            block_cnt_str, data=w_grd_logpsi,
        )
        f['local_energies'].create_dataset(
            block_cnt_str, data=local_energies,
        )

        # B. Per-combo secondary data
        for _, _, label in single_frag_combos:
            c_ee_en = jnp.vstack(
                combo_grd_ee_en[label],
            )
            c_ke = jnp.vstack(combo_grd_ke[label])
            c_logpsi = jnp.vstack(
                combo_grd_logpsi[label],
            )
            c_w = jnp.concatenate(combo_weights[label])
            c_E = jnp.concatenate(combo_E_local[label])

            for grp, data in [
                ('grd_ee_en', c_ee_en),
                ('grd_ke', c_ke),
                ('grd_logpsi', c_logpsi),
            ]:
                if label not in f[grp]:
                    f[grp].create_group(label)
                f[grp][label].create_dataset(
                    block_cnt_str, data=data,
                )

            if label not in f['fragment_weights']:
                f['fragment_weights'].create_group(label)
            f['fragment_weights'][label].create_dataset(
                block_cnt_str, data=c_w,
            )

            if label not in f['local_energies']:
                f['local_energies'].create_group(label)
            f['local_energies'][label].create_dataset(
                block_cnt_str, data=c_E,
            )

    # Per-combo weighted-mean block energies
    combo_block_E = {}
    for _, _, label in single_frag_combos:
        c_E = jnp.concatenate(combo_E_local[label])
        w = jnp.concatenate(combo_weights[label])
        combo_block_E[label] = _weighted_block_energy(w, c_E)
    return combo_block_E


def save_gto_gradients(
    block_cnt,
    sampled_walkers,
    local_energies,
    batch_size,
    num_batches,
    single_frag_combos,
    ofname_grd,
    vmc_gradient_batch,
    log_psi_batch,
    local_energy_batch,
    apply_single_frag_symmop,
    param_response_batch=None,
    grd_storage='samples',
    grd_num_groups=DEFAULT_GRD_NUM_GROUPS,
):
    """Save per-block nuclear-force gradient data.

    Evaluates gradient components (Hellmann-Feynman,
    kinetic, Pulay) at the reference walker positions
    and at each symmetry-related secondary
    configuration, then writes everything to an HDF5
    file.

    This is a free-function equivalent of the former
    ``_VMCDriverGTO._gradient_save`` method.  All
    JIT-compiled kernels are passed in explicitly,
    so no performance is lost.

    Args:
        block_cnt: Current production-block index.
        sampled_walkers: Walker positions, shape
            ``(num_steps_per_block * num_walkers,
            nelec, 3)``.
        local_energies: Local energies, shape
            ``(num_steps_per_block, num_walkers)``.
        batch_size: Walkers per gradient batch.
        num_batches: Number of batches.
        single_frag_combos: List of
            ``(frag_pos, op, label)`` tuples
            describing fragment symmetry operations.
        ofname_grd: Path to the gradient HDF5 file.
        vmc_gradient_batch: JIT-compiled callable
            ``(walkers) -> (g_ee, g_en, g_ke,
            g_logpsi)``.
        log_psi_batch: JIT-compiled callable
            ``(walkers) -> log|ψ|`` (batched).
        local_energy_batch: JIT-compiled callable
            ``(walkers) -> E_local`` (batched).
        apply_single_frag_symmop: JIT-compiled
            callable
            ``(walkers, frag_pos, op_matrix)
            -> transformed_walkers``.
        param_response_batch : callable or None
            When not ``None``, a JIT-compiled callable
            ``(walkers) -> (O_flat, dEL_dp_flat,
            dEL_dR_nuc, dlogpsi_dR_nuc)`` providing
            per-walker Jastrow parameter derivatives
            for the ZVZB2 estimator.
        grd_storage : str
            ``'samples'`` (default) writes every sample;
            ``'grouped'`` writes per-(walker group, state) sums
            (see :mod:`OmegaQMC.grd_store`).  Not with
            *param_response_batch*.
        grd_num_groups : int
            Walker groups per block of the grouped layout.

    Returns:
        Dict mapping combo labels to their
        weighted-mean block energies, or empty dict
        if *single_frag_combos* is empty.
    """
    from ..symm.operations import (
        symmetry_operations_map,
    )

    num_samples_per_block = sampled_walkers.shape[0]

    # Reference gradient accumulators
    w_grd_ee_en = []
    w_grd_ke = []
    w_grd_logpsi = []

    # Parameter-response accumulators (ZVZB2)
    w_O_params = []
    w_dEL_dparams = []
    w_dEL_dR_nuc = []
    w_dlogpsi_dR_nuc = []

    # Per-combo accumulators
    combo_grd_ee_en = {label: [] for _, _, label in single_frag_combos}
    combo_grd_ke = {label: [] for _, _, label in single_frag_combos}
    combo_grd_logpsi = {label: [] for _, _, label in single_frag_combos}
    combo_weights = {label: [] for _, _, label in single_frag_combos}
    combo_E_local = {label: [] for _, _, label in single_frag_combos}

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(
            start_idx + batch_size,
            num_samples_per_block,
        )
        batch_orig = (sampled_walkers[start_idx:end_idx, :, :])

        # Reference gradients
        g_ee, g_en, g_ke, g_logpsi = (vmc_gradient_batch(batch_orig))
        w_grd_ee_en.append(g_ee + g_en)
        w_grd_ke.append(g_ke)
        w_grd_logpsi.append(g_logpsi)

        # Parameter-response derivatives (ZVZB2)
        if param_response_batch is not None:
            O_f, dEL_f, dEL_R, dlp_R = param_response_batch(batch_orig)
            w_O_params.append(O_f)
            w_dEL_dparams.append(dEL_f)
            w_dEL_dR_nuc.append(dEL_R)
            w_dlogpsi_dR_nuc.append(dlp_R)

        # log|ψ| at original positions (once)
        log_psi_orig = log_psi_batch(batch_orig)

        # Single-fragment symmetry combos
        for frag_pos, op, label in single_frag_combos:
            batch_trans = apply_single_frag_symmop(
                batch_orig, frag_pos,
                symmetry_operations_map[op],
            )

            # Weight |psi(TR)|^2 / |psi(R)|^2 (unit Jacobian); the
            # screened samples get weight 0 at R
            batch_trans, weight = _screen_image(
                log_psi_batch(batch_trans), log_psi_orig,
                batch_trans, batch_orig,
            )

            g_ee, g_en, g_ke, g_logpsi = (vmc_gradient_batch(batch_trans))
            combo_grd_ee_en[label].append(
                g_ee + g_en,
            )
            combo_grd_ke[label].append(g_ke)
            combo_grd_logpsi[label].append(
                g_logpsi,
            )
            combo_weights[label].append(weight)

            E_trans = local_energy_batch(
                batch_trans,
            )
            combo_E_local[label].append(E_trans)

    # Stack all batches
    w_grd_ee_en = jnp.vstack(w_grd_ee_en)
    w_grd_ke = jnp.vstack(w_grd_ke)
    w_grd_logpsi = jnp.vstack(w_grd_logpsi)

    has_pr = param_response_batch is not None
    if has_pr:
        w_O_params = jnp.vstack(w_O_params)
        w_dEL_dparams = jnp.vstack(w_dEL_dparams)
        w_dEL_dR_nuc = jnp.vstack(w_dEL_dR_nuc)
        w_dlogpsi_dR_nuc = jnp.vstack(
            w_dlogpsi_dR_nuc,
        )

    if grd_storage == 'grouped':
        if has_pr:
            raise ValueError("the zvzb2 parameter response has no"
                             " grouped layout; use grd_storage="
                             "'samples'")
        return _write_grouped_and_energies(
            ofname_grd, block_cnt, grd_num_groups, local_energies,
            (w_grd_ee_en, w_grd_ke, w_grd_logpsi),
            single_frag_combos, combo_grd_ee_en, combo_grd_ke,
            combo_grd_logpsi, combo_weights, combo_E_local,
        )

    # Save to HDF5
    with h5py.File(ofname_grd, "a") as f:
        block_cnt_str = f'{block_cnt}'

        grp_names = [
            'grd_ee_en', 'grd_ke',
            'grd_logpsi', 'local_energies',
        ]
        if has_pr:
            grp_names += [
                'O_params', 'dEL_dparams',
                'dEL_dR_nuc', 'dlogpsi_dR_nuc',
            ]
        if single_frag_combos:
            grp_names.append('fragment_weights')
        for k in grp_names:
            if k not in f.keys():
                f.create_group(k)

        # Clean up existing block (restart)
        if block_cnt_str in f['grd_ee_en'].keys():
            del f['grd_ee_en'][block_cnt_str]
            del f['grd_ke'][block_cnt_str]
            del f['grd_logpsi'][block_cnt_str]
            del f['local_energies'][block_cnt_str]
            if has_pr:
                for prk in [
                    'O_params', 'dEL_dparams',
                    'dEL_dR_nuc', 'dlogpsi_dR_nuc',
                ]:
                    if prk in f and block_cnt_str in f[prk]:
                        del f[prk][block_cnt_str]
            for _, _, label in single_frag_combos:
                if label in f['grd_ee_en'] \
                        and block_cnt_str in f['grd_ee_en'][label]:
                    del f['grd_ee_en'][label][block_cnt_str]
                    del f['grd_ke'][label][block_cnt_str]
                    del f['grd_logpsi'][label][block_cnt_str]
                    del f['fragment_weights'][label][block_cnt_str]
                if (
                    label in f['local_energies']
                    and block_cnt_str in f['local_energies'][label]
                ):
                    del f['local_energies'][label][block_cnt_str]

        # A. Reference gradients
        f['grd_ee_en'].create_dataset(
            block_cnt_str, data=w_grd_ee_en,
        )
        f['grd_ke'].create_dataset(
            block_cnt_str, data=w_grd_ke,
        )
        f['grd_logpsi'].create_dataset(
            block_cnt_str, data=w_grd_logpsi,
        )
        f['local_energies'].create_dataset(
            block_cnt_str, data=local_energies,
        )

        # A2. Parameter-response data (ZVZB2)
        if has_pr:
            f['O_params'].create_dataset(
                block_cnt_str, data=w_O_params,
            )
            f['dEL_dparams'].create_dataset(
                block_cnt_str, data=w_dEL_dparams,
            )
            f['dEL_dR_nuc'].create_dataset(
                block_cnt_str, data=w_dEL_dR_nuc,
            )
            f['dlogpsi_dR_nuc'].create_dataset(
                block_cnt_str,
                data=w_dlogpsi_dR_nuc,
            )

        # B. Per-combo secondary gradients/weights
        for _, _, label in single_frag_combos:
            c_ee_en = jnp.vstack(
                combo_grd_ee_en[label],
            )
            c_ke = jnp.vstack(
                combo_grd_ke[label],
            )
            c_logpsi = jnp.vstack(
                combo_grd_logpsi[label],
            )
            c_w = jnp.concatenate(
                combo_weights[label],
            )

            for grp, data in [
                ('grd_ee_en', c_ee_en),
                ('grd_ke', c_ke),
                ('grd_logpsi', c_logpsi),
            ]:
                if label not in f[grp]:
                    f[grp].create_group(label)
                f[grp][label].create_dataset(
                    block_cnt_str, data=data,
                )

            if label not in f['fragment_weights']:
                f['fragment_weights'].create_group(
                    label,
                )
            f['fragment_weights'][label].create_dataset(
                block_cnt_str, data=c_w,
            )

            c_E = jnp.concatenate(
                combo_E_local[label],
            )
            if label not in f['local_energies']:
                f['local_energies'].create_group(
                    label,
                )
            f['local_energies'][label].create_dataset(
                block_cnt_str, data=c_E,
            )

    # Return per-combo weighted-mean block energies
    combo_weights_all = {
        label: jnp.concatenate(
            combo_weights[label],
        )
        for _, _, label in single_frag_combos
    }
    combo_block_E = {}
    for _, _, label in single_frag_combos:
        c_E = jnp.concatenate(
            combo_E_local[label],
        )
        w = combo_weights_all[label]
        combo_block_E[label] = _weighted_block_energy(w, c_E)
    return combo_block_E


def _solve_param_response(
    f, block_nums, enr_mean,
):
    """Estimate Jastrow parameter response dp/dR.

    Uses analytical linear response at the VMC
    optimum: ``dp/dR = -H_pp^{-1} · H_pR`` where
    ``H_pp`` is the energy Hessian w.r.t. Jastrow
    parameters and ``H_pR`` is the mixed
    parameter–nuclear second derivative.

    Leading-order estimators:

    .. math::

        H_{pp}[i,j] \\approx 2\\,\\mathrm{Cov}(
            E_L^{(i)}, O_j) + 2\\,\\mathrm{Cov}(
            E_L^{(j)}, O_i)

        H_{pR}[i,A,k] \\approx 2\\,\\mathrm{Cov}(
            \\partial E_L/\\partial R_{A,k}, O_i)
            + 2\\,\\mathrm{Cov}(E_L^{(i)},
            \\partial\\log|\\psi|/\\partial R_{A,k})

    Per-block walker-axis covariance moments are
    stream-accumulated so peak host RAM stays
    O(per-block) instead of O(total-walkers).

    Parameters
    ----------
    f : h5py.File
        Open HDF5 file handle for the gradient data.
    block_nums : list of int
        Sorted list of block indices.
    enr_mean : float
        Global mean local energy.

    Returns
    -------
    dp_dR : jnp.ndarray, shape (n_params, natom, 3)
        Parameter response vector, or ``None`` if
        the Hessian is singular.
    """
    # Stream over blocks: accumulate per-walker sums
    # and sums of products (the moments that determine
    # the covariances).  Each block array sees only
    # this loop iteration.
    s_O = None
    s_dEL_dp = None
    s_dEL_dR = None
    s_dlp_dR = None
    # Outer-product accumulators:
    s_dEL_dp_O = None       # (n_p, n_p)
    s_dEL_dR_O = None       # (n_nuc, 3, n_p)
    s_dEL_dp_dlp_dR = None  # (n_p, n_nuc, 3)
    n_w_total = 0

    for bc in block_nums:
        bcs = f'{bc}'
        O = np.asarray(
            f['O_params'][bcs][()], dtype=np.float64,
        )
        dEL_dp = np.asarray(
            f['dEL_dparams'][bcs][()], dtype=np.float64,
        )
        dEL_dR = np.asarray(
            f['dEL_dR_nuc'][bcs][()], dtype=np.float64,
        )
        dlp_dR = np.asarray(
            f['dlogpsi_dR_nuc'][bcs][()], dtype=np.float64,
        )
        n_w_total += O.shape[0]

        b_s_O = O.sum(axis=0)
        b_s_dEL_dp = dEL_dp.sum(axis=0)
        b_s_dEL_dR = dEL_dR.sum(axis=0)
        b_s_dlp_dR = dlp_dR.sum(axis=0)

        b_s_dEL_dp_O = dEL_dp.T @ O                # (n_p, n_p)
        b_s_dEL_dR_O = np.einsum(
            'wAk,wj->Akj', dEL_dR, O,
        )                                          # (n_nuc, 3, n_p)
        b_s_dEL_dp_dlp_dR = np.einsum(
            'wi,wAk->iAk', dEL_dp, dlp_dR,
        )                                          # (n_p, n_nuc, 3)

        if s_O is None:
            s_O = b_s_O
            s_dEL_dp = b_s_dEL_dp
            s_dEL_dR = b_s_dEL_dR
            s_dlp_dR = b_s_dlp_dR
            s_dEL_dp_O = b_s_dEL_dp_O
            s_dEL_dR_O = b_s_dEL_dR_O
            s_dEL_dp_dlp_dR = b_s_dEL_dp_dlp_dR
        else:
            s_O += b_s_O
            s_dEL_dp += b_s_dEL_dp
            s_dEL_dR += b_s_dEL_dR
            s_dlp_dR += b_s_dlp_dR
            s_dEL_dp_O += b_s_dEL_dp_O
            s_dEL_dR_O += b_s_dEL_dR_O
            s_dEL_dp_dlp_dR += b_s_dEL_dp_dlp_dR

    n_w = float(n_w_total)
    O_mean = s_O / n_w
    dEL_dp_mean = s_dEL_dp / n_w
    dEL_dR_mean = s_dEL_dR / n_w
    dlp_dR_mean = s_dlp_dR / n_w

    n_p = O_mean.shape[0]
    n_nuc = dEL_dR_mean.shape[0]

    # Cov(X, Y) = E[XY] - E[X]E[Y]
    cov_dEL_dp_O = (
        s_dEL_dp_O / n_w
        - np.outer(dEL_dp_mean, O_mean)
    )                                              # (n_p, n_p)
    cov_dEL_dR_O = (
        s_dEL_dR_O / n_w
        - np.einsum('Ak,j->Akj', dEL_dR_mean, O_mean)
    )                                              # (n_nuc, 3, n_p)
    cov_dEL_dp_dlp_dR = (
        s_dEL_dp_dlp_dR / n_w
        - np.einsum('i,Ak->iAk', dEL_dp_mean, dlp_dR_mean)
    )                                              # (n_p, n_nuc, 3)

    # H_pp = 2*(Cov(dEL_dp, O) + Cov(dEL_dp, O).T)
    H_pp = jnp.asarray(
        2.0 * (cov_dEL_dp_O + cov_dEL_dp_O.T)
    )

    # H_pR[i,A,k] = 2*(Cov(dEL_dR[A,k], O[i])
    #               + Cov(dEL_dp[i], dlp_dR[A,k]))
    H_pR = jnp.asarray(
        2.0 * (
            cov_dEL_dR_O.transpose(2, 0, 1)
            + cov_dEL_dp_dlp_dR
        )
    )                                              # (n_p, n_nuc, 3)

    # Solve dp/dR = -H_pp^{-1} H_pR
    cond_hpp = float(jnp.linalg.cond(H_pp))
    H_pR_flat = H_pR.reshape(n_p, -1)
    dp_dR_flat = -jnp.linalg.solve(
        H_pp, H_pR_flat,
    )
    dp_dR = dp_dR_flat.reshape(n_p, n_nuc, 3)

    if (
        not jnp.all(jnp.isfinite(dp_dR))
        or cond_hpp > 1e12
    ):
        print(
            f"  ZVZB2: H_pp ill-conditioned "
            f"(cond={cond_hpp:.2e}), skipping "
            f"parameter response correction"
        )
        dp_dR = None
    else:
        print(
            f"  ZVZB2: param response solved "
            f"({n_p} params, "
            f"cond(H_pp)={cond_hpp:.2e})"
        )

    return dp_dR


def _block_correlation(series, bin_size):
    """Correlation matrix of the columns of a block series.

    *series* has shape ``(T, M)``; its blocks are averaged in bins of
    *bin_size* and the sample correlation of the ``(N_b, M)`` bin
    means is returned.  Columns with zero variance (e.g. components a
    symmetry fixes at zero) are treated as uncorrelated with the rest.
    Returns ``None`` when fewer than two bins exist.
    """
    series = np.asarray(series, dtype=np.float64)
    bin_size = max(1, int(bin_size))
    n_b = series.shape[0] // bin_size
    if n_b < 2:
        return None
    bins = series[:n_b * bin_size].reshape(
        n_b, bin_size, -1,
    ).mean(axis=1)
    centered = bins - bins.mean(axis=0)
    cov = centered.T @ centered / (n_b - 1)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    ok = sd > 1e-12 * max(float(sd.max()), 1e-300)
    corr = np.eye(len(sd))
    sub = np.ix_(ok, ok)
    corr[sub] = cov[sub] / np.outer(sd[ok], sd[ok])
    return corr


def _sum_rule_matrix(coords, ref):
    """The 6 x 3N matrix ``C`` of the net force and torque about *ref*.

    ``C g`` stacks ``sum_i g_i`` (rows 0-2) and ``sum_i (r_i - ref) x
    g_i`` (rows 3-5) for a flattened field ``g`` (row-major over
    atoms, then x, y, z): the net force and the torque about *ref*,
    up to sign, of a gradient field.  Only rows 0-2, the
    translational sum rule, are enforced by
    :func:`_project_force_sum_rules`; rows 3-5 give the torque
    diagnostic.
    """
    rel = np.asarray(coords, dtype=float) - np.asarray(ref, dtype=float)
    n = rel.shape[0]
    C = np.zeros((6, 3 * n))
    for i in range(n):
        x, y, z = rel[i]
        # Translational rows.
        C[0, 3 * i + 0] = 1.0
        C[1, 3 * i + 1] = 1.0
        C[2, 3 * i + 2] = 1.0
        # Rotational rows: tau = sum_i r_i x F_i.
        # tau_x = sum (y F_z - z F_y)
        C[3, 3 * i + 2] += y
        C[3, 3 * i + 1] += -z
        # tau_y = sum (z F_x - x F_z)
        C[4, 3 * i + 0] += z
        C[4, 3 * i + 2] += -x
        # tau_z = sum (x F_y - y F_x)
        C[5, 3 * i + 1] += x
        C[5, 3 * i + 0] += -y
    return C


def _net_errors_from_cov(cov, coords, ref):
    """Errors of the net force and the torque about *ref*.

    *cov* is the ``(3N, 3N)`` covariance of the flattened force
    components; the errors are ``sqrt(diag(C cov C^T))`` with ``C``
    from :func:`_sum_rule_matrix`, returned as a ``(2, 3)`` array
    (net force, torque).  After the translational sum-rule projection
    the net-force rows of ``C (I - P)`` vanish, so its error is zero,
    while the torque keeps a finite error;
    :func:`_project_force_sum_rules` returns both as
    ``info['net_err']``, formed from ``C (I - P)`` directly.
    """
    C = _sum_rule_matrix(coords, ref)
    var = np.diag(C @ np.asarray(cov, dtype=float) @ C.T)
    return np.sqrt(np.clip(var, 0.0, None)).reshape(2, 3)


# Smallest eigenvalue of the component correlation matrix, relative to
# its largest, for the projection to be weighted by the full covariance
# (see :func:`_project_force_sum_rules`).
SUM_RULE_CORR_EIG_RTOL = 1e-8


def _sum_rule_weighting(corr, n_bins):
    """Choose the covariance weighting of the sum-rule projection.

    The projection enforces the translational sum rule only (see
    :func:`_project_force_sum_rules`), but the weighting covers all
    3N components.  Returns ``(use_full, description)``: the full
    covariance ``V = D corr D`` is used only when *corr* is given,
    there are at least ``MIN_BINS_PER_STATE`` bins per component (the
    rule :func:`OmegaQMC.utils.blue_combine_states` applies to its
    states) and *corr* is positive definite to within
    :data:`SUM_RULE_CORR_EIG_RTOL`; otherwise the diagonal weighting.
    """
    if corr is None:
        return False, "diagonal (no correlations available)"
    corr = np.asarray(corr, dtype=float)
    m = corr.shape[0]
    need = MIN_BINS_PER_STATE * m
    if n_bins is None:
        return False, "diagonal (number of bins unknown)"
    if n_bins < need:
        return False, (
            f"diagonal (only {n_bins} bins for {m} components;"
            f" the full covariance needs >= {need})"
        )
    eig = np.linalg.eigvalsh(0.5 * (corr + corr.T))
    if not eig[0] > SUM_RULE_CORR_EIG_RTOL * eig[-1]:
        return False, (
            "diagonal (correlation matrix not positive definite:"
            f" min / max eigenvalue = {eig[0] / eig[-1]:.2e})"
        )
    return True, f"full covariance ({n_bins} bins, {m} components)"


def _project_force_sum_rules(grd, grd_err, coords, ref, corr=None,
                             n_bins=None, return_info=False,
                             rotational=False):
    """Project a force/gradient estimate onto the translational
    sum rule (and, optionally, the rotational one) via constrained
    generalized least squares (Lagrange multipliers).

    The exact forces of an isolated molecule obey

        sum_i F_i = 0          (translational invariance of E)

    at any geometry.  SWCT enforces it per state (sample by sample
    with the ``'simple'`` estimator), but the fragment-wise PGCS
    average breaks it (different atoms are averaged over different
    state subsets).  Given the noisy averaged gradient ``grd`` with
    covariance ``W``, the minimum-chi-squared correction satisfying
    ``C g = 0`` is the oblique projection

        g_proj = (I - W C^T (C W C^T)^+ C) g ,

    where ``C`` is the 3 x 3N translational block (rows 0-2 of
    :func:`_sum_rule_matrix`).  The residual is absorbed mostly by
    the least well-determined components and the result satisfies
    the translational sum rule exactly.

    The rotational rule ``sum_i r_i x F_i = 0`` is deliberately *not*
    enforced.  For a GTO trial the MO coefficients are fixed on
    lab-frame (p, d, ...) AOs, so a rigid rotation of the nuclei at
    fixed coefficients is not a rotation of the wavefunction: the
    estimand, ``-grad E_V`` at fixed parameters, has the total
    torque ``-dE_V/d theta`` at fixed ``C``, which vanishes only if
    ``E_V`` is stationary in ``C``.  A rigid-rotation test on the
    water dimer gave 0.05-0.07 Ha/rad for a perturbed trial and
    ``|tau| < 0.005`` for a production RHF + Jastrow trial, so
    constraining ``tau = 0`` would bias the forces.  The torque about
    *ref* is instead reported, with its propagated error, as a
    diagnostic (``info['net_err']``).

    With *rotational*, ``C`` is the full 6 x 3N matrix and the torque
    about *ref* is constrained to zero as well.  This is unbiased
    only when the estimand is rotation-covariant, i.e. for forces
    with the CPHF orbital response (``mo_relax=True`` in
    :func:`OmegaQMC.vmc_gto.get_vmc_gto_func`); for a linear molecule
    the axial torque row vanishes and the pseudo-inverse drops it.

    The error is propagated as ``(I - P) V (I - P)^T``.  Without
    *corr*, ``V = W = Sigma = diag(grd_err**2)`` (independent
    components), which never exceeds the input variances.  Force
    components are not independent, though: SWCT makes
    ``sum_i F_i = 0`` hold sample by sample, so e.g. F_O,z and
    -(F_H1,z + F_H2,z) of a water are almost the same random
    variable, and the diagonal propagation would average their common
    noise away as if they were two independent measurements.  With
    *corr*, the correlation matrix of the components (from their
    block series), ``V = D corr D`` with ``D = diag(grd_err)``: the
    input errors are kept and only their correlations are added, so
    the propagated error is that of the projected estimate.

    The projection is then weighted by the same ``W = V``, which makes
    ``g_proj`` the minimum-chi-squared estimate under ``V`` and its
    variances ``diag(V - V C^T (C V C^T)^+ C V) <= diag(V)``: no error
    bar grows.  A correlation matrix from few bins is noisy or
    singular, so ``W = V`` only when there are at least
    ``MIN_BINS_PER_STATE`` (5) bins per component (*n_bins* >= 5 * 3N,
    the rule :func:`OmegaQMC.utils.blue_combine_states` applies to its
    states) and *corr* is positive definite to within
    :data:`SUM_RULE_CORR_EIG_RTOL`; otherwise ``W = Sigma`` and the
    error is still propagated with ``V`` (an honest error for a
    projection that is then not optimal, which can exceed the input
    error).
    ``C W C^T`` is nonsingular for any positive weights, linear
    molecules included (the axial torque row, which vanished, is no
    longer a constraint); a pseudo-inverse is kept anyway, so a
    degenerate ``W`` (e.g. zero errors) is handled gracefully.

    Parameters
    ----------
    grd, grd_err : array_like, shape (N, 3)
        Averaged gradient estimate and its per-component 1-sigma error.
    coords : array_like, shape (N, 3)
        Nuclear coordinates.
    ref : array_like, shape (3,)
        Reference point of the torque diagnostic (the translational
        projection itself does not depend on it).
    corr : array_like, shape (3N, 3N), optional
        Correlation matrix of the flattened components (row-major
        over atoms, then x, y, z), e.g. from
        :func:`_block_correlation`.  ``None`` (default) treats them as
        independent.
    n_bins : int, optional
        Number of bins *corr* was estimated from.  Without it the
        projection keeps the diagonal weighting.
    return_info : bool, optional
        Also return a dict with the weighting used and the
        propagated covariance.
    rotational : bool, optional
        Also enforce the rotational sum rule (zero torque about
        *ref*).  Default ``False``.

    Returns
    -------
    grd_proj : ndarray, shape (N, 3)
        Gradient obeying the translational sum rule (and the
        rotational one with *rotational*).
    grd_err_proj : ndarray, shape (N, 3)
        Propagated 1-sigma error of ``grd_proj``.
    info : dict
        Only with *return_info*: ``weighting``, ``"full covariance
        (...)"`` or ``"diagonal (<reason>)"``; ``cov``, the
        ``(3N, 3N)`` covariance ``(I - P) V (I - P)^T`` of
        ``grd_proj``; and ``net_err``, the ``(2, 3)`` errors of its
        net force (zero to round-off) and of its torque about *ref*
        (finite; see :func:`_net_errors_from_cov`).
    """
    grd = np.asarray(grd, dtype=float)
    grd_err = np.asarray(grd_err, dtype=float)
    coords = np.asarray(coords, dtype=float)
    ref = np.asarray(ref, dtype=float)
    n = grd.shape[0]
    g = grd.reshape(-1)                       # (3N,)
    sigma2 = (grd_err.reshape(-1)) ** 2        # (3N,)

    C6 = _sum_rule_matrix(coords, ref)         # (6, 3N)
    C = C6 if rotational else C6[:3]           # constrained rows

    if corr is None:
        cov_in = np.diag(sigma2)
    else:
        sd = np.sqrt(sigma2)
        cov_in = sd[:, None] * np.asarray(corr, dtype=float) * sd
    use_full, weighting = _sum_rule_weighting(corr, n_bins)

    # W C^T, (3N, k), with W = V or W = Sigma and k = 3 or 6
    sc_t = cov_in @ C.T if use_full else sigma2[:, None] * C.T
    csct = C @ sc_t                            # C W C^T, (k, k)
    csct_pinv = np.linalg.pinv(csct, rcond=1e-10)
    p = sc_t @ csct_pinv @ C                   # P = W C^T (..)^+ C
    m = np.eye(3 * n) - p                       # I - P

    g_proj = m @ g
    cov_proj = m @ cov_in @ m.T                 # (I-P) V (I-P)^T
    var_proj = np.clip(np.diag(cov_proj), 0.0, None)

    grd_proj = g_proj.reshape(n, 3)
    grd_err_proj = np.sqrt(var_proj).reshape(n, 3)
    if return_info:
        # Net force and torque errors from C6 (I - P), formed first
        # so that its round-off, not the square root of the round-off
        # of C6 cov_proj C6^T, sets the net-force error (C (I - P) = 0
        # exactly); the torque keeps its propagated error.
        cm = C6 @ m
        net_var = np.diag(cm @ cov_in @ cm.T)
        return grd_proj, grd_err_proj, {
            'weighting': weighting, 'cov': cov_proj,
            'net_err': np.sqrt(np.clip(net_var, 0.0, None)).reshape(2, 3),
        }
    return grd_proj, grd_err_proj


def _fragment_states(atom_frag_map, blue_states):
    """States entering each fragment's force BLUE.

    Maps every fragment id of *atom_frag_map* to the reference
    (``None``) followed by the kept secondary states (*blue_states*
    after the first) whose label applies a non-identity operation to
    that fragment; a fragment without one takes the reference alone.
    """
    frag_to_states = {fid: [None] for fid in set(atom_frag_map)}
    for label in blue_states[1:]:
        for part in label.split(','):
            fid_str, op = part.split(':')
            if op != 'E':
                frag_to_states[int(fid_str)].append(label)
                break
    return frag_to_states


# Number of standard errors by which a total torque must differ from
# zero for :func:`_torque_note` to flag it.
TORQUE_NSIGMA = 4.0

# Torque components (Hartree) at or below this magnitude are zero to
# round-off -- e.g. those a symmetric PGCS average cancels sample by
# sample, whose propagated error is round-off too -- and are never
# flagged by :func:`_torque_note`.  Statistical torques of a VMC run
# are many orders of magnitude larger.
TORQUE_ATOL = 1e-10


def _torque_note(where, torque, dtau, nsigma=TORQUE_NSIGMA,
                 mo_relax=False, atol=TORQUE_ATOL):
    """Flag a total torque that differs significantly from zero.

    The translational sum rule is exact, but the torque of a frozen-
    coefficient GTO trial is ``-dE_V/d theta`` at fixed MO
    coefficients (see :func:`_project_force_sum_rules`), which is
    nonzero unless the orbitals are stationary with respect to a
    rotation.  With the CPHF orbital response (*mo_relax* ``True``,
    the ``mo_relax`` attribute of the ``.grd.h5`` file) the orbitals
    follow a rotation and the expected torque is zero, so a large
    one points to an underestimated error or an estimator problem;
    *mo_relax* ``None`` means the file does not record it.  A
    torque is a diagnostic, never an error: when some component
    exceeds *nsigma* times its (nonzero) error, this issues a
    warning and returns the note for the log, else returns
    ``None``.  Components no larger than *atol* in magnitude are
    zero to round-off (a symmetric average cancels them; their
    error is round-off as well) and are never flagged.  *where*
    names the rows (e.g. ``"reference state"``).
    """
    torque = np.asarray(torque, dtype=float)
    dtau = np.asarray(dtau, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.where((dtau > 0.0) & (np.abs(torque) > atol),
                     np.abs(torque) / dtau, 0.0)
    if not np.any(z > nsigma):
        return None
    head = (f"Note: total torque of the {where} is {z.max():.1f} sigma"
            " from zero; ")
    if mo_relax is None:
        note = head + (
            "the file does not record mo_relax, so whether the"
            " orbitals follow a rotation is unknown; the torque is a"
            " diagnostic, not a constraint"
        )
    elif mo_relax:
        note = head + (
            "with the CPHF orbital response (mo_relax=True) the"
            " expected torque is zero, so check the error bars"
            " (blocking) and the force estimator; the torque is a"
            " diagnostic, not a constraint"
        )
    else:
        note = head + (
            "the orbitals are not stationary w.r.t. rotation"
            " (frozen MO coefficients), so the torque is a"
            " diagnostic, not a constraint"
        )
    warnings.warn(note, stacklevel=3)
    return note


# Markers delimiting the geometry block echoed at the head of a
# postprocessing log; ``read_omega_xyz_block`` slices between them.
XYZ_BEGIN = "--- Geometry (xyz, Angstrom) ---"
XYZ_END = "--- End geometry ---"


def _format_xyz_lines(symbols, coords_ang, frag_ids=None,
                      comment=None, ndec=10):
    """Render a geometry as xyz lines with a fragment-index column.

    Produces the project's extended-xyz flavour: an atom count, a
    comment line carrying a ``Properties=`` spec, then one
    ``symbol x y z fragment`` row per atom, wrapped in the
    :data:`XYZ_BEGIN` / :data:`XYZ_END` markers.

    Parameters
    ----------
    symbols : sequence of str
        Element symbols, one per atom.
    coords_ang : ndarray, shape (N, 3)
        Nuclear coordinates **in Angstrom** (xyz convention).
    frag_ids : sequence of int, optional
        Per-atom fragment labels.  ``None`` emits ``0`` for every atom,
        matching the default of
        :func:`~OmegaQMC.utils.parse_molecular_inspheres` when an xyz
        file carries no fragment column.
    comment : str, optional
        Appended to the ``Properties=`` spec on the comment line.
    ndec : int, optional
        Decimal places for the coordinates.  The default of 10 keeps the
        Bohr -> Angstrom conversion lossless well below any tolerance
        used downstream.

    Returns
    -------
    list of str
        The block's lines, without trailing newlines.
    """
    coords_ang = np.asarray(coords_ang, dtype=float)
    n = len(symbols)
    if frag_ids is None:
        frag_ids = [0] * n
    # ``parse_molecular_inspheres`` warns unless the comment line
    # advertises a molecule (fragment) column, so always emit the spec.
    head = "Properties=species:S:1:pos:R:3:molecule:I:1"
    if comment:
        head = f"{head}  {comment}"
    lines = [XYZ_BEGIN, str(n), head]
    w = ndec + 8
    for i in range(n):
        x, y, z = coords_ang[i]
        lines.append(
            f"{str(symbols[i]):<2s} {x:>{w}.{ndec}f} "
            f"{y:>{w}.{ndec}f} {z:>{w}.{ndec}f} "
            f"{int(frag_ids[i]):>4d}"
        )
    lines.append(XYZ_END)
    return lines


def _combo_local_energies(f, label, bcs, ref_local_energies):
    """E_L(T R) of secondary state *label* in block *bcs*.

    Both :func:`save_gto_gradients` and :func:`save_nn_gradients`
    store it as ``local_energies/<label>/<blk>``.  A file without it
    falls back to the reference E_L(R), which is exact only when T is
    a symmetry of the trial function acting on all electrons.
    """
    grp = f['local_energies']
    if label in grp and bcs in grp[label]:
        return jnp.asarray(grp[label][bcs][()])
    warnings.warn(
        f"local_energies/{label}/{bcs} missing; the Pulay term of "
        f"state {label} uses the reference E_L(R) (biased unless the "
        "operation is an exact symmetry of the trial function).",
        stacklevel=3,
    )
    return ref_local_energies


# Offset threshold of the correlated-sampling diagnostics of a PGCS
# secondary state (see :func:`_cs_diagnostic_lines`); the ESS/N
# threshold is :data:`OmegaQMC.utils.CS_ESS_MIN`.
CS_OFFSET_WARN_Z = 4.0
# Offsets below this many Ha are round-off (e.g. an exact symmetry,
# whose offset and error both vanish) and are never flagged.
CS_OFFSET_ATOL = 1e-8


def _new_cs_accumulator(has_el):
    """Per-block running sums for :func:`_cs_diagnostic_lines`."""
    return {
        'has_el': has_el, 'dmax': 0.0, 'w_blk': [], 'y_blk': [],
        'd_blk': [], 'n_blk': [],
    }


def _cs_accumulate(acc, w, e_t, e_ref, e_v):
    """Fold one block of a secondary state into *acc*.

    *w* are the PGCS weights psi^2(T R) / psi^2(R), *e_t* and *e_ref*
    the local energies E_L(T R) and E_L(R) of the same samples, and
    *e_v* the reference variational energy (the mean of *e_ref* over
    the analysed blocks).  Only scalars are kept (four per block), so
    memory stays per-block.  The weight statistics come from
    :func:`OmegaQMC.utils.select_cs_states`.
    """
    if acc['has_el']:
        w = np.asarray(w, dtype=np.float64).ravel()
        e_t = np.asarray(e_t, dtype=np.float64).ravel()
        e_ref = np.asarray(e_ref, dtype=np.float64).ravel()
        _cs_accumulate_sums(
            acc, float(w.sum()), float((w * (e_t - e_v)).sum()),
            float((e_ref - e_v).sum()), e_ref.size,
            float(np.abs(e_t - e_ref).max()),
        )


def _cs_accumulate_sums(acc, w_sum, y_sum, d_sum, n, dmax):
    """Fold one block's sums into *acc* (see :func:`_cs_accumulate`).

    ``w_sum = sum w``, ``y_sum = sum w (E_L(T R) - E_V)``, ``d_sum =
    sum (E_L(R) - E_V)`` over the block's *n* samples, and *dmax* its
    ``max |E_L(T R) - E_L(R)|``; the grouped layout gives these from
    its per-group sums.
    """
    acc['dmax'] = max(acc['dmax'], float(dmax))
    acc['w_blk'].append(float(w_sum))
    acc['y_blk'].append(float(y_sum))
    acc['d_blk'].append(float(d_sum))
    acc['n_blk'].append(int(n))


def _center_block_series(series, d_series, d_enr):
    """Block series whose scatter is that of the force estimate.

    The Pulay term ``2 <(E_L - E_V) dlnpsi/dR>`` uses the mean E_V of
    all analysed blocks, so the estimate depends on the samples
    through E_V as well.  A series formed with E_V held fixed misses
    that dependence: it carries the fluctuation ``2 <dlnpsi/dR>
    (E_b - E_V)`` of the block energies E_b, which cancels in the
    estimate itself.  The delta-method series

        G_b + <dG/dE_V> (E_b - E_V)

    removes it; it is the series of the covariance ``2 cov(E_L,
    dlnpsi/dR)``, unchanged when a constant is added to dlnpsi/dR.
    Its mean is that of *series*, because ``sum_b d_enr = 0``.

    Parameters
    ----------
    series : array_like, shape (T, natom, 3)
        Per-block gradients G_b, formed with the common E_V.
    d_series : array_like, shape (T, natom, 3)
        Their derivatives dG_b/dE_V, ``-2 <w dlnpsi/dR>_b / <w>_b``
        (plus the parameter-response part, if any).
    d_enr : array_like, shape (T,)
        ``(sum_b E_L - n_b E_V) / nbar`` of the reference samples of
        each block, E_b - E_V for blocks of equal size.  E_V is the
        reference mean for every state, so this is the reference
        series for the secondary states too.
    """
    series = np.asarray(series, dtype=np.float64)
    d_series = np.asarray(d_series, dtype=np.float64)
    # an undefined (nan) block, where a state's weights sum to zero,
    # stays nan without spreading to the others
    ok = np.isfinite(d_series).all(axis=(1, 2))
    if not ok.any():
        return series
    slope = d_series[ok].mean(axis=0)
    return series + np.asarray(d_enr)[:, None, None] * slope


def _grouped_block_terms(rd, block_cnt, states, grd_nn, enr_mean):
    """One block's force terms per state from the grouped layout.

    The block's term of the force series of state *s* is the ratio
    of block sums ``A / W`` over all its samples, with ``W = sum w``
    and

        A = W grd_nn + sum w grd_ee_en + sum w grd_ke
            + 2 [sum w (E_L - c) grd_logpsi
                 + (c - E_V) sum w grd_logpsi] ,

    each sum the total over the walker groups: the estimator the
    samples layout uses, so both layouts agree for any grouping
    (for the reference state, w = 1, it is the flat block mean).

    A state whose weights sum to zero in the block (all its samples
    screened) has a ``nan`` block mean.

    Returns
    -------
    dict
        Per state: ``(block_mean, ee_en_sum, ke_sum, pulay_sum,
        w_sum, cs, d_bmean)``, the sums over the block weighted by w,
        with ``cs = (w_sum, y_sum, d_sum, n, dmax)`` for
        :func:`_cs_accumulate_sums` (``None`` for the reference) and
        ``d_bmean`` the derivative of ``block_mean`` with respect to
        E_V, for :func:`_center_block_series`.
    """
    vec = rd.vectors(block_cnt)
    nn = np.asarray(grd_nn, dtype=np.float64)
    ref = rd.scalars(block_cnt, None)
    c = ref['shift']
    n_tot = int(ref['n'].sum())
    d_sum = float(ref['sum_we'].sum()) + (c - enr_mean) * n_tot
    out = {}
    for label in states:
        k = rd.index[label]
        sc = rd.scalars(block_cnt, label)
        sw = sc['sum_w']
        ee = vec['sum_w_grd_ee_en'][k]
        ke = vec['sum_w_grd_ke'][k]
        pul = 2.0 * (vec['sum_w_e_grd_logpsi'][k]
                     + (c - enr_mean) * vec['sum_w_grd_logpsi'][k])
        w_sum = float(sw.sum())
        # undefined (nan) when every sample of the block is screened
        bmean = ((w_sum * nn + ee.sum(axis=0) + ke.sum(axis=0)
                  + pul.sum(axis=0)) / w_sum if w_sum > 0.0
                 else np.full_like(nn, np.nan))
        d_bmean = (-2.0 * vec['sum_w_grd_logpsi'][k].sum(axis=0) / w_sum
                   if w_sum > 0.0 else np.full_like(nn, np.nan))
        cs = None
        if label is not None:
            cs = (w_sum,
                  float(sc['sum_we'].sum()) + (c - enr_mean) * w_sum,
                  d_sum, n_tot, float(sc['max_abs_de'].max()))
        out[label] = (bmean, ee.sum(axis=0), ke.sum(axis=0),
                      pul.sum(axis=0), w_sum, cs, d_bmean)
    return out


def _cs_diagnostic_lines(label, acc, stats):
    """Correlated-sampling diagnostics of PGCS secondary state *label*.

    Over the analysed samples (after ``equil_cutoff``) reports

    * the mean weight, ``max w / sum w`` and the Kish
      effective-sample-size ratio ``ESS/N = (sum w)^2 / (N sum w^2)``,
      taken from *stats*, this state's entry of the statistics
      returned by :func:`OmegaQMC.utils.select_cs_states` (which also
      warns about a small ESS/N);
    * the energy offset ``<w E_L(T R)>/<w> - E_V`` and its standard
      error.  The offset is the ratio estimator ``r = sum_b Y_b /
      sum_b W_b`` over per-block sums ``Y_b = sum w (E_L(T R) -
      E_V)`` and ``W_b = sum w``.  ``E_V`` is the mean of the same
      blocks' ``E_L(R)``, so the error is that of the difference:
      the delta-method series of both ratios,

          Z_b = (Y_b - r W_b) / Wbar - (D_b - d n_b) / nbar ,

      with ``D_b = sum (E_L(R) - E_V)`` over the block's ``n_b``
      samples and ``d = sum_b D_b / sum_b n_b`` (zero), gets its
      error from its autocorrelation time
      (:func:`OmegaQMC.utils.fft_block_error`), as every state does,
      so correlation between blocks is accounted for and the noise
      common to ``E_L(T R)`` and ``E_L(R)`` cancels;
    * ``max |E_L(T R) - E_L(R)|``.

    The offset is zero in expectation for any operation (it estimates
    the same E_V from the transformed samples), and it and the weight
    statistics vanish identically for an exact symmetry.  Warns, and
    never raises, when the offset is more than
    :data:`CS_OFFSET_WARN_Z` standard errors from zero (and above the
    round-off level :data:`CS_OFFSET_ATOL`).  The energy
    items are skipped when ``local_energies/<label>`` is absent.

    Returns:
        List of lines for the state's section of the log.
    """
    if not stats['n'] > 0 or not stats['mean_w'] > 0.0:
        return ["Correlated sampling: no weights to analyse"]
    scr = stats.get('screened', float('nan'))
    lines = [
        f"Correlated sampling: mean w = {stats['mean_w']:.6g},"
        f" max w / sum w = {stats['max_frac']:.3e},"
        f" ESS/N = {stats['ess']:.4f} (N = {stats['n']}),"
        + (f" screened (w = 0) {100.0 * scr:.4g}%" if scr == scr
           else " screened n/a"),
    ]
    if not acc['has_el']:
        lines.append(
            "Correlated sampling: local_energies/"
            f"{label} absent; energy offset not available",
        )
        return lines
    W = np.asarray(acc['w_blk'])
    Y = np.asarray(acc['y_blk'])
    D = np.asarray(acc['d_blk'])
    n = np.asarray(acc['n_blk'], dtype=np.float64)
    offset = float(Y.sum() / W.sum())
    nblk = len(W)
    if nblk > 1:
        z = ((Y - offset * W) / W.mean()
             - (D - D.sum() / n.sum() * n) / n.mean())
        serr = float(fft_block_error(z))
    else:
        serr = float('nan')
    lines.append(
        "Correlated sampling: <w E_L(TR)>/<w> - E_V ="
        f" {offset:.6g} ± {serr:.3g} Ha,"
        f" max |E_L(TR) - E_L(R)| = {acc['dmax']:.3e} Ha",
    )
    if (serr > 0.0 and abs(offset) > CS_OFFSET_WARN_Z * serr
            and abs(offset) > CS_OFFSET_ATOL):
        warnings.warn(
            f"PGCS state {label}: <w E_L(TR)>/<w> - E_V ="
            f" {offset:.3g} Ha is {abs(offset) / serr:.1f} standard"
            " errors from zero; the correlated-sampling estimate of"
            " this state is biased or its weights are undersampled.",
            stacklevel=3,
        )
    return lines


def postproc_h5_pgcs(
        prefix: str = "vmc",
        logfile: bool | str = False,
        walker_based_batch_size: int = 10,
        project_states: bool = False,
        equil_cutoff: int | str = 0,
        ess_min: float | None = CS_ESS_MIN,
        project_sum_rules: bool | str = "auto",
        project_torque: bool = False,
        check_old_fallback: bool = False,
) -> jnp.ndarray:
    """Post-process VMC gradient data to obtain \
nuclear forces using PGCS.

    Reads the gradient HDF5 file written by
    :meth:`_VMCDriverGTO.__call__` and applies Point
    Group Correlated Sampling (PGCS) to obtain
    symmetry-averaged estimates of the nuclear forces
    and their statistical errors.

    Both layouts of the file are read (see
    :mod:`OmegaQMC.grd_store`) and give the same results.  A
    secondary state's term of the per-block force series is the
    PGCS ratio of block sums, ``sum w X(T R) / sum w`` over all the
    block's samples (the flat block mean for the reference state);
    its ee+eN, KE and Pulay rows are its means weighted by w over all
    analysed samples.  Every energy, weight and offset is likewise
    formed from per-block sums.

    Each secondary state's section of the log starts with its
    correlated-sampling diagnostics (mean weight, ``max w / sum
    w``, Kish ESS/N, the energy offset ``<w E_L(TR)>/<w> - E_V``
    and ``max |E_L(TR) - E_L(R)|``), with a warning for a small
    ESS/N or a significant offset; see
    :func:`_cs_diagnostic_lines`.

    Only the secondary states chosen by
    :func:`OmegaQMC.utils.select_cs_states` enter the fragment-wise
    BLUE: a state whose Kish ESS/N is below *ess_min* is still
    analysed and printed, but not combined, and an atom whose fragment
    has no kept secondary state takes the reference force alone.  The
    energy post-processing
    (:func:`OmegaQMC.observables.energy.postproc_h5_pgcs`) makes the
    same decision on the same blocks, and both logs print it in the
    same lines.

    Every printed error bar (per-atom forces, net force and torque,
    per state and averaged) comes from the walker-averaged per-block
    series of that quantity and its integrated autocorrelation time
    (:func:`OmegaQMC.utils.fft_block_error`), so it accounts for
    correlation between blocks.  The series includes the dependence of
    the Pulay term on the sampled E_V (:func:`_center_block_series`),
    which leaves every per-state force unchanged and removes noise
    from its error that the force does not have.  These are the
    variances of the
    covariance :func:`OmegaQMC.utils.blue_combine_states` combines
    the states with, and of the covariance the sum-rule projection
    is weighted by and propagates; both take the correlations from
    bins of ``ceil(2 kappa)`` blocks.

    Parameters
    ----------
    prefix : str, optional
        File-name stem used when the VMC run was set
        up (the ``prefix`` argument of
        :func:`get_vmc_gto_func`).  The function looks
        for ``<prefix>.grd.h5``; trailing ``.chk.h5``
        or ``.grd.h5`` suffixes are stripped
        automatically.  Default is ``"vmc"``.
    logfile : bool or str, optional
        Controls logging output.  ``False`` (default)
        suppresses logging.  ``True`` writes to
        ``<prefix>.log``.  A string is used as the log
        file path directly (a ``.log`` extension is
        appended if absent).
    walker_based_batch_size : int, optional
        Unused; kept for backward compatibility.  (It
        batched the per-walker binning within each block,
        which no longer takes place.)  Default is 10.
    project_states : bool, optional
        When ``True``, apply the translational
        sum-rule projection
        (:func:`_project_force_sum_rules`) to *each*
        per-state force vector before it is printed.
        With the ``'simple'`` SWCT estimator the
        translational sum is already exact sample by
        sample, so this changes nothing there; it
        matters for estimators where the rule holds
        only in expectation.  The torque is not
        constrained (it is ``-dE_V/d theta`` at fixed
        MO coefficients, nonzero unless the orbitals
        are stationary w.r.t. rotation) and is printed
        as a diagnostic.  The flag does **not** change
        the fragment-wise averaged result, which is
        projected separately (see *project_sum_rules*).
        Default is ``False``.
    equil_cutoff : int or str, optional
        Number of leading blocks to discard as
        equilibration before the time-series analysis;
        equivalently the block index (in sorted order) at
        which the analysis starts.  Applied uniformly to
        the energy mean, parameter-response solve, and the
        per-state force series.  Pass the string ``"auto"``
        to detect the cutoff from the reference per-block
        energy series via
        :func:`OmegaQMC.utils.equilibration_length`.
        Default is ``0`` (use all blocks).
    ess_min : float or None, optional
        Smallest Kish ESS/N of a secondary state's
        fragment weights for it to enter the BLUE; see
        :func:`OmegaQMC.utils.select_cs_states`.  ``0``
        or ``None`` combines every state.  Default
        :data:`OmegaQMC.utils.CS_ESS_MIN` (0.1).
    project_sum_rules : bool or str, optional
        Whether the fragment-wise averaged forces are projected onto
        the translational sum rule (:func:`_project_force_sum_rules`).
        The projection repairs the defect of combining different atoms
        over different states; when every fragment is left with the
        reference state alone there is no such defect, and projecting
        would only push a noisy estimate onto the sum rule.
        ``"auto"`` (default) therefore skips it in that case, and
        reports the reference rows as the averaged rows; ``True``
        always projects, ``False`` never does.  The log states which
        applied, and the covariance weighting of the projection.
        The per-state rows are governed by *project_states* alone.
        The total torque about the center of mass is not
        constrained unless *project_torque* says so; it is printed
        with its error, and a warning flags one more than
        ``TORQUE_NSIGMA`` (4) sigma from zero (see
        :func:`_torque_note`, whose note depends on the
        ``mo_relax`` attribute of the ``.grd.h5`` file; a file
        without it, written before it was recorded, gets a warning
        and is treated as unknown).
    project_torque : bool, optional
        When ``True``, the projections chosen by *project_sum_rules*
        and *project_states* also constrain the total torque about
        the center of mass to zero (:func:`_project_force_sum_rules`
        with ``rotational=True``).  That is unbiased only for forces
        with the CPHF orbital response, so it is applied only when
        the file records ``mo_relax=True``; otherwise a warning is
        issued and the projection stays translational.  Default
        ``False``.
    check_old_fallback : bool, optional
        When ``True``, flag the samples of the earlier PGCS fallback
        (weight 1 at ``R`` for ``psi^2(TR)/psi^2(R) <= 1e-4``) in the
        blocks written before the zero-weight screen, and print each
        state's flagged fraction with its ESS/N and mean w as stored
        and with the flagged weights set to 0 (see
        :func:`OmegaQMC.grd_store.old_fallback_stats`; samples layout
        only).  It does not change the estimates.  Default ``False``.

    Returns
    -------
    grd : jnp.ndarray, shape (num_atoms, 3)
        Mean nuclear forces (negative energy gradient)
        in Hartree/Bohr.
    grd_err : jnp.ndarray, shape (num_atoms, 3)
        Statistical error (standard error of the mean)
        of each force component.
    """
    from pyscf import gto

    if project_sum_rules not in ("auto", True, False):
        raise ValueError(
            "project_sum_rules must be 'auto', True or False,"
            f" got {project_sum_rules!r}"
        )

    suffixes_checked = [".chk.h5", ".grd.h5"]
    for s in suffixes_checked:
        if prefix.endswith(s):
            prefix = prefix[:-len(s)]
    # ofname_chkpt = prefix + ".chk.h5"
    ofname_grd = prefix + ".grd.h5"
    if not logfile or (
        isinstance(logfile, str) and logfile == ""
    ):
        ofname_log = None
    elif logfile is True:
        # Documented behaviour: ``True`` -> "<prefix>.log".
        ofname_log = prefix + ".log"
    else:
        ofname_log = logfile.strip() \
            if logfile.endswith(".log") \
            else logfile.strip() + ".log"

    # 64 MiB chunk cache — coalesces multi-dataset
    # per-block reads into fewer libhdf5 calls.
    with h5py.File(
        ofname_grd, 'r', rdcc_nbytes=64 * 1024 ** 2,
    ) as f:
        atom_symbols = (
            f["system"]["atom_symbols"][()].split()
        )
        atom_coords = f["system"]["atom_coords"]
        # ``atom_coords`` is always Bohr: every writer fills it from
        # pyscf's ``mol.atom_coords()``, which converts to Bohr
        # whatever ``Mole.unit`` the input geometry used.  The stored
        # ``units`` label records ``Mole.unit`` -- the unit of that
        # *input* -- so a run set up in Angstrom labels Bohr
        # coordinates 'ANGSTROM'.  Feeding that label back to
        # ``gto.M`` scaled every length by 1 / 0.52917721 = 1.8897 and
        # silently corrupted the sum-rule projection and the torque
        # rows, so the geometry is rebuilt in Bohr unconditionally and
        # the label is only checked.  Files written before this was
        # fixed therefore read correctly here.
        myUnits = (
            f["system"]["units"][()].decode()
        )
        if myUnits.strip().upper() not in ("BOHR", "AU", "A.U."):
            warnings.warn(
                f"{ofname_grd}: system/units is {myUnits!r} but "
                "system/atom_coords is written in Bohr; ignoring the "
                "label and reading the geometry as Bohr.",
                stacklevel=2,
            )
        mole_data = [
            (atom_symbols[i].decode(),
             atom_coords[i, :])
            for i in range(len(atom_symbols))
        ]
        # Geometry/mass container only: nothing below this point builds
        # integrals, it is read for atom_coords, atom_mass_list and
        # atom_symbol alone, so every element gets a one-primitive
        # placeholder rather than a real basis. Naming a real basis tied
        # this call to that basis's element coverage; the name used here
        # was "mini", which pyscf does not ship, so it raised
        # BasisNotFoundError unless the optional basis-set-exchange
        # package happened to be installed. spin=None lets pyscf pick a
        # consistent spin so open-shell systems build as well.
        placeholder = [[0, [1.0, 1.0]]]
        myMol = gto.M(
            atom=mole_data,
            basis={sym: placeholder for sym, _ in mole_data},
            unit='Bohr', spin=None,
        )

        if "atom_fragment_map" in f["system"]:
            atom_frag_map = list(
                f["system"]["atom_fragment_map"][:]
            )
        else:
            atom_frag_map = None

        # Per-block arrays are read lazily from ``f``
        # inside the streaming block loop below
        # — peak host RAM stays O(per-block) instead of O(total file size).

        # Either layout (see :mod:`OmegaQMC.grd_store`): the
        # grouped one holds per-(block, walker group, state) sums.
        grouped = grd_storage_of(f) == 'grouped'
        rd = GroupedReader(f) if grouped else None
        block_nums = file_block_nums(f)

        # Streaming pass over blocks — read only one block
        # of ``local_energies`` at a time, keeping the
        # per-block sum/size so the energy mean can be
        # formed after the equilibration cutoff is applied
        # (and, for ``"auto"``, the per-block mean series
        # the cutoff is detected from).
        block_sums = []
        block_sizes = []
        for block_cnt in block_nums:
            if grouped:
                s_, n_ = rd.ref_energy_sum(block_cnt)
                block_sums.append(s_)
                block_sizes.append(n_)
                continue
            le_block = f['local_energies'][f'{block_cnt}']
            block_sums.append(
                float(np.asarray(le_block[()]).sum(
                    dtype=np.float64,
                ))
            )
            block_sizes.append(le_block.size)

        # Resolve the equilibration cutoff (auto or int);
        # the single slice below feeds the energy mean, the
        # parameter-response solve, and the force series.
        auto_msg = None
        if equil_cutoff == "auto":
            ref_series = [
                s / n for s, n in zip(block_sums, block_sizes)
            ]
            equil_cutoff = equilibration_length(ref_series)
            auto_msg = (
                "Auto-detected equilibration at block"
                f" index {equil_cutoff}"
            )
        elif isinstance(equil_cutoff, bool) \
                or not isinstance(equil_cutoff, int):
            raise ValueError(
                "equil_cutoff must be a non-negative int"
                f" or 'auto', got {equil_cutoff!r}"
            )
        elif equil_cutoff < 0:
            raise ValueError(
                "equil_cutoff must be non-negative,"
                f" got {equil_cutoff}"
            )
        if equil_cutoff >= len(block_nums):
            raise ValueError(
                f"equil_cutoff ({equil_cutoff}) discards"
                f" all {len(block_nums)} blocks"
            )
        block_nums = block_nums[equil_cutoff:]
        enr_mean = (
            sum(block_sums[equil_cutoff:])
            / sum(block_sizes[equil_cutoff:])
        )

        # Deviation of each analysed block's energy from E_V, for the
        # error bars (see _center_block_series); sums to zero.
        n_ana = np.asarray(block_sizes[equil_cutoff:], dtype=np.float64)
        d_enr_blk = (
            np.asarray(block_sums[equil_cutoff:], dtype=np.float64)
            - enr_mean * n_ana
        ) / n_ana.mean()

        grd_nn = jnp.asarray(f['grd_nn'][()])

        # Which estimator wrote the file (absent in older files).
        if 'force_warp' in f.attrs:
            warp_weights = f.attrs.get('warp_weights', None)
            print(
                f"Force estimator: warp = {f.attrs['force_warp']}"
                + (f", weights = {warp_weights}"
                   if warp_weights is not None else "")
            )

        # Whether the forces include the CPHF orbital response, which
        # makes the expected total torque zero (absent in older
        # files: unknown).
        mo_relax = f.attrs.get('mo_relax', None)
        if mo_relax is None:
            warnings.warn(
                f"{ofname_grd} does not record mo_relax (written"
                " before it was recorded); the torque diagnostic"
                " treats it as unknown",
                stacklevel=2,
            )
        else:
            mo_relax = bool(mo_relax)
            print(f"Force estimator: mo_relax = {mo_relax}")
        rotational = bool(project_torque) and mo_relax is True
        if project_torque and not rotational:
            warnings.warn(
                "project_torque=True needs forces with the CPHF"
                f" orbital response, but mo_relax = {mo_relax} in"
                f" {ofname_grd}; projecting the translational sum"
                " rule only",
                stacklevel=2,
            )
        proj_kind = ("translational + rotational" if rotational
                     else "translational only")

        # Secondary state labels (sorted, either layout)
        combo_labels = file_combo_labels(f)
        states = [None] + combo_labels
        # States entering the BLUE, decided from the
        # fragment weights of the analysed blocks only, as
        # in the energy post-processing.
        blue_states, cs_stats = select_cs_states(
            f, states, block_nums, ess_min,
        )

        # Detect parameter-response data (ZVZB2).
        # ``_solve_param_response`` streams per-block.
        has_pr = ('O_params' in f)
        dp_dR = None
        if has_pr and states[0] is None:
            dp_dR = _solve_param_response(
                f, block_nums, enr_mean,
            )

        if ofname_log is None:
            fout = sys.stdout
        else:
            fout = open(ofname_log, 'w', 1)

        # Echo the geometry the forces are computed from, first thing,
        # so the log is self-contained: the frame-transform pipeline
        # (:func:`make_reframe_log`) reads it back to align this run
        # against another package's standard orientation.
        # ``atom_coords`` is always Bohr (written from pyscf
        # ``mol.atom_coords()``); convert here rather than going through
        # ``myMol``, whose ``unit=myUnits`` round-trip misreads runs that
        # were set up in Angstrom.
        for line in _format_xyz_lines(
            [s.decode() for s in atom_symbols],
            np.asarray(atom_coords[:]) * BOHR,
            frag_ids=atom_frag_map,
            comment=("OmegaQMC working frame "
                     "(center of nuclear charge + "
                     "charge-inertia axes)"),
        ):
            print(line, file=fout)

        if auto_msg is not None:
            print(auto_msg, file=fout)

        ref_grd_tot = None
        ref_grd_err = None
        all_state_results = {}

        # Per-state accumulators, indexed by state_label.
        # Loop order is inverted vs the eager-preload
        # version so each block is read from disk once
        # and all states are processed before moving on
        # to the next block.
        valid_samples_count = {s: 0 for s in states}
        grd_ee_en_sum = {s: 0.0 for s in states}
        grd_ke_sum = {s: 0.0 for s in states}
        grd_pulay_sum = {s: 0.0 for s in states}
        # Per-block walker-averaged force series, feeding
        # the final mean, every printed error bar
        # (``fft_block_error``) and the BLUE block series.
        # Each entry is reduced to (num_nuc, 3) per
        # block so peak RAM stays O(num_nuc) rather than
        # growing as O(num_blocks * num_walkers).
        grd_blockmean_list = {s: [] for s in states}
        # d(block mean)/dE_V of the same terms.
        d_blockmean_list = {s: [] for s in states}
        # Correlated-sampling diagnostics of each secondary
        # state (per-block scalars only).
        cs_acc = {
            label: _new_cs_accumulator(
                grouped or label in f['local_energies'],
            )
            for label in combo_labels
        }
        # The net force and the torque about the center of
        # mass get their errors from their own block series
        # (linear in the force series, so formed after the
        # loop): a sum rule that holds sample by sample then
        # gives a zero error, which adding the per-atom
        # errors in quadrature does not.
        coords_net = np.asarray(myMol.atom_coords())
        com_net = np.average(
            coords_net, axis=0,
            weights=np.asarray(myMol.atom_mass_list()),
        )
        rel_com = coords_net - com_net

        for block_cnt in block_nums:
            bcs = f'{block_cnt}'

            if grouped:
                # Per-group sums -> the same per-block terms as
                # the samples layout (block-level ratios; component
                # sums weighted by w).
                terms = _grouped_block_terms(
                    rd, block_cnt, states, grd_nn, enr_mean,
                )
                for state_label in states:
                    bmean, ee_s, ke_s, pu_s, w_s, cs, d_bmean = (
                        terms[state_label]
                    )
                    grd_blockmean_list[state_label].append(
                        jnp.asarray(bmean)
                    )
                    d_blockmean_list[state_label].append(d_bmean)
                    grd_ee_en_sum[state_label] = (
                        grd_ee_en_sum[state_label] + ee_s[None]
                    )
                    grd_ke_sum[state_label] = (
                        grd_ke_sum[state_label] + ke_s[None]
                    )
                    grd_pulay_sum[state_label] = (
                        grd_pulay_sum[state_label] + pu_s[None]
                    )
                    valid_samples_count[state_label] += w_s
                    if cs is not None:
                        _cs_accumulate_sums(cs_acc[state_label], *cs)
                continue

            # Reference local energies E_L(R): Pulay term
            # of the reference state (and of any secondary
            # state written without its own E_L, see below).
            local_energies = jnp.asarray(
                f['local_energies'][bcs][()]
            )
            d_enr = local_energies - enr_mean
            num_steps_per_block, num_walkers = (
                local_energies.shape
            )

            # Param-response per-block tensors (loaded
            # once per block, reused only on the
            # reference state).
            if dp_dR is not None:
                O_p_block = jnp.asarray(
                    f['O_params'][bcs][()]
                )
                dEL_p_block = jnp.asarray(
                    f['dEL_dparams'][bcs][()]
                )

            # Hoist all per-state HDF5 dataset reads
            # for this block up front: one indexed
            # lookup per dataset instead of repeating
            # ``f['grd_ee_en'][...][bcs][()]`` style
            # chains inside the state loop.  Caches
            # group handles too.
            block_data = {}
            ee_en_grp = f['grd_ee_en']
            ke_grp = f['grd_ke']
            lp_grp = f['grd_logpsi']
            block_data[None] = (
                jnp.asarray(ee_en_grp[bcs][()]),
                jnp.asarray(ke_grp[bcs][()]),
                jnp.asarray(lp_grp[bcs][()]),
                None,
                local_energies,
            )
            if combo_labels:
                fw_grp = f['fragment_weights']
                for label in combo_labels:
                    block_data[label] = (
                        jnp.asarray(
                            ee_en_grp[label][bcs][()]
                        ),
                        jnp.asarray(
                            ke_grp[label][bcs][()]
                        ),
                        jnp.asarray(
                            lp_grp[label][bcs][()]
                        ),
                        jnp.asarray(
                            fw_grp[label][bcs][()]
                        ),
                        _combo_local_energies(
                            f, label, bcs, local_energies,
                        ),
                    )

            for state_label in states:
                grd_ee_en, grd_ke, grd_logpsi, frag_w, e_loc = (
                    block_data[state_label]
                )

                _, num_nuc, _ = grd_ee_en.shape

                grd_ee_en = grd_ee_en.reshape(
                    num_steps_per_block,
                    num_walkers, num_nuc, 3,
                )
                grd_ke = grd_ke.reshape(
                    num_steps_per_block,
                    num_walkers, num_nuc, 3,
                )
                grd_logpsi = grd_logpsi.reshape(
                    num_steps_per_block,
                    num_walkers, num_nuc, 3,
                )
                # Pulay term at the configuration the state's
                # gradients were evaluated at: E_L(T R) for a
                # secondary state, so that the whole local
                # force O(T R) enters the correlated-sampling
                # identity <O> = <w O(T R)> / <w>.  E_V stays
                # the reference mean (= <w E_L(T R)> / <w> in
                # expectation).
                grd_pulay = 2.0 * jnp.einsum(
                    'sw,swnK->swnK',
                    e_loc.reshape(
                        num_steps_per_block, num_walkers,
                    ) - enr_mean,
                    grd_logpsi,
                )

                # Sum the gradient contributions directly
                # instead of ``jnp.stack(...).sum(axis=0)``,
                # which would materialize a 4x ``(s, w, n, 3)``
                # tensor only to immediately reduce it away.
                # ``grd_nn`` broadcasts over the leading
                # step/walker axes on its own, so the explicit
                # ``broadcast_to`` is unnecessary too.
                grd_tot_sw = (
                    grd_nn[jnp.newaxis, jnp.newaxis, :, :]
                    + grd_ee_en + grd_ke + grd_pulay
                )

                # dF/dE_V of the local terms (error bars only)
                d_grd_sw = -2.0 * grd_logpsi

                # Parameter-response correction
                if (
                    dp_dR is not None
                    and state_label is None
                ):
                    n_jp = O_p_block.shape[-1]
                    O_p = O_p_block.reshape(
                        num_steps_per_block,
                        num_walkers, n_jp,
                    )
                    dEL_p = dEL_p_block.reshape(
                        num_steps_per_block,
                        num_walkers, n_jp,
                    )
                    cv = (
                        dEL_p
                        + 2.0 * (d_enr[..., None] * O_p)
                    )
                    delta_f = jnp.einsum(
                        'swi,inK->swnK', cv, dp_dR,
                    )
                    grd_tot_sw = grd_tot_sw + delta_f
                    d_grd_sw = d_grd_sw - 2.0 * jnp.einsum(
                        'swi,inK->swnK', O_p, dp_dR,
                    )

                # ``frag_w`` for combo states was already
                # read into ``block_data`` above.
                if frag_w is not None:
                    frag_w = frag_w.reshape(
                        num_steps_per_block,
                        num_walkers,
                    )
                    _cs_accumulate(
                        cs_acc[state_label], frag_w, e_loc,
                        local_energies, enr_mean,
                    )

                # This block's term of the force series: the mean
                # over all its samples, for a secondary state the
                # ratio of block sums sum w X(T R) / sum w (the
                # PGCS estimator, ratio bias O(1 / samples per
                # block)).  A mean of per-walker ratios, over each
                # walker's few steps, carried a larger ratio bias.
                # Only this (num_nuc, 3) reduction is kept per
                # block; every error comes from the block series.
                if frag_w is None:
                    grd_blockmean_list[state_label].append(
                        grd_tot_sw.mean(axis=0).mean(axis=0)
                    )
                    d_blockmean_list[state_label].append(
                        np.asarray(d_grd_sw.mean(axis=(0, 1)))
                    )
                    grd_ee_en_sum[state_label] = (
                        grd_ee_en_sum[state_label]
                        + grd_ee_en.sum(axis=0)
                    )
                    grd_ke_sum[state_label] = (
                        grd_ke_sum[state_label]
                        + grd_ke.sum(axis=0)
                    )
                    grd_pulay_sum[state_label] = (
                        grd_pulay_sum[state_label]
                        + grd_pulay.sum(axis=0)
                    )
                    valid_samples_count[state_label] += (
                        local_energies.shape[0]
                    )
                    continue

                # undefined (nan) when every sample of the block
                # is screened (weight 0)
                w_blk = float(frag_w.sum())
                grd_blockmean_list[state_label].append(
                    jnp.einsum('sw,swnk->nk', frag_w, grd_tot_sw)
                    / w_blk if w_blk > 0.0
                    else jnp.full_like(grd_nn, jnp.nan)
                )
                d_blockmean_list[state_label].append(np.asarray(
                    jnp.einsum('sw,swnk->nk', frag_w, d_grd_sw)
                    / w_blk if w_blk > 0.0
                    else jnp.full_like(grd_nn, jnp.nan)
                ))
                # The ee+eN / KE / Pulay rows of a secondary state
                # are its means weighted by w over all analysed
                # samples, as in the grouped layout.
                for acc_, x_ in ((grd_ee_en_sum, grd_ee_en),
                                 (grd_ke_sum, grd_ke),
                                 (grd_pulay_sum, grd_pulay)):
                    acc_[state_label] = acc_[state_label] + jnp.einsum(
                        'sw,swnk->nk', frag_w, x_,
                    )[None]
                valid_samples_count[state_label] += float(w_blk)

        # --- Per-state post-loop averaging + report ---
        # ``num_nuc`` is reused below and is constant
        # across states / blocks; pull it from the
        # reference NN gradient tensor.
        num_nuc = int(grd_nn.shape[0])

        # The force series all errors and BLUE covariances are formed
        # from, with the fluctuation of E_V included.
        grd_series = {
            s: _center_block_series(
                jnp.stack(grd_blockmean_list[s]), d_blockmean_list[s],
                d_enr_blk,
            )
            for s in states if grd_blockmean_list[s]
        }

        # Kappa of every force component of every state: its
        # per-state error (fft_block_error), the diagonal of its
        # BLUE covariance.  One correlation bin size per
        # component (atom, direction): that of the component's
        # fragment-wise BLUE, from the kappas of the states
        # entering it (the reference alone when nothing is
        # combined); it is also the fallback bin size of a
        # non-finite kappa.
        # A state with an undefined (nan) block, where its weights
        # sum to zero, is not analysed; select_cs_states has
        # dropped it from the BLUE.
        comp_kappa = {}
        zero_w_blocks = {}
        for s in states:
            if valid_samples_count[s] > 0 and s in grd_series:
                ser = grd_series[s]
                bad = ~np.isfinite(ser.reshape(len(ser), -1)).all(1)
                if bad.any():
                    zero_w_blocks[s] = (int(bad.sum()), len(ser))
                    continue
                comp_kappa[s] = block_kappas(
                    ser.reshape(len(ser), -1), nan_to=None,
                ).reshape(num_nuc, 3)
        n_blk_all = (len(grd_series[None])
                     if None in grd_series else len(block_nums))
        frag_states = (
            _fragment_states(atom_frag_map, blue_states)
            if atom_frag_map is not None and combo_labels else None
        )
        comp_bin = np.ones((num_nuc, 3), dtype=int)
        for i in range(num_nuc):
            rel = ([None] if frag_states is None
                   else frag_states[atom_frag_map[i]])
            rel = [s for s in rel if s in comp_kappa]
            for k in range(3):
                kmax = max((comp_kappa[s][i, k] for s in rel
                            if np.isfinite(comp_kappa[s][i, k])),
                           default=1.0)
                comp_bin[i, k] = blue_bin_size(
                    n_blk_all, kmax, max(len(rel), 1),
                )

        for state_label in states:
            vsc = valid_samples_count[state_label]
            if state_label in zero_w_blocks:
                nan3 = jnp.full_like(grd_nn, jnp.nan)
                grd_ee_en = grd_ke = grd_pulay = nan3
                grd_tot = grd_err = nan3
                torque = jnp.full(3, jnp.nan)
                net_err = np.full((2, 3), np.nan)
                grd_block_series = None
                state_bin_size = 1
            elif vsc > 0:
                grd_ee_en = (
                    grd_ee_en_sum[state_label] / vsc
                )
                grd_ke = grd_ke_sum[state_label] / vsc
                grd_pulay = (
                    grd_pulay_sum[state_label] / vsc
                )

                # Per-block walker-averaged force series,
                # (num_blocks, num_nuc, 3); ``grd_tot`` is
                # its mean over blocks (which the centering in
                # ``grd_series`` leaves unchanged).
                grd_block_series = jnp.asarray(grd_series[state_label])
                grd_tot = grd_block_series.mean(axis=0)

                # Standard errors from the autocorrelation time
                # of each component's block series, the
                # variances the BLUE uses, so that the
                # per-state rows and the averaged rows agree.
                series_np = np.asarray(grd_block_series)
                n_blk = series_np.shape[0]
                err_np = fft_block_error(
                    series_np.reshape(n_blk, -1),
                    kappa=comp_kappa[state_label].reshape(-1),
                    fallback_bin_size=comp_bin.reshape(-1),
                )
                grd_err = jnp.asarray(err_np.reshape(num_nuc, 3))
                state_bin_size = int(comp_bin.max())

                torque, _ = (
                    compute_torque_with_error(
                        myMol, grd_tot, grd_err,
                    )
                )
                # Errors of the net force and of the torque
                # about the center of mass, (2, 3), from their
                # own block series, estimated the same way.
                net_series = np.concatenate([
                    series_np.sum(axis=1),
                    np.cross(rel_com, series_np).sum(axis=1),
                ], axis=1)
                net_err = fft_block_error(
                    net_series,
                ).reshape(2, 3)

                grd_ee_en = jnp.mean(grd_ee_en, axis=0)
                grd_ke = jnp.mean(grd_ke, axis=0)
                grd_pulay = jnp.mean(grd_pulay, axis=0)

                grd_block_series = np.asarray(
                    grd_block_series
                )
            else:
                grd_ee_en = jnp.zeros_like(grd_nn)
                grd_ke = jnp.zeros_like(grd_nn)
                grd_pulay = jnp.zeros_like(grd_nn)
                grd_tot = jnp.zeros_like(grd_nn)
                grd_err = jnp.zeros_like(grd_nn)
                torque = jnp.zeros(3)
                net_err = np.zeros((2, 3))
                grd_block_series = None
                state_bin_size = 1

            if state_label is None:
                ref_grd_tot = grd_tot
                ref_grd_err = grd_err

            all_state_results[state_label] = (
                grd_tot, grd_err, grd_block_series, net_err,
            )

            # Per-state printing optionally uses copies
            # projected onto the translational sum rule
            # (``project_states``).  The values stored in
            # ``all_state_results`` above and the returned
            # reference force stay unprojected, so neither the
            # fragment-wise average nor the return value is
            # affected.  The torque is constrained only with
            # ``project_torque`` on an ``mo_relax=True`` file.
            proj_line = None
            if project_states and grd_block_series is not None:
                coords_state = np.asarray(myMol.atom_coords())
                masses_state = np.asarray(
                    myMol.atom_mass_list()
                )
                com_state = np.average(
                    coords_state, axis=0, weights=masses_state,
                )
                grd_tot_p, grd_err_p, proj_info = (
                    _project_force_sum_rules(
                        grd_tot, grd_err,
                        coords_state, com_state,
                        corr=_block_correlation(
                            np.asarray(grd_block_series).reshape(
                                len(grd_block_series), -1,
                            ),
                            state_bin_size,
                        ),
                        n_bins=(
                            len(grd_block_series) // state_bin_size
                        ),
                        return_info=True, rotational=rotational,
                    )
                )
                proj_line = (
                    f"Sum-rule projection ({proj_kind}):"
                    f" weighting = {proj_info['weighting']}"
                )
                grd_tot_print = jnp.asarray(grd_tot_p)
                grd_err_print = jnp.asarray(grd_err_p)
                torque_print, _ = (
                    compute_torque_with_error(
                        myMol, grd_tot_print, grd_err_print,
                    )
                )
                net_err_print = proj_info['net_err']
            else:
                grd_tot_print = grd_tot
                grd_err_print = grd_err
                torque_print = torque
                net_err_print = net_err
            dF_sys, dtau_print = net_err_print

            with jnp.printoptions(
                precision=12, suppress=True,
            ):
                if state_label is not None:
                    print("\n--- Secondary state:"
                          f" {state_label} ---",
                          file=fout)
                    for line in _cs_diagnostic_lines(
                        state_label, cs_acc[state_label],
                        cs_stats[state_label],
                    ):
                        print(line, file=fout)
                    if state_label in zero_w_blocks:
                        nb, nt = zero_w_blocks[state_label]
                        print(f"Not analysed: sum w = 0 in {nb} of"
                              f" {nt} blocks (all samples screened);"
                              " dropped from the BLUE", file=fout)
                else:
                    print("\n--- Reference state ---",
                          file=fout)
                if proj_line is not None:
                    print(proj_line, file=fout)

                print('NN gradients\n', grd_nn, file=fout)
                print('ee+eN gradients\n', grd_ee_en,
                      file=fout)
                print('KE gradients\n', grd_ke, file=fout)
                print('Pulay gradients\n', grd_pulay,
                      file=fout)
                print('Total gradients\n', grd_tot_print,
                      file=fout)

                fout.write("Total forces (-gradients)\n")
                for i in range(num_nuc):
                    fout.write(
                        "{:4s}"
                        "{:>16.6g} ± {:>12.6g}"
                        "{:>16.6g} ± {:>12.6g}"
                        "{:>16.6g} ± {:>12.6g}\n"
                        .format(
                            myMol.atom_symbol(i),
                            -grd_tot_print[i, 0],
                            grd_err_print[i, 0],
                            -grd_tot_print[i, 1],
                            grd_err_print[i, 1],
                            -grd_tot_print[i, 2],
                            grd_err_print[i, 2],
                        )
                    )
                F_sys = -np.asarray(grd_tot_print).sum(axis=0)
                fout.write("Total force on system\n")
                fout.write(
                    "    {:>16.6g} ± {:>12.6g}"
                    "{:>16.6g} ± {:>12.6g}"
                    "{:>16.6g} ± {:>12.6g}\n"
                    .format(
                        F_sys[0], dF_sys[0],
                        F_sys[1], dF_sys[1],
                        F_sys[2], dF_sys[2],
                    )
                )
                coords_np = np.asarray(myMol.atom_coords())
                centroid = coords_np.mean(axis=0)
                F_np = -np.asarray(grd_tot_print)
                dF_np = np.asarray(grd_err_print)
                fout.write(
                    "Torque per atom (about centroid)\n"
                )
                for i in range(num_nuc):
                    x, y, z = coords_np[i] - centroid
                    Fx, Fy, Fz = F_np[i]
                    dFx, dFy, dFz = dF_np[i]
                    tau_i = np.array([
                        y * Fz - z * Fy,
                        z * Fx - x * Fz,
                        x * Fy - y * Fx,
                    ])
                    dtau_i = np.sqrt(np.array([
                        (y * dFz) ** 2 + (z * dFy) ** 2,
                        (z * dFx) ** 2 + (x * dFz) ** 2,
                        (x * dFy) ** 2 + (y * dFx) ** 2,
                    ]))
                    fout.write(
                        "{:4s}"
                        "{:>16.6g} ± {:>12.6g}"
                        "{:>16.6g} ± {:>12.6g}"
                        "{:>16.6g} ± {:>12.6g}\n"
                        .format(
                            myMol.atom_symbol(i),
                            tau_i[0], dtau_i[0],
                            tau_i[1], dtau_i[1],
                            tau_i[2], dtau_i[2],
                        )
                    )
                fout.write("Total torque (about center of mass)\n")
                fout.write(
                    "    {:>16.6g} ± {:>12.6g}"
                    "{:>16.6g} ± {:>12.6g}"
                    "{:>16.6g} ± {:>12.6g}\n"
                    .format(
                        torque_print[0], dtau_print[0],
                        torque_print[1], dtau_print[1],
                        torque_print[2], dtau_print[2],
                    )
                )
                if grd_block_series is not None:
                    note = _torque_note(
                        "reference state" if state_label is None
                        else f"state {state_label}",
                        torque_print, dtau_print, mo_relax=mo_relax,
                    )
                    if note is not None:
                        fout.write(note + "\n")
                fout.write("\n")

        if combo_labels:
            for line in cs_selection_lines(
                states, blue_states, cs_stats, ess_min,
            ):
                print(line, file=fout)
            if check_old_fallback:
                for line in old_fallback_lines(
                    f, combo_labels, block_nums,
                ):
                    print(line, file=fout)

        # --- Fragment-wise BLUE averaging of PGCS ---
        if atom_frag_map is not None and combo_labels:
            # Only the kept states; a fragment left without
            # a secondary state takes the reference alone.
            frag_to_states = frag_states

            avg_grd_tot_np = np.zeros((num_nuc, 3))
            avg_grd_err_np = np.zeros((num_nuc, 3))
            # Per-block series of each combined component,
            # sum_s w_s F_s(t), for the correlations the
            # sum-rule projection propagates its error with.
            avg_series = None
            avg_bin_size = 1

            # The projection repairs the defect of combining
            # atoms over different states; with every fragment
            # reference-only there is none, so "auto" skips it
            # and the reference rows are reported unchanged.
            all_reference = all(
                len(v) == 1 for v in frag_to_states.values()
            )
            do_project = (
                not all_reference
                if project_sum_rules == "auto"
                else project_sum_rules
            )
            reference_rows = all_reference and not do_project

            if not reference_rows:
                # Per-(atom, direction) BLUE combination across
                # the states that touched atom i's fragment.
                # The (num_blocks,) scalar series feeding BLUE
                # is the per-block walker-averaged force
                # component ``F_{i,k}`` for each relevant state.
                for i in range(num_nuc):
                    fid = atom_frag_map[i]
                    relevant_states = frag_to_states.get(
                        fid, [None],
                    )
                    series_block = {
                        s: all_state_results[s][2]
                        for s in relevant_states
                    }
                    # Fallback when any state has no valid
                    # samples (no time series available): use
                    # the per-state mean/error directly.
                    if any(
                        series_block[s] is None
                        for s in relevant_states
                    ):
                        forces = jnp.stack([
                            all_state_results[s][0][i]
                            for s in relevant_states
                        ])
                        errors = jnp.stack([
                            all_state_results[s][1][i]
                            for s in relevant_states
                        ])
                        N = len(relevant_states)
                        avg_series = False      # no correlations
                        avg_grd_tot_np[i] = np.asarray(
                            forces.mean(axis=0)
                        )
                        avg_grd_err_np[i] = np.asarray(
                            jnp.sqrt(jnp.sum(errors ** 2, axis=0))
                            / N
                        )
                        continue

                    for k in range(3):
                        series_ik = {
                            s: series_block[s][:, i, k]
                            for s in relevant_states
                        }
                        mean, err, _, w_ik, bin_ik = (
                            blue_combine_states(
                                series_ik, relevant_states,
                                kappa_per_label={
                                    s: comp_kappa[s][i, k]
                                    for s in relevant_states
                                },
                            )
                        )
                        avg_grd_tot_np[i, k] = mean
                        avg_grd_err_np[i, k] = err
                        if avg_series is None:
                            avg_series = np.zeros(
                                (len(series_ik[None]), num_nuc, 3),
                            )
                        if avg_series is not False:
                            avg_series[:, i, k] = sum(
                                w_s * np.asarray(series_ik[s])
                                for w_s, s in zip(w_ik, relevant_states)
                            )
                            avg_bin_size = max(avg_bin_size, bin_ik)

            # Enforce the exact translational sum rule
            # (sum F = 0) that the fragment-wise averaging
            # breaks, via constrained GLS projection weighted by
            # the components' covariance.  The torque is not
            # constrained: for frozen MO coefficients on lab-frame
            # AOs it is -dE_V/d theta, nonzero unless the orbitals
            # are stationary w.r.t. rotation (see
            # ``_project_force_sum_rules``).  It is reported about
            # the center of mass, matching
            # ``compute_torque_with_error`` below, as a diagnostic.
            # The net force and torque errors come from the
            # covariance of the printed rows: the reference
            # state's own series, the projected covariance (zero
            # for the net force after projection), or the BLUE
            # errors with the combined series' correlations.
            coords_for_proj = np.asarray(myMol.atom_coords())
            masses_for_proj = np.asarray(myMol.atom_mass_list())
            com_for_proj = np.average(
                coords_for_proj, axis=0, weights=masses_for_proj,
            )
            avg_corr = avg_n_bins = None
            if not reference_rows and isinstance(avg_series, np.ndarray):
                avg_corr = _block_correlation(
                    avg_series.reshape(len(avg_series), -1),
                    avg_bin_size,
                )
                avg_n_bins = len(avg_series) // avg_bin_size
            if reference_rows:
                avg_grd_tot_np = np.asarray(all_state_results[None][0])
                avg_grd_err_np = np.asarray(all_state_results[None][1])
                avg_net_err = all_state_results[None][3]
                proj_line = (
                    f"Sum-rule projection ({proj_kind}): skipped"
                    " (every fragment is reference-only, so the"
                    " fragment average has no defect to repair); the"
                    " averaged rows are the reference rows"
                    if project_sum_rules == "auto" else
                    f"Sum-rule projection ({proj_kind}): disabled"
                    " (project_sum_rules=False); the averaged rows are"
                    " the reference rows"
                )
            elif do_project:
                avg_grd_tot_np, avg_grd_err_np, proj_info = (
                    _project_force_sum_rules(
                        avg_grd_tot_np, avg_grd_err_np,
                        coords_for_proj, com_for_proj,
                        corr=avg_corr, n_bins=avg_n_bins,
                        return_info=True, rotational=rotational,
                    )
                )
                avg_net_err = proj_info['net_err']
                proj_line = (
                    f"Sum-rule projection ({proj_kind}):"
                    f" weighting = {proj_info['weighting']}"
                )
            else:
                sd = avg_grd_err_np.reshape(-1)
                avg_net_err = _net_errors_from_cov(
                    np.diag(sd ** 2) if avg_corr is None
                    else sd[:, None] * avg_corr * sd,
                    coords_for_proj, com_for_proj,
                )
                proj_line = (
                    f"Sum-rule projection ({proj_kind}):"
                    " disabled (project_sum_rules=False)"
                )
            print(proj_line, file=fout)

            avg_grd_tot = jnp.asarray(avg_grd_tot_np)
            avg_grd_err = jnp.asarray(avg_grd_err_np)

            avg_torque, _ = (
                compute_torque_with_error(
                    myMol, avg_grd_tot, avg_grd_err,
                )
            )
            dF_sys, avg_dtau = np.asarray(avg_net_err)

            with jnp.printoptions(
                precision=12, suppress=True,
            ):
                fout.write("\nℹ️\tFragment-wise averaged forces\n")
                fout.write("Total gradients (averaged)\n")
                fout.write(f" {avg_grd_tot}\n")
                fout.write("Total forces (-gradients, averaged)\n")
                for i in range(num_nuc):
                    fid = atom_frag_map[i]
                    n_states = len(
                        frag_to_states.get(
                            fid, [None],
                        )
                    )
                    fout.write(
                        "{:4s}"
                        "{:>16.6g} ± {:>12.6g}"
                        "{:>16.6g} ± {:>12.6g}"
                        "{:>16.6g} ± {:>12.6g}"
                        "  (fragment {},"
                        " over {} states)\n"
                        .format(
                            myMol.atom_symbol(i),
                            -avg_grd_tot[i, 0], avg_grd_err[i, 0],
                            -avg_grd_tot[i, 1], avg_grd_err[i, 1],
                            -avg_grd_tot[i, 2], avg_grd_err[i, 2],
                            fid, n_states,
                        )
                    )
                F_sys = -np.asarray(avg_grd_tot).sum(axis=0)
                fout.write(
                    "Total force on system (averaged)\n"
                )
                fout.write(
                    "    {:>16.6g} ± {:>12.6g}"
                    "{:>16.6g} ± {:>12.6g}"
                    "{:>16.6g} ± {:>12.6g}\n"
                    .format(
                        F_sys[0], dF_sys[0],
                        F_sys[1], dF_sys[1],
                        F_sys[2], dF_sys[2],
                    )
                )
                coords_np = np.asarray(myMol.atom_coords())
                centroid = coords_np.mean(axis=0)
                F_np = -np.asarray(avg_grd_tot)
                dF_np = np.asarray(avg_grd_err)
                fout.write(
                    "Torque per atom (about centroid,"
                    " averaged)\n"
                )
                for i in range(num_nuc):
                    x, y, z = coords_np[i] - centroid
                    Fx, Fy, Fz = F_np[i]
                    dFx, dFy, dFz = dF_np[i]
                    tau_i = np.array([
                        y * Fz - z * Fy,
                        z * Fx - x * Fz,
                        x * Fy - y * Fx,
                    ])
                    dtau_i = np.sqrt(np.array([
                        (y * dFz) ** 2 + (z * dFy) ** 2,
                        (z * dFx) ** 2 + (x * dFz) ** 2,
                        (x * dFy) ** 2 + (y * dFx) ** 2,
                    ]))
                    fout.write(
                        "{:4s}"
                        "{:>16.6g} ± {:>12.6g}"
                        "{:>16.6g} ± {:>12.6g}"
                        "{:>16.6g} ± {:>12.6g}\n"
                        .format(
                            myMol.atom_symbol(i),
                            tau_i[0], dtau_i[0],
                            tau_i[1], dtau_i[1],
                            tau_i[2], dtau_i[2],
                        )
                    )
                fout.write(
                    "Total torque (about center of mass,"
                    " averaged)\n"
                )
                fout.write(
                    "    {:>16.6g} ± {:>12.6g}"
                    "{:>16.6g} ± {:>12.6g}"
                    "{:>16.6g} ± {:>12.6g}\n"
                    .format(
                        avg_torque[0], avg_dtau[0],
                        avg_torque[1], avg_dtau[1],
                        avg_torque[2], avg_dtau[2],
                    )
                )
                note = _torque_note(
                    "fragment-wise average", avg_torque, avg_dtau,
                    mo_relax=mo_relax,
                )
                if note is not None:
                    fout.write(note + "\n")
                fout.write("\n")

            ref_grd_tot = avg_grd_tot
            ref_grd_err = avg_grd_err

        if ofname_log is not None:
            fout.close()

        return -ref_grd_tot, ref_grd_err


# ---------------------------------------------------------------------------
# Cross-code frame transforms ("reframing")
# ---------------------------------------------------------------------------
# OmegaQMC reorients a molecule into its own canonical frame (center of
# nuclear charge + charge-weighted-inertia axes) before doing any work, and
# every other quantum-chemistry package does something similar with its own
# convention for the degrees of freedom that symmetry does not fix (for a
# Cs system both may put the mirror plane at z = 0, yet the in-plane axes
# differ by a rotation about z -- see tests/orient-molecule/FINDINGS.md).
#
# The two working geometries are therefore the *same rigid body* expressed
# in different frames.  Rather than reproduce any package's orientation
# convention, we recover the map between the frames and record it compactly
# as a translation vector and a rotation matrix in a ``reframe.log``:
#
#     x_target = R @ (x_source + t)        (translate first, then rotate)
#
# Forces are vectors and torques are pseudovectors, so with det(R) = +1
#
#     F_target = R @ F_source     tau_target = R @ tau_source
#
# and the translation cancels for both.  Everything below reads plain-text
# stdout/log files; the HDF5 gradient file is not re-read.

# per-atom force line:  "O   <Fx> ± <dFx> <Fy> ± <dFy> <Fz> ± <dFz> ..."
# The symbol may carry a numeric tag ("O1") when atoms were labelled.
_FORCE_LINE = re.compile(
    r"^\s*([A-Za-z]{1,2}\d*)\s+"
    r"([-+0-9.eE]+|[-+]?(?:nan|inf))\s*±\s*([-+0-9.eE]+|[-+]?(?:nan|inf))\s+"
    r"([-+0-9.eE]+|[-+]?(?:nan|inf))\s*±\s*([-+0-9.eE]+|[-+]?(?:nan|inf))\s+"
    r"([-+0-9.eE]+|[-+]?(?:nan|inf))\s*±\s*([-+0-9.eE]+|[-+]?(?:nan|inf))")

# Force/torque block headers written by postproc_h5_pgcs.
_BLOCK_HEADERS = {
    "Total forces (-gradients)": ("force", "state"),
    "Total forces (-gradients, averaged)": ("force", "averaged"),
    "Torque per atom (about centroid)": ("torque", "state"),
    "Torque per atom (about centroid, averaged)": ("torque", "averaged"),
}

SUPPORTED_PACKAGES = ("g16", "nwchem")


def _bare_symbol(sym):
    """Strip a trailing numeric tag from an element symbol ("O1" -> "O")."""
    return re.sub(r"\d+$", "", str(sym)).strip()


# ---------------------------------------------------------------------------
# Readers: OmegaQMC postprocessing log
# ---------------------------------------------------------------------------

def read_omega_xyz_block(logpath):
    """Parse the geometry echoed at the head of a postprocessing log.

    Reads the block that :func:`postproc_h5_pgcs` writes between the
    :data:`XYZ_BEGIN` and :data:`XYZ_END` markers.

    Returns
    -------
    (symbols, coords_ang, frag_ids)
        Element symbols, an ``(N, 3)`` array of coordinates **in
        Angstrom**, and the per-atom fragment labels.

    Raises
    ------
    ValueError
        If the log carries no geometry block (e.g. it predates this
        feature); callers may then fall back to
        :func:`read_omega_orientation`.
    """
    with open(logpath) as fh:
        lines = fh.read().splitlines()
    try:
        i0 = next(i for i, ln in enumerate(lines)
                  if ln.strip() == XYZ_BEGIN)
    except StopIteration:
        raise ValueError(
            f"No geometry block ({XYZ_BEGIN!r}) in {logpath!r}") from None
    try:
        i1 = next(i for i in range(i0 + 1, len(lines))
                  if lines[i].strip() == XYZ_END)
    except StopIteration:
        raise ValueError(
            f"Unterminated geometry block in {logpath!r}") from None

    body = lines[i0 + 1:i1]
    if len(body) < 2:
        raise ValueError(f"Empty geometry block in {logpath!r}")
    natoms = int(body[0].split()[0])
    symbols, coords, frags = [], [], []
    for ln in body[2:2 + natoms]:
        parts = ln.split()
        symbols.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
        frags.append(int(parts[4]) if len(parts) > 4 else 0)
    if len(symbols) != natoms:
        raise ValueError(
            f"Geometry block in {logpath!r} declares {natoms} atoms but "
            f"carries {len(symbols)} rows")
    return symbols, np.array(coords, dtype=float), frags


def read_omega_orientation(logpath):
    """Parse OmegaQMC's reoriented geometry from a VMC run's stdout.

    Legacy/alternate source, kept for logs written before
    :func:`postproc_h5_pgcs` began echoing its geometry (see
    :func:`read_omega_xyz_block`, which should be preferred).
    ``generate_molecular_orbitals`` echoes the post-transformation
    geometry as a Python-literal list of ``(symbol, [x, y, z],
    fragment_id)`` tuples when ``mol.verbose >= 3``.

    Returns ``(symbols, coords_bohr, frag_ids)`` -- note the
    coordinates are **in Bohr**, unlike
    :func:`read_omega_xyz_block`.
    """
    with open(logpath) as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("[('") or s.startswith("[("):
                atoms = ast.literal_eval(s)
                symbols = [a[0] for a in atoms]
                coords = np.array([a[1] for a in atoms], float)
                frags = [a[2] if len(a) > 2 else 0 for a in atoms]
                return symbols, coords, frags
    raise ValueError(f"No OmegaQMC geometry line found in {logpath!r}")


def read_omega_force_blocks(logpath):
    """Parse every per-atom force/torque block in a postprocessing log.

    Scans the whole log, tracking the ``--- Reference state ---`` /
    ``--- Secondary state: <label> ---`` markers, so each block is
    labelled by the state it belongs to.  Blocks whose header mentions
    ``reframed`` are skipped, so re-reading a file that already contains
    reframed output cannot rotate it a second time.

    Returns
    -------
    list of dict
        One entry per block, in file order, with keys ``quantity``
        (``"force"`` / ``"torque"``), ``kind`` (``"state"`` /
        ``"averaged"``), ``label`` (``None`` for the reference state,
        else the secondary-state label), ``header``, ``symbols``,
        ``values`` and ``errors`` (both ``(N, 3)``), plus ``frag_ids``
        and ``n_states`` where the averaged block records them.
    """
    with open(logpath) as fh:
        lines = fh.read().splitlines()

    blocks = []
    state_label = None
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("--- Reference state"):
            state_label = None
        elif s.startswith("--- Secondary state:"):
            state_label = s.split(":", 1)[1].strip().rstrip("-").strip()
        elif s in _BLOCK_HEADERS and "reframed" not in s:
            quantity, kind = _BLOCK_HEADERS[s]
            syms, vals, errs, frags, nsts = [], [], [], [], []
            j = i + 1
            while j < len(lines):
                m = _FORCE_LINE.match(lines[j])
                if not m:
                    break
                g = [float(m.group(k)) for k in range(2, 8)]
                syms.append(m.group(1))
                vals.append(g[0::2])
                errs.append(g[1::2])
                tail = re.search(r"\(fragment\s+(\d+),\s*over\s+(\d+)",
                                 lines[j])
                frags.append(int(tail.group(1)) if tail else None)
                nsts.append(int(tail.group(2)) if tail else None)
                j += 1
            if syms:
                blocks.append({
                    "quantity": quantity, "kind": kind,
                    # The fragment-averaged block combines every state,
                    # so it belongs to none of them.
                    "label": None if kind == "averaged" else state_label,
                    "header": s,
                    "symbols": syms,
                    "values": np.array(vals, float),
                    "errors": np.array(errs, float),
                    "frag_ids": (frags if any(x is not None for x in frags)
                                 else None),
                    "n_states": (nsts[0] if nsts and nsts[0] is not None
                                 else None),
                })
            i = j
            continue
        i += 1
    if not blocks:
        raise ValueError(f"No force/torque blocks found in {logpath!r}")
    return blocks


def read_omega_forces(logpath, kind="averaged"):
    """Parse OmegaQMC total forces from a postprocessing log.

    Thin wrapper over :func:`read_omega_force_blocks` kept for
    backwards compatibility.  ``kind="averaged"`` selects the
    fragment-wise BLUE-averaged block (falling back to the reference
    state when a run produced no secondary states); ``kind="state"``
    selects the **reference** state.

    .. note::
       Earlier revisions returned the *last secondary* state for
       ``kind="state"``, not the reference state.

    Returns ``(symbols, forces, forces_err)`` in Hartree/Bohr.
    """
    if kind not in ("averaged", "state"):
        raise ValueError("kind must be 'averaged' or 'state'")
    blocks = [b for b in read_omega_force_blocks(logpath)
              if b["quantity"] == "force"]
    chosen = None
    if kind == "averaged":
        chosen = next((b for b in blocks if b["kind"] == "averaged"), None)
    if chosen is None:
        chosen = next((b for b in blocks
                       if b["kind"] == "state" and b["label"] is None), None)
    if chosen is None:
        raise ValueError(f"No matching force block in {logpath!r}")
    return chosen["symbols"], chosen["values"], chosen["errors"]


# ---------------------------------------------------------------------------
# Readers: target quantum-chemistry packages
# ---------------------------------------------------------------------------

def read_g16_standard_orientation(logpath, strict=False):
    """Parse the "Standard orientation" block of a Gaussian 16 log file.

    Returns ``(symbols, coords)`` with ``coords`` an ``(N, 3)`` array in
    Angstrom (Gaussian prints orientation blocks in Angstrom).  The
    *last* "Standard orientation" block is used.  If the log has none
    (Gaussian omits it when symmetry is turned off) the last "Input
    orientation" block is used instead, which then coincides with the
    working frame; set ``strict=True`` to raise instead of falling back.
    """
    from pyscf.data.elements import ELEMENTS

    with open(logpath) as fh:
        text = fh.read()
    header = "Standard orientation:"
    if header not in text:
        if strict:
            raise ValueError(
                f"No 'Standard orientation:' block in {logpath!r}")
        header = "Input orientation:"
        warnings.warn(
            f"{logpath!r} has no 'Standard orientation:' block; falling "
            "back to 'Input orientation:'.  These coincide only when "
            "Gaussian ran with symmetry turned off.", stacklevel=2)
    idx = text.rfind(header)
    if idx < 0:
        raise ValueError(f"No orientation block found in {logpath!r}")

    rows = []
    # Skip the header line + 4 ruler/column-label lines; data rows follow.
    for line in text[idx:].splitlines()[5:]:
        if set(line.strip()) <= set("- "):
            if rows:
                break          # closing ruler of the table
            continue           # ruler above the data
        parts = line.split()
        if len(parts) == 6 and parts[0].isdigit():
            rows.append((ELEMENTS[int(parts[1])],
                         [float(parts[3]), float(parts[4]),
                          float(parts[5])]))
        elif rows:
            break
    if not rows:
        raise ValueError(f"Could not parse any atoms from {logpath!r}")
    return [r[0] for r in rows], np.array([r[1] for r in rows], float)


def read_nwchem_orientation(path):
    """Parse the working geometry NWChem echoes for its run.

    Returns ``(symbols, coords)`` with ``coords`` an ``(N, 3)`` array in
    Angstrom, matching :func:`read_g16_standard_orientation`.  NWChem
    echoes its working frame under a ``Geometry "..." -> "..."`` heading
    followed by an ``Output coordinates in <unit>`` line and a table of
    ``No. Tag Charge X Y Z`` rows.  The *last* such block is used, so a
    geometry optimization reframes against its converged geometry, while a
    single-point or numerical-gradient run (which echoes the block only
    once, before the finite-difference displacements) reframes against its
    input geometry.  Coordinates printed in atomic units are converted to
    Angstrom.
    """
    from pyscf.data.elements import ELEMENTS
    from pyscf.data.nist import BOHR          # Angstrom per bohr

    _elem_set = set(ELEMENTS)

    with open(path) as fh:
        text = fh.read()

    # The last echoed geometry is the frame the (final) step ran on.
    idx = text.rfind('Geometry "')
    if idx < 0:
        raise ValueError(
            f"No 'Geometry \"...\"' block found in {path!r}")
    lines = text[idx:].splitlines()

    # Units: honor the "Output coordinates in <unit>" line so a run that
    # used ``geometry units au`` is still returned in Angstrom.
    to_ang = 1.0
    for line in lines[:8]:
        low = line.lower()
        if "output coordinates in" in low:
            # The Angstrom banner also names a.u. ("scale by ... to
            # convert to a.u."), so test for angstrom first and only
            # treat the frame as atomic units when it is not Angstrom.
            if "angstrom" not in low and (
                    "a.u." in low or "atomic units" in low
                    or "bohr" in low):
                to_ang = BOHR
            break

    # Locate the coordinate table's column-label row, then read the rows
    # that follow (skipping the ruler beneath the labels).
    start = None
    for k, line in enumerate(lines):
        if line.split()[:3] == ["No.", "Tag", "Charge"]:
            start = k + 1
            break
    if start is None:
        raise ValueError(
            f"No coordinate table found in {path!r}")

    rows = []
    for line in lines[start:]:
        parts = line.split()
        if len(parts) >= 6 and parts[0].isdigit():
            tag = parts[1]
            # Element from the tag (e.g. 'O', 'Fe1' -> 'Fe'); fall back
            # to the nuclear-charge column for exotic / ghost tags.
            elem = tag.rstrip("0123456789_").title()
            if elem not in _elem_set:
                z = int(round(float(parts[2])))
                elem = (ELEMENTS[z] if 0 < z < len(ELEMENTS) else tag)
            rows.append((elem,
                         [float(parts[3]), float(parts[4]),
                          float(parts[5])]))
        elif rows:
            break                # blank line / next section closes it

    if not rows:
        raise ValueError(f"Could not parse any atoms from {path!r}")
    coords = np.array([r[1] for r in rows], float) * to_ang
    return [r[0] for r in rows], coords


def _sniff_qc_package(path, nlines=400):
    """Identify which quantum-chemistry package wrote a text output file."""
    head = []
    with open(path, errors="ignore") as fh:
        for _, line in zip(range(nlines), fh):
            head.append(line)
    text = "".join(head)
    if "Gaussian, Inc." in text or "Entering Gaussian System" in text:
        return "g16"
    if ("Northwest Computational Chemistry" in text
            or "NWChem" in text):
        return "nwchem"
    raise ValueError(
        f"Could not identify the quantum-chemistry package that wrote "
        f"{path!r}; pass package= explicitly.  Supported: "
        f"{', '.join(SUPPORTED_PACKAGES)}.")


def read_target_orientation(path, package="auto"):
    """Read a target package's working orientation.

    Dispatches to the per-package reader and returns everything in a
    common form.  ``package="auto"`` sniffs the file (see
    :func:`_sniff_qc_package`); pass ``"g16"``/``"gaussian"`` or
    ``"nwchem"`` to force it.

    Returns
    -------
    (symbols, coords_ang, package)
        Element symbols, an ``(N, 3)`` array of coordinates **in
        Angstrom**, and the resolved package name.
    """
    pkg = _sniff_qc_package(path) if package == "auto" else str(package)
    pkg = {"gaussian": "g16", "g09": "g16", "g16": "g16",
           "nwchem": "nwchem"}.get(pkg.lower(), pkg.lower())
    if pkg == "g16":
        symbols, coords = read_g16_standard_orientation(path)
    elif pkg == "nwchem":
        symbols, coords = read_nwchem_orientation(path)
    else:
        raise ValueError(
            f"Unsupported package {package!r}; supported: "
            f"{', '.join(SUPPORTED_PACKAGES)}.")
    return symbols, coords, pkg


# ---------------------------------------------------------------------------
# Rigid-body checks and the frame transform
# ---------------------------------------------------------------------------

def check_rigid_body(src_coords, tgt_coords, src_symbols=None,
                     tgt_symbols=None, atom_map=None, dist_tol=1e-4):
    """Compare two geometries for rigid-body equivalence, atom for atom.

    The pairwise distance matrix is the complete frame-independent
    invariant of a rigid body, so comparing it needs no superposition
    and localizes the offending atom pair.  It is, however, **blind to
    chirality**: an enantiomer has an identical distance matrix.  The
    post-superposition RMSD computed by
    :func:`compute_reframe_transform` is what rejects mirror images
    (note that ``det(R)`` does *not*: Kabsch always returns a proper
    rotation, so a reflected target simply fails to superpose).

    Returns a diagnostics dict with ``max_dist_dev``, ``worst_pair``,
    ``symbols_match`` and ``natoms``; it never raises.  Use
    :func:`assert_rigid_body` for the raising form.
    """
    src = np.asarray(src_coords, float)
    tgt = np.asarray(tgt_coords, float)
    if atom_map is not None:
        src = src[list(atom_map)]
        if src_symbols is not None:
            src_symbols = [src_symbols[i] for i in atom_map]
    if src.shape != tgt.shape:
        return {"natoms": (len(src), len(tgt)), "symbols_match": False,
                "max_dist_dev": float("inf"), "worst_pair": None,
                "shape_mismatch": True}

    symbols_match = True
    if src_symbols is not None and tgt_symbols is not None:
        symbols_match = ([_bare_symbol(s) for s in src_symbols]
                         == [_bare_symbol(s) for s in tgt_symbols])

    d_src = np.linalg.norm(src[:, None] - src[None], axis=-1)
    d_tgt = np.linalg.norm(tgt[:, None] - tgt[None], axis=-1)
    dev = np.abs(d_src - d_tgt)
    k = int(np.argmax(dev))
    return {"natoms": (len(src), len(tgt)), "symbols_match": symbols_match,
            "max_dist_dev": float(dev.max()),
            "worst_pair": (k // len(src), k % len(src)),
            "shape_mismatch": False,
            "dist_ok": bool(dev.max() <= dist_tol)}


def assert_rigid_body(src_coords, tgt_coords, src_symbols=None,
                      tgt_symbols=None, atom_map=None, dist_tol=1e-4):
    """Raise :class:`ValueError` unless two geometries are the same body.

    See :func:`check_rigid_body`; this is the enforcing wrapper.
    """
    d = check_rigid_body(src_coords, tgt_coords, src_symbols,
                         tgt_symbols, atom_map, dist_tol)
    if d.get("shape_mismatch"):
        raise ValueError(
            f"Atom-count mismatch: source has {d['natoms'][0]} atoms, "
            f"target has {d['natoms'][1]}.")
    if not d["symbols_match"]:
        raise ValueError(
            "Element symbols differ between the source and target "
            "geometries (after any atom_map); pass atom_map= to line "
            "the two atom orders up.")
    if not d["dist_ok"]:
        i, j = d["worst_pair"]
        raise ValueError(
            f"Geometries are not the same rigid body: interatomic "
            f"distances differ by {d['max_dist_dev']:.3e} (tolerance "
            f"{dist_tol:.1e}), worst for the atom pair ({i}, {j}).")
    return d


def _rotation_angle_axis(R):
    """Return the rotation angle (degrees) and unit axis of ``R``.

    Uses the general ``theta = arccos((tr R - 1) / 2)`` with the axis
    from the antisymmetric part, valid for any proper rotation -- unlike
    ``arctan2(R[1, 0], R[0, 0])``, which is only the rotation about z.
    """
    R = np.asarray(R, float)
    cos_t = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_t)
    if np.isclose(theta, 0.0):
        return 0.0, np.array([0.0, 0.0, 1.0])
    if np.isclose(theta, np.pi):
        # sin(theta) == 0: recover the axis from R + I, whose columns
        # are all parallel to it.
        w, v = np.linalg.eigh((R + np.eye(3)) / 2.0)
        axis = v[:, int(np.argmax(w))]
    else:
        axis = np.array([R[2, 1] - R[1, 2],
                         R[0, 2] - R[2, 0],
                         R[1, 0] - R[0, 1]]) / (2.0 * np.sin(theta))
    n = np.linalg.norm(axis)
    axis = axis / n if n > 0 else np.array([0.0, 0.0, 1.0])
    return float(np.degrees(theta)), axis


def compute_reframe_transform(src_coords, tgt_coords, src_symbols=None,
                              tgt_symbols=None, atom_map=None,
                              rmsd_tol=1e-4, dist_tol=1e-4, sv_tol=1e-6,
                              strict=True):
    """Recover the rigid map taking a source frame onto a target frame.

    Kabsch superposition, reported in **translate-then-rotate** form::

        x_target = R @ (x_source + t)

    Kabsch natively yields ``x_t = R x_s + t_post`` with ``t_post =
    c_t - R c_s``; the two are related by ``t = R.T @ t_post = R.T @ c_t
    - c_s``.  Both are returned, since confusing them would corrupt any
    reframing of *positions* while leaving forces (which need only
    ``R``) looking correct.

    Parameters
    ----------
    src_coords, tgt_coords : ndarray, shape (N, 3)
        Source and target coordinates in the **same length unit**.
    src_symbols, tgt_symbols : sequence of str, optional
        Element symbols, checked when both are given.
    atom_map : sequence of int, optional
        Permutation lining ``src_coords[atom_map]`` up with
        ``tgt_coords``.
    rmsd_tol, dist_tol : float, optional
        Superposition and interatomic-distance tolerances, in the
        coordinate unit.  Defaults suit Angstrom input: Gaussian prints
        6 decimals, so ~2e-6 A of disagreement is expected from print
        rounding alone.
    sv_tol : float, optional
        Relative threshold for calling the fit degenerate (see below).
    strict : bool, optional
        When ``True`` (default) failed checks raise; otherwise they warn.

    Returns
    -------
    dict
        ``R``, ``t``, ``t_post``, ``rmsd``, ``max_dist_dev``, ``det_R``,
        ``singular_values``, ``angle_deg``, ``axis``, ``degenerate``.

    Notes
    -----
    A **linear** molecule leaves the rotation about its own axis
    undetermined (two vanishing singular values), so transverse force
    components cannot be reframed; this is reported via ``degenerate``
    and raised under ``strict``.  A **planar** molecule (one vanishing
    singular value) is *not* a problem -- the proper-rotation constraint
    fixes the frame uniquely.
    """
    src = np.asarray(src_coords, float)
    tgt = np.asarray(tgt_coords, float)
    if atom_map is not None:
        src = src[list(atom_map)]
        if src_symbols is not None:
            src_symbols = [src_symbols[i] for i in atom_map]

    checks = (assert_rigid_body if strict else check_rigid_body)(
        src, tgt, src_symbols, tgt_symbols, None, dist_tol)

    cs, ct = src.mean(0), tgt.mean(0)
    H = (src - cs).T @ (tgt - ct)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t_post = ct - R @ cs                 # x_t = R x_s + t_post
    t = R.T @ ct - cs                    # x_t = R (x_s + t)

    rmsd = float(np.sqrt((((src + t) @ R.T - tgt) ** 2).sum(1).mean()))
    det_R = float(np.linalg.det(R))
    scale = max(S[0], 1e-300)
    # Two vanishing singular values => linear molecule => the rotation
    # about the molecular axis is unobservable from the geometry.
    degenerate = bool(S[1] < sv_tol * scale)
    planar = bool(S[2] < sv_tol * scale) and not degenerate

    msgs = []
    if rmsd > rmsd_tol:
        msgs.append(
            f"superposition RMSD {rmsd:.3e} exceeds {rmsd_tol:.1e}; the "
            "geometries are not the same rigid body (a mirror image / "
            "enantiomer fails here even though interatomic distances "
            "match), or the atom order differs")
    if abs(det_R - 1.0) > 1e-8:
        msgs.append(f"det(R) = {det_R:+.6f}, not +1")
    if degenerate:
        msgs.append(
            "the geometry is linear, so the rotation about the molecular "
            "axis is undetermined and transverse force components cannot "
            "be reframed; supply the rotation explicitly")
    if msgs:
        text = "compute_reframe_transform: " + "; ".join(msgs) + "."
        if strict:
            raise ValueError(text)
        warnings.warn(text, stacklevel=2)
    if planar:
        warnings.warn(
            "compute_reframe_transform: planar geometry (one vanishing "
            "singular value).  The proper-rotation constraint still "
            "determines the frame uniquely; proceeding.", stacklevel=2)

    angle_deg, axis = _rotation_angle_axis(R)
    return {"R": R, "t": t, "t_post": t_post, "rmsd": rmsd,
            "max_dist_dev": checks["max_dist_dev"], "det_R": det_R,
            "singular_values": S, "angle_deg": angle_deg, "axis": axis,
            "degenerate": degenerate, "planar": planar}


def rotate_force_covariance(R, err, cov=None):
    """Rotate per-atom force (or torque) uncertainties into a new frame.

    With only per-component error bars (``cov is None``) the source
    covariance is taken to be diagonal, ``C_i = diag(err_i ** 2)``, and
    the rotated error bars are the axis half-widths of the rotated error
    ellipsoid::

        C' = R C R.T        s'_k = sqrt(sum_j R_kj**2 * s_j**2)

    This is exact for that covariance, and preserves ``sum_k s_k**2``.
    It does ignore correlations *between* the components of one atom's
    force, which the postprocessing log does not record.  Pass an
    ``(N, 3, 3)`` ``cov`` to propagate the full covariance exactly.

    Returns
    -------
    (err_rot, cov_rot)
        Rotated per-component error bars ``(N, 3)``, and the rotated
        covariance ``(N, 3, 3)`` when ``cov`` was supplied, else
        ``None``.
    """
    R = np.asarray(R, float)
    err = np.asarray(err, float)
    if cov is None:
        return np.sqrt((err ** 2) @ (R.T ** 2)), None
    cov = np.asarray(cov, float)
    cov_rot = np.einsum('ij,njk,lk->nil', R, cov, R)
    err_rot = np.sqrt(np.clip(np.einsum('nii->ni', cov_rot), 0.0, None))
    return err_rot, cov_rot


# ---------------------------------------------------------------------------
# reframe.log:  writing, reading, and the driver
# ---------------------------------------------------------------------------

REFRAME_LOG = "reframe.log"


def format_reframe_log(xf, source_log=None, target_log=None,
                       package=None, symbols=None, atom_map=None,
                       length_unit="angstrom"):
    """Render a reframe transform as the text of a ``reframe.log``.

    The layout is meant to be read by both people and
    :func:`read_reframe_log`: ``#`` starts a comment, ``key: value``
    gives a scalar or whitespace-separated vector, and a bare ``key:``
    introduces a matrix whose indented rows follow.

    Returns a list of lines (no trailing newlines).
    """
    R, t = np.asarray(xf["R"], float), np.asarray(xf["t"], float)
    n = len(symbols) if symbols is not None else 0
    lines = [
        "# OmegaQMC reframe transform",
        "# Maps the OmegaQMC working frame onto a target package's frame.",
        "# Convention:  x_target = R @ (x_source + t)",
        "#              (translate first, then rotate)",
        "# Forces:      F_target = R @ F_source",
        "# Torques:     tau_target = R @ tau_source",
        "#              (the translation cancels for both; the torque",
        "#               rule needs det(R) = +1, asserted below)",
        "# Error bars:  rotated as the axis half-widths of the error",
        "#              ellipsoid, s'_k = sqrt(sum_j R_kj^2 s_j^2),",
        "#              i.e. assuming the source covariance is diagonal",
        "#              (the source log records no cross-component",
        "#               correlations).",
        f"# Generated:   {datetime.now().isoformat(timespec='seconds')}",
        "version: 1",
    ]
    if source_log is not None:
        lines.append(f"source_log: {os.path.abspath(source_log)}")
    if target_log is not None:
        lines.append(f"target_log: {os.path.abspath(target_log)}")
    if package is not None:
        lines.append(f"target_package: {package}")
    lines.append(f"length_unit: {length_unit}")
    if symbols is not None:
        lines.append(f"natoms: {n}")
        lines.append("symbols: " + " ".join(_bare_symbol(s)
                                            for s in symbols))
    if atom_map is not None:
        lines.append("atom_map: " + " ".join(str(int(i))
                                             for i in atom_map))
    lines += [
        f"rmsd: {xf['rmsd']:.6e}",
        f"max_dist_dev: {xf['max_dist_dev']:.6e}",
        f"det_R: {xf['det_R']:+.12f}",
        "singular_values: " + " ".join(f"{v:.6e}"
                                       for v in xf["singular_values"]),
        f"rotation_angle_deg: {xf['angle_deg']:.6f}",
        "rotation_axis: " + " ".join(f"{v:.12f}" for v in xf["axis"]),
        "translation:",
        "    " + " ".join(f"{v:>21.14e}" for v in t),
        "rotation:",
    ]
    for row in R:
        lines.append("    " + " ".join(f"{v:>21.14e}" for v in row))
    return lines


def write_reframe_log(path, xf, **kwargs):
    """Write a ``reframe.log``; see :func:`format_reframe_log`.

    Returns the path written.
    """
    with open(path, "w") as fh:
        fh.write("\n".join(format_reframe_log(xf, **kwargs)) + "\n")
    return path


def read_reframe_log(path):
    """Parse a ``reframe.log`` written by :func:`write_reframe_log`.

    Returns a dict with ``R`` (3, 3), ``t`` (3,) and whichever metadata
    the file carries (``symbols``, ``natoms``, ``length_unit``,
    ``target_package``, ``rmsd``, ...).  ``R`` is re-validated on load
    (orthogonality to 1e-10 and ``det(R) = +1``) so a hand-edited or
    truncated file cannot silently corrupt the reframed forces.
    """
    data, matrices = {}, {}
    key = None
    with open(path) as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if line[:1].isspace() and key is not None:
                matrices[key].append([float(v) for v in line.split()])
                continue
            key = None
            if ":" not in line:
                continue
            k, _, v = line.partition(":")
            k, v = k.strip(), v.strip()
            if v == "":
                key = k
                matrices[key] = []
            else:
                data[k] = v

    out = {}
    for k, v in data.items():
        parts = v.split()
        if k in ("symbols", "target_package", "length_unit",
                 "source_log", "target_log"):
            out[k] = parts if k == "symbols" else v
            continue
        try:
            nums = [float(x) for x in parts]
        except ValueError:
            out[k] = v
            continue
        if k in ("natoms", "version"):
            out[k] = int(nums[0])
        elif k == "atom_map":
            out[k] = [int(x) for x in nums]
        else:
            out[k] = nums[0] if len(nums) == 1 else np.array(nums)

    for k, rows in matrices.items():
        out[k] = np.array(rows, float)

    if "rotation" not in out or "translation" not in out:
        raise ValueError(
            f"{path!r} is missing a 'rotation' or 'translation' block")
    R = out["rotation"]
    if R.shape != (3, 3):
        raise ValueError(f"{path!r}: rotation must be 3x3, got {R.shape}")
    t = np.asarray(out["translation"], float).reshape(-1)
    if t.size != 3:
        raise ValueError(f"{path!r}: translation must have 3 components")
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-10):
        raise ValueError(f"{path!r}: rotation is not orthogonal")
    if abs(np.linalg.det(R) - 1.0) > 1e-10:
        raise ValueError(
            f"{path!r}: det(rotation) = {np.linalg.det(R):+.12f}, not +1; "
            "reflections would flip the sign of pseudovectors (torque).")
    out["R"], out["t"] = R, t
    return out


def _read_source_geometry(main_log):
    """Return ``(symbols, coords_ang, frag_ids)`` for an OmegaQMC log.

    Prefers the xyz block echoed by :func:`postproc_h5_pgcs`; falls back
    to the geometry line echoed in a VMC run's stdout (Bohr, converted
    here) so logs written before that feature still work.
    """
    try:
        return read_omega_xyz_block(main_log)
    except ValueError:
        symbols, coords_bohr, frags = read_omega_orientation(main_log)
        return symbols, coords_bohr * BOHR, frags


def make_reframe_log(main_log, target_log, package="auto", out=None,
                     atom_map=None, rmsd_tol=1e-4, dist_tol=1e-4,
                     sv_tol=1e-6, strict=True):
    """Build a ``reframe.log`` from an OmegaQMC log and a target output.

    Reads OmegaQMC's working geometry (the xyz block at the head of a
    postprocessing log, or a VMC run's stdout as a fallback), reads the
    target package's working frame via
    :func:`read_target_orientation`, asserts the two are the same rigid
    body, computes the translate-then-rotate transform, and writes it to
    ``reframe.log``.

    Both geometries are handled in Angstrom, so no Bohr conversion
    enters the transform and the packages' differing Bohr constants
    never matter.

    Parameters
    ----------
    main_log : str
        OmegaQMC postprocessing log (or VMC run stdout).
    target_log : str
        Output file of the target package.
    package : str, optional
        ``"auto"`` (default), ``"g16"`` or ``"nwchem"``.
    out : str, optional
        Where to write.  Defaults to ``reframe.log`` in the directory of
        *main_log* (the run path).
    atom_map : sequence of int, optional
        Permutation lining the OmegaQMC atom order up with the target's.
    rmsd_tol, dist_tol, sv_tol, strict :
        Passed to :func:`compute_reframe_transform`.

    Returns
    -------
    dict
        The transform dict, with ``path`` (the file written),
        ``symbols`` and ``package`` added.
    """
    src_syms, src_xyz, _ = _read_source_geometry(main_log)
    tgt_syms, tgt_xyz, pkg = read_target_orientation(target_log, package)

    xf = compute_reframe_transform(
        src_xyz, tgt_xyz, src_symbols=src_syms, tgt_symbols=tgt_syms,
        atom_map=atom_map, rmsd_tol=rmsd_tol, dist_tol=dist_tol,
        sv_tol=sv_tol, strict=strict)

    if out is None:
        out = os.path.join(
            os.path.dirname(os.path.abspath(main_log)), REFRAME_LOG)
    write_reframe_log(out, xf, source_log=main_log, target_log=target_log,
                      package=pkg, symbols=tgt_syms, atom_map=atom_map,
                      length_unit="angstrom")
    xf["path"] = out
    xf["symbols"] = list(tgt_syms)
    xf["package"] = pkg
    return xf


# ---------------------------------------------------------------------------
# Applying a recorded transform to printed forces
# ---------------------------------------------------------------------------

def reframe_forces(force_log, reframe_log=None, blocks="averaged",
                   include_torque=False, fout=sys.stdout,
                   check_invariants=True):
    """Express forces from a postprocessing log in the target frame.

    Reads the rotation recorded in a ``reframe.log`` and the per-atom
    blocks printed by :func:`postproc_h5_pgcs`, rotates each vector
    (``F -> R F``) and its error bars (see
    :func:`rotate_force_covariance`), and prints the result in the same
    column layout as the source blocks.

    Parameters
    ----------
    force_log : str
        Postprocessing log holding the force blocks.
    reframe_log : str, optional
        Transform to apply.  Defaults to ``reframe.log`` beside
        *force_log*.
    blocks : str, optional
        ``"averaged"`` (default; the production result, falling back to
        the reference state), ``"reference"``, ``"all"``, or a specific
        secondary-state label.
    include_torque : bool, optional
        Also reframe the torque blocks.  Torque is a pseudovector; under
        a proper rotation it transforms as ``tau' = R tau`` and the
        translation cancels.  Default ``False``.
    fout : file object, optional
        Where to print.  Defaults to ``sys.stdout``.
    check_invariants : bool, optional
        Report ``max |d|F_i||`` and ``max |d sum_k s_k^2|``, both of
        which a rotation must preserve.  These validate the code path,
        not the diagonal-covariance assumption.

    Returns
    -------
    list of dict
        The reframed blocks, each the source dict with ``values``,
        ``errors`` and ``header`` replaced.
    """
    if reframe_log is None:
        reframe_log = os.path.join(
            os.path.dirname(os.path.abspath(force_log)), REFRAME_LOG)
    xf = read_reframe_log(reframe_log)
    R = xf["R"]
    pkg = xf.get("target_package", "target")

    found = read_omega_force_blocks(force_log)
    wanted = [b for b in found
              if include_torque or b["quantity"] == "force"]
    if blocks == "all":
        chosen = wanted
    elif blocks == "averaged":
        chosen = [b for b in wanted if b["kind"] == "averaged"]
        if not chosen:
            chosen = [b for b in wanted
                      if b["kind"] == "state" and b["label"] is None]
    elif blocks == "reference":
        chosen = [b for b in wanted
                  if b["kind"] == "state" and b["label"] is None]
    else:
        chosen = [b for b in wanted if b["label"] == blocks]
    if not chosen:
        raise ValueError(
            f"No blocks matching {blocks!r} in {force_log!r}")

    angle, axis = xf.get("rotation_angle_deg"), xf.get("rotation_axis")
    print(f"# Forces reframed into the {pkg} working frame", file=fout)
    if angle is not None and axis is not None:
        print(f"#   rotation {float(angle):.6f} deg about "
              f"[{axis[0]:.6f}, {axis[1]:.6f}, {axis[2]:.6f}]; "
              f"det(R) = {np.linalg.det(R):+.6f}", file=fout)
    if "rmsd" in xf:
        print(f"#   frame alignment RMSD {float(xf['rmsd']):.3e} "
              f"{xf.get('length_unit', '')}".rstrip() + " (from "
              f"{os.path.basename(reframe_log)})", file=fout)
    print("#   error bars: diagonal-covariance ellipsoid projection; "
          "correlations", file=fout)
    print("#   between force components are not recorded by the source "
          "log.", file=fout)

    out_blocks = []
    for b in chosen:
        v_rot = b["values"] @ R.T
        e_rot, _ = rotate_force_covariance(R, b["errors"])
        header = b["header"].rstrip(")")
        header = (f"{header}, reframed to {pkg})" if b["header"].endswith(")")
                  else f"{b['header']} (reframed to {pkg})")
        print("", file=fout)
        if b["label"] is not None:
            print(f"--- Secondary state: {b['label']} ---", file=fout)
        print(header, file=fout)
        for i, s in enumerate(b["symbols"]):
            tail = ""
            if b["frag_ids"] is not None and b["frag_ids"][i] is not None:
                tail = (f"  (fragment {b['frag_ids'][i]},"
                        f" over {b['n_states']} states)")
            print("{:4s}{:>16.6g} ± {:>12.6g}{:>16.6g} ± {:>12.6g}"
                  "{:>16.6g} ± {:>12.6g}{}".format(
                      s, v_rot[i, 0], e_rot[i, 0], v_rot[i, 1],
                      e_rot[i, 1], v_rot[i, 2], e_rot[i, 2], tail),
                  file=fout)
        tot = v_rot.sum(0)
        dtot = np.sqrt((e_rot ** 2).sum(0))
        label = ("Total force on system" if b["quantity"] == "force"
                 else "Total torque")
        print(f"{label} (reframed to {pkg})", file=fout)
        print("    {:>16.6g} ± {:>12.6g}{:>16.6g} ± {:>12.6g}"
              "{:>16.6g} ± {:>12.6g}".format(
                  tot[0], dtot[0], tot[1], dtot[1], tot[2], dtot[2]),
              file=fout)

        if check_invariants:
            dn = np.abs(np.linalg.norm(v_rot, axis=1)
                        - np.linalg.norm(b["values"], axis=1)).max()
            dt = np.abs((e_rot ** 2).sum(1)
                        - (b["errors"] ** 2).sum(1)).max()
            print(f"#   invariants: max |d|v_i|| = {dn:.2e}, "
                  f"max |d sum_k s_k^2| = {dt:.2e}", file=fout)

        nb = dict(b)
        nb.update({"values": v_rot, "errors": e_rot, "header": header})
        out_blocks.append(nb)
    return out_blocks


def align_forces_to_reference(ref_coords, work_coords, work_forces,
                              work_forces_err=None, atom_map=None,
                              rmsd_warn=1e-2):
    """Rotate per-atom force vectors into a reference geometry's frame.

    Convenience wrapper around :func:`compute_reframe_transform` and
    :func:`rotate_force_covariance` for callers holding arrays rather
    than log files.  ``ref_coords`` and ``work_coords`` must share a
    length unit and atom order (see ``atom_map``).

    Returns a dict with ``R``, ``t`` (translate-then-rotate), ``t_post``
    (rotate-then-translate), ``rmsd``, ``forces`` in the reference
    frame, ``forces_err`` (or ``None``) and ``ref_coords``.
    """
    ref = np.asarray(ref_coords, float)
    work = np.asarray(work_coords, float)
    forces = np.asarray(work_forces, float)
    err = None if work_forces_err is None \
        else np.asarray(work_forces_err, float)
    if atom_map is not None:
        sel = list(atom_map)
        work, forces = work[sel], forces[sel]
        if err is not None:
            err = err[sel]

    xf = compute_reframe_transform(work, ref, rmsd_tol=rmsd_warn,
                                   dist_tol=rmsd_warn, strict=False)
    err_rot = None if err is None \
        else rotate_force_covariance(xf["R"], err)[0]
    return {"R": xf["R"], "t": xf["t"], "t_post": xf["t_post"],
            "rmsd": xf["rmsd"], "forces": forces @ xf["R"].T,
            "forces_err": err_rot, "ref_coords": ref}


def compare_forces_with_g16(g16_log, omq_geom_log, omq_force_log=None,
                            forces=None, forces_err=None,
                            force_kind="averaged", atom_map=None,
                            print_table=True):
    """Deprecated: use :func:`make_reframe_log` + :func:`reframe_forces`.

    Kept as a shim over the generalized pipeline.  The replacement is::

        make_reframe_log(omq_geom_log, g16_log, package="g16")
        reframe_forces(omq_force_log)
    """
    warnings.warn(
        "compare_forces_with_g16 is deprecated; use make_reframe_log() "
        "to record the frame transform and reframe_forces() to apply it.",
        DeprecationWarning, stacklevel=2)

    src_syms, src_xyz, _ = _read_source_geometry(omq_geom_log)
    tgt_syms, tgt_xyz, _ = read_target_orientation(g16_log, "g16")
    xf = compute_reframe_transform(
        src_xyz, tgt_xyz, src_symbols=src_syms, tgt_symbols=tgt_syms,
        atom_map=atom_map, strict=False)

    if forces is None:
        if omq_force_log is None:
            raise ValueError("provide either `forces` or `omq_force_log`")
        _, forces, forces_err = read_omega_forces(omq_force_log,
                                                  kind=force_kind)
    forces = np.asarray(forces, float)
    forces_err = None if forces_err is None \
        else np.asarray(forces_err, float)
    err_rot = None if forces_err is None \
        else rotate_force_covariance(xf["R"], forces_err)[0]

    res = {"R": xf["R"], "t": xf["t"], "t_post": xf["t_post"],
           "rmsd": xf["rmsd"], "forces": forces @ xf["R"].T,
           "forces_err": err_rot, "ref_coords": tgt_xyz / BOHR,
           "symbols": list(tgt_syms)}
    if print_table:
        print(f"# OmegaQMC forces reframed to g16 "
              f"(rotation {xf['angle_deg']:.4f} deg, "
              f"RMSD {xf['rmsd']:.2e} A)")
        for i, s in enumerate(res["symbols"]):
            e = res["forces_err"]
            row = "  ".join(
                f"{res['forces'][i, k]:9.5f}"
                + (f"±{e[i, k]:.5f}" if e is not None else "")
                for k in range(3))
            print(f"{s:>3s}{i:<2d}  {row}")
    return res
