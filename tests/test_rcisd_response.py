"""Orbital and CI response of RCISD trials in the GTO VMC forces.

The force terms of a multi-determinant trial with response must be the
derivatives of the local energy and of log|psi| of a trial rebuilt (RHF
and RCISD) at displaced nuclei.  Compared electron configuration by
electron configuration, so no sampling is involved.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from OmegaQMC import get_vmc_gto_func
from OmegaQMC.psi import trial as tr
from OmegaQMC.psi.gto import get_psi_fun
from OmegaQMC.vmc_gto import (
    _build_cusp_params, _validate_params_corr, generate_molecular_orbitals,
)

jax.config.update("jax_enable_x64", True)

ATOMS = """
O 0.02 0.01 -0.22
H 0.05 1.45  0.86
H -0.03 -1.38 0.93
"""
JASTROW = {"J1_pade": {"O": jnp.array([0.9, 1.1]),
                       "H": jnp.array([0.5, 0.9])},
           "J2_pade": {"like": jnp.array([0.25, 0.7]),
                       "unlike": jnp.array([0.5, 0.8])}}


@pytest.fixture(scope="module")
def water():
    mf = generate_molecular_orbitals(ATOMS, units="Bohr", basis="6-31G")
    trial = tr.rcisd_trial_with_response(
        mf, frozen=1, coeff_threshold=1e-2)
    return mf, trial


def _walkers(n=4, seed=5):
    rng = np.random.default_rng(seed)
    centre = np.array([[0.02, 0.01, -0.22]] * 8
                      + [[0.05, 1.45, 0.86], [-0.03, -1.38, 0.93]])
    return jnp.array(centre + 0.8 * rng.normal(size=(n, 10, 3)))


def _rebuilt(mf, trial, params, shift):
    """(log|psi|, kinetic energy) fns of the trial at shifted nuclei."""
    coords = mf.mol.atom_coords() + shift
    C, c, _ = tr._rcisd_at(mf, coords, ((0, 1), (1, 5), (5, 13)), 1,
                           1e-12)
    _, up, dn, _ = tr._solve_rcisd(mf, mf.mo_coeff, 1, 1e-12)
    index = {(*a, *b): i for i, (a, b) in enumerate(
        zip(up.tolist(), dn.tolist()))}
    sel = [index[(*a, *b)] for a, b in zip(
        np.asarray(trial['occ_up']).tolist(),
        np.asarray(trial['occ_dn']).tolist())]
    new = dict(trial, mo_coeff=C, ci_coeffs=jnp.asarray(c[sel]))
    logpsi, (_, _, _, ke), _, _ = get_psi_fun(
        mf, params_cusp=_build_cusp_params(mf, "Quady2025", 3), trial=new)
    R = jnp.asarray(coords)
    return (jax.vmap(lambda x: logpsi(x, R, params)),
            jax.vmap(lambda x: ke(x, R, params)))


def _response_terms(mf, trial, params, walkers):
    """Bare nuclear derivatives (no space warp) of log|psi| and KE."""
    fns = get_psi_fun(mf, trial=trial,
                      params_cusp=_build_cusp_params(mf, "Quady2025", 3))
    logpsi, (_, _, _, ke), _, (logpsi_C, ke_C) = fns
    R = jnp.asarray(mf.mol.atom_coords())
    C = {'mo': jnp.asarray(trial['mo_coeff']), 'ci': trial['ci_coeffs']}
    resp = {'mo': trial['mo_coeff_resp'], 'ci': trial['ci_coeffs_resp']}

    def total(f, f_C):
        def one(x):
            g = jax.grad(f_C, argnums=3)(x, R, params, C)
            return jax.grad(f, argnums=1)(x, R, params) + sum(
                jnp.tensordot(resp[k], g[k], axes=g[k].ndim) for k in C)
        return jax.vmap(one)(walkers)
    return total(logpsi, logpsi_C), total(ke, ke_C)


def test_response_matches_rebuilt_trial(water):
    mf, trial = water
    params = _validate_params_corr(JASTROW, mf)
    x = _walkers()
    d_log, d_ke = _response_terms(mf, trial, params, x)
    _, modes = tr._rigid_and_internal(mf.mol.atom_coords())
    assert modes.shape == (3, 9)
    h = 2e-3
    for u in modes:
        u = u.reshape(3, 3)
        val = [[f(x) for f in _rebuilt(mf, trial, params, k * h * u)]
               for k in (-2, -1, 1, 2)]
        for got, i in ((d_log, 0), (d_ke, 1)):
            m2, m1, p1, p2 = (v[i] for v in val)
            fd = (8 * (p1 - m1) - (p2 - m2)) / (12 * h)
            want = jnp.einsum('bnk,nk->b', got, u)
            np.testing.assert_allclose(want, fd, rtol=2e-5, atol=2e-4)


def test_response_is_translation_and_rotation_covariant(water):
    """log|psi| and KE do not change if electrons and nuclei move
    rigidly together."""
    mf, trial = water
    params = _validate_params_corr(JASTROW, mf)
    x = _walkers()
    d_log, d_ke = _response_terms(mf, trial, params, x)
    logpsi, (_, _, _, ke), _, _ = get_psi_fun(
        mf, trial=trial, params_cusp=_build_cusp_params(mf, "Quady2025", 3))
    R = jnp.asarray(mf.mol.atom_coords())
    for got, f in ((d_log, logpsi), (d_ke, ke)):
        e = jax.vmap(jax.grad(lambda y: f(y, R, params)))(x)
        scale = float(jnp.abs(e).max())
        force = got.sum(axis=1) + e.sum(axis=1)
        torque = (jnp.cross(R, got).sum(axis=1)
                  + jnp.cross(x, e).sum(axis=1))
        assert float(jnp.abs(force).max()) < 1e-9 * scale
        assert float(jnp.abs(torque).max()) < 1e-9 * scale


def test_gradient_batch_adds_the_response(water, tmp_path):
    """mo_relax=True adds exactly the response terms to the forces."""
    mf, trial = water
    x = _walkers()
    out = {}
    for relax in (True, False):
        drv = get_vmc_gto_func(mf, JASTROW, trial=trial, mo_relax=relax,
                               prefix=str(tmp_path / f"r{relax}"))
        assert drv.mo_relax is relax
        out[relax] = drv.vmc_gradient_batch(x)
    params = _validate_params_corr(JASTROW, mf)
    with_resp = _response_terms(mf, trial, params, x)
    frozen = dict(trial,
                  mo_coeff_resp=0 * trial['mo_coeff_resp'],
                  ci_coeffs_resp=0 * trial['ci_coeffs_resp'])
    without = _response_terms(mf, frozen, params, x)
    for i in (0, 1):
        np.testing.assert_array_equal(out[True][i], out[False][i])
    for i, j in ((3, 0), (2, 1)):
        np.testing.assert_allclose(
            out[True][i] - out[False][i], with_resp[j] - without[j],
            atol=1e-8, rtol=1e-8)


def test_trial_without_response_disables_mo_relax(water, tmp_path):
    mf, trial = water
    bare = {k: v for k, v in trial.items() if not k.endswith('_resp')}
    with pytest.warns(UserWarning, match="no orbital and CI response"):
        drv = get_vmc_gto_func(mf, JASTROW, trial=bare,
                               prefix=str(tmp_path / "bare"))
    assert drv.mo_relax is False


def test_determinants_that_vanish_by_symmetry_are_kept():
    """N2: symmetry-breaking determinants enter through dc/dR only."""
    mf = generate_molecular_orbitals(
        "N 0 0 0\nN 0 0 2.07", units="Bohr", basis="6-31G")
    t = tr.rcisd_trial_with_response(mf, frozen=2, coeff_threshold=2e-2,
                                     response_threshold=2e-3)
    c = np.abs(np.asarray(t['ci_coeffs']))
    d = np.linalg.norm(t['ci_coeffs_resp'], axis=(0, 1))
    assert np.all((c > 0.99 * 2e-2) | (d > 0.99 * 2e-3))
    pairs = {(tuple(a), tuple(b)) for a, b in zip(
        np.asarray(t['occ_up']).tolist(), np.asarray(t['occ_dn']).tolist())}
    assert all((b, a) in pairs for a, b in pairs)
