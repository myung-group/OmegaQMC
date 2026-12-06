"""Energy gradient with respect to the Jastrow parameters.

The linear-method optimizer reports g_p = dE_V/dp at the parameters
each epoch sampled, and at the returned ones, so that the
stationarity assumed by the force estimator (which drops the
parameter response) can be tested.

Toy model: Psi_a(x) = exp(-a x^2 / 2) for H = -1/2 d^2/dx^2 + x^2 / 2.
|Psi_a|^2 is the normal density of variance 1 / (2 a), O = -x^2 / 2,
E_L = a / 2 + (1 - a^2) x^2 / 2 and E_V(a) = a / 4 + 1 / (4 a), so
dE_V/da = 1/4 - 1 / (4 a^2), zero at a = 1.
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from OmegaQMC.vmcopt_gto_linear import (
    _VMCOptDriverGTO_Linear, _param_grad_stats, _safe_param_grad_stats)


def _toy_samples(a, n_walkers, n_blocks, rho, rng):
    """AR(1) chains of correlation *rho* with the |Psi_a|^2 marginal."""
    sd = (0.5 / a) ** 0.5
    x = np.empty((n_blocks, n_walkers))
    x[0] = rng.normal(0.0, sd, n_walkers)
    for t in range(1, n_blocks):
        x[t] = (rho * x[t - 1]
                + (1.0 - rho**2) ** 0.5 * rng.normal(0.0, sd, n_walkers))
    x = x.reshape(-1)                      # row = block * nw + walker
    e_l = 0.5 * a + 0.5 * (1.0 - a**2) * x**2
    o = (-0.5 * x**2)[:, None]
    cluster = np.arange(x.size) % n_walkers
    return e_l, o, cluster


def _exact(a):
    return 0.25 - 0.25 / a**2


@pytest.mark.parametrize("a", [0.7, 1.5])
def test_harmonic_oscillator_gradient(a):
    rng = np.random.default_rng(3)
    e_l, o, cl = _toy_samples(a, 4000, 4, 0.0, rng)
    st = _param_grad_stats(e_l, o, cl)
    g, err = st['grad'][0], st['err'][0]
    assert np.sign(g) == np.sign(_exact(a))
    assert abs(g - _exact(a)) < 4.0 * err
    assert st['dof'] == 1 and st['num_walkers'] == 4000
    assert st['num_samples'] == 16000


def test_zero_variance_point_is_handled():
    # a = 1 is the exact ground state: E_L is constant and g = 0
    rng = np.random.default_rng(0)
    e_l, o, cl = _toy_samples(1.0, 100, 2, 0.0, rng)
    st = _param_grad_stats(e_l, o, cl)
    assert st['grad'][0] == pytest.approx(0.0, abs=1e-14)
    assert st['err'][0] == pytest.approx(0.0, abs=1e-14)


def test_errors_calibrated_for_correlated_walkers():
    # snapshots of one walker are serially correlated (rho = 0.9); the
    # walker-clustered error must follow the spread of g, the error
    # that treats every snapshot as independent must not
    a, R = 1.5, 300
    rng = np.random.default_rng(11)
    gs, errs, naive = [], [], []
    for _ in range(R):
        e_l, o, cl = _toy_samples(a, 200, 8, 0.9, rng)
        st = _param_grad_stats(e_l, o, cl)
        gs.append(st['grad'][0])
        errs.append(st['err'][0])
        naive.append(_param_grad_stats(e_l, o,
                                       np.arange(e_l.size))['err'][0])
    spread = np.std(gs, ddof=1)
    assert 0.9 < np.mean(errs) / spread < 1.1
    assert np.mean(naive) / spread < 0.6
    assert abs(np.mean(gs) - _exact(a)) < 4.0 * spread / R**0.5


def test_chi2_under_null():
    # E_L independent of the O_p: g = 0, so chi^2 ~ chi^2_P
    rng = np.random.default_rng(5)
    P, R = 3, 400
    mix = np.array([[1.0, 0.6, 0.0], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    chi2, pv = [], []
    for _ in range(R):
        o = rng.normal(size=(2000, P)) @ mix
        e_l = rng.normal(size=2000)
        st = _param_grad_stats(e_l, o, np.arange(2000))
        assert st['chi2_kind'] == 'full' and st['dof'] == P
        chi2.append(st['chi2'])
        pv.append(st['chi2_pvalue'])
    assert abs(np.mean(chi2) - P) < 4.0 * (2.0 * P / R) ** 0.5
    assert 0.4 < np.mean(pv) < 0.6


def test_chi2_falls_back_to_diagonal():
    rng = np.random.default_rng(1)
    o = rng.normal(size=(500, 2))
    o = np.column_stack([o, o[:, 0]])      # exactly collinear column
    e_l = rng.normal(size=500) + o[:, 1]
    st = _param_grad_stats(e_l, o, np.arange(500))
    assert st['chi2_kind'] == 'diagonal'
    z = st['grad'] / st['err']
    assert st['chi2'] == pytest.approx(np.sum(z**2))
    # too few walkers for a full covariance
    st = _param_grad_stats(e_l[:5], o[:5], np.arange(5))
    assert st['chi2_kind'] == 'diagonal'


def test_gradient_is_twice_lm_h10():
    rng = np.random.default_rng(2)
    o = rng.normal(size=(300, 4))
    e_l = rng.normal(size=300) + o @ np.array([0.3, -0.2, 0.0, 0.1])
    dEL = rng.normal(size=(300, 4))
    H, _ = _VMCOptDriverGTO_Linear._build_matrices(
        jnp.asarray(e_l), jnp.asarray(o), jnp.asarray(dEL))
    st = _param_grad_stats(e_l, o, np.arange(300))
    np.testing.assert_allclose(st['grad'], 2.0 * np.asarray(H[1:, 0]),
                               rtol=1e-12, atol=1e-14)


def test_diagnostic_never_raises():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        st = _param_grad_stats(np.ones(4), np.ones((4, 2)), np.zeros(4))
        assert any("no error estimate" in str(x.message) for x in w)
    assert not np.isfinite(st['err']).any() and st['dof'] == 0
    with pytest.warns(UserWarning, match="diagnostic failed"):
        st = _safe_param_grad_stats(np.ones(3), np.ones((4, 2)),
                                    np.arange(4))
    assert st['grad'].shape == (2,) and np.isnan(st['grad']).all()


# --------------------------------------------------------------- driver

H2 = "H 0 0 -0.7005 1\nH 0 0 0.7005 1"
FROZEN = {"J2_pade": {"like": [0], "unlike": [0]}}
# 1024 walkers: |g| / err >= 5 at b = 0.05 and 3 over seeds 0-3
KW = dict(frozen_keys=FROZEN, num_walkers=1024, num_steps_per_block=20,
          num_opt_samples=4096, num_blocks_equil=3,
          deriv_batch_size=1024, verbose=0)


@pytest.fixture(scope="module")
def h2_driver():
    from OmegaQMC import generate_molecular_orbitals
    from OmegaQMC.vmcopt_gto_linear import get_vmcopt_gto_func
    modrv = generate_molecular_orbitals(H2, units="Bohr", basis="sto-3g")
    return get_vmcopt_gto_func(modrv)


def _pj(b):
    return {"J2_pade": {"like": jnp.array([0.25, 0.6]),
                        "unlike": jnp.array([0.5, b])}}


@pytest.mark.parametrize("b, sign", [(0.05, -1.0), (3.0, 1.0)])
def test_driver_gradient_sign(h2_driver, b, sign):
    # the opposite-spin Pade b is displaced below / above its optimum
    # (about 0.4), so dE/db < 0 / > 0; with no epoch, the final
    # evaluation is at the given parameters
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, st = h2_driver(jax.random.key(0), params_corr_init=_pj(b),
                          num_epochs=0, **KW)
    assert st['param_grad_labels'] == ['J2_pade/like[1]',
                                       'J2_pade/unlike[1]']
    assert st['param_grad'].shape == (0, 2)
    g, err = st['param_grad_final'], st['param_grad_final_err']
    # one alpha and one beta electron: like-spin terms are absent
    assert g[0] == 0.0 and err[0] == 0.0
    assert np.sign(g[1]) == sign and abs(g[1]) > 3.0 * err[1]
    summ = st['param_grad_final_summary']
    assert summ['dof'] == 1 and summ['num_walkers'] == 1024
    assert summ['max_abs_z'] == pytest.approx(abs(g[1]) / err[1])


def test_driver_epoch_rows_and_warning(h2_driver):
    with pytest.warns(UserWarning, match="not stationary"):
        _, st = h2_driver(jax.random.key(1), params_corr_init=_pj(0.05),
                          num_epochs=2, max_param_change=0.01, **KW)
    assert st['param_grad'].shape == (2, 2)
    assert st['param_grad_err'].shape == (2, 2)
    assert len(st['param_grad_summary']) == 2
    # each epoch: 4 blocks of 1024 walkers, clustered by walker
    for s in st['param_grad_summary']:
        assert s['num_samples'] == 4096 and s['num_walkers'] == 1024
    # b moves by at most 0.02 from 0.05: still well below the optimum
    assert (st['param_grad'][:, 1] < 0.0).all()


def test_driver_param_grad_off(h2_driver):
    _, st = h2_driver(jax.random.key(0), params_corr_init=_pj(0.4),
                      num_epochs=1, param_grad=False, **KW)
    assert not any(k.startswith('param_grad') for k in st)
