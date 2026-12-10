"""Zero-weight screen of the PGCS image samples.

An image sample whose psi^2(TR)/psi^2(R) is not above 1e-4 (or not
finite) gets weight 0, its terms taken at R (an earlier version gave it
weight 1 at R, which mixed reference samples into the image estimates):

* the writers' screen (shared by the GTO and NN drivers);
* the screened count, stored per (block, state, group) in the grouped
  layout and visible as weight 0 in the samples layout, and its
  fraction printed per state, the same from both layouts;
* a state whose weights sum to zero in a block has an undefined block
  ratio: it is reported as not analysed and dropped from the BLUE,
  with warnings and no crash;
* files without the screening attributes (the earlier fallback) are
  flagged, and in the samples layout the fallback samples can be
  counted after the fact;
* a driver run whose images collapse (an (H2)2 at in-radius scale 2.5)
  reports a small ESS/N, not the ESS/N = 1 of the earlier fallback.
"""
import re
import warnings

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from OmegaQMC.grd_store import (
    GRD_FORMAT_VERSION, GroupedReader, group_grd_file, old_fallback_stats,
    pgcs_screen_info, reduce_state, resolve_restart_screen,
    set_pgcs_screen_attrs, write_block)
from OmegaQMC.observables import energy, force
from OmegaQMC.observables.force import PSI2_RATIO_THRESHOLD, _screen_image
from OmegaQMC.utils import select_cs_states

from tests.test_pgcs_postproc import (
    BAD, GOOD, LABELS, N_BLOCKS, N_STEPS, N_WALKERS, _write_file,
)

N = N_STEPS * N_WALKERS


def test_screen_image():
    lp0 = jnp.zeros(6)
    ratio = np.array([2.0, 1e-3, 1.01e-4, 0.99e-4, 1e-30, 1.0])
    lpt = jnp.asarray(0.5 * np.log(ratio)).at[5].set(jnp.nan)
    r = jnp.arange(6 * 2 * 3, dtype=float).reshape(6, 2, 3)
    tr = -r
    b, w = _screen_image(lpt, lp0, tr, r)
    np.testing.assert_allclose(w, [2.0, 1e-3, 1.01e-4, 0, 0, 0],
                               rtol=1e-12)
    keep = np.array([1, 1, 1, 0, 0, 0], bool)
    np.testing.assert_array_equal(b[keep], tr[keep])
    np.testing.assert_array_equal(b[~keep], r[~keep])
    # an infinite ratio is not finite: screened too
    b, w = _screen_image(jnp.array([jnp.inf]), jnp.zeros(1),
                         tr[:1], r[:1])
    assert float(w[0]) == 0.0
    np.testing.assert_array_equal(b, r[:1])
    assert PSI2_RATIO_THRESHOLD == 1e-4


def test_reduce_state_counts_screened():
    S, W, G = 3, 5, 2                      # groups of 3 and 2 walkers
    w = np.ones((S, W))
    w[0, 0] = w[1, 0] = w[2, 4] = 0.0
    z = np.zeros((S * W, 1, 3))
    out = reduce_state(z, z, z, np.zeros((S, W)), w, np.zeros((S, W)),
                       0.0, S, W, G)
    np.testing.assert_array_equal(out['n_screened'], [2, 1])
    ref = reduce_state(z, z, z, np.zeros((S, W)), None, None, 0.0,
                       S, W, G)
    np.testing.assert_array_equal(ref['n_screened'], [0, 0])


def _screened_file(path, frac=0.25, zero_blocks=(), old=False,
                   fallback=0, seed=1):
    """The synthetic file of test_pgcs_postproc with screened samples.

    GOOD gets weight 0 on a fraction *frac* of its samples (all of them
    in *zero_blocks*); with *fallback*, that many samples per block
    instead look like the earlier fallback (weight 1 and the reference
    force terms, re-evaluated: equal to ~1e-13 relative, as on a GPU).
    *old* leaves out the screening attributes.
    """
    _write_file(path)
    rng = np.random.default_rng(seed)
    with h5py.File(path, 'a') as f:
        if not old:
            # the synthetic blocks are numbered from 0
            set_pgcs_screen_attrs(f, first_block=0)
        for b in range(N_BLOCKS):
            bcs = f'{b}'
            w = f['fragment_weights'][GOOD][bcs][()]
            if b in zero_blocks:
                w[:] = 0.0
            else:
                w[rng.permutation(N)[:int(frac * N)]] = 0.0
            if fallback:
                idx = rng.permutation(N)[:fallback]
                w[idx] = 1.0
                for k in ('grd_ee_en', 'grd_logpsi'):
                    x = f[k][GOOD][bcs][()]
                    x0 = f[k][bcs][()][idx]
                    x[idx] = x0 * (1.0 + 1e-13 * rng.normal(
                        size=x0.shape))
                    f[k][GOOD][bcs][...] = x
            f['fragment_weights'][GOOD][bcs][...] = w


def _post(pre, **kw):
    out, caught = {}, []
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        for name, mod in (('energy', energy), ('force', force)):
            log = f'{pre}_{name}.log'
            kw_m = {k: v for k, v in kw.items()
                    if name == 'force' or k != 'check_old_fallback'}
            res = mod.postproc_h5_pgcs(prefix=pre, logfile=log, **kw_m)
            with open(log) as fh:
                out[name] = (res, fh.read())
    caught = [str(w.message) for w in rec]
    return out, caught


def _screen_pct(text, label):
    m = re.search(re.escape(label) + r'\s+ESS/N = .*screened (\S+)%',
                  text)
    return float(m.group(1))


@pytest.fixture(scope='module')
def screened(tmp_path_factory):
    d = tmp_path_factory.mktemp('scr')
    src = str(d / 'syn')
    _screened_file(src + '.grd.h5')
    group_grd_file(src + '.grd.h5', str(d / 'g3.grd.h5'), num_groups=3)
    return {'samples': src, 'grouped': str(d / 'g3')}


def test_screened_fraction_both_layouts(screened):
    res = {k: _post(p) for k, p in screened.items()}
    for k, (out, caught) in res.items():
        assert not any('earlier PGCS fallback' in c for c in caught)
        for name in ('energy', 'force'):
            text = out[name][1]
            assert 'screening: weight 0 where' in text
            assert _screen_pct(text, GOOD) == pytest.approx(
                100.0 * int(0.25 * N) / N, abs=1e-3)
            assert _screen_pct(text, BAD) == 0.0
        assert 'screened (w = 0) 25%' in out['force'][1]
    a, b = res['samples'][0], res['grouped'][0]
    np.testing.assert_allclose(b['energy'][0], a['energy'][0],
                               rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.asarray(b['force'][0][0]),
                               np.asarray(a['force'][0][0]),
                               rtol=0, atol=1e-13)
    with h5py.File(screened['samples'] + '.grd.h5', 'r') as fs, \
            h5py.File(screened['grouped'] + '.grd.h5', 'r') as fg:
        bl = list(range(N_BLOCKS))
        sa = select_cs_states(fs, [None] + list(LABELS), bl)[1]
        sb = select_cs_states(fg, [None] + list(LABELS), bl)[1]
        assert sa[GOOD]['n_screened'] == sb[GOOD]['n_screened'] \
            == N_BLOCKS * int(0.25 * N)
        assert fg.attrs['grd_format_version'] == 3
        assert fg['grouped/n_screened'].shape == (N_BLOCKS, 3, 3)


@pytest.mark.parametrize('layout', ['samples', 'grouped'])
@pytest.mark.parametrize('ess_min', [0.1, 0.0])
def test_zero_weight_block(tmp_path, layout, ess_min):
    src = str(tmp_path / 'syn')
    _screened_file(src + '.grd.h5', zero_blocks=(5,))
    pre = src
    if layout == 'grouped':
        pre = str(tmp_path / 'g')
        group_grd_file(src + '.grd.h5', pre + '.grd.h5', num_groups=3)
    out, caught = _post(pre, ess_min=ess_min)
    assert any(f'PGCS state {GOOD}: its weights sum to zero in 1 of'
               in c for c in caught)
    e_txt, f_txt = out['energy'][1], out['force'][1]
    assert f'E[{GOOD}] = not analysed: sum w = 0 in 1 of' in e_txt
    assert 'Not analysed: sum w = 0 in 1 of' in f_txt
    assert f'dropped states {GOOD} (sum w = 0 in some blocks)' in e_txt
    # the state is out of the BLUE: the reported results are finite
    assert np.isfinite(out['energy'][0][0])
    assert np.isfinite(np.asarray(out['force'][0][0])).all()
    if 'BLUE weights:' in e_txt:
        blue = e_txt.split('BLUE weights:')[1].split('Reported')[0]
        assert GOOD not in blue


def test_old_file_warns(tmp_path):
    pre = str(tmp_path / 'old')
    _screened_file(pre + '.grd.h5', old=True)
    out, caught = _post(pre)
    assert any('earlier PGCS fallback' in c for c in caught)
    assert 'screening: earlier fallback' in out['energy'][1]
    with h5py.File(pre + '.grd.h5', 'r') as f:
        assert pgcs_screen_info(f) is None


def test_old_fallback_check(tmp_path):
    pre = str(tmp_path / 'fb')
    k = 5
    _screened_file(pre + '.grd.h5', frac=0.0, old=True, fallback=k)
    with h5py.File(pre + '.grd.h5', 'r') as f:
        st = old_fallback_stats(f, GOOD, range(N_BLOCKS))
        assert st['n'] == N * N_BLOCKS
        assert st['n_flagged'] == st['n_w1'] == k * N_BLOCKS
        assert st['mean_w_corrected'] < st['mean_w']
        assert old_fallback_stats(f, BAD, range(N_BLOCKS))[
            'n_flagged'] == 0
    out, _ = _post(pre, check_old_fallback=True)
    txt = out['force'][1]
    assert 'Earlier-fallback check' in txt
    m = re.search(re.escape(GOOD) + r'\s+flagged (\d+) of (\d+) \S+;'
                  r' w = 1\.0 alone (\d+)', txt)
    assert (int(m.group(1)), int(m.group(2)), int(m.group(3))) == (
        k * N_BLOCKS, N * N_BLOCKS, k * N_BLOCKS)
    assert 'within rel 1e-09' in txt
    # the grouped layout cannot be taken apart; a screened file has
    # nothing to check
    g = str(tmp_path / 'g')
    group_grd_file(pre + '.grd.h5', g + '.grd.h5', num_groups=2)
    assert 'not possible for the grouped layout' in _post(
        g, check_old_fallback=True)[0]['force'][1]
    new = str(tmp_path / 'new')
    _screened_file(new + '.grd.h5')
    assert 'none of the analysed blocks' in _post(
        new, check_old_fallback=True)[0]['force'][1]


def test_restart_of_old_files(tmp_path):
    # an old grouped file (format 2: no n_screened, no attributes)
    src = str(tmp_path / 'syn.grd.h5')
    _screened_file(src, frac=0.0, old=True)
    g = str(tmp_path / 'g.grd.h5')
    group_grd_file(src, g, num_groups=2)
    with h5py.File(g, 'a') as f:
        del f['grouped/n_screened']
        f.attrs['grd_format_version'] = 2
    with pytest.warns(UserWarning, match='mixes the two'):
        resolve_restart_screen(g, N_BLOCKS)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        resolve_restart_screen(g, N_BLOCKS + 7)     # recorded once
    z = np.zeros((N, 2, 3))
    w = np.ones(N)
    w[:3] = 0.0
    el = np.zeros((N_STEPS, N_WALKERS))
    with h5py.File(g, 'a') as f:
        write_block(f, N_BLOCKS, 2, el, (z, z, z),
                    {lab: (z, z, z, w, el.ravel()) for lab in LABELS})
    with h5py.File(g, 'r') as f:
        assert f.attrs['grd_format_version'] == \
            GRD_FORMAT_VERSION['grouped']
        assert pgcs_screen_info(f)['first_block'] == N_BLOCKS
        ns = f['grouped/n_screened'][()]
        assert (ns[:N_BLOCKS] == -1).all()
        rd = GroupedReader(f)
        assert rd.scalars(N_BLOCKS, GOOD)['n_screened'].sum() == 3
        # blocks with an unknown count: the fraction is unknown
        st = select_cs_states(f, [None, GOOD],
                              range(N_BLOCKS + 1))[1][GOOD]
        assert st['n_screened'] is None and st['screened'] != \
            st['screened']
        with pytest.warns(UserWarning, match='restarted with the'):
            select_cs_states(f, [None, GOOD], range(N_BLOCKS + 1))


# --------------------------------------------------------------- driver

def test_driver_collapsed_images_are_screened(tmp_path):
    from OmegaQMC import generate_molecular_orbitals, get_vmc_gto_func
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mf = generate_molecular_orbitals(
            "H 0 0 -0.7 0\nH 0 0 0.7 0\nH 4 0 -0.7 1\nH 4 0 0.7 1",
            units="Bohr", basis="sto-3g")
        pre = str(tmp_path / 'h2h2')
        drv = get_vmc_gto_func(mf, None, prefix=pre,
                               symmop_list={0: ['E', 'Rz180']},
                               inradius_scale=2.5)
        drv(jax.random.key(3), num_walkers=32, num_steps_per_block=5,
            num_blocks=3, num_blocks_equil=2, compute_gradients=True)
    with h5py.File(pre + '.grd.h5', 'r') as f:
        assert f.attrs['pgcs_screen_rule'] == 'zero_weight'
        assert f.attrs['grd_format_version'] == 3
        lab = GroupedReader(f).combo_labels[0]
        st = select_cs_states(f, [None, lab], [1, 2, 3], 0.0)[1][lab]
    # rho_f = 5 bohr takes in the other H2: its electrons are rotated
    # away from their nuclei and psi^2 collapses; the earlier fallback
    # reported ESS/N = 1 here
    assert st['screened'] > 0.5
    assert st['mean_w'] < 0.5
    assert st['ess'] < 0.5
