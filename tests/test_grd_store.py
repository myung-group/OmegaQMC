"""Grouped layout of the force data (``OmegaQMC.grd_store``).

The grouped layout keeps per-(block, walker group, state) float64 sums
instead of every sample.  The post-processing must give the same
energies, forces, error bars, ESS/N, offsets and BLUE weights from it:

* for any number of groups, every line of both logs agrees with the
  samples layout to round-off: every estimate is formed from per-block
  sums (a secondary state's force from the PGCS ratio of block sums
  sum w X / sum w), and those do not depend on the grouping;
* the samples reader's secondary-state force is that block-level ratio
  (checked against a direct evaluation from the per-sample data);
* the Pulay difference <w E_L g> - E_V <w g> keeps its precision with
  E_L around -100 Ha.
"""
import difflib
import re
import warnings

import h5py
import jax
import numpy as np
import pytest

from OmegaQMC import generate_molecular_orbitals, get_vmc_gto_func
from OmegaQMC.grd_store import (
    GroupedReader, group_grd_file, reduce_state, resolve_restart_storage,
    walker_group_sizes, write_block,
)
from OmegaQMC.observables import energy, force
from OmegaQMC.utils import select_cs_states

from tests.test_pgcs_postproc import (
    LABELS, N_BLOCKS, N_NUC, N_STEPS, N_WALKERS, _write_file,
)


def _post(pre, **kw):
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for name, mod in (('energy', energy), ('force', force)):
            log = f'{pre}_{name}.log'
            res = mod.postproc_h5_pgcs(prefix=pre, logfile=log, **kw)
            with open(log) as fh:
                out[name] = (res, fh.read())
    return out


def _assert_roundoff(lines, atol=1e-12):
    """Paired -/+ diff lines differ only in numbers, by < atol."""
    num = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'
    old = [ln[1:] for ln in lines if ln.startswith('-')]
    new = [ln[1:] for ln in lines if ln.startswith('+')]
    assert len(old) == len(new)
    for x, y in zip(old, new):
        assert (re.sub(num, '#', x).split()
                == re.sub(num, '#', y).split())
        np.testing.assert_allclose(
            [float(v) for v in re.findall(num, y)],
            [float(v) for v in re.findall(num, x)], rtol=0, atol=atol)


def _diff(a, b):
    return [ln for ln in difflib.unified_diff(
        a.splitlines(), b.splitlines(), lineterm='', n=0)
        if not ln.startswith(('---', '+++', '@@'))]


@pytest.fixture(scope='module')
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp('grd')
    src = str(d / 'syn')
    _write_file(src + '.grd.h5')
    out = {'samples': src}
    for g in (N_WALKERS, 3, 1):
        out[g] = str(d / f'g{g}')
        group_grd_file(src + '.grd.h5', out[g] + '.grd.h5', num_groups=g)
    return out


@pytest.mark.parametrize('groups', [N_WALKERS, 3, 1])
@pytest.mark.parametrize('equil_cutoff', [0, 'auto'])
def test_grouped_reproduces_samples(files, groups, equil_cutoff):
    a = _post(files['samples'], equil_cutoff=equil_cutoff)
    b = _post(files[groups], equil_cutoff=equil_cutoff)
    np.testing.assert_allclose(b['energy'][0], a['energy'][0],
                               rtol=0, atol=1e-13)
    for k in range(2):
        np.testing.assert_allclose(np.asarray(b['force'][0][k]),
                                   np.asarray(a['force'][0][k]),
                                   rtol=0, atol=1e-13)
    # every line of both logs, to round-off
    _assert_roundoff(_diff(a['energy'][1], b['energy'][1]))
    _assert_roundoff(_diff(a['force'][1], b['force'][1]))


def _force_rows(text, k):
    """Printed force rows (Fx, Fy, Fz per atom) of secondary state k."""
    part = text.split('--- Secondary state')[1 + k]
    m = re.search(r'Total forces \(-gradients\)\n((?:.*\n){%d})'
                  % N_NUC, part)
    return np.array([[float(v) for v in re.findall(
        r'(\S+) ±', ln.split(None, 1)[1])] for ln in
        m.group(1).splitlines()])


def test_samples_secondary_force_is_block_ratio(files):
    # the force of a secondary state from the per-sample data: per
    # block, sum w X(T R) / sum w over all its samples, averaged over
    # blocks
    pre = files['samples']
    with h5py.File(pre + '.grd.h5', 'r') as f:
        nn = f['grd_nn'][()]
        bl = range(N_BLOCKS)
        e_v = np.mean([f['local_energies'][f'{b}'][()] for b in bl])
        rows = {}
        for lab in LABELS:
            blk = []
            for b in bl:
                bcs = f'{b}'
                w = f['fragment_weights'][lab][bcs][()]
                e_t = f['local_energies'][lab][bcs][()]
                x = (nn + f['grd_ee_en'][lab][bcs][()]
                     + f['grd_ke'][lab][bcs][()]
                     + 2.0 * (e_t - e_v)[:, None, None]
                     * f['grd_logpsi'][lab][bcs][()])
                blk.append(np.einsum('k,knc->nc', w, x) / w.sum())
            rows[lab] = -np.mean(blk, axis=0)
    text = _post(pre)['force'][1]
    # secondary states are printed in sorted order
    for i, lab in enumerate(sorted(LABELS)):
        np.testing.assert_allclose(_force_rows(text, i), rows[lab],
                                   rtol=1e-5, atol=1e-6)


def test_select_cs_states_same(files):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sa = select_cs_states(files['samples'] + '.grd.h5',
                              [None] + list(LABELS), range(N_BLOCKS))
        sb = select_cs_states(files[3] + '.grd.h5',
                              [None] + list(LABELS), range(N_BLOCKS))
    assert sa[0] == sb[0]
    for lab in LABELS:
        assert sa[1][lab]['n'] == sb[1][lab]['n']
        for k in ('ess', 'mean_w', 'max_frac'):
            assert sb[1][lab][k] == pytest.approx(sa[1][lab][k],
                                                  rel=1e-13)


def test_group_sizes_and_totals():
    assert list(walker_group_sizes(10, 4)) == [3, 3, 2, 2]
    assert list(walker_group_sizes(3, 5)) == [1, 1, 1, 0, 0]
    rng = np.random.default_rng(0)
    S, W, natom = 5, 7, 2
    x = [rng.normal(size=(S * W, natom, 3)) for _ in range(3)]
    e = rng.normal(size=(S, W))
    w = rng.random(S * W)
    for G in (1, 3, 7, 10):
        out = reduce_state(*x, e, w, None, 0.0, S, W, G)
        assert out['n'].sum() == S * W
        assert out['n'].shape == (G,)
        np.testing.assert_allclose(out['sum_w'].sum(), w.sum())
        np.testing.assert_allclose(
            out['sum_w_grd_ke'].sum(axis=0),
            (w[:, None, None] * x[1]).sum(axis=0))
        assert out['max_w'].max() == w.max()
        # empty groups hold zeros
        assert np.all(out['sum_w'][out['n'] == 0] == 0.0)


def test_pulay_precision_with_large_energies():
    # E_L ~ -100 Ha with 0.5 Ha spread; the Pulay term
    # <(E_L - E_V) g> is O(1e-2): exact to round-off of its own size
    rng = np.random.default_rng(1)
    S, W = 50, 400
    e = -100.0 + 0.5 * rng.normal(size=(S, W))
    g = rng.normal(size=(S * W, 1, 3)) + 0.02 * (
        e.reshape(-1) + 100.0)[:, None, None]
    z = np.zeros_like(g)
    out = reduce_state(z, z, g, e, None, None, float(e.mean()), S, W, 10)
    ev = float(e.mean())
    c = float(e.mean())
    pul = (out['sum_w_e_grd_logpsi'].sum(axis=0)
           + (c - ev) * out['sum_w_grd_logpsi'].sum(axis=0)) / (S * W)
    el = np.asarray(e.reshape(-1), dtype=np.longdouble)
    exact = ((el - el.mean())[:, None, None]
             * g.astype(np.longdouble)).mean(axis=0)
    np.testing.assert_allclose(pul, np.asarray(exact, float),
                               rtol=1e-12, atol=0)


def test_restart_overwrites_and_appends(tmp_path):
    rng = np.random.default_rng(2)
    S, W = 3, 4

    def blk():
        el = rng.normal(size=(S, W)) - 1.0
        terms = tuple(rng.normal(size=(S * W, 1, 3)) for _ in range(3))
        return el, terms

    path = str(tmp_path / 'r.grd.h5')
    with h5py.File(path, 'w') as f:
        for b in (1, 2):
            write_block(f, b, 2, *blk(), {})
        el, terms = blk()
        write_block(f, 2, 2, el, terms, {})      # restart: overwrite
        write_block(f, 3, 2, *blk(), {})
    with h5py.File(path, 'r') as f:
        rd = GroupedReader(f)
        assert rd.block_nums == [1, 2, 3]
        assert f['grouped/block_index'].shape == (3,)
        s, n = rd.ref_energy_sum(2)
        assert n == S * W
        assert s == pytest.approx(el.sum(), rel=1e-14)


def test_layout_guards(tmp_path):
    src = str(tmp_path / 'syn.grd.h5')
    _write_file(src)
    with h5py.File(src, 'a') as f:
        el = np.zeros((N_STEPS, N_WALKERS))
        z = np.zeros((N_STEPS * N_WALKERS, N_NUC, 3))
        with pytest.raises(ValueError, match='samples layout'):
            write_block(f, 99, 4, el, (z, z, z), {})
    with pytest.warns(UserWarning, match="continues in it"):
        assert resolve_restart_storage(src, 'grouped', 100) == (
            'samples', 100)


def _h2_driver(tmp_path, storage, **kw):
    modrv = generate_molecular_orbitals(
        "H 0 0 -0.7005 1\nH 0 0 0.7005 1", units="Bohr",
        basis="sto-3g")
    pre = str(tmp_path / f'h2_{storage}')
    drv = get_vmc_gto_func(modrv, None, prefix=pre,
                           symmop_list=['E', 'C2z'],
                           grd_storage=storage, **kw)
    return drv, pre


def test_driver_layouts_agree(tmp_path):
    res = {}
    for storage in ('samples', 'grouped'):
        drv, pre = _h2_driver(tmp_path, storage, grd_num_groups=4)
        drv(jax.random.key(5), num_walkers=16, num_steps_per_block=5,
            num_blocks=6, num_blocks_equil=2, compute_gradients=True)
        with h5py.File(pre + '.grd.h5', 'r') as f:
            assert f.attrs['grd_storage'] == storage
            assert ('grouped' in f) == (storage == 'grouped')
            assert ('local_energies' in f) == (storage == 'samples')
        res[storage] = _post(pre)
    a, b = res['samples'], res['grouped']
    np.testing.assert_allclose(b['energy'][0], a['energy'][0],
                               rtol=0, atol=1e-10)
    # reference force: identical; the C2z state is an exact symmetry
    # (w = 1), so the averaged force is too.  The x, y components vanish
    # by symmetry, so their errors are round-off (1e-18 to 1e-10)
    for k in range(2):
        np.testing.assert_allclose(np.asarray(b['force'][0][k]),
                                   np.asarray(a['force'][0][k]),
                                   rtol=1e-10, atol=1e-9)


def test_driver_grouped_restart(tmp_path):
    drv, pre = _h2_driver(tmp_path, 'grouped', grd_num_groups=4)
    kw = dict(num_walkers=16, num_steps_per_block=5, num_blocks_equil=2,
              compute_gradients=True)
    drv(jax.random.key(5), num_blocks=3, **kw)
    drv(jax.random.key(5), num_blocks=2, mode_restart=True, **kw)
    with h5py.File(pre + '.grd.h5', 'r') as f:
        assert GroupedReader(f).block_nums == [1, 2, 3, 4, 5]
        assert f['grouped/n'].shape == (5, 4)
    # a restart asking for the samples layout continues grouped
    drv_s, _ = _h2_driver(tmp_path, 'samples')
    drv_s.ofname_grd, drv_s.ofname_chkpt = (pre + '.grd.h5',
                                            pre + '.chk.h5')
    with pytest.warns(UserWarning, match='continues in it'):
        drv_s(jax.random.key(5), num_blocks=1, mode_restart=True, **kw)
    with h5py.File(pre + '.grd.h5', 'r') as f:
        assert GroupedReader(f).block_nums == [1, 2, 3, 4, 5, 6]


def test_zvzb2_writes_samples(tmp_path):
    with pytest.warns(UserWarning, match="no grouped layout"):
        drv, _ = _h2_driver(tmp_path, 'grouped',
                            force_estimator='zvzb2')
    assert drv.grd_storage == 'samples'
    with pytest.raises(ValueError, match='grd_storage'):
        _h2_driver(tmp_path, 'bins')
