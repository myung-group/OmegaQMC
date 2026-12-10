"""Scaled in-spheres of the fragment-local PGCS map (``inradius_scale``).

A secondary state applies an operation of fragment f to the electrons
within rho_f of its centroid.  rho_f is the Voronoi in-radius (half the
distance to the nearest other fragment centroid) times
``inradius_scale``:

* the map moves exactly the electrons inside the scaled sphere, keeps
  their distance to the centroid, is its own inverse composed with the
  inverse operation, and has |det J| = 1, also when the scaled spheres
  overlap or contain another fragment's nuclei;
* a single-fragment molecule keeps rho_f = inf at any scale;
* scale 1 reproduces the unscaled map and driver output bit for bit;
* the scale and radii are recorded in the ``.grd.h5`` attributes, and
  a restart keeps the file's scale with a warning.
"""
import warnings

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from OmegaQMC import generate_molecular_orbitals, get_vmc_gto_func
from OmegaQMC.grd_store import (
    resolve_restart_inradius_scale, set_inradius_attrs)
from OmegaQMC.symm.fragments import (
    build_frag_transform_data, check_inradius_scale,
    make_apply_single_frag_symmop, report_frag_inradii,
    scale_frag_inradii)
from OmegaQMC.symm.operations import symmetry_operations_map as OPS

# two fragments 5 bohr apart along x: Voronoi in-radius 2.5
CTR = jnp.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
VH = jnp.stack([jnp.eye(3), jnp.eye(3)])
RHO = np.array([2.5, 2.5])


def _electrons():
    # distances from fragment 0: 1.0, 2.0, 2.9, 3.6, 4.5 (the last two
    # sit 1.4 and 0.5 bohr from fragment 1's centroid)
    return jnp.array([[[0.6, 0.8, 0.0],
                       [0.0, 1.2, -1.6],
                       [-1.7, 1.2, 2.0],
                       [3.6, 0.0, 0.0],
                       [4.5, 0.0, 0.0]]])


def test_check_and_scale():
    assert check_inradius_scale(1) == 1.0
    for bad in (0.0, -1.0, np.nan, np.inf, 'big', None):
        with pytest.raises(ValueError, match='inradius_scale'):
            check_inradius_scale(bad)
    r = scale_frag_inradii([2.5, 3.25, np.inf], 1.5)
    assert r.dtype == np.float64
    np.testing.assert_array_equal(r, [3.75, 4.875, np.inf])
    # scale 1 is exact; a single fragment stays infinite at any scale
    np.testing.assert_array_equal(scale_frag_inradii(RHO, 1.0), RHO)
    for s in (0.1, 1.0, 7.0):
        assert scale_frag_inradii([np.inf], s)[0] == np.inf


@pytest.mark.parametrize("scale, moved", [
    (0.5, [True, False, False, False, False]),
    (1.0, [True, True, False, False, False]),
    (1.5, [True, True, True, True, False]),   # overlaps fragment 1
    (2.0, [True, True, True, True, True]),
])
def test_map_moves_inside_scaled_sphere(scale, moved):
    rho = jnp.asarray(scale_frag_inradii(RHO, scale))
    apply = make_apply_single_frag_symmop(CTR, VH, rho)
    x = _electrons()
    y = apply(x, 0, OPS['Rz180'])
    changed = np.any(np.abs(np.asarray(y - x)) > 1e-12, axis=-1)[0]
    np.testing.assert_array_equal(changed, moved)
    # distances to the centroid are kept, so the sphere maps onto itself
    np.testing.assert_allclose(jnp.linalg.norm(y - CTR[0], axis=-1),
                               jnp.linalg.norm(x - CTR[0], axis=-1),
                               rtol=0, atol=1e-14)
    # the inverse operation maps the image back
    np.testing.assert_allclose(apply(y, 0, OPS['Rz180']), x,
                               rtol=0, atol=1e-14)
    z = apply(x, 0, OPS['Rz90'])
    np.testing.assert_allclose(apply(z, 0, OPS['Rz270']), x,
                               rtol=0, atol=1e-14)
    # fragment 1's map leaves fragment 0's sphere at scale <= 1 alone
    if scale <= 1.0:
        y1 = apply(x, 1, OPS['Rz180'])
        np.testing.assert_array_equal(y1[0, :3], x[0, :3])


@pytest.mark.parametrize("op", ['Rz180', 'Rz90', 'sz', 'i'])
@pytest.mark.parametrize("scale", [1.0, 1.7])
def test_unit_jacobian(op, scale):
    rho = jnp.asarray(scale_frag_inradii(RHO, scale))
    apply = make_apply_single_frag_symmop(CTR, VH, rho)
    x = _electrons()[0]

    def f(v):
        return apply(v.reshape(1, -1, 3), 0, OPS[op]).reshape(-1)

    jac = jax.jacfwd(f)(x.reshape(-1))
    assert abs(abs(float(jnp.linalg.det(jac))) - 1.0) < 1e-12


def _h2_dimer(units_sep=4.0):
    a = 0.7
    return generate_molecular_orbitals(
        f"H 0 0 {-a} 0\nH 0 0 {a} 0\n"
        f"H {units_sep} 0 {-a} 1\nH {units_sep} 0 {a} 1",
        units="Bohr", basis="sto-3g")


@pytest.fixture(scope='module')
def dimer():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _h2_dimer()


def test_transform_data_scale(dimer, capsys):
    mol = dimer.mol
    nuc = jnp.array(mol.atom_coords(unit='Bohr'))
    fs = {0: ['E', 'Rz180'], 1: ['E']}
    base = build_frag_transform_data(mol, nuc, frag_symmops=fs)
    one = build_frag_transform_data(mol, nuc, frag_symmops=fs,
                                    inradius_scale=1.0)
    big = build_frag_transform_data(mol, nuc, frag_symmops=fs,
                                    inradius_scale=1.5)
    for a, b in zip(base, one):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    np.testing.assert_allclose(np.asarray(base[1]), [2.0, 2.0],
                               rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(big[1]),
                                  1.5 * np.asarray(base[1]))
    # report: radii, overlap; at scale 2.5 the sphere holds fragment
    # 1's nuclei (4.06 bohr from fragment 0's centroid)
    capsys.readouterr()
    report_frag_inradii([0, 1], big[0], big[1], 1.5, nuc,
                        mol.map_nuc_frag)
    out = capsys.readouterr().out
    assert 'scale 1.5' in out and '0: 3.0000, 1: 3.0000' in out
    assert 'overlap' in out and 'contains nuclei' not in out
    report_frag_inradii([0, 1], big[0], 2.5 / 1.5 * big[1], 2.5, nuc,
                        mol.map_nuc_frag)
    out = capsys.readouterr().out
    assert 'fragment 0 contains nuclei [2, 3]' in out
    report_frag_inradii([0, 1], base[0], base[1], 1.0, nuc,
                        mol.map_nuc_frag)
    assert 'overlap' not in capsys.readouterr().out
    # a diagnostic: bad input warns and never raises
    with pytest.warns(UserWarning, match='report_frag_inradii failed'):
        report_frag_inradii([0], None, object(), 1.0)


def test_single_fragment_inf():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mf = generate_molecular_orbitals(
            "H 0 0 -0.7005\nH 0 0 0.7005", units="Bohr", basis="sto-3g")
    nuc = jnp.array(mf.mol.atom_coords(unit='Bohr'))
    for s in (0.5, 1.0, 3.0):
        r = build_frag_transform_data(mf.mol, nuc, inradius_scale=s)[1]
        assert np.all(np.isinf(np.asarray(r)))


def test_attrs_and_restart_resolution(tmp_path):
    p = str(tmp_path / 'x.grd.h5')
    with h5py.File(p, 'w') as f:
        pass
    # a file without the attribute was written at scale 1
    assert resolve_restart_inradius_scale(p, 1.0) == 1.0
    with pytest.warns(UserWarning, match='inradius_scale=1'):
        assert resolve_restart_inradius_scale(p, 1.5) == 1.0
    with h5py.File(p, 'a') as f:
        set_inradius_attrs(f, 1.5, [0, 1], [3.0, 3.0])
    with h5py.File(p, 'r') as f:
        assert f.attrs['inradius_scale'] == 1.5
        np.testing.assert_array_equal(f.attrs['frag_ids'], [0, 1])
        np.testing.assert_array_equal(f.attrs['frag_inradii'], [3., 3.])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert resolve_restart_inradius_scale(p, 1.5) == 1.5
    with pytest.warns(UserWarning, match='continues with it'):
        assert resolve_restart_inradius_scale(p, 0.5) == 1.5
    # a missing file: the requested scale
    assert resolve_restart_inradius_scale(str(tmp_path / 'no'), 0.5) == 0.5


# --------------------------------------------------------------- driver

SYMM = {0: ['E', 'Rz180']}
RUN = dict(num_walkers=16, num_steps_per_block=5, num_blocks_equil=2,
           compute_gradients=True)


def _driver(mf, tmp_path, name, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return get_vmc_gto_func(mf, None, prefix=str(tmp_path / name),
                                symmop_list=SYMM, **kw)


def _datasets(path):
    out = {}
    with h5py.File(path, 'r') as f:
        f.visititems(lambda k, v: out.__setitem__(k, v[()])
                     if isinstance(v, h5py.Dataset) else None)
    return out


def test_driver_scale_one_is_bit_identical(dimer, tmp_path):
    drvs = {}
    for name, kw in (('plain', {}), ('one', {'inradius_scale': 1.0}),
                     ('big', {'inradius_scale': 1.5})):
        drvs[name] = drv = _driver(dimer, tmp_path, name, **kw)
        drv(jax.random.key(3), num_blocks=2, **RUN)
    np.testing.assert_array_equal(drvs['plain'].frag_inradii,
                                  drvs['one'].frag_inradii)
    a = _datasets(tmp_path / 'plain.grd.h5')
    b = _datasets(tmp_path / 'one.grd.h5')
    c = _datasets(tmp_path / 'big.grd.h5')
    assert a.keys() == b.keys() == c.keys()
    for k in a:
        if 'grd' in k.split('/')[-1] and k != 'grd_nn':
            # the force sums are not bitwise reproducible from run to
            # run on the CPU (threaded reductions; ~1e-15 between two
            # runs without the keyword)
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-13,
                                       err_msg=k)
        else:
            # weights, energies, images: bit for bit
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    # the reference state is the same; the images differ
    assert not np.array_equal(a['grouped/sum_w'][:, 1],
                              c['grouped/sum_w'][:, 1])
    np.testing.assert_array_equal(a['grouped/sum_w'][:, 0],
                                  c['grouped/sum_w'][:, 0])
    for name, s in (('plain', 1.0), ('big', 1.5)):
        for suffix, grp in (('.grd.h5', '/'), ('.chk.h5', 'system')):
            with h5py.File(tmp_path / (name + suffix), 'r') as f:
                at = f[grp].attrs
                assert at['inradius_scale'] == s
                np.testing.assert_allclose(at['frag_inradii'],
                                           [2.0 * s, 2.0 * s],
                                           rtol=1e-12)
                np.testing.assert_array_equal(at['frag_ids'], [0, 1])


def test_driver_restart_keeps_file_scale(dimer, tmp_path, capsys):
    drv = _driver(dimer, tmp_path, 'r', inradius_scale=1.5)
    drv(jax.random.key(3), num_blocks=2, **RUN)
    drv1 = _driver(dimer, tmp_path, 'r', inradius_scale=1.0)
    capsys.readouterr()
    with pytest.warns(UserWarning, match='continues with it'):
        drv1(jax.random.key(3), num_blocks=1, mode_restart=True, **RUN)
    assert 'scale 1.5 x Voronoi): 0: 3.0000' in capsys.readouterr().out
    with h5py.File(tmp_path / 'r.grd.h5', 'r') as f:
        assert f.attrs['inradius_scale'] == 1.5
        assert list(f['grouped/block_index'][()]) == [1, 2, 3]
    with h5py.File(tmp_path / 'r.chk.h5', 'r') as f:
        assert f['system'].attrs['inradius_scale'] == 1.5
    # the driver's own setting is unchanged for a fresh run
    assert drv1.inradius_scale == 1.0


def test_nn_driver_records_radii(tmp_path):
    # single fragment: rho = inf at any scale; the NN driver records the
    # scale and radii like the GTO driver
    from OmegaQMC.utils import Mole_custom
    from OmegaQMC.vmc_nn import get_vmc_nn_func
    mol = Mole_custom.from_arrays(
        charges=[1, 1], coords=[[0.0, 0.0, -0.7005], [0.0, 0.0, 0.7005]],
        n_up=1, n_down=1)
    with pytest.raises(ValueError, match='inradius_scale'):
        get_vmc_nn_func(mol, 'psiformer', jax.random.key(0),
                        inradius_scale=-1.0)
    pre = str(tmp_path / 'nn')
    drv = get_vmc_nn_func(mol, 'psiformer', jax.random.key(0), prefix=pre,
                          symmop_list=['E', 'Rz180'], inradius_scale=1.5)
    assert drv.inradius_scale == 1.5
    assert np.all(np.isinf(np.asarray(drv.frag_inradii)))
    drv(jax.random.key(1), num_walkers=8, num_steps_per_block=4,
        num_blocks=1, num_blocks_equil=1, mc_timestep=0.1,
        compute_gradients=True, verbose=0)
    for suffix, grp in (('.grd.h5', '/'), ('.chk.h5', 'vmc')):
        with h5py.File(pre + suffix, 'r') as f:
            assert f[grp].attrs['inradius_scale'] == 1.5
            assert np.all(np.isinf(f[grp].attrs['frag_inradii']))
