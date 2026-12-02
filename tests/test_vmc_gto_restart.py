"""Restart bookkeeping of the GTO VMC driver and the linear optimizer.

A restarted VMC run appends to its log rather than overwriting the
block lines already written, and the linear-method optimizer returns
its overlap shift so that a chunked optimization continues with it.
"""
import jax
import numpy as np
import pytest

from OmegaQMC import generate_molecular_orbitals, get_vmc_gto_func

H2 = "H 0 0 -0.7005 1\nH 0 0 0.7005 1"
PARAMS_J = {"J2_pade": {"like": jax.numpy.array([0.25, 0.6]),
                        "unlike": jax.numpy.array([0.5, 0.4])}}
# the cusp coefficients stay fixed
FROZEN = {"J2_pade": {"like": [0], "unlike": [0]}}


def _block_lines(path):
    with open(path) as fh:
        lines = fh.read().splitlines()
    head = [ln for ln in lines if ln.startswith('#')]
    blocks = [int(ln.split()[0]) for ln in lines
              if ln.strip() and not ln.startswith('#')]
    return head, blocks


def test_restart_appends_to_log(tmp_path):
    modrv = generate_molecular_orbitals(H2, units="Bohr", basis="sto-3g")
    prefix = str(tmp_path / "h2_vmc")
    vmc_run = get_vmc_gto_func(modrv, None, prefix=prefix)
    flog = str(tmp_path / "h2_vmc.log")
    kw = dict(num_walkers=16, num_steps_per_block=5, num_blocks_equil=2)
    vmc_run(jax.random.key(2), num_blocks=3, fname_log=flog, **kw)
    vmc_run(jax.random.key(2), num_blocks=2, fname_log=flog,
            mode_restart=True, **kw)
    head, blocks = _block_lines(flog)
    assert len(head) == 1
    assert blocks == [1, 2, 3, 4, 5]

    # A restart into a new log (the E_loc.<epoch>.dat pattern) gets
    # its own header and only the new blocks.
    flog2 = str(tmp_path / "h2_vmc.2.log")
    vmc_run(jax.random.key(2), num_blocks=2, fname_log=flog2,
            mode_restart=True, **kw)
    head, blocks = _block_lines(flog2)
    assert len(head) == 1
    assert blocks == [6, 7]



def test_restart_continues_rng_stream(tmp_path):
    import shutil
    import h5py
    modrv = generate_molecular_orbitals(H2, units="Bohr", basis="sto-3g")
    kw = dict(num_walkers=16, num_steps_per_block=5, num_blocks_equil=2,
              fname_log=None)
    key0 = np.asarray(jax.random.key_data(jax.random.key(2)))

    def chk(prefix):
        with h5py.File(prefix + ".chk.h5", "r") as f:
            return np.asarray(f["rng_key"][:]), np.asarray(f["E_blocks"])

    prefix = str(tmp_path / "a")
    vmc_run = get_vmc_gto_func(modrv, None, prefix=prefix)
    vmc_run(jax.random.key(2), num_blocks=3, **kw)
    key1, _ = chk(prefix)
    # the saved key is the advanced one, not the starting key
    assert not np.array_equal(key1, key0)

    # Emulate the old checkpoint, which held the starting key.
    replay = str(tmp_path / "b")
    shutil.copy(prefix + ".chk.h5", replay + ".chk.h5")
    with h5py.File(replay + ".chk.h5", "a") as f:
        f["rng_key"][...] = key0

    vmc_run(jax.random.key(2), num_blocks=2, mode_restart=True, **kw)
    key2, e_cont = chk(prefix)
    assert not np.array_equal(key2, key1)
    assert len(e_cont) == 5

    get_vmc_gto_func(modrv, None, prefix=replay)(
        jax.random.key(2), num_blocks=2, mode_restart=True, **kw)
    _, e_replay = chk(replay)
    # same walkers, same first three blocks; different random stream
    np.testing.assert_array_equal(e_replay[:3], e_cont[:3])
    assert not np.allclose(e_replay[3:], e_cont[3:])


def test_linear_returns_shift_and_binned_error():
    from OmegaQMC.vmcopt_gto_linear import get_vmcopt_gto_func
    modrv = generate_molecular_orbitals(H2, units="Bohr", basis="sto-3g")
    drv = get_vmcopt_gto_func(modrv)
    params, stats = drv(jax.random.key(0), params_corr_init=PARAMS_J,
                        frozen_keys=FROZEN,
                        num_epochs=1, num_walkers=64,
                        num_steps_per_block=40, num_opt_samples=256,
                        num_blocks_equil=2, deriv_batch_size=64,
                        shift_s=2.0, shift_s_base=4.0, verbose=0)
    # one epoch from shift_s = 2: accepted -> 0.5, rejected -> 8
    assert stats['shift_s'] in (pytest.approx(0.5), pytest.approx(8.0))
    e = stats['energy']
    assert np.isfinite(e['mean'])
    assert np.isfinite(e['stderr']) and e['stderr'] > 0
    assert np.isfinite(e['stderr_naive']) and e['stderr_naive'] > 0
    assert 1 <= e['bin_size'] <= 20

    # a continuing call takes the returned shift
    _, stats2 = drv(jax.random.key(1), params_corr_init=params,
                    frozen_keys=FROZEN,
                    num_epochs=1, num_walkers=64,
                    num_steps_per_block=40, num_opt_samples=256,
                    num_blocks_equil=2, deriv_batch_size=64,
                    shift_s=stats['shift_s'], verbose=0)
    s0 = stats['shift_s']
    assert stats2['shift_s'] in (
        pytest.approx(s0 / 4.0 if s0 > 1e-2 else s0),
        pytest.approx(s0 * 4.0))
