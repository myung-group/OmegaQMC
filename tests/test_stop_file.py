"""Soft stop of VMC and AFQMC runs through a ``<prefix>.STOP`` file.

As in QMCPACK, creating ``<prefix>.STOP`` stops a run cleanly at the
end of the current production block, and the file is removed on
detection so that it does not stop a restarted run.  Each run here
starts with the file already present, so it must stop after its first
production block.
"""
import h5py
import jax
import jax.numpy as jnp
from pyscf import gto, scf

from OmegaQMC import generate_molecular_orbitals, get_vmc_gto_func
from OmegaQMC.afqmc_gto import get_afqmc_func
from OmegaQMC.utils import stop_file_found


def test_stop_file_found(tmp_path):
    fname = tmp_path / "run.STOP"
    assert not stop_file_found(str(fname))
    assert not stop_file_found(None)
    fname.touch()
    assert stop_file_found(str(fname))
    assert not fname.exists()


def test_afqmc_stops_after_first_production_block(tmp_path):
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol)
    mf.kernel()
    prefix = str(tmp_path / "h2_afqmc")
    driver = get_afqmc_func(mf, verbose=False, prefix=prefix)
    assert driver.fname_stop == prefix + ".STOP"

    kw = dict(rng_key=jax.random.key(1), num_walkers=8,
              num_steps_per_block=2, num_blocks_equil=2, num_blocks=5,
              fname_log=None)
    out = driver(**kw)
    assert out['stop_reason'] == 'num_blocks'
    assert len(out['energy_blocks']) == 7

    # The file is ignored during equilibration and consumed at the end
    # of the first production block.
    (tmp_path / "h2_afqmc.STOP").touch()
    out = driver(**kw)
    assert out['stop_reason'] == 'stop_file'
    assert len(out['energy_blocks']) == 3
    assert not (tmp_path / "h2_afqmc.STOP").exists()
    assert jnp.isfinite(out['energy_mean'])


def test_vmc_gto_stops_after_first_production_block(tmp_path):
    modrv = generate_molecular_orbitals(
        "H 0 0 -0.7005 1\nH 0 0 0.7005 1", units="Bohr", basis="sto-3g")
    prefix = str(tmp_path / "h2_vmc")
    vmc_run = get_vmc_gto_func(modrv, None, prefix=prefix)
    assert vmc_run.fname_stop == prefix + ".STOP"

    (tmp_path / "h2_vmc.STOP").touch()
    vmc_run(jax.random.key(2), num_walkers=16, num_steps_per_block=5,
            num_blocks=5, num_blocks_equil=2,
            fname_log=str(tmp_path / "h2_vmc.log"))
    assert not (tmp_path / "h2_vmc.STOP").exists()
    with h5py.File(prefix + ".chk.h5", "r") as f:
        assert len(f['E_blocks']) == 1
