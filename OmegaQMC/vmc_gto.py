import os
import sys
import pathlib
import pickle
from collections.abc import Collection
from datetime import datetime
import warnings

from pyscf import scf, symm
import jax
import jax.numpy as jnp
# from functools import partial
import h5py
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec

from .psi.gto import (
    get_psi_fun, _sanitize_J3_eeI_params, compute_orbital_response,
)
from .psi.cusp import get_cusp_params
from .utils import (parse_molecular_inspheres,
                    Mole_custom,
                    _length_in_au,
                    do_binning_analysis,
                    _make_sharding,
                    stop_file_found)
from .gpu_memory import (MemoryPlan, GiB, allocator_config,
                         compile_with_memory_stats, device_budget_bytes,
                         gpu_devices, physical_gpu, query_gpus,
                         reuse_compiled)
# from .symm.water_rotation_matrix import symmetrize_water_molecule
from .symm.operations import populate_fragment_symmops
from .symm.fragments import (
    build_frag_transform_data,
    build_frag_symmops,
    build_single_frag_combos,
    check_inradius_scale,
    make_apply_single_frag_symmop,
    report_frag_inradii,
    scale_frag_inradii,
)
from .observables.force import (
    vmc_gto_gradients,
    _build_param_response_fns,
    save_gto_gradients,
)
from .symm.point_groups import (auto_symmetrize_molecule,
                                detect_symmetry_quality,
                                charge_inertia_axes,
                                canonicalize_symmetry_axes)
# from .constants import CHEMICAL_ACCURACY
from .constants import MIN_DIST_THRESHOLD
from .grd_store import (DEFAULT_GRD_NUM_GROUPS, check_grd_storage,
                        resolve_restart_inradius_scale,
                        resolve_restart_screen,
                        resolve_restart_storage, set_grd_storage_attrs,
                        set_inradius_attrs, set_pgcs_screen_attrs)

# VMC hyperparameters
TARGET_ACCEPTANCE_RATE = 0.4
STEP_SIZE_ADAPTATION_RATE = 0.05

# Initial basin-thermalization (charge-transfer ergodicity).
# The local Gaussian move cannot carry an electron across the
# low-density gap between well-separated fragments, so without
# this step every walker is stuck in the electron-to-nucleus
# partition it was initialized in.  A single-electron move that
# relocates one electron to a Gaussian blob around a randomly
# chosen nucleus restores ergodicity over charge-transfer
# (ionic / covalent) basins; see ``_VMCDriverGTO`` __init__.
BASIN_RELOC_SIGMA = 1.5          # bohr; nucleus-blob proposal width
N_BASIN_THERMAL_STEPS = 800      # single-electron relocation steps


def _initialize_walkers(rng_key: jax.Array,
                        num_walkers: int,
                        nelec: int,
                        Z_charges: jnp.ndarray,
                        nuc_crds: jnp.ndarray,
                        mol_charge: int) -> jnp.ndarray:
    """Initialize walker positions near nuclear centers.

    Electrons are assigned to atoms by nuclear charge, then
    scattered about their centers with a spread scaled to the
    molecular geometry, following QMCPACK's
    ``InitMolecularSystem``: a uniform ball of radius 40% of the
    shortest internuclear distance for a molecule, or a Gaussian
    of width ``0.5 * sqrt(nelec)`` for a single atom.  The
    distance-scaled spread keeps the starting cloud broad at
    stretched geometries instead of gluing every electron to a
    nucleus, giving the basin thermalization a well-spread
    initial ensemble.
    """
    # Assign electrons to atoms based on atomic number
    idx_cnt = []
    for ia, iz in enumerate(Z_charges):
        idx_cnt.extend([ia] * iz)

    # Adjust for molecular charge
    if mol_charge < 0:
        idx_cnt.extend([0] * abs(mol_charge))
    elif mol_charge > 0:
        idx_cnt = idx_cnt[:-mol_charge]

    idx_cnt = jnp.array(idx_cnt)
    centers = nuc_crds[idx_cnt]

    # Distance-scaled spread about the assigned centers.
    num_nuc = nuc_crds.shape[0]
    key_dir, key_rad = jax.random.split(rng_key)
    if num_nuc > 1:
        # Uniform ball of radius 40% of the shortest bond.
        iu, ju = jnp.triu_indices(num_nuc, k=1)
        bonds = jnp.linalg.norm(nuc_crds[iu] - nuc_crds[ju], axis=-1)
        sep = 0.4 * jnp.min(bonds)
        dirs = jax.random.normal(key_dir, (num_walkers, nelec, 3))
        dirs = dirs / jnp.linalg.norm(dirs, axis=-1, keepdims=True)
        radii = sep * jax.random.uniform(
            key_rad, (num_walkers, nelec, 1)) ** (1.0 / 3.0)
        offsets = dirs * radii
    else:
        # Single atom: Gaussian of width 0.5 * sqrt(nelec).
        sep = 0.5 * jnp.sqrt(float(nelec))
        offsets = sep * jax.random.normal(
            key_dir, (num_walkers, nelec, 3))

    walkers = centers[jnp.newaxis, :, :] + offsets

    return walkers


def _adapt_step_size(step_size: float, acceptance_ratio: float) -> float:
    """Adapt step size based on acceptance ratio."""
    log_step = jnp.log(step_size) + STEP_SIZE_ADAPTATION_RATE * (
        acceptance_ratio - TARGET_ACCEPTANCE_RATE
    )
    return jnp.exp(log_step)


def _load_dm0_pickle(path, mol, basis):
    """Load and validate an SCF initial-guess density matrix from a pickle.

    Returns the density-matrix array if *path* exists and is compatible with
    *mol* / *basis*, otherwise returns ``None`` (caller falls back to the
    default SCF initial guess).  A missing file is silent; a present-but-
    incompatible file warns.

    The pickle may hold either a bare density-matrix ``ndarray`` or a dict of
    the form written by `make_dm0`::

        {"dm": ndarray, "basis": ..., "atoms_string": ..., "units": ..., ...}

    When metadata is present the basis is checked, and the atom ordering is
    checked by parsing the source ``atoms_string`` into element symbols and
    comparing against the target molecule; the density-matrix shape is always
    checked against the number of AOs.
    """
    import numpy as np

    p = pathlib.Path(path)
    if not p.is_file():
        return None  # no pickle -> use default guess, no noise

    try:
        with open(p, "rb") as fh:
            payload = pickle.load(fh)
    except Exception as e:  # noqa: BLE001 - fall back on any read error
        warnings.warn(f"Could not read dm0 pickle {p!s}: {e}; "
                      "using default SCF initial guess.", stacklevel=2)
        return None

    if isinstance(payload, dict):
        dm = payload.get("dm")
        meta_basis = payload.get("basis")
        # Derive the source atom ordering (a tuple of element symbols) from the
        # "atoms_string" geometry stored in the pickle, parsed the same way
        # generate_molecular_orbitals parses its own geometry, so it can be
        # compared against the target molecule (mol.elements).  Falls back to
        # no atom-ordering check if the geometry cannot be parsed (e.g. an
        # .xyz path that is no longer accessible).
        from pyscf import gto
        _src_astr = payload.get("atoms_string")
        try:
            if _src_astr is None:
                meta_atoms = None
            else:
                if isinstance(_src_astr, str) and _src_astr.endswith(".xyz"):
                    _src_astr = gto.mole.fromfile(_src_astr)
                meta_atoms = tuple(gto.mole._std_symbol(a[0])
                                   for a in gto.mole.format_atom(_src_astr))
        except Exception:  # noqa: BLE001 - skip the check if unparseable
            meta_atoms = None
    else:
        dm = payload
        meta_basis = None
        meta_atoms = None

    if dm is None:
        warnings.warn(f"dm0 pickle {p!s} has no density matrix; "
                      "using default SCF initial guess.", stacklevel=2)
        return None

    dm = np.asarray(dm)
    nao = mol.nao_nr()
    if dm.ndim < 2 or dm.shape[-1] != nao or dm.shape[-2] != nao:
        warnings.warn(f"dm0 pickle {p!s} shape {dm.shape} is incompatible "
                      f"with this molecule (nao={nao}); "
                      "using default SCF initial guess.", stacklevel=2)
        return None

    if meta_basis is not None and meta_basis != basis:
        warnings.warn(f"dm0 pickle {p!s} was built for basis "
                      f"{meta_basis!r}, but this run uses {basis!r}; "
                      "using default SCF initial guess.", stacklevel=2)
        return None

    if meta_atoms is not None and tuple(meta_atoms) != tuple(mol.elements):
        warnings.warn(f"dm0 pickle {p!s} atom order {tuple(meta_atoms)} "
                      f"!= molecule {tuple(mol.elements)}; "
                      "using default SCF initial guess.", stacklevel=2)
        return None

    print(f"generate_molecular_orbitals: using SCF initial guess dm0 "
          f"from {p!s}")
    return dm


def generate_molecular_orbitals(astr: str,
                                unit: str = None, units: str = "Bohr",
                                spin: int = 0,
                                basis: str | dict = "aug-cc-pVTZ",
                                postHF: str = None,
                                ignore_hydrogen_mass: bool = False,
                                symmetrization_level: int = 1,
                                scf_options: dict | None = None,
                                dm0_pkl: str | None = "dm0.pkl",
                                ao_splines: bool | dict | None = None):
    """Run a PySCF mean-field calculation and return the result object.

    Wraps PySCF to build a molecule, detect its point-group symmetry,
    run a restricted Hartree-Fock (or post-HF) calculation, and symmetrize
    the resulting molecular orbitals.  The returned object is passed directly
    to :func:`get_vmc_gto_func` and :func:`get_vmcopt_gto_func`.

    Parameters
    ----------
    astr : str
        Atom specification accepted by PySCF: an inline string such as
        ``"H 0 0 0; H 0 0 1.4"`` **or** a path to an ``.xyz`` file.
    unit : str, optional
        Deprecated alias for *units*.  If provided it takes precedence.
    units : str, optional
        Length unit of *astr* coordinates.  Accepts ``"Bohr"`` / ``"au"``
        (default) or ``"angstrom"`` / ``"ang"``.  ``.xyz`` files are always
        in ångströms regardless of this setting.
    spin : int, optional
        Number of unpaired electrons (2S).  Default is 0 (singlet).
    basis : str or dict, optional
        Basis-set name (e.g. ``"aug-cc-pVTZ"``) or an element-keyed dict for
        mixed basis sets.  Default is ``"aug-cc-pVTZ"``.
    postHF : str, optional
        Post-HF method to run on top of the RHF reference, e.g. ``"MP2"``,
        ``"CCSD"``.  If *None* (default) only RHF natural orbitals are used.
    ignore_hydrogen_mass : bool, optional
        Replace hydrogen masses with a small value so that H nuclei do not
        dominate center-of-mass translations.  Default is ``False``.
    symmetrization_level : int, optional
        How aggressively to symmetrize the MOs.  ``0`` = no symmetrization,
        ``1`` = symmetrize degenerate blocks (default), ``2`` = full
        projection onto irreducible representations.
    scf_options : dict, optional
        Extra attributes set on the ``pyscf`` mean-field object before
        ``mf.kernel()`` is called, e.g. ``{"level_shift": 0.3, "damp": 0.5,
        "max_cycle": 200}``.  Useful for stretched-geometry / near-degenerate
        cases where the default RHF SCF iteration oscillates instead of
        converging.  The special key ``"dm0"`` is popped out and passed as
        the initial density matrix to ``mf.kernel(dm0=...)`` (e.g. the
        converged density from a nearby, easier-to-converge geometry).  An
        explicit ``"dm0"`` here takes precedence over *dm0_pkl* below.
    dm0_pkl : str or None, optional
        Path to a pickled SCF initial-guess density matrix.  Defaults to
        ``"dm0.pkl"``, i.e. a file of that name in the current working
        directory.  If the file exists and is compatible with this molecule
        (matching basis, atom ordering, and number of AOs) its density matrix
        is used as ``mf.kernel(dm0=...)``; otherwise the default SCF initial
        guess is used.  Set to ``None`` to disable the lookup entirely.  The
        pickle may be a bare density-matrix array or a metadata dict as
        produced by `make_dm0`.  Ignored if ``scf_options["dm0"]`` is given.
    ao_splines : bool or dict or None, optional
        Opt-in QMCPACK-style AO→quintic-spline radial transform.  When
        truthy, every GTO shell except the cusp-corrected first s-shells
        is evaluated from a log-grid quintic spline of its radial
        function instead of the analytic contracted Gaussian (see
        ``OmegaQMC.psi.gto._build_quintic_radial_spline``).  The value is
        stashed on ``mf.mol.ao_radial_transform`` and consumed later when
        the ``_PsiGTO`` trial is built.  Pass a dict to override the grid
        parameters (``smin``, ``tol``, ``npts``, ``rmax_cap``).  Default
        ``None`` keeps the analytic radial path, so existing runs are
        unchanged.

    Returns
    -------
    mf : pyscf.scf.RHF
        Converged mean-field object with the molecule (``mf.mol``) and MO
        coefficients (``mf.mo_coeff``) attached.  Point-group information is
        stored on ``mf.mol`` via custom attributes set by this function.
    """
    if unit is not None:
        units = unit
        # "unit" (sic) takes precedence

    if astr.endswith(".xyz"):
        if units.upper().startswith("B") or units.upper().startswith("AU"):
            warnings.warn("XYZ input uses Å units by default, "
                          "but the user has specified Bohrs.")

        elif units is None or units == "":
            units = "angstroms"

    # mol = gto.M(atom=astr, basis=basis, unit=units)
    mol = Mole_custom()
    mol.build(atom=astr, basis=basis, unit=units, spin=spin)
    # see pyscf.gto.mole.is_au(unit)

    gpname = "C1"
    if symmetrization_level >= 1:
        # Detect symmetry and get principal axes transformation.
        # ``detect_symm`` centers on the center of nuclear charge (CNC) and
        # returns the point group, that center, and symmetry axes.
        gpname, centroid, axes = symm.geom.detect_symm(mol._atom)

        # Replace pyscf's orientation with a deterministic canonical frame
        # built from the nuclear-charge-weighted inertia about the center
        # of nuclear charge (isotope-independent; matches the Gaussian
        # "Standard orientation" -- see tests/orient-molecule/FINDINGS.md).
        #   * C1: pyscf returns identity axes and a zero centroid (it never
        #     reorients asymmetric molecules), so use the charge-inertia
        #     principal axes ordered by ascending moment.
        #   * Symmetric non-degenerate groups: the charge-inertia
        #     directions coincide with pyscf's symmetry axes, so keep
        #     pyscf's axis assignment (needed by the downstream point-group
        #     operations) but re-sign it deterministically, since pyscf's
        #     signs otherwise depend on the input orientation.
        #   * (Near-)degenerate groups (C3v, Td, C4v, D4h, linear): the
        #     principal axes are ill-defined, so keep pyscf's axes.
        if gpname == 'C1':
            canon = charge_inertia_axes(mol.atom_coords(),
                                        mol.atom_charges())
        else:
            canon = canonicalize_symmetry_axes(mol.atom_coords(),
                                               mol.atom_charges(), axes,
                                               gpname)
        if canon is not None:
            centroid, axes = canon

        # Apply the transformation: center at the CNC and rotate to the
        # canonical axes.  ``shift_atom`` returns Bohr, so convert back to
        # the input units; ``b[2]`` re-attaches each atom's fragment index.
        mol.atom = [[a[0], a[1] / _length_in_au(units), b[2]]
                    for a, b in zip(symm.geom.shift_atom(mol._atom,
                                                         centroid, axes),
                                    mol._atom)]
        mol.build()

    # TODO: 여기를 포함하여 모든 centroid 계산을
    # utils.compute_center_of_mass 호출하는 것으로 일원화 할 것
    if ignore_hydrogen_mass:
        import numpy as np
        Z = mol.atom_charges()
        masses_adjusted = np.where(Z == 1, 0.0, mol.atom_mass_list())
        if masses_adjusted.sum() > 0.0:
            centroid = np.average(mol.atom_coords(), axis=0,
                                  weights=masses_adjusted)
            mol.set_geom_((mol.atom_coords() - centroid) / _length_in_au(units))
            mol.build()
        else:
            warnings.warn(
                "ignore_hydrogen_mass parameter will be disabled "
                "for systems that consist of only hydrogen atoms.",
                stacklevel=2
            )

    # Apply additional symmetrization for improved numerical precision
    if symmetrization_level >= 2:
        if ignore_hydrogen_mass:
            warnings.warn(
                "ignore_hydrogen_mass parameter will be disabled "
                "for symmetrization_level >= 2.",
                stacklevel=2
            )

        # Check if symmetrization is beneficial for this molecule
        try:
            quality = detect_symmetry_quality(mol.atom, gpname)

            if mol.verbose >= 3:
                print("Symmetry quality check - Max deviation: "
                      f"{quality['max_deviation']:.2e}")
                print("Needs symmetrization: "
                      f"{quality['needs_symmetrization']}")

            if quality['needs_symmetrization']:
                # Apply automatic symmetrization
                symmetrized_atoms = auto_symmetrize_molecule(mol.atom, gpname)

                # Apply symmetrization regardless
                mol.atom = symmetrized_atoms
                mol.build()

                if mol.verbose >= 3:
                    print(f"Applied {gpname} symmetrization "
                          "for improved numerical precision")
        except Exception as e:
            if mol.verbose >= 2:
                print(f"Symmetrization skipped due to error: {e}")

    if mol.verbose >= 3:
        print(mol._atom)
        # mol._atom and mol.atom_coords() in au (internal)
        # mol.atom in input units

    mol.ignore_hydrogen_mass = ignore_hydrogen_mass
    mol.symmetrization_level = symmetrization_level
    # Opt-in AO→quintic-spline radial transform decision; read later by
    # _PsiGTO when the trial is built.  None keeps the analytic radial.
    mol.ao_radial_transform = ao_splines
    parse_molecular_inspheres(mol)
    assert hasattr(mol, "map_nuc_frag")
    assert hasattr(mol, "map_frag_ctr") and isinstance(mol.map_frag_ctr, dict)
    assert hasattr(mol, "inradii") and isinstance(mol.inradii, dict)

    populate_fragment_symmops(mol)
    # TODO: later use symmetrization_level option

    mf = scf.UHF(mol) if spin & 1 else scf.RHF(mol)
    dm0 = None
    if scf_options:
        scf_options = dict(scf_options)
        dm0 = scf_options.pop("dm0", None)
        for key, val in scf_options.items():
            setattr(mf, key, val)
    if dm0 is None and dm0_pkl is not None:
        # Look for a pickled initial-guess density matrix (default: a
        # "dm0.pkl" in the current directory).  Used if present and
        # compatible, otherwise the default SCF guess is used.
        dm0 = _load_dm0_pickle(dm0_pkl, mol, basis)
    mf.kernel(dm0=dm0)
    # mf_grad = mf.nuc_grad_method()
    # grad = mf_grad.kernel()

    if postHF is not None:
        if postHF == "CCSD":
            from pyscf import cc
            postmf = cc.CCSD(mf).run()
            # cc_grad = postmf.nuc_grad_method()
            # cc_grad.kernel()
            postmf.mol.groupname = gpname
            return postmf
    else:
        # XXX: hack - merely tag the molecule afterwards
        #      without doing any symmetry-adapted SCF
        mf.mol.groupname = gpname
        return mf


def make_dm0(astr: str,
             unit: str = None, units: str = "Bohr",
             spin: int = 0,
             basis: str | dict = "aug-cc-pVTZ",
             postHF: str = None,
             ignore_hydrogen_mass: bool = False,
             symmetrization_level: int = 1,
             scf_options: dict | None = None,
             dm0_pkl: str | None = None,
             out: str = "dm0_pre.pkl"):
    """Run a mean-field calculation and pickle its density matrix as a reusable
    SCF initial guess.

    Thin wrapper around :func:`generate_molecular_orbitals`: it takes the exact
    same arguments (so the *source* geometry / basis / etc. are specified the
    same way), runs the mean field, and writes the resulting AO-basis 1-RDM to
    *out* (default ``"dm0_pre.pkl"``) together with the metadata that
    :func:`_load_dm0_pickle` validates against.

    The output is deliberately named ``dm0_pre.pkl`` rather than ``dm0.pkl`` so
    it never collides with the file that ``generate_molecular_orbitals`` reads
    back.  Rename it to ``dm0.pkl`` (or whatever path you pass as *dm0_pkl* to
    the next call) to have that call pick it up as its initial guess.

    Typical use: run this on an *easy* geometry (e.g. a shorter bond length)
    that converges cleanly, then feed the pickled density into a hard,
    stretched-geometry run that would otherwise not converge.

    Parameters
    ----------
    astr, unit, units, spin, basis, postHF, ignore_hydrogen_mass,
    symmetrization_level, scf_options :
        Passed straight through to :func:`generate_molecular_orbitals`.
    dm0_pkl : str or None, optional
        Passed through to :func:`generate_molecular_orbitals`, but defaults to
        ``None`` here (rather than ``"dm0.pkl"``) so the source density is
        computed from a pristine SCF guess and is never seeded by a pre-existing
        ``dm0.pkl``.  Set it explicitly to chain guesses on purpose.
    out : str, optional
        Path to write the pickled density matrix to.  Default
        ``"dm0_pre.pkl"``.

    Returns
    -------
    mf : pyscf.scf.RHF or post-HF object
        Whatever :func:`generate_molecular_orbitals` returned (also written to
        *out* as a side effect).
    """
    mf = generate_molecular_orbitals(
        astr, unit=unit, units=units, spin=spin, basis=basis, postHF=postHF,
        ignore_hydrogen_mass=ignore_hydrogen_mass,
        symmetrization_level=symmetrization_level,
        scf_options=scf_options, dm0_pkl=dm0_pkl,
    )

    # generate_molecular_orbitals returns the mean-field object for postHF=None,
    # or a post-HF object (e.g. CCSD) otherwise; in the latter case the
    # underlying SCF object carries the AO-basis density we want for a guess.
    scf_obj = getattr(mf, "_scf", mf)
    if not scf_obj.converged:
        warnings.warn(
            f"Source SCF did not converge; the density written to {out!r} "
            "may be a poor initial guess.", stacklevel=2)

    payload = {
        "dm": scf_obj.make_rdm1(),                   # AO-basis 1-RDM
        "basis": basis,
        "atoms_string": astr,                        # source geometry
        "units": unit if unit is not None else units,
        "spin": spin,
        "source_e_tot": float(scf_obj.e_tot),
    }
    with open(out, "wb") as fh:
        pickle.dump(payload, fh)

    target = dm0_pkl if dm0_pkl else "dm0.pkl"
    print(f"make_dm0: wrote SCF initial-guess density matrix to {out!r} "
          f"(source E={scf_obj.e_tot:.10f} Ha).")
    print(f"make_dm0: rename it to {target!r} to use it as the SCF initial "
          "guess for the next generate_molecular_orbitals call.")
    return mf


# ---------------------------------------------------------------------------
# Module-level helpers (no JAX, called once during get_vmc_gto_func setup)
# ---------------------------------------------------------------------------

def _validate_params_corr(params_corr, mf) -> dict:
    """Validate and clean params_corr in-place; return it."""
    eps = jnp.finfo(jnp.array(mf.mol.atom_coords(unit='Bohr')).dtype).eps
    if params_corr is None:
        return dict()
    kList = []
    for k, v in params_corr.items():
        assert isinstance(k, str)
        if isinstance(v, dict):
            # J1_pade: per-element dict; J2_pade: "like"/"unlike" dict
            for sk in v:
                assert isinstance(sk, str)
            if len(v) == 0:
                kList.append(k)
        else:
            assert isinstance(v, jnp.ndarray)
            if k == "J2_pade" and params_corr[k].shape[0] < 2:
                warnings.warn(f"Correlation parameter set \"{k}\" "
                              "requires 2 elements, "
                              "but the user provided fewer.  Deleting...")
                kList.append(k)
    for k in kList:
        del params_corr[k]

    # Check J2 cusp coefficients
    if "J2_pade" in params_corr:
        j2 = params_corr["J2_pade"]
        if isinstance(j2, dict):
            if "like" in j2 and abs(float(j2["like"][0]) - 0.25) > eps:
                warnings.warn(
                    f"J2_pade['like'][0] = {float(j2['like'][0]):.8f}, "
                    "expected 0.25 (same-spin cusp condition)")
            if "unlike" in j2 and abs(float(j2["unlike"][0]) - 0.5) > eps:
                warnings.warn(
                    f"J2_pade['unlike'][0] = {float(j2['unlike'][0]):.8f}, "
                    "expected 0.5 (opposite-spin cusp condition)")

    # Validate B-spline params
    for bkey in ("J1_bspline", "J2_bspline"):
        if bkey not in params_corr:
            continue
        v = params_corr[bkey]
        if not isinstance(v, dict):
            raise TypeError(
                f"{bkey} must be a dict, got {type(v)}"
            )
        for sk, sv in v.items():
            if not hasattr(sv, 'shape') or sv.shape[0] < 2:
                raise ValueError(
                    f"{bkey}['{sk}'] must have >= 2 "
                    "coefficients"
                )

    # Validate and sanitize J3_eeI params
    if "J3_eeI" in params_corr:
        v = params_corr["J3_eeI"]
        if not isinstance(v, dict):
            raise TypeError(
                "J3_eeI params must be a dict, "
                f"got {type(v)}"
            )
        for sk in v:
            if not (sk.startswith("like+")
                    or sk.startswith("unlike+")):
                raise ValueError(
                    f"J3_eeI sub-key '{sk}' must "
                    "start with 'like+' or 'unlike+'"
                )
        params_corr["J3_eeI"] = (
            _sanitize_J3_eeI_params(v)
        )

    # Warn if both pade + bspline present for same body
    if "J1_pade" in params_corr \
            and "J1_bspline" in params_corr:
        warnings.warn(
            "Both J1_pade and J1_bspline are present; "
            "their contributions will be summed.")
    if "J2_pade" in params_corr \
            and "J2_bspline" in params_corr:
        warnings.warn(
            "Both J2_pade and J2_bspline are present; "
            "their contributions will be summed.")

    return params_corr


def _build_cusp_params(mf, cusp_scheme, num_nuc) -> dict | None:
    """Return cusp params dict for cusp_scheme='Quady2025', else None."""
    if cusp_scheme != "Quady2025":
        return None
    params_cusp = {}
    for i in range(num_nuc):
        atom_symbol = mf.mol.atom_symbol(i)
        if atom_symbol not in params_cusp:
            if isinstance(mf.mol.basis, str):
                p = get_cusp_params(atom_symbol, mf.mol.basis)
            else:
                p = get_cusp_params(atom_symbol, mf.mol.basis[atom_symbol])
            params_cusp[atom_symbol] = p[atom_symbol]
    return params_cusp


def _apply_fragment_op(elec_crds: jnp.ndarray,
                       centroid: jnp.ndarray,
                       Vh: jnp.ndarray,
                       inradius: float,
                       is_planar: bool,
                       op_fn) -> tuple[jnp.ndarray, float]:
    """Generic fragment-level symmetry operation proposal.

    Applies `op_fn` to all electrons within `inradius` of `centroid`
    in the fragment's principal-axis frame. `is_planar` gates the mask.
    Returns (proposed_crds, proposal_ratio=1.0).
    """
    elec_centered = elec_crds - centroid
    elec_rotated = elec_centered @ Vh.T
    elec_operated = op_fn(elec_rotated)
    elec_proposed = elec_operated @ Vh + centroid

    dist_from_centroid = jnp.linalg.norm(elec_centered, axis=-1)
    mask = is_planar & (dist_from_centroid <= inradius)
    proposed_crds = jnp.where(mask[:, None], elec_proposed, elec_crds)
    return proposed_crds, 1.0


# ---------------------------------------------------------------------------
# _VMCDriverGTO: holds all precompiled VMC kernels and runs the simulation
# ---------------------------------------------------------------------------

class _VMCDriverGTO:
    """Holds all precompiled VMC computation kernels
    and runs the simulation."""

    def __init__(self, mf, params_corr, params_cusp, mo_relax,
                 nuc_crds, frag_transform_data, single_frag_combos,
                 frag_symmops, frag_ops_sets, frag_ids,
                 ofname_chkpt, ofname_grd, fname_stop, timestamp_init,
                 gr_scheme='scheme1',
                 force_estimator='simple',
                 force_warp='swct',
                 trial=None,
                 jastrow_config=None,
                 grd_storage='grouped',
                 grd_num_groups=DEFAULT_GRD_NUM_GROUPS,
                 inradius_scale=1.0):
        # --- Store state ---
        self.mf = mf
        self.grd_storage = grd_storage
        self.grd_num_groups = int(grd_num_groups)
        self.params_corr = params_corr
        self.mo_relax = mo_relax
        self.force_estimator = force_estimator
        self.force_warp = force_warp
        self.gr_scheme = gr_scheme
        self.nuc_crds = nuc_crds
        self.single_frag_combos = single_frag_combos
        self.frag_symmops = frag_symmops
        self.frag_ops_sets = frag_ops_sets
        self.frag_ids = frag_ids
        self.ofname_chkpt = ofname_chkpt
        self.ofname_grd = ofname_grd
        self.fname_stop = fname_stop
        self.timestamp_init = timestamp_init

        # Unpack frag_transform_data.  Its in-radii are the Voronoi
        # ones (scale 1); the map uses them times inradius_scale.
        frag_centroids, frag_inradii, frag_Vh, frag_is_planar \
            = frag_transform_data
        self.frag_centroids = frag_centroids
        self.frag_inradii_voronoi = np.asarray(frag_inradii,
                                               dtype=np.float64)
        self.inradius_scale = check_inradius_scale(inradius_scale)
        frag_inradii = jnp.asarray(scale_frag_inradii(
            self.frag_inradii_voronoi, self.inradius_scale))
        self.frag_inradii = frag_inradii
        self.frag_Vh = frag_Vh
        self.frag_is_planar = frag_is_planar

        # Derived scalars
        nelec = mf.mol.tot_electrons()
        self.nelec = nelec
        self.Z_charges = mf.mol.atom_charges()
        self.mol_charge = mf.mol.charge
        num_nuc = mf.mol.natm
        self.num_nuc = num_nuc
        eps = jnp.finfo(nuc_crds.dtype).eps
        i_e, j_e = jnp.triu_indices(nelec, k=1)
        self.i_e = i_e
        self.j_e = j_e

        # Get wavefunction and energy functions
        log_trial_wavefunction, local_energy, mo_fns, C_fns \
            = get_psi_fun(mf, params_cusp=params_cusp,
                          trial=trial,
                          jastrow_config=jastrow_config)
        _, get_psi_mo_partition_vg = mo_fns
        local_energy_ee, local_energy_nn, local_energy_en, local_energy_ke \
            = local_energy
        self.local_energy_ee = local_energy_ee
        self.local_energy_en = local_energy_en
        self.local_energy_ke = local_energy_ke

        # Precompute nuclear-nuclear energy and gradient
        self.enr_nn = local_energy_nn(nuc_crds)
        self.grd_nn = jax.grad(local_energy_nn)(nuc_crds)

        # Orbital response (if enabled): from CPHF, or the orbital
        # and CI response that a multi-determinant trial carries
        if mo_relax:
            log_trial_wavefunction_C, local_energy_ke_C = C_fns
            if trial is None:
                nocc = jnp.count_nonzero(jnp.array(mf.mo_occ) > 0)
                # (natm, 3, nao, nocc)
                mo1s = compute_orbital_response(mf)
                C0 = jnp.array(mf.mo_coeff[:, :nocc])
            else:
                C0 = {'mo': jnp.asarray(trial['mo_coeff']),
                      'ci': jnp.asarray(trial['ci_coeffs'])}
                mo1s = {'mo': jnp.asarray(trial['mo_coeff_resp']),
                        'ci': jnp.asarray(trial['ci_coeffs_resp'])}
                for k, v in C0.items():
                    if mo1s[k].shape != (num_nuc, 3, *v.shape):
                        raise ValueError(
                            f"trial response '{k}' has shape "
                            f"{mo1s[k].shape}, expected "
                            f"{(num_nuc, 3, *v.shape)}")

        # --- Build batched gradient function ---
        _mo_kw = {}
        if mo_relax:
            _mo_kw = dict(
                local_energy_ke_C=local_energy_ke_C,
                log_trial_wavefunction_C=(
                    log_trial_wavefunction_C
                ),
                C0=C0,
                mo1s=mo1s,
                num_nuc=num_nuc,
            )
        self.vmc_gradient_batch = vmc_gto_gradients(
            local_energy_ee,
            local_energy_en,
            local_energy_ke,
            log_trial_wavefunction,
            nuc_crds,
            params_corr,
            get_psi_mo_partition_vg,
            eps,
            gr_scheme,
            mo_relax=mo_relax,
            force_warp=force_warp,
            **_mo_kw,
        )

        # Parameter-response functions (ZVZB2)
        # ref. Assaraf and Caffarel. JCP (2003) Eq 79
        if force_estimator == 'zvzb2':
            pr_batch, n_jp = (
                _build_param_response_fns(
                    log_trial_wavefunction,
                    local_energy_ke,
                    local_energy_en,
                    nuc_crds,
                    params_corr,
                )
            )
            self.param_response_batch = pr_batch
            self.n_jastrow_params = n_jp
        else:
            # ref. Assaraf and Caffarel. JCP (2003) Eq 73
            self.param_response_batch = None
            self.n_jastrow_params = 0

        @jax.jit
        def _log_psi_batch(batch):
            """Evaluate log|ψ| for a batch of walker configurations."""
            return jax.vmap(
                lambda x: log_trial_wavefunction(x, nuc_crds, params_corr)
            )(batch)

        self._log_psi_batch = _log_psi_batch

        enr_nn_val = self.enr_nn

        @jax.jit
        def _local_energy_batch(batch):
            """Total local energy for a batch of walker configurations."""
            ee = jax.vmap(local_energy_ee)(batch)
            en = jax.vmap(local_energy_en,
                          in_axes=(0, None))(batch, nuc_crds)
            ke = jax.vmap(local_energy_ke,
                          in_axes=(0, None, None))(
                batch, nuc_crds, params_corr)
            return ee + en + ke + enr_nn_val

        self._local_energy_batch = _local_energy_batch

        # --- Metropolis moves ---
        def metropolis_move_alle(rng_key: jax.Array,
                                 elec_crds: jnp.ndarray,
                                 step_size: float,
                                 frag_idx: int = -1) \
                -> tuple[jnp.ndarray, float]:
            """Gaussian proposal. Returns (proposed_crds, proposal_ratio).
            `frag_idx` unused (present for lax.switch signature compat)."""
            key_displace, _ = jax.random.split(rng_key)

            proposed_crds = elec_crds \
                + step_size * jax.random.normal(key_displace, elec_crds.shape)

            # Check for singularities (electron-electron and electron-nuclei)
            diffs_ee = proposed_crds[i_e] - proposed_crds[j_e]
            dists_ee = jnp.linalg.norm(diffs_ee, axis=-1)

            diffs_en = proposed_crds[:, None, :] - nuc_crds[None, :, :]
            dists_en = jnp.linalg.norm(diffs_en, axis=-1)

            # Whether this is a valid move
            is_invalid_move = (dists_en.min() < MIN_DIST_THRESHOLD) \
                | (dists_ee.min() < MIN_DIST_THRESHOLD)
            return jax.lax.cond(is_invalid_move,
                                lambda: (proposed_crds, 0.0),
                                lambda: (proposed_crds, 1.0))

        @jax.jit
        def metropolis_move_1w(rng_key: jax.Array,
                               elec_crds: jnp.ndarray,
                               _step_size: float,
                               step_count: int) \
                -> tuple[jnp.ndarray, bool, bool]:
            """Single-walker Metropolis step with per-fragment branching.

            1. Pick a random electron and find its fragment (Voronoi).
            2. Per-fragment alternation:
                 planar    -> deterministic (step_count % 7)
                 non-planar -> random
            3. Eight-way dispatch:
                 0 = Gaussian, 1 = z-reflection, 2 = x-reflection,
                 3 = y-reflection, 4 = C2x rotation, 5 = C2y rotation,
                 6 = C2z rotation, 7 = no-op
            """
            key_elec, key_disp, key_prop, key_accept \
                = jax.random.split(rng_key, 4)

            # # 1. Pick random electron, find its fragment
            # elec_idx = jax.random.randint(key_elec, (), 0, nelec)
            # elec_pos = elec_crds[elec_idx]  # (3,)
            # dists = jnp.linalg.norm(
            #     frag_centroids - elec_pos[None, :], axis=-1)
            # frag_idx = jnp.argmin(dists)
            # is_planar = frag_is_planar[frag_idx]

            # # 2. Per-fragment alternation type
            # displacement_idx = jnp.where(
            #     is_planar,
            #     step_count % 7,
            #     jax.random.randint(key_disp, (), 0, 2))

            # # 3. Eight-way dispatch via _apply_fragment_op
            # switch_idx = jnp.where(
            #     displacement_idx == 0, 0,
            #     jnp.where(~is_planar, 7,         # noop for non-planar
            #               displacement_idx))      # 1-6 for planar

            # proposed_crds, proposal_ratio = jax.lax.switch(
            #     switch_idx,
            #     [metropolis_move_alle,      # 0: Gaussian
            #      ...specific closures using _apply_fragment_op...
            #      metropolis_fragment_noop], # 7: no-op
            #     key_prop, elec_crds, _step_size, frag_idx)

            # 1.-3. XXX: Disable per-fragment displacements for now.
            displacement_idx = 0
            proposed_crds, proposal_ratio \
                = metropolis_move_alle(key_prop, elec_crds, _step_size)

            # 4. Metropolis accept/reject
            log_psi_old = log_trial_wavefunction(elec_crds, nuc_crds,
                                                 params_corr)
            log_psi_new = log_trial_wavefunction(proposed_crds, nuc_crds,
                                                 params_corr)

            accept = jax.random.uniform(key_accept) \
                < jnp.exp(2.0 * (log_psi_new - log_psi_old)) \
                * proposal_ratio
            new_crds = jnp.where(accept, proposed_crds, elec_crds)

            is_gaussian = (displacement_idx == 0)
            return new_crds, accept, is_gaussian

        self.metropolis_move_allw = jax.vmap(metropolis_move_1w,
                                             in_axes=(0, 0, None, None))

        # --- Basin-hopping move for initial thermalization ---
        # Proposes relocating one randomly chosen electron to a
        # Gaussian blob (width BASIN_RELOC_SIGMA) around a randomly
        # chosen nucleus.  Accepted with the exact Metropolis-
        # Hastings probability, including the asymmetric proposal
        # ratio q(old)/q(new) with q(x) proportional to
        # sum_J exp(-|x - R_J|^2 / (2 sigma^2)), so the stationary
        # distribution is exactly |psi|^2.  Unlike the local move it
        # can teleport an electron between far-apart nuclei, which is
        # required to populate charge-transfer (ionic) basins at
        # large fragment separations.  Used only to thermalize the
        # initial ensemble; the production move set is unchanged.
        _sigma = BASIN_RELOC_SIGMA
        _inv2s2 = 1.0 / (2.0 * _sigma * _sigma)

        def _basin_log_q(x):
            d2 = ((x[jnp.newaxis, :] - nuc_crds) ** 2).sum(-1)
            return jax.scipy.special.logsumexp(-d2 * _inv2s2)

        @jax.jit
        def basin_move_1w(rng_key, elec_crds):
            key_e, key_j, key_pos, key_acc = jax.random.split(rng_key, 4)
            k = jax.random.randint(key_e, (), 0, nelec)
            j = jax.random.randint(key_j, (), 0, num_nuc)
            rk_new = nuc_crds[j] \
                + _sigma * jax.random.normal(key_pos, (3,))
            proposed_crds = elec_crds.at[k].set(rk_new)

            # Reject proposals that hit an electron-nucleus or
            # electron-electron singularity.
            diffs_ee = proposed_crds[i_e] - proposed_crds[j_e]
            dists_ee = jnp.linalg.norm(diffs_ee, axis=-1)
            diffs_en = proposed_crds[:, None, :] - nuc_crds[None, :, :]
            dists_en = jnp.linalg.norm(diffs_en, axis=-1)
            is_invalid = (dists_en.min() < MIN_DIST_THRESHOLD) \
                | (dists_ee.min() < MIN_DIST_THRESHOLD)

            log_qratio = _basin_log_q(elec_crds[k]) \
                - _basin_log_q(rk_new)
            log_psi_old = log_trial_wavefunction(elec_crds, nuc_crds,
                                                 params_corr)
            log_psi_new = log_trial_wavefunction(proposed_crds, nuc_crds,
                                                 params_corr)
            log_alpha = 2.0 * (log_psi_new - log_psi_old) + log_qratio
            accept = (jnp.log(jax.random.uniform(key_acc)) < log_alpha) \
                & (~is_invalid)
            new_crds = jnp.where(accept, proposed_crds, elec_crds)
            return new_crds, accept

        self.basin_move_allw = jax.vmap(basin_move_1w, in_axes=(0, 0))

        # --- Per-fragment symmetry operation for gradient batches ---
        self._apply_single_frag_symmop = (
            make_apply_single_frag_symmop(
                frag_centroids, frag_Vh, frag_inradii,
            )
        )

    def _make_basin_step(self, num_walkers, walker_keys_sharding):
        """Jitted basin-relocation step over all walkers (scan body)."""
        basin_move_allw = self.basin_move_allw

        @jax.jit
        def basin_step(state, _):
            rng_key, walkers = state
            rng_key, key = jax.random.split(rng_key)
            walker_keys = jax.random.split(key, num_walkers)
            if walker_keys_sharding is not None:
                walker_keys = jax.lax.with_sharding_constraint(
                    walker_keys, walker_keys_sharding)
            walkers, accepted = basin_move_allw(walker_keys, walkers)
            return (rng_key, walkers), accepted.mean()

        return basin_step

    def _make_production_step(self, num_walkers, walker_keys_sharding,
                              num_steps_decorr):
        """Jitted production step (scan body): moves + local energies."""
        metropolis_move_allw = self.metropolis_move_allw
        local_energy_ee = self.local_energy_ee
        local_energy_en = self.local_energy_en
        local_energy_ke = self.local_energy_ke
        nuc_crds = self.nuc_crds
        params_corr = self.params_corr

        @jax.jit
        def production_step(state, step_number):
            rng_key, walkers, step_size = state

            # Acceptance over all the moves, not just the last one.
            acc_sum = 0.0
            for d in range(num_steps_decorr):
                rng_key, key_displace = jax.random.split(rng_key)
                walker_keys = jax.random.split(key_displace, num_walkers)
                if walker_keys_sharding is not None:
                    walker_keys = jax.lax.with_sharding_constraint(
                        walker_keys, walker_keys_sharding)
                step_count = step_number * num_steps_decorr + d
                new_walkers, accepted, _is_gaussian \
                    = metropolis_move_allw(walker_keys, walkers, step_size,
                                           step_count)
                walkers = new_walkers
                acc_sum = acc_sum + accepted.mean()

            ratio = acc_sum / num_steps_decorr
            # new_step_size = step_size * (0.5 + ratio)

            # calculate energy
            # energies = jax.vmap(total_local_energy_fn)(new_walkers)
            enr_ee = jax.vmap(local_energy_ee)(new_walkers)
            enr_en = jax.vmap(local_energy_en,
                              in_axes=(0, None))(new_walkers,
                                                 nuc_crds)
            enr_ke = jax.vmap(local_energy_ke,
                              in_axes=(0, None, None))(new_walkers,
                                                       nuc_crds,
                                                       params_corr)

            return (rng_key, walkers, step_size), \
                (ratio, enr_ee, enr_en, enr_ke, new_walkers)
        # walkers.shape == (num_walkers, nelec, 3)
        # ratios.shape == (num_steps_per_block,)
        # energies.shape == (num_steps_per_block, num_walkers)

        return production_step

    def _thermalize_basins(self, rng_key, walkers, num_walkers,
                           walker_keys_sharding, n_steps, basin_step=None):
        """Thermalize charge-transfer basins of the initial ensemble.

        Runs ``n_steps`` single-electron relocation moves (see
        ``basin_move_allw``) so the walker ensemble populates the
        electron-to-nucleus partitions in proportion to |psi|^2.
        The local production move cannot do this across well-
        separated fragments, so this is what makes the dissociation
        limit (e.g. ionic configurations of a stretched bond) get
        sampled at all.  Returns ``(rng_key, walkers, mean_accept)``.
        """
        if basin_step is None:
            basin_step = self._make_basin_step(num_walkers,
                                               walker_keys_sharding)
        (rng_key, walkers), accepts = jax.lax.scan(
            basin_step, (rng_key, walkers), None, length=n_steps)
        return rng_key, walkers, accepts.mean()

    def _plan_gpu_memory(self, *, check, rng_key, walkers,
                         walkers_sharding, num_walkers,
                         num_steps_per_block, step_size, basin_step,
                         equilibration_step, production_step,
                         compute_gradients, batch_size):
        """Check that the run fits in device memory before sampling.

        Compiles every kernel the run executes at its real per-device
        shape and sharding, reads the XLA scratch-buffer sizes, adds
        the long-lived device arrays, and compares the estimated peak
        with the allocator budget (see :mod:`OmegaQMC.gpu_memory`).
        Force kernels that do not fit get a smaller gradient batch;
        if the walker kernels do not fit, the run stops
        (``check='error'``) or warns (``'warn'``) with the estimated
        walker capacity.

        Returns ``(batch_size, grad_kernels)``: the possibly reduced
        gradient batch size and the gradient-phase kernels, with
        full-size batches dispatched to the executables compiled here
        so the (slow) force-kernel compilation is not repeated.
        """
        grad_kernels = {
            'vmc_gradient_batch': self.vmc_gradient_batch,
            'param_response_batch': self.param_response_batch,
            'log_psi_batch': self._log_psi_batch,
            'local_energy_batch': self._local_energy_batch,
        }
        devices = gpu_devices()
        if check == 'off' or not devices:
            return batch_size, grad_kernels
        gpus = query_gpus()
        phys = [physical_gpu(d, gpus) for d in devices]
        if any(g is None for g in phys):
            print("ℹ️\tGPU memory check skipped: cannot map JAX devices "
                  "to nvidia-smi GPUs")
            return batch_size, grad_kernels

        config = allocator_config()
        budget = min(device_budget_bytes(g, config) for g in phys)
        n_dev = len(devices)
        n_loc = num_walkers // n_dev
        nelec, num_nuc = self.nelec, self.num_nuc
        itemsize = walkers.dtype.itemsize
        conf_bytes = nelec * 3 * itemsize
        time_start = datetime.now()
        print(f"ℹ️\tGPU memory check: compiling kernels at run shapes "
              f"(GPU {', '.join(str(g.index) for g in phys)}) ...",
              flush=True)

        # Walker-phase kernels (scan bodies), sharded like the run.
        step_idx = jnp.arange(1)[0]
        state = (rng_key, walkers,
                 jnp.asarray(step_size, dtype=walkers.dtype))
        walker_stats = []
        for name, fn, args in (
                ("basin step", basin_step, ((rng_key, walkers), None)),
                ("equilibration step", equilibration_step,
                 (state, step_idx)),
                ("production step", production_step, (state, step_idx))):
            if fn is None:
                continue
            _, stats = compile_with_memory_stats(fn, *args)
            if stats is None:
                print("ℹ️\tGPU memory check unavailable: XLA memory "
                      "analysis failed")
                return batch_size, grad_kernels
            walker_stats.append((name, stats))

        # Gradient-phase kernels at batch b; inputs are replicated
        # across devices (see the production loop), so each device
        # holds the full batch.
        def compile_batch(b):
            probe = jnp.zeros((b, nelec, 3), dtype=walkers.dtype)
            if walkers_sharding is not None:
                probe = jax.device_put(
                    probe, NamedSharding(walkers_sharding.mesh,
                                         PartitionSpec()))
            out = {}
            for name, fn in grad_kernels.items():
                if fn is None:
                    continue
                compiled, stats = compile_with_memory_stats(fn, probe)
                if stats is None:
                    return None, probe
                out[name] = (compiled, stats)
            return out, probe

        def build(batch_stats, b):
            plan = MemoryPlan(config, budget)
            for name, stats in walker_stats:
                plan.add_kernel(f"{name} ({n_loc} walkers)", stats,
                                'walkers')
            plan.add_persistent("walkers (current + proposed)",
                                2 * n_loc * conf_bytes, 'walkers')
            # Scan outputs of the running and the previous block.
            plan.add_persistent(
                "production samples (2 blocks)",
                2 * num_steps_per_block * n_loc
                * (conf_bytes + 3 * itemsize), 'walkers')
            if batch_stats is not None:
                for name, (_, stats) in batch_stats.items():
                    plan.add_kernel(f"{name} (batch {b})", stats, 'batch')
                n_samples = num_steps_per_block * num_walkers
                plan.add_persistent(
                    "gradient inputs",
                    n_samples * conf_bytes * (2 if n_dev > 1 else 1),
                    'walkers')
                vec = num_nuc * 3 * itemsize
                per_sample = 3 * vec + len(self.single_frag_combos) \
                    * (3 * vec + 2 * itemsize)
                if self.param_response_batch is not None:
                    per_sample += 2 * self.n_jastrow_params * itemsize \
                        + 2 * vec
                # Per-batch lists plus their stacked copies.
                plan.add_persistent("gradient accumulators",
                                    2 * n_samples * per_sample, 'walkers')
            return plan

        b = batch_size
        batch_stats, probe = None, None
        if compute_gradients:
            for _ in range(4):
                batch_stats, probe = compile_batch(b)
                if batch_stats is None:
                    print("ℹ️\tGPU memory check unavailable: XLA memory "
                          "analysis failed")
                    return batch_size, grad_kernels
                plan = build(batch_stats, b)
                if plan.fits():
                    break
                # Temps are ~linear in b at large b; re-verify anyway.
                b_new = min(b - 1, int(b * plan.max_scale('batch', hi=1.0)))
                if b_new < 1:
                    break
                print(f"ℹ️\tGradient batch {b} does not fit; "
                      f"trying {b_new}", flush=True)
                b = b_new
        else:
            plan = build(None, b)

        elapsed = (datetime.now() - time_start).total_seconds()
        print(plan.report(f"GPU memory plan per device ({elapsed:.0f} s):"))
        capacity = int(n_loc * plan.max_scale('walkers')) * n_dev
        batch_txt = f"; gradient batch {b}" if compute_gradients else ""
        print(f"ℹ️\tEst. GPU capacity: {capacity} walkers "
              f"(user requested {num_walkers}{batch_txt})")
        if b != batch_size:
            print(f"ℹ️\tGradient batch size lowered from {batch_size} "
                  f"to {b} to fit device memory")

        if not plan.fits():
            msg = (f"Estimated peak device memory "
                   f"{plan.peak_bytes() / GiB:.1f} GiB exceeds the usable "
                   f"{plan.usable_bytes / GiB:.1f} GiB per device "
                   f"({config.description}).")
            if capacity > 0:
                msg += f" Reduce num_walkers to at most {capacity}."
            elif compute_gradients:
                msg += (f" The force kernels do not fit even at "
                        f"gradient batch {b}.")
            else:
                msg += " Not even one walker per device fits."
            if config.mode == 'growth':
                msg += (" Alternatively use the preallocated pool (unset "
                        "XLA_PYTHON_CLIENT_PREALLOCATE, set "
                        "XLA_PYTHON_CLIENT_MEM_FRACTION, e.g. 0.9), whose "
                        "freed blocks can be reused by larger buffers.")
            msg += " Pass gpu_memory_check='warn' to run anyway."
            if check == 'error':
                raise RuntimeError(msg)
            warnings.warn(msg)

        if batch_stats is not None:
            for name, (compiled, _) in batch_stats.items():
                grad_kernels[name] = reuse_compiled(
                    grad_kernels[name], compiled, probe)
        return b, grad_kernels

    def __call__(self, rng_key: int | jnp.ndarray,
                 num_walkers: int = 1000,
                 num_steps_per_block: int = 100, num_steps_decorr: int = 1,
                 num_blocks: int = 1000, num_blocks_equil: int = 100,
                 mc_timestep: float = 0.1,
                 fname_log: str = None,
                 mode_restart: bool = False,
                 num_steps_basin: int = N_BASIN_THERMAL_STEPS,
                 compute_gradients: bool = False,
                 gpu_memory_check: str = 'error') -> None:
        """Execute a VMC run and write results to HDF5 checkpoint files.

        Runs Metropolis-Hastings Monte Carlo sampling of the trial wave
        function, accumulating the local energy (and optionally nuclear-force
        gradients) block by block.  Results are written to ``<prefix>.chk.h5``
        (energies / walker snapshots) and, when *compute_gradients* is
        ``True``, ``<prefix>.grd.h5`` (gradient data).

        Creating a file ``<prefix>.STOP`` stops the run cleanly at the
        end of the current production block; the results so far are
        written as usual and the file is removed.

        Parameters
        ----------
        rng_key : int or jnp.ndarray
            JAX PRNG key used to initialise the walkers and Monte Carlo moves.
            Pass an integer to use ``jax.random.key(rng_key)``.
        num_walkers : int, optional
            Number of independent electron-position walkers.  Default 1000.
        num_steps_per_block : int, optional
            Monte Carlo steps between successive energy measurements.
            Default 100.
        num_steps_decorr : int, optional
            Additional decorrelation steps taken *within* each block.
            Default 1.
        num_blocks : int, optional
            Total number of measurement blocks (including equilibration).
            Default 1000.
        num_blocks_equil : int, optional
            Number of leading blocks discarded as equilibration.  Default 100.
        mc_timestep : float, optional
            Gaussian proposal width for Metropolis moves (in Bohr).
            Adjusted adaptively to reach ~40 % acceptance.  Default 0.1.
        fname_log : str, optional
            Path for the plain-text log file.  Defaults to
            ``<prefix>.log`` when *None*.
        mode_restart : bool, optional
            If ``True``, attempt to resume from an existing checkpoint file
            and continue accumulating blocks.  The log *fname_log* is
            then appended to, not overwritten, and gets the column
            header only if it is new or empty.  Default ``False``.
        num_steps_basin : int, optional
            Number of single-electron relocation moves used to thermalize
            charge-transfer basins before equilibration.  Required for an
            unbiased energy when fragments are well separated (e.g. a
            stretched bond); harmless otherwise.  Set to ``0`` to disable.
            Default :data:`N_BASIN_THERMAL_STEPS`.
        compute_gradients : bool, optional
            If ``True``, accumulate and save nuclear-force gradient data
            needed by :func:`~OmegaQMC.observables.force.postproc_h5_pgcs`.
            Default ``False``.
        gpu_memory_check : {'error', 'warn', 'off'}, optional
            Before sampling, compile the run's kernels at their real
            shapes, estimate peak device memory from XLA's buffer
            assignment and the allocator settings, and lower the
            gradient batch size if needed.  ``'error'`` stops a run
            that is estimated not to fit, ``'warn'`` only warns,
            ``'off'`` skips the check.  Ignored on CPU.
            Default ``'error'``.

        Returns
        -------
        None
            All output is written to disk.  Use
            :func:`~OmegaQMC.observables.force.postproc_h5_pgcs` to
            post-process the gradient file.
        """
        # tolerance_enr_std_per_elec=CHEMICAL_ACCURACY,
        mf = self.mf
        nuc_crds = self.nuc_crds
        nelec = self.nelec
        Z_charges = self.Z_charges
        mol_charge = self.mol_charge
        num_nuc = self.num_nuc
        enr_nn = self.enr_nn
        grd_nn = self.grd_nn
        metropolis_move_allw = self.metropolis_move_allw
        ofname_chkpt = self.ofname_chkpt
        ofname_grd = self.ofname_grd
        timestamp_init = self.timestamp_init

        if gpu_memory_check not in ('error', 'warn', 'off'):
            raise ValueError("gpu_memory_check must be 'error', 'warn' "
                             f"or 'off', got {gpu_memory_check!r}")

        if isinstance(rng_key, int):
            rng_key = jax.random.key(rng_key)

        # Initialize electron positions more efficiently
        rng_key, init_key = jax.random.split(rng_key)
        walkers = _initialize_walkers(init_key,
                                      num_walkers, nelec,
                                      Z_charges, nuc_crds, mol_charge)
        walkers_sharding, walker_keys_sharding = _make_sharding(num_walkers)
        if walkers_sharding is not None:
            walkers = jax.device_put(walkers, walkers_sharding)

        mc_stepsize = (3 * mc_timestep)**0.5

        # Equilibration phase
        @jax.jit
        def equilibration_step(state, step_idx):
            rng_key, walkers, step_size = state
            rng_key, key = jax.random.split(rng_key)
            walker_keys = jax.random.split(key, num_walkers)
            if walker_keys_sharding is not None:
                walker_keys = jax.lax.with_sharding_constraint(
                    walker_keys, walker_keys_sharding)
            new_walkers, accepted, is_gaussian \
                = metropolis_move_allw(walker_keys, walkers, step_size,
                                       step_idx)

            # Only use Gaussian acceptance for step size adaptation
            n_gauss = jnp.sum(is_gaussian)
            gauss_accept_sum = jnp.where(is_gaussian, accepted, 0.0).sum()
            gauss_ratio = jnp.where(n_gauss > 0, gauss_accept_sum / n_gauss,
                                    TARGET_ACCEPTANCE_RATE)
            new_step_size = _adapt_step_size(step_size, gauss_ratio)

            return (rng_key, new_walkers, new_step_size), gauss_ratio
        # walkers.shape == (num_walkers, nelec, 3)

        # Production phase
        production_step = self._make_production_step(
            num_walkers, walker_keys_sharding, num_steps_decorr)

        do_basin = not mode_restart and num_steps_basin > 0
        basin_step = (self._make_basin_step(num_walkers,
                                            walker_keys_sharding)
                      if do_basin else None)

        # TEST: the cap on the gradient batch can be set
        # with the environment variable OMEGAQMC_GRAD_BATCH_CAP (default 1000);
        # the memory planner below still lowers the batch if it does not fit.
        grad_batch_cap = int(os.environ.get("OMEGAQMC_GRAD_BATCH_CAP", "1000"))
        base_batch_size = max(500, grad_batch_cap)
        memory_factor = max(1, nelec * num_nuc // 1000)
        batch_size = min(grad_batch_cap, base_batch_size // memory_factor)

        # Pre-flight device-memory check at the real kernel shapes.
        # May lower batch_size; returns the gradient-phase kernels
        # bound to the executables it compiled.
        batch_size, grad_kernels = self._plan_gpu_memory(
            check=gpu_memory_check, rng_key=rng_key, walkers=walkers,
            walkers_sharding=walkers_sharding, num_walkers=num_walkers,
            num_steps_per_block=num_steps_per_block,
            step_size=mc_stepsize, basin_step=basin_step,
            equilibration_step=(None if mode_restart
                                else equilibration_step),
            production_step=production_step,
            compute_gradients=compute_gradients, batch_size=batch_size)
        num_batches = (num_steps_per_block * num_walkers + batch_size - 1) \
            // batch_size

        # Thermalize charge-transfer basins before equilibration so
        # the initial ensemble populates electron-to-nucleus
        # partitions per |psi|^2.  The local move alone cannot reach
        # ionic configurations across well-separated fragments, which
        # otherwise biases the energy below the trial-wavefunction
        # value at large bond lengths.  Skipped on restart (the
        # restored walkers are already thermalized).
        if do_basin:
            rng_key, basin_key = jax.random.split(rng_key)
            basin_key, walkers, basin_accept = self._thermalize_basins(
                basin_key, walkers, num_walkers, walker_keys_sharding,
                num_steps_basin, basin_step=basin_step)
            print(f"ℹ️\tBasin thermalization: {num_steps_basin} "
                  f"relocation steps, acceptance {basin_accept:.2f}")

        if mode_restart:
            with h5py.File(ofname_chkpt, 'r') as f:
                # Load metadata
                block_cnt_start = int(f['block_count'][()]) + 1
                mc_stepsize = f['mc_stepsize'][()]
                mc_timestep = mc_stepsize * mc_stepsize / 3
                rng_key = jax.random.wrap_key_data(
                    jnp.array(f['rng_key'][:],
                              dtype=jnp.uint32))
                # The saved key is the one the previous segment ended
                # with; splitting it moves the stream on.
                rng_key, init_key = jax.random.split(rng_key)
                walkers = jnp.array(f['walkers'][:])
                if walkers_sharding is not None:
                    walkers = jax.device_put(walkers, walkers_sharding)
                E_b = list(f['E_blocks'][:])
                E_cs_b = list(f['E_cs_blocks'][:]) \
                    if 'E_cs_blocks' in f else []
                print("Restarting ...")

            # for _ in range(num_blocks_equil):
            #     initial_state = (rng_key, walkers, mc_stepsize)
            #     final_state, ratios = jax.lax.scan(equilibration_step,
            #                                        initial_state,
            #                                        jnp.arange(num_steps_per_block))
            #     rng_key, walkers, mc_stepsize = final_state
        else:
            for _ in range(num_blocks_equil):
                initial_state = (rng_key, walkers, mc_stepsize)
                final_state, ratios \
                    = jax.lax.scan(equilibration_step,
                                   initial_state,
                                   jnp.arange(num_steps_per_block))
                rng_key, walkers, mc_stepsize = final_state
            block_cnt_start = 1
            mc_timestep = mc_stepsize * mc_stepsize / 3
            E_b = []
            E_cs_b = []    # CS-averaged block energies
            # std_E_b = []

        if not mode_restart:
            ratio = ratios[-1]
            print(f"ℹ️\tEquilibration acceptance rate: "
                  f"{ratio:.2f}")
        print(f"ℹ️\tAdjusted step size: {mc_stepsize:.4f} bohr "
              f"~ {mc_timestep:.4f} Ha⁻¹ in Brownian time")

        # On restart the log is appended to, so the block lines of the
        # earlier runs are kept; the column header is written only to
        # a new or empty log.
        write_header = True
        if fname_log is None \
                or (isinstance(fname_log, str) and fname_log == ""):
            fout = sys.stdout
        elif mode_restart:
            p_log = pathlib.Path(fname_log)
            write_header = not (p_log.exists()
                                and p_log.stat().st_size > 0)
            fout = open(fname_log, 'a', 1)
        else:
            fout = open(fname_log, 'w', 1)

        # could turn this into a one-liner if requirement becomes Python 3.8+
        p = pathlib.Path(ofname_chkpt)
        if p.exists():
            p.unlink()
        with h5py.File(ofname_chkpt, 'a') as f:
            f.create_dataset("version", data="0.1.0")
            # TODO: take version info from pyproject.toml using tomli/tomllib

            g = f.create_group("timestamps")
            g.create_dataset("start",
                             data=str(timestamp_init))

            g = f.create_group("system")
            asym = [mf.mol.atom_symbol(i) for i in range(num_nuc)]
            g.create_dataset("atom_symbols", data=" ".join(asym))
            g.create_dataset("atom_coords", data=mf.mol.atom_coords())
            aobs = [mf.mol.basis] * num_nuc \
                if isinstance(mf.mol.basis, str) \
                else [mf.mol.basis[asym[i]] for i in range(num_nuc)]
            # TODO: add pseudopotentials ~"atom_pp" here as needed
            g.create_dataset("ao_basis", data=" ".join(aobs))
            # atom_coords above is mf.mol.atom_coords(), always Bohr;
            # mf.mol.unit describes the *input* geometry.
            g.create_dataset("units", data="BOHR")

        # Layout of the gradient file; a restart keeps the file's.
        grd_storage, grd_num_groups = (
            self.grd_storage, self.grd_num_groups)
        if compute_gradients and mode_restart:
            grd_storage, grd_num_groups = resolve_restart_storage(
                ofname_grd, grd_storage, grd_num_groups)
            # a file from before the zero-weight screen: record where
            # the screened blocks start (warns)
            resolve_restart_screen(ofname_grd, block_cnt_start)
        # In-spheres of the PGCS map; a restart keeps the file's.
        inradius_scale = self.inradius_scale
        frag_inradii = self.frag_inradii
        apply_single_frag_symmop = self._apply_single_frag_symmop
        if compute_gradients and mode_restart:
            inradius_scale = resolve_restart_inradius_scale(
                ofname_grd, inradius_scale)
            if inradius_scale != self.inradius_scale:
                frag_inradii = jnp.asarray(scale_frag_inradii(
                    self.frag_inradii_voronoi, inradius_scale))
                apply_single_frag_symmop = make_apply_single_frag_symmop(
                    self.frag_centroids, self.frag_Vh, frag_inradii)
                report_frag_inradii(
                    self.frag_ids, self.frag_centroids, frag_inradii,
                    inradius_scale, self.nuc_crds,
                    getattr(mf.mol, 'map_nuc_frag', None))
        if compute_gradients and not mode_restart:
            p = pathlib.Path(ofname_grd)
            if p.exists():
                p.unlink()
            with h5py.File(ofname_grd, 'a') as f:
                f.attrs['force_warp'] = self.force_warp
                f.attrs['warp_weights'] = (
                    'distance' if 'scheme2' in self.gr_scheme
                    else 'mo_density'
                )
                # Whether the forces include the CPHF orbital
                # response; postproc_h5_pgcs reads it for the
                # torque diagnostic.
                f.attrs['mo_relax'] = bool(self.mo_relax)
                set_grd_storage_attrs(f, grd_storage, grd_num_groups)
                set_inradius_attrs(f, inradius_scale, self.frag_ids,
                                   frag_inradii)
                set_pgcs_screen_attrs(f)
                f.create_dataset('grd_nn', data=grd_nn)
                g = f.create_group("system")
                asym = [mf.mol.atom_symbol(i) for i in range(num_nuc)]
                g.create_dataset("atom_symbols", data=" ".join(asym))
                g.create_dataset("atom_coords", data=mf.mol.atom_coords())
                # atom_coords above is always Bohr (see above).
                g.create_dataset("units", data="BOHR")
                g.create_dataset("atom_fragment_map",
                                 data=mf.mol.map_nuc_frag)

        # mark_samples = ((jnp.arange(num_steps_per_block)+1) == 0)
        print("ℹ️\tAdjusted batch size, number of batches: "
              f"{batch_size}, {num_batches}")
        if write_header:
            print("# block_cnt        E_loc_mean      E_loc_std"
                  "       eePotential     enPotential     Kinetic"
                  "          weight_block        Δt_block"
                  " acc_ratio", file=fout)

        timestamp_prev = datetime.now()
        # Main sampling phase with pre-allocated arrays
        for block_cnt in range(block_cnt_start,
                               block_cnt_start+num_blocks):
            initial_state = (rng_key, walkers, mc_stepsize)
            final_state, result \
                = jax.lax.scan(production_step,
                               initial_state,
                               jnp.arange(num_steps_per_block))

            rng_key, walkers, _ = final_state
            ratios, enr_ee_sw, enr_en_sw, enr_ke_sw, sampled_walkers = result
            E_loc_sw = enr_ee_sw + enr_en_sw + enr_ke_sw + enr_nn
            # sampled_walkers.shape
            #   == (num_steps_per_block, num_walkers, nelec, 3)
            # E_loc_sw.shape == (num_steps_per_block, num_walkers)

            # mean over walkers
            enr_ee_s = enr_ee_sw.mean(axis=1)
            enr_en_s = enr_en_sw.mean(axis=1)
            enr_ke_s = enr_ke_sw.mean(axis=1)
            E_loc_s = enr_ee_s + enr_en_s + enr_ke_s + enr_nn

            # mean over steps in block
            enr_ee = enr_ee_s.mean()
            enr_en = enr_en_s.mean()
            enr_ke = enr_ke_s.mean()

            E_mean = E_loc_s.mean()             # mean over steps
            std_E_s = E_loc_s.std()             # std over steps

            E_b.append(E_mean)              # append to block data
            # std_E_b.append(std_E_s)

            timestamp_curr = datetime.now()
            tdelta_block = (timestamp_curr - timestamp_prev).total_seconds()
            # Every sample carries unit weight, so the effective
            # number of samples is the number of local energies.
            weight_block = float(E_loc_sw.size)
            print(f"{block_cnt:>8d}{E_mean:>24.8e}{std_E_s:>16.8e}"
                  f"{enr_ee:>16.8e}{enr_en:>16.8e}{enr_ke:>16.8e}"
                  f"{weight_block:>16.8e}"
                  f"{tdelta_block:>16.6f}"
                  f"{float(ratios.mean()):>10.4f}", file=fout)

            if compute_gradients:
                if walkers_sharding is not None:
                    sampled_walkers = jax.device_put(
                        sampled_walkers,
                        NamedSharding(walkers_sharding.mesh,
                                      PartitionSpec(None, None, None, None)))
                combo_E = save_gto_gradients(
                    block_cnt,
                    sampled_walkers.reshape(-1, nelec, 3),
                    E_loc_sw,
                    batch_size, num_batches,
                    self.single_frag_combos,
                    self.ofname_grd,
                    grad_kernels['vmc_gradient_batch'],
                    grad_kernels['log_psi_batch'],
                    grad_kernels['local_energy_batch'],
                    apply_single_frag_symmop,
                    param_response_batch=(
                        grad_kernels['param_response_batch']
                    ),
                    grd_storage=grd_storage,
                    grd_num_groups=grd_num_groups,
                )
                if combo_E:
                    # a state with no weight in the block (all its
                    # samples screened) has a nan block energy
                    all_E = [float(E_mean)] + [
                        x for x in combo_E.values() if np.isfinite(x)]
                    E_cs_b.append(sum(all_E) / len(all_E))

            # if std_E_s < tolerance_enr_std_per_elec * nelec:
            #     break

            timestamp_prev = timestamp_curr

            # Soft stop: <prefix>.STOP ends the run after this block.
            if (stop_file_found(self.fname_stop)
                    and block_cnt < block_cnt_start + num_blocks - 1):
                print(f"ℹ️\tFound {self.fname_stop}: stopping after "
                      f"block {block_cnt}")
                break

        if not (fname_log is None
                or (isinstance(fname_log, str) and fname_log == "")):
            fout.close()

        timestamp_fin = datetime.now()
        print("End time: {}\t({:.6f} seconds total)"
              .format(timestamp_fin,
                      (timestamp_fin-timestamp_init).total_seconds()))

        E_blocks = jnp.array(E_b)
        e_mean, e_serr, _, e_kappa = do_binning_analysis(E_blocks)
        e_neff = E_blocks.shape[0] / e_kappa
        print(f"ℹ️\tVMC energy: {e_mean:.8f} ± {e_serr:.8f} Ha"
              f" (N_eff = {e_neff:.1f})")

        if compute_gradients and E_cs_b:
            E_cs_blocks = jnp.array(E_cs_b)
            ecs_mean, ecs_serr, _, ecs_kappa \
                = do_binning_analysis(E_cs_blocks)
            ecs_neff = E_cs_blocks.shape[0] / ecs_kappa
            print(f"ℹ️\tCS-averaged VMC energy: {ecs_mean:.8f} "
                  f"± {ecs_serr:.8f} Ha (N_eff = {ecs_neff:.1f})")

        with h5py.File(ofname_chkpt, 'a') as f:
            f.create_dataset('E_blocks', data=E_b)
            if E_cs_b:
                f.create_dataset('E_cs_blocks', data=E_cs_b)
            # The key after the last block, so that a restart continues
            # the random stream instead of replaying this segment's.
            f.create_dataset('rng_key',
                             data=jax.random.key_data(rng_key))
            f.create_dataset('block_count', data=block_cnt,
                             dtype=jnp.int32)
            f.create_dataset('mc_stepsize',
                             data=float(mc_stepsize))
            f.create_dataset('walkers', data=sampled_walkers[-1, :, :, :])
            f["timestamps"].create_dataset("end", data=str(timestamp_fin))
            set_inradius_attrs(f["system"], inradius_scale, self.frag_ids,
                               frag_inradii)


def get_vmc_gto_func(mf,
                     params_corr: dict | None,
                     cusp_scheme='Quady2025',
                     gr_scheme='scheme1',
                     force_estimator='simple',
                     force_warp='swct',
                     prefix='vmc',
                     symmop_list: str | list[str] | dict[int, list[str]] | None = None,
                     cluster_idx: Collection[int] = None,
                     mo_relax: bool = True,
                     trial: dict | None = None,
                     jastrow_config: dict | None = None,
                     grd_storage: str = 'grouped',
                     grd_num_groups: int = DEFAULT_GRD_NUM_GROUPS,
                     inradius_scale: float = 1.0):
    """Construct a callable VMC driver for the given mean-field object.

    Assembles the trial wave function (Slater determinant + Jastrow factor
    with optional cusp corrections) and returns a :class:`_VMCDriverGTO`
    instance that can be called directly to run a VMC simulation.

    Parameters
    ----------
    mf : pyscf.scf.RHF
        Converged mean-field object as returned by
        :func:`generate_molecular_orbitals`.
    params_corr : dict or None
        Jastrow-factor parameters.  Pass a dict with key ``"J2_pade"``
        containing a 1-D array of optimizable coefficients, or ``None`` /
        ``{"J2_pade": jnp.array([])}`` to use no Jastrow factor.
    cusp_scheme : str, optional
        Cusp-correction scheme to apply near nuclei.  ``"Quady2025"``
        (default) uses the scheme described in Quady *et al.* (2025).
        Pass ``None`` to disable cusp corrections.
    gr_scheme : str, optional
        Space-warp weights of the force estimator: ``"scheme1"``
        (default) from per-atom MO densities, ``"scheme2"`` from
        inverse fourth powers of the electron-nucleus distances.
    force_estimator : str, optional
        Force estimator to use.  ``'simple'`` (default)
        uses the standard ZVZB estimator.  ``'zvzb2'``
        adds a parameter-response variance-reduction
        correction via analytical linear response of
        the Jastrow parameters.
    force_warp : str, optional
        How the space warp enters the force estimator.
        ``'swct'`` (default) differentiates every local-energy
        term along the warp, which for the kinetic energy takes
        third derivatives of the trial wavefunction.
        ``'fast_warp'`` (Qian, Li and Chen, 2024) keeps the same
        warp and *gr_scheme* weights but removes the kinetic-energy
        derivatives by Hermiticity, needing only the same-electron
        Hessian blocks of ``log|psi|``.  Both have the same
        expectation value and write the same ``.grd.h5`` layout;
        the choice is recorded in its ``force_warp`` attribute.
    prefix : str, optional
        Stem used for output file names (``<prefix>.chk.h5``,
        ``<prefix>.grd.h5``, ``<prefix>.log``).  Default is ``"vmc"``.
        A file ``<prefix>.STOP``, once created, stops the run at the
        end of the current production block and is then removed.
    symmop_list : str, list of str, dict mapping int to list of str, or None
        Point-group symmetry operations to use for correlated sampling.
        ``None`` (default) applies only the identity ``"E"`` (no correlated
        sampling overhead).  ``"auto"`` auto-derives all allowed operations
        from the molecule's fragment symmetry map.  A plain list applies the
        same operations to every fragment.  A dict maps fragment indices (as
        defined in the atom string by trailing integer labels) to their own
        operation lists.
    cluster_idx : collection of int, optional
        Indices of atoms forming a sub-cluster for gradient calculations.
        ``None`` (default) treats all atoms as one cluster.
    mo_relax : bool, optional
        If ``True`` (default), the force estimator includes the
        orbital response: the derivatives of the occupied MO
        coefficients with respect to the nuclear coordinates,
        solved from the coupled-perturbed Hartree-Fock (CPHF)
        equations of *mf*, enter the kinetic-energy and
        ``log|psi|`` (Pulay) terms of each gradient.  The
        estimated force is then that of HF orbitals which relax
        with the nuclei rather than of frozen MO coefficients, so
        it follows a rigid rotation of the molecule and its total
        torque is expected to vanish.  It changes neither the
        sampled wave function and energy nor the cusp correction,
        and it acts only with ``compute_gradients=True``.  With
        ``force_warp='fast_warp'`` the orbital-response kinetic
        term is dropped, as the bare one is (see
        :func:`OmegaQMC.observables.force.vmc_gto_gradients`).
        The value used is recorded in the ``mo_relax`` attribute
        of ``<prefix>.grd.h5``.  A multi-determinant *trial* must
        carry the derivatives of its orbitals and CI coefficients
        (:func:`OmegaQMC.psi.trial.rcisd_trial_with_response`),
        which then take the place of the CPHF ones; without them
        the option is disabled with a warning.
    trial : dict or None, optional
        Multi-Slater-determinant trial wave function, as produced
        by :func:`OmegaQMC.psi.trial.trial_from_pyscf` (CASSCF,
        CASCI, FCI, selected CI or CISD, on restricted or UHF
        orbitals).  ``None`` (default) uses the HF determinant in
        ``mf``.  For the response terms of the forces see
        *mo_relax*.
    jastrow_config : dict or None, optional
        Cutoff radii for B-spline Jastrow factors.
        Example::

            {"J1": {"H": {"r_cut": 5.0}},
             "J2": {"r_cut": 10.0},
             "J3": {"r_cut": 5.0, "N_eI": 3, "N_ee": 3}}
    grd_storage : str, optional
        Layout of ``<prefix>.grd.h5`` (see
        :mod:`OmegaQMC.grd_store`).  ``'grouped'`` (default) stores,
        per block, walker group and PGCS state, float64 sums of the
        weights, energies and force terms: everything the
        post-processing reads, at a size independent of the number
        of steps and walkers.  ``'samples'`` stores every sample, the
        layout of earlier versions.  Force estimator ``'zvzb2'``
        always uses ``'samples'``.  A restart continues in the
        layout of the file it extends.
    grd_num_groups : int, optional
        Number of contiguous walker groups per block of the grouped
        layout.  Default 100.
    inradius_scale : float, optional
        Factor multiplying the in-radius rho_f of every fragment in
        the fragment-local PGCS map, which applies a secondary
        state's operation to the electrons within rho_f of the
        fragment's centroid only.  The default 1.0 keeps the Voronoi
        in-radius, half the distance to the nearest other fragment
        centroid; a single-fragment molecule has rho_f = inf at any
        scale.  A scale above 1 makes neighbouring spheres overlap,
        which is allowed: each secondary state maps one fragment's
        sphere onto itself, so the map stays a bijection with unit
        Jacobian (see
        :func:`~OmegaQMC.symm.fragments.scale_frag_inradii`).  The
        effective radii are printed at setup and recorded with the
        scale in the attributes of ``<prefix>.grd.h5`` and of the
        ``system`` group of ``<prefix>.chk.h5``.  A restart keeps
        the scale of the gradient file it extends.

    Returns
    -------
    driver : _VMCDriverGTO
        A callable object.  Call it with ``driver(rng_key, ...)`` to run the
        VMC simulation; see :meth:`_VMCDriverGTO.__call__` for parameters.
    """
    # Build per-fragment symmetry operations dict
    if hasattr(mf.mol, 'map_frag_symmops') and mf.mol.map_frag_symmops:
        frag_ids = sorted(mf.mol.map_frag_ctr.keys())
    else:
        frag_ids = [0]

    frag_symmops = build_frag_symmops(mf.mol, symmop_list, frag_ids)
    single_frag_combos = build_single_frag_combos(frag_ids, frag_symmops)
    frag_ops_sets = [set(frag_symmops[fid]) for fid in frag_ids]

    if mf.mol.groupname == 'C1' \
            and any(len(ops) > 1 for ops in frag_symmops.values()):
        warnings.warn(
            "Calculating symmetry-adapted forces "
            "on a system with no symmetry (C1)",
            stacklevel=2
        )

    # check prefix
    for s in [".chk.h5", ".grd.h5"]:
        if prefix.endswith(s):
            prefix = prefix[:-len(s)]
    ofname_chkpt = prefix + ".chk.h5"
    ofname_grd = prefix + ".grd.h5"
    fname_stop = prefix + ".STOP"

    if trial is not None and mo_relax and not (
            'mo_coeff_resp' in trial and 'ci_coeffs_resp' in trial):
        warnings.warn(
            "The multi-determinant trial has no orbital and CI "
            "response (see rcisd_trial_with_response). "
            "Disabling mo_relax.",
            stacklevel=2)
        mo_relax = False

    check_grd_storage(grd_storage, grd_num_groups)
    if force_estimator == 'zvzb2' and grd_storage == 'grouped':
        warnings.warn(
            "force_estimator='zvzb2' stores per-sample parameter"
            " derivatives, which have no grouped layout; writing"
            " grd_storage='samples'",
            stacklevel=2)
        grd_storage = 'samples'

    params_corr = _validate_params_corr(params_corr, mf)
    params_cusp = _build_cusp_params(mf, cusp_scheme, mf.mol.natm)

    inradius_scale = check_inradius_scale(inradius_scale)
    nuc_crds = jnp.array(mf.mol.atom_coords(unit='Bohr'))
    frag_transform_data = build_frag_transform_data(
        mf.mol, nuc_crds, frag_symmops=frag_symmops,
    )
    report_frag_inradii(
        frag_ids, frag_transform_data[0],
        scale_frag_inradii(frag_transform_data[1], inradius_scale),
        inradius_scale, nuc_crds, getattr(mf.mol, 'map_nuc_frag', None))

    timestamp_init = datetime.now()
    print("Begin time: {}".format(timestamp_init))

    return _VMCDriverGTO(mf, params_corr, params_cusp, mo_relax,
                         nuc_crds, frag_transform_data,
                         single_frag_combos,
                         frag_symmops, frag_ops_sets, frag_ids,
                         ofname_chkpt, ofname_grd, fname_stop,
                         timestamp_init,
                         gr_scheme=gr_scheme,
                         force_estimator=force_estimator,
                         force_warp=force_warp,
                         trial=trial,
                         jastrow_config=jastrow_config,
                         grd_storage=grd_storage,
                         grd_num_groups=grd_num_groups,
                         inradius_scale=inradius_scale)
