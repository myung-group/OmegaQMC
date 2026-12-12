"""
Reference: https://pubs.acs.org/doi/10.1021/jacs.1c13201
QED-Unrestricted-Hartree-Fock in the dipole gauge (PySCF backend).

This is the open-shell (spin-unrestricted) analogue of
:mod:`OmegaQMC.addons.qed_hf`, which is restricted (RHF). It is a
self-consistent mean-field for the Pauli-Fierz Hamiltonian

    H = H_elec + ω a†a + √(ω/2)(a + a†)(λ·d) + (1/2)(λ·d)²

solved with independent α and β spin orbitals. The QED-UHF Fock
matrices in the dipole gauge are, for each spin σ ∈ {α, β},

    F_σ = H_core + J[ρ_α+ρ_β] - K[ρ_σ]
          + (λ·μ_AO) ⟨λ·μ⟩ + (1/2)<λλ:rr>_AO          # 1-electron DSE
          + ⟨ρ, λ·μ⟩ (λ·μ_AO) − (λ·μ_AO) ρ_σ (λ·μ_AO)  # 2-electron DSE

where J is built from the *total* density ρ = ρ_α + ρ_β, the exchange
K is built from the same-spin density ρ_σ, ⟨λ·μ⟩ is the electronic
dipole-moment expectation value over the total density, μ_AO are the
position integrals <i|r|j> and <λλ:rr>_AO are the second-moment
integrals.

As in the dipole gauge, the dipole-expectation ("⟨λ·μ⟩") pieces of the
one-electron DSE and the two-electron DSE Coulomb term cancel exactly,
so the net cavity contribution to each spin Fock matrix is the
one-body quadrupole (1/2)<λλ:rr> plus a spin-resolved DSE exchange
−(λ·μ_AO) ρ_σ (λ·μ_AO). The implementation keeps the two pieces
explicit (rather than pre-cancelling) so the code reads as a direct
generalisation of the RHF reference in :mod:`OmegaQMC.addons.qed_hf`
and reduces to it term-by-term when ρ_α = ρ_β.

PySCF does not provide a built-in QED-UHF, so we iterate the dressed
Fock build manually, seeding the orbitals with a plain UHF.

The output dict mirrors :func:`OmegaQMC.addons.qed_hf.run_qed_hf` but
with spin-resolved orbitals (``Ca``/``Cb``), Fock matrices
(``Fa``/``Fb``) and occupations (``nocc_a``/``nocc_b``). It also
reports the spin expectation ``<S^2>`` and multiplicity, which gauge
the spin contamination of the unrestricted solution.

:func:`run_qed_uhf_frozen` builds the same reference dict *without*
optimising the orbitals: a set of frozen orbitals (typically the
converged orbitals of the neutral parent molecule) and an occupation are
given, and the dressed Fock matrices and energy functional are evaluated
once at the resulting density. Feeding that reference to QED-CCSD gives
a Delta-method ionisation potential or electron affinity with orbital
relaxation switched off, which separates relaxation from differential
correlation when comparing with a quasiparticle -eps_HOMO^QED-QP.

Sign convention: pyscf's ``int1e_rr`` returns positive
<i|x_a x_b|j>, whereas psi4's ``so_quadrupole`` used by the
DePrince/White reference code returns the same integrals with the
opposite sign (the "electronic moment" convention). To match the
published QED-HF reference value we pre-flip the sign here so the
subsequent ``oei -= quadrupole`` line corresponds to the physically
correct +(1/2)<λλ:rr> Pauli-Fierz 1-electron DSE term.

Validation: for a closed-shell molecule QED-UHF reproduces the
QED-RHF energy of :func:`OmegaQMC.addons.qed_hf.run_qed_hf` to ≲ 10⁻¹⁰
Ha (the unrestricted solution collapses to the restricted one), and
the λ = 0 limit reproduces pyscf's plain UHF.
"""

import numpy as np
from pyscf import gto, scf as pyscf_scf

from .qed_hf import build_eri_df


def _spin_square(Ca, Cb, nocc_a, nocc_b, S):
    """<S^2> and spin multiplicity (2S+1) for a UHF determinant.

    Uses the standard expression

        <S^2> = Sz(Sz+1) + N_β − Σ_{i∈occα, j∈occβ} |⟨ψ_i^α|ψ_j^β⟩|²

    with Sz = (N_α − N_β)/2 and the orbital overlaps taken in the AO
    metric S.
    """
    Ca_occ = Ca[:, :nocc_a]
    Cb_occ = Cb[:, :nocc_b]
    s_ab = Ca_occ.T @ S @ Cb_occ          # (nocc_a, nocc_b)
    n_ab = np.einsum('ij,ij->', s_ab, s_ab, optimize=True)
    sz = 0.5 * (nocc_a - nocc_b)
    ss = sz * (sz + 1.0) + nocc_b - n_ab
    mult = np.sqrt(1.0 + 4.0 * ss)        # <S^2> = S(S+1) ⇒ 2S+1 = √(1+4<S^2>)
    return float(ss), float(mult)


# ---------------------------------------------------------------------------
# Shared pieces: AO operator setup and one dressed Fock/energy build
# ---------------------------------------------------------------------------
def _ao_cavity_operators(mol, lambda_cav, auxbasis=None):
    """AO integrals plus the λ-contracted dipole/quadrupole operators.

    Nothing here depends on the density, so the same set serves the SCF
    loop of :func:`run_qed_uhf` and the single build of
    :func:`run_qed_uhf_frozen`.
    """
    lambda_x, lambda_y, lambda_z = (float(v) for v in lambda_cav)

    S = mol.intor('int1e_ovlp')
    H_core = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
    nao = mol.nao_nr()
    if auxbasis is not None:
        B_df = build_eri_df(mol, auxbasis)          # (naux, nao, nao)
        eri_ao = None
    else:
        eri_ao = mol.intor('int2e').reshape(nao, nao, nao, nao)
        B_df = None

    # Symmetric orthogonalisation X = S^{-1/2}
    s_eig, s_vec = np.linalg.eigh(S)
    X = s_vec @ np.diag(s_eig ** -0.5) @ s_vec.T

    # Dipole / position integrals
    mu_xyz = mol.intor('int1e_r', comp=3)  # (3, nao, nao), pure <i|r|j>
    mu_x_ao, mu_y_ao, mu_z_ao = mu_xyz[0], mu_xyz[1], mu_xyz[2]

    # Quadrupole / second-moment integrals (sign-flipped vs raw int1e_rr;
    # see module docstring for the convention mismatch with psi4).
    rr = mol.intor('int1e_rr', comp=9).reshape(3, 3, nao, nao)
    quadrupole_x_lambda2_tot = -(0.5 * (
        lambda_x * lambda_x * rr[0, 0]
        + lambda_y * lambda_y * rr[1, 1]
        + lambda_z * lambda_z * rr[2, 2]
    ) + (
        lambda_x * lambda_y * rr[0, 1]
        + lambda_x * lambda_z * rr[0, 2]
        + lambda_y * lambda_z * rr[1, 2]
    ))

    dipole_x_lambda_tot = (lambda_x * mu_x_ao
                           + lambda_y * mu_y_ao
                           + lambda_z * mu_z_ao)

    return {
        'S': S,
        'X': X,
        'H_core': H_core,
        'eri_ao': eri_ao,
        'eri_df': B_df,
        'E_nuc': mol.energy_nuc(),
        'mu_x_ao': mu_x_ao,
        'mu_y_ao': mu_y_ao,
        'mu_z_ao': mu_z_ao,
        'dipole_x_lambda_tot': dipole_x_lambda_tot,
        'quadrupole_x_lambda2_tot': quadrupole_x_lambda2_tot,
        'lambda_cav': (lambda_x, lambda_y, lambda_z),
    }


def _dressed_fock_energy(ao, Da, Db):
    """One dressed QED-UHF Fock build and energy evaluation at fixed
    densities ``(Da, Db)``.

    Returns ``(E, E_nocav, Fa, Fb, oei)``; ``E_nocav`` is the same
    expectation value with the cavity terms dropped (the plain UHF
    energy of that density). The SCF loop iterates this build; the
    frozen-orbital reference evaluates it exactly once.
    """
    H_core = ao['H_core']
    eri_ao = ao['eri_ao']
    B_df = ao['eri_df']
    dipole_x_lambda_tot = ao['dipole_x_lambda_tot']
    quadrupole_x_lambda2_tot = ao['quadrupole_x_lambda2_tot']

    Dt = Da + Db

    # Coulomb from the total density; exchange from the same-spin density
    if B_df is not None:
        gamma = np.einsum('Prs,rs->P', B_df, Dt, optimize=True)
        J = np.einsum('Ppq,P->pq', B_df, gamma, optimize=True)
        Kat = np.einsum('Pqs,rs->Pqr', B_df, Da, optimize=True)
        Ka = np.einsum('Ppr,Pqr->pq', B_df, Kat, optimize=True)
        Kbt = np.einsum('Pqs,rs->Pqr', B_df, Db, optimize=True)
        Kb = np.einsum('Ppr,Pqr->pq', B_df, Kbt, optimize=True)
    else:
        J = np.einsum('pqrs,rs->pq', eri_ao, Dt, optimize=True)
        Ka = np.einsum('prqs,rs->pq', eri_ao, Da, optimize=True)
        Kb = np.einsum('prqs,rs->pq', eri_ao, Db, optimize=True)

    Fa_el = H_core + J - Ka
    Fb_el = H_core + J - Kb
    E_nocav = (0.5 * (np.einsum('pq,pq->', H_core, Dt, optimize=True)
                      + np.einsum('pq,pq->', Fa_el, Da, optimize=True)
                      + np.einsum('pq,pq->', Fb_el, Db, optimize=True))
               + ao['E_nuc'])

    Fa = Fa_el
    Fb = Fb_el

    # Electronic dipole expectation over the total density
    mu_x_exp = np.einsum('pq,pq->', Dt, ao['mu_x_ao'], optimize=True)
    mu_y_exp = np.einsum('pq,pq->', Dt, ao['mu_y_ao'], optimize=True)
    mu_z_exp = np.einsum('pq,pq->', Dt, ao['mu_z_ao'], optimize=True)
    lambda_x, lambda_y, lambda_z = ao['lambda_cav']
    mu_lambda_tot = -(lambda_x * mu_x_exp
                      + lambda_y * mu_y_exp
                      + lambda_z * mu_z_exp)

    DSE = 0.5 * mu_lambda_tot * mu_lambda_tot

    # One-electron DSE (spin-independent): dipole-expectation + quadrupole
    oei = dipole_x_lambda_tot * mu_lambda_tot
    oei -= quadrupole_x_lambda2_tot
    Fa = Fa + oei
    Fb = Fb + oei

    # Two-electron DSE: Coulomb-like (total density) + exchange-like
    # (same-spin density). The Coulomb-like piece cancels the
    # dipole-expectation part of oei at self-consistency; it is kept
    # explicit so the build mirrors the RHF reference.
    scaled_mu = np.einsum('pq,pq->', Dt, dipole_x_lambda_tot, optimize=True)
    Fa = Fa + scaled_mu * dipole_x_lambda_tot
    Fb = Fb + scaled_mu * dipole_x_lambda_tot
    Fa = Fa - np.einsum('pr,qs,rs->pq',
                        dipole_x_lambda_tot, dipole_x_lambda_tot, Da,
                        optimize=True)
    Fb = Fb - np.einsum('pr,qs,rs->pq',
                        dipole_x_lambda_tot, dipole_x_lambda_tot, Db,
                        optimize=True)

    # Energy. The (1/2)Tr[D F] form would under-count the one-body
    # DSE (oei) by half, so the missing half Tr[oei Dt] is added back.
    # Reduces exactly to the RHF expression when Da = Db.
    E = (0.5 * (np.einsum('pq,pq->', H_core, Dt, optimize=True)
                + np.einsum('pq,pq->', Fa, Da, optimize=True)
                + np.einsum('pq,pq->', Fb, Db, optimize=True))
         + 0.5 * np.einsum('pq,pq->', oei, Dt, optimize=True)
         + ao['E_nuc'] + DSE)

    return float(E), float(E_nocav), Fa, Fb, oei


def run_qed_uhf(mol, omega, lambda_cav, max_iter=500, tol=1e-10,
                damping=0.0, verbose=False, auxbasis=None):
    """Self-consistent QED-Unrestricted-Hartree-Fock in the dipole gauge.

    Args:
        mol: PySCF :class:`gto.Mole` object (open or closed shell).
        omega: cavity frequency in Hartree.
        lambda_cav: 3-vector of coupling λ = (λx, λy, λz).
        max_iter: SCF iteration cap.
        tol: energy convergence threshold (on total energy).
        damping: linear density mixing, D ← (1−damping)·D_new +
            damping·D_old. 0 (default) is the plain fixed-point
            iteration; values around 0.2–0.5 stabilise oscillating
            cases (e.g. orbitally degenerate open-shell cations such as
            CH4+, whose t2 hole makes the undamped iteration cycle
            between symmetry-broken solutions).
        verbose: print per-iteration energies.
        auxbasis: if ``None`` (default) the exact dense ``nao⁴`` ERI is used and
            the result carries ``'eri_ao'``. If an auxiliary-basis name is given
            the SCF J/K are built density-fitted and the result carries
            ``'eri_df'`` (shape ``(naux, nao, nao)``) instead — see
            :func:`OmegaQMC.addons.qed_hf.run_qed_hf`.

    Returns:
        dict with the converged spin-resolved orbitals, dressed Fock
        matrices, AO operators and other quantities. The keys mirror
        :func:`OmegaQMC.addons.qed_hf.run_qed_hf` but α/β resolved.
    """
    # --- Plain UHF (used purely as the starting guess for the orbitals) ---
    mf_uhf = pyscf_scf.UHF(mol)
    mf_uhf.verbose = 0
    E_uhf = mf_uhf.kernel()

    # --- AO-basis integrals and cavity operators ---
    ao = _ao_cavity_operators(mol, lambda_cav, auxbasis)
    S, X, H_core = ao['S'], ao['X'], ao['H_core']
    use_df = auxbasis is not None
    nao = mol.nao_nr()
    nocc_a, nocc_b = mol.nelec  # (nalpha, nbeta)

    # Initial densities from UHF
    Ca, Cb = (np.asarray(c) for c in mf_uhf.mo_coeff)
    Da = Ca[:, :nocc_a] @ Ca[:, :nocc_a].T
    Db = Cb[:, :nocc_b] @ Cb[:, :nocc_b].T

    E_old = 0.0
    E_new = 0.0
    Fa = np.zeros_like(H_core)
    Fb = np.zeros_like(H_core)
    oei = np.zeros_like(H_core)
    mo_energy_a = np.zeros(nao)
    mo_energy_b = np.zeros(nao)

    for scf_iter in range(1, max_iter + 1):
        E_new, _, Fa, Fb, oei = _dressed_fock_energy(ao, Da, Db)

        if verbose:
            print('QED-UHF iter %3d: E = %20.12f  dE = % .3E'
                  % (scf_iter, E_new, E_new - E_old))

        if abs(E_new - E_old) < tol:
            break
        E_old = E_new

        mo_energy_a, Ca_t = np.linalg.eigh(X @ Fa @ X)
        mo_energy_b, Cb_t = np.linalg.eigh(X @ Fb @ X)
        Ca = X @ Ca_t
        Cb = X @ Cb_t
        Da_new = Ca[:, :nocc_a] @ Ca[:, :nocc_a].T
        Db_new = Cb[:, :nocc_b] @ Cb[:, :nocc_b].T
        Da = (1.0 - damping) * Da_new + damping * Da
        Db = (1.0 - damping) * Db_new + damping * Db
    else:
        raise RuntimeError("QED-UHF did not converge in %d iterations" % max_iter)

    ss, mult = _spin_square(Ca, Cb, nocc_a, nocc_b, S)

    result = {
        'E_qed_uhf': float(E_new),
        'E_uhf': float(E_uhf),
        'E_nuc': float(ao['E_nuc']),
        'Ca': Ca,
        'Cb': Cb,
        'Fa': Fa,
        'Fb': Fb,
        'mo_energy_a': mo_energy_a,
        'mo_energy_b': mo_energy_b,
        'H_core': H_core,
        'oei': oei,
        'mu_x_ao': ao['mu_x_ao'],
        'mu_y_ao': ao['mu_y_ao'],
        'mu_z_ao': ao['mu_z_ao'],
        'dipole_x_lambda_tot': ao['dipole_x_lambda_tot'],
        'nocc_a': nocc_a,
        'nocc_b': nocc_b,
        'nmo_spatial': Ca.shape[1],
        's_squared': ss,
        'multiplicity': mult,
        'lambda_cav': ao['lambda_cav'],
        'omega': float(omega),
        'mol': mol,
    }
    if use_df:
        result['eri_df'] = ao['eri_df']
    else:
        result['eri_ao'] = ao['eri_ao']
    return result


def _semicanonicalize(C, F, nocc):
    """Rotate ``C`` within its occupied and virtual blocks so that both
    diagonal blocks of the MO Fock matrix become diagonal.

    Occupied-occupied and virtual-virtual rotations leave the reference
    determinant (and hence every energy) invariant; they only fix the
    orbital energies used as CC denominators. The occupied-virtual block
    is *not* touched — for a frozen-orbital reference it is nonzero, and
    that is precisely the missing orbital relaxation.
    """
    C = np.asarray(C)
    f = C.T @ np.asarray(F) @ C
    C_new = np.array(C)
    eps = np.empty(C.shape[1])
    for sl in (slice(None, nocc), slice(nocc, None)):
        if C[:, sl].shape[1] == 0:
            continue
        e_blk, U = np.linalg.eigh(f[sl, sl])
        C_new[:, sl] = C[:, sl] @ U
        eps[sl] = e_blk
    return C_new, eps


def run_qed_uhf_frozen(mol, omega, lambda_cav, Ca, Cb, nocc_a=None,
                       nocc_b=None, semicanonical=True, auxbasis=None):
    """Non-self-consistent QED-UHF reference built on *frozen* orbitals.

    The spin orbitals ``Ca``/``Cb`` are taken as given — typically the
    converged orbitals of the neutral parent molecule — and only the
    occupation changes. The dressed Fock matrices and the QED-UHF energy
    functional are evaluated once at the resulting density, with no SCF
    iteration, so the result is the expectation value of the Pauli-Fierz
    Hamiltonian in that single determinant.

    This is what isolates orbital relaxation in a Δ-method ionisation
    potential: with the neutral orbitals frozen, ``E(N-1) - E(N)`` at the
    mean-field level reproduces Koopmans' theorem (up to the dipole
    self-energy's nonlinearity in the density, which does not cancel),
    and the same difference at the QED-CCSD level adds *only* the
    differential correlation energy. The gap to the fully relaxed
    Δ-method value is then the orbital-relaxation contribution that a
    quasiparticle energy -ε_HOMO^QED-QP does not contain in the same way.

    Because the orbitals are not eigenvectors of their own Fock matrix,
    the Brillouin condition is violated and the occupied-virtual Fock
    block f_ov is nonzero. The QED-CCSD backends carry the f_ov terms in
    both the amplitude equations and the energy expression, so the CC
    energy obtained from this reference is exact for it.

    Args:
        mol: PySCF :class:`gto.Mole` for the *target* species (same
            geometry and basis as the parent, with the target charge and
            spin, so ``mol.nelec`` gives the occupation).
        omega: cavity frequency in Hartree.
        lambda_cav: 3-vector of coupling λ = (λx, λy, λz).
        Ca, Cb: frozen α/β MO coefficients (nao × nmo), orthonormal with
            respect to the AO overlap of ``mol``. A restricted parent
            passes the same array twice.
        nocc_a, nocc_b: occupations. Default ``mol.nelec``; the lowest
            ``nocc_σ`` columns of ``Cσ`` are occupied, so reorder the
            columns to place a hole (or an extra electron) elsewhere.
        semicanonical: block-diagonalise the occupied and virtual Fock
            blocks (default). Leaves all energies invariant and gives
            well-defined orbital energies for the CC denominators.
        auxbasis: density-fitting auxiliary basis, as in
            :func:`run_qed_uhf`.

    Returns:
        dict with the same keys as :func:`run_qed_uhf` — a drop-in
        reference for :func:`OmegaQMC.addons.qed_ccsd.run_qed_ccsd` —
        plus ``'frozen_orbitals': True`` and ``'brillouin_norm_a/b'``,
        the Frobenius norms of the occupied-virtual Fock blocks (zero
        for a self-consistent reference, a measure of the missing
        relaxation otherwise). ``'E_uhf'`` is the cavity-free
        expectation value of the *same* frozen determinant, not a
        separately optimised plain UHF energy as in
        :func:`run_qed_uhf`.
    """
    if nocc_a is None or nocc_b is None:
        nocc_a, nocc_b = mol.nelec
    nocc_a, nocc_b = int(nocc_a), int(nocc_b)

    ao = _ao_cavity_operators(mol, lambda_cav, auxbasis)
    S, H_core = ao['S'], ao['H_core']
    use_df = auxbasis is not None

    Ca = np.asarray(Ca)
    Cb = np.asarray(Cb)
    for name, C in (('Ca', Ca), ('Cb', Cb)):
        dev = np.abs(C.T @ S @ C - np.eye(C.shape[1])).max()
        if dev > 1e-8:
            raise ValueError(
                f"frozen {name} is not orthonormal for this molecule "
                f"(max |C^T S C - 1| = {dev:.2E}); the frozen orbitals "
                "must come from the same geometry and basis")

    Da = Ca[:, :nocc_a] @ Ca[:, :nocc_a].T
    Db = Cb[:, :nocc_b] @ Cb[:, :nocc_b].T

    E_qed, E_plain, Fa, Fb, oei = _dressed_fock_energy(ao, Da, Db)

    # Densities — hence Fa/Fb and every energy — are invariant under the
    # occupied/virtual block rotations, so semicanonicalise afterwards.
    if semicanonical:
        Ca, mo_energy_a = _semicanonicalize(Ca, Fa, nocc_a)
        Cb, mo_energy_b = _semicanonicalize(Cb, Fb, nocc_b)
    else:
        mo_energy_a = (Ca.T @ Fa @ Ca).diagonal().copy()
        mo_energy_b = (Cb.T @ Fb @ Cb).diagonal().copy()

    brillouin = {}
    for s, (C, F, no) in (('a', (Ca, Fa, nocc_a)), ('b', (Cb, Fb, nocc_b))):
        f = C.T @ F @ C
        brillouin[s] = float(np.linalg.norm(f[:no, no:]))

    ss, mult = _spin_square(Ca, Cb, nocc_a, nocc_b, S)

    result = {
        'E_qed_uhf': float(E_qed),
        'E_uhf': float(E_plain),
        'E_nuc': float(ao['E_nuc']),
        'Ca': Ca,
        'Cb': Cb,
        'Fa': Fa,
        'Fb': Fb,
        'mo_energy_a': mo_energy_a,
        'mo_energy_b': mo_energy_b,
        'H_core': H_core,
        'oei': oei,
        'mu_x_ao': ao['mu_x_ao'],
        'mu_y_ao': ao['mu_y_ao'],
        'mu_z_ao': ao['mu_z_ao'],
        'dipole_x_lambda_tot': ao['dipole_x_lambda_tot'],
        'nocc_a': nocc_a,
        'nocc_b': nocc_b,
        'nmo_spatial': Ca.shape[1],
        's_squared': ss,
        'multiplicity': mult,
        'lambda_cav': ao['lambda_cav'],
        'omega': float(omega),
        'mol': mol,
        'frozen_orbitals': True,
        'brillouin_norm_a': brillouin['a'],
        'brillouin_norm_b': brillouin['b'],
    }
    if use_df:
        result['eri_df'] = ao['eri_df']
    else:
        result['eri_ao'] = ao['eri_ao']
    return result


if __name__ == '__main__':
    # --- Open-shell demo: triplet O2 / STO-3G in a cavity ---
    mol = gto.M(
        atom='O 0 0 0; O 0 0 1.208',
        basis='STO-3G',
        spin=2,            # triplet ground state (N_alpha - N_beta = 2)
        unit='Angstrom',
        symmetry=False,
        verbose=0,
    )

    omega_eV = 3.0
    omega = omega_eV / 27.211386245988
    lambda_cav = (0.0, 0.0, 0.1)

    print(f"omega  = {omega_eV} eV  ({omega:.6f} Ha)")
    print(f"lambda = {lambda_cav}")

    qeduhf = run_qed_uhf(mol, omega, lambda_cav, verbose=True)
    print(f"\nE_QED_UHF = {qeduhf['E_qed_uhf']:.15f}")
    print(f"E_UHF     = {qeduhf['E_uhf']:.15f}  (pyscf, no cavity)")
    print(f"ΔE_cavity = {qeduhf['E_qed_uhf'] - qeduhf['E_uhf']:+.6f} Ha")
    print(f"<S^2>     = {qeduhf['s_squared']:.6f}  (2S+1 = {qeduhf['multiplicity']:.4f})")

    # --- Closed-shell consistency check: QED-UHF must match QED-RHF ---
    from OmegaQMC.addons.qed_hf import run_qed_hf

    mol_cs = gto.M(
        atom='O 0 0 0; H 0 0 0.96; H 0 0.93 -0.24',
        basis='STO-3G',
        unit='Angstrom',
        symmetry=False,
        verbose=0,
    )
    rhf = run_qed_hf(mol_cs, omega, lambda_cav)
    uhf = run_qed_uhf(mol_cs, omega, lambda_cav)
    print("\nClosed-shell H2O / STO-3G consistency check:")
    print(f"E_QED_RHF = {rhf['E_qed_hf']:.15f}")
    print(f"E_QED_UHF = {uhf['E_qed_uhf']:.15f}")
    print(f"difference = {abs(rhf['E_qed_hf'] - uhf['E_qed_uhf']):.3E} Ha "
          f"(<S^2> = {uhf['s_squared']:.2E})")
