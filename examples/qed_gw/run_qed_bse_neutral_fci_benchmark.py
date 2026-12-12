"""FCI benchmark of cavity-induced shifts of neutral excitations (QED-BSE).

Referee-response benchmark: compares the screening-folded (non-TDA)
QED-BSE@QED-evGW neutral excitation energies and their cavity-induced
shifts delta_lambda Omega = Omega(lambda=0.05) - Omega(0) against exact
polaritonic QED-FCI (all determinants x photon numbers 0..nph_max) for
H2O and HF in STO-3G, at the paper's off-resonant setting
(omega_cav = 0.415668 Eh, z-polarized). Geometries are recentered at the
nuclear center of mass, as in the main text.

FCI states are spin-classified by <S^2> and only states with photon
number < 0.3 (electronic excitations) are compared; states are matched
by energy order within each spin manifold.

The explicit-photon polaritonic QED-BSE (Eq. bsepol) and a combined
("unified") kernel -- photon folded into W for the direct channel AND kept
explicit for the exchange channel -- are reported alongside; their roots
are matched to the folded-BSE lambda=0 levels by energy among roots with
photon weight < 0.3. A resonant Rabi-splitting scan of the unified kernel
(H2O, tuned to its own bright A1 state) complements
run_qed_bse_polaritonic_fci_benchmark.py.

Writes qed_bse_neutral_fci_results.json.
"""
import json
import math
import os

import numpy as np
from pyscf import gto, scf, ao2mo
from pyscf.fci import direct_spin1, cistring, spin_op

from OmegaQMC.addons.qed_hf import run_qed_hf
from OmegaQMC.addons.qed_bse import run_qed_bse
from OmegaQMC.addons.qed_bse_polaritonic import (run_qed_bse_polaritonic,
                                                 _electronic_bse_blocks)
from OmegaQMC.addons.qed_bse import _resolve_eps_QP
from OmegaQMC.addons.qed_gw import (_build_static_quantities, _rpa_at_eps,
                                    _solve_qed_rpa_eigensystem)
from OmegaQMC.addons.qed_fci import _build_fci_matrices

EV = 27.211386245988
HERE = os.path.dirname(os.path.abspath(__file__))
OMEGA = 0.415668
LAMS = [0.0, 0.05]
NS, NT = 3, 2           # singlets / triplets compared


def com_center(atoms):
    from pyscf.data.elements import MASSES, charge
    m = np.array([MASSES[charge(a)] for a, _ in atoms])
    r = np.array([x for _, x in atoms], dtype=float)
    com = (m[:, None] * r).sum(0) / m.sum()
    return [[a, tuple(x - com)] for (a, _), x in zip(atoms, r)]


def build(name):
    if name == 'H2O':
        half = math.radians(104.5 / 2.0)
        atoms = [['O', (0, 0, 0)], ['H', (math.sin(half), 0, -math.cos(half))],
                 ['H', (-math.sin(half), 0, -math.cos(half))]]
    else:
        atoms = [['F', (0, 0, 0)], ['H', (0, 0, 0.917)]]
    return gto.M(atom=com_center(atoms), basis='sto-3g', unit='Angstrom',
                 symmetry=False, verbose=0)


def unique(levels, tol=1e-3):
    """Distinct energy levels (eV), degenerate members merged."""
    out = []
    for e in sorted(levels):
        if not out or abs(e - out[-1]) > tol:
            out.append(e)
    return out


def bse_states(mol, lam):
    qh = run_qed_hf(mol, OMEGA, (0, 0, lam), verbose=False, tol=1e-12)
    b = run_qed_bse(qh, gw_mode='evGW', tda=False, verbose=False)
    om = np.asarray(b['Omega_BSE']) * EV
    spin = np.asarray(b['spin'])
    S = unique([float(e) for e, s in zip(om, spin) if s == 'S'])
    T = unique([float(e) for e, s in zip(om, spin) if s == 'T'])
    pol = run_qed_bse_polaritonic(qh, gw_mode='evGW', tda=False,
                                  verbose=False)
    P = [(float(e) * EV, float(w)) for e, w in
         zip(pol['Omega'], pol['photon_weight'])]
    return S[:NS], T[:NT], P, unified_roots(qh)


def unified_roots(qh):
    """Combined kernel: photon folded into W (direct channel, static
    photon exchange cancels the direct DSE term) AND kept explicit in the
    excitation space (exchange channel, g_ai). The two are distinct
    diagrams, so the photon is not double counted.
    Returns [(energy_eV, photon_weight)] sorted by energy."""
    omega = qh['omega']
    eps = _resolve_eps_QP(qh, 'evGW', 1e-3, None, False)
    st = _build_static_quantities(qh, direct=True, include_photon=True,
                                  include_dse=True)
    Om, M = _rpa_at_eps(st, eps)
    A, B = _electronic_bse_blocks(st, Om, M, eps, False)
    so = st['so']
    no = so['nocc']
    nov = (so['nso'] - no) * no
    g = -math.sqrt(omega / 2.0) * so['d_so'][no:, :no].reshape(nov)
    Ab = np.zeros((nov + 1, nov + 1))
    Bb = np.zeros_like(Ab)
    Ab[:nov, :nov] = A
    Bb[:nov, :nov] = B
    Ab[:nov, -1] = Ab[-1, :nov] = g
    Ab[-1, -1] = omega
    Bb[:nov, -1] = Bb[-1, :nov] = g
    W, U, V = _solve_qed_rpa_eigensystem(Ab, Bb)
    w = (U + V)[-1, :] ** 2
    o = np.argsort(W)
    return [(float(W[i]) * EV, float(w[i])) for i in o]


def match(P, e_ref):
    """Electronic-like (photon weight < 0.3) polaritonic root nearest e_ref."""
    return min((e for e, w in P if w < 0.3), key=lambda e: abs(e - e_ref))


def fci_states(mol, lam, nph_max=4):
    norb = mol.nao_nr()
    nelec = mol.nelec
    enuc = mol.energy_nuc()
    mf = scf.RHF(mol); mf.verbose = 0; mf.kernel()
    hcore = mf.get_hcore()
    mu_ao = mol.intor('int1e_r', comp=3)
    quad_ao = mol.intor('int1e_rr', comp=9).reshape(3, 3, norb, norb)
    qh = run_qed_hf(mol, OMEGA, (0, 0, lam), verbose=False, tol=1e-12)
    C = np.asarray(qh['C'])
    h1e = C.T @ hcore @ C
    eri = ao2mo.restore(1, ao2mo.full(mol, C), norb)
    dip = lam * (C.T @ mu_ao[2] @ C)
    H_e, D_e, nd = _build_fci_matrices(
        h1e + 0.5 * lam ** 2 * (C.T @ quad_ao[2, 2] @ C),
        eri + np.einsum('pq,rs->pqrs', dip, dip), dip, norb, nelec, enuc)
    H_e = 0.5 * (H_e + H_e.T); D_e = 0.5 * (D_e + D_e.T)
    if lam > 0:
        d0 = sum(dip[i, i] for i in range(nelec[0])) + \
            sum(dip[i, i] for i in range(nelec[1]))
        H_e = H_e - d0 * D_e + 0.5 * d0 ** 2 * np.eye(nd)
        D_e = D_e - d0 * np.eye(nd)
    nph = nph_max + 1
    N = nd * nph
    H = np.zeros((N, N))
    for n in range(nph):
        a, b = n * nd, (n + 1) * nd
        H[a:b, a:b] = H_e + OMEGA * n * np.eye(nd)
        if n + 1 < nph:
            c = math.sqrt(OMEGA / 2.0) * math.sqrt(n + 1) * D_e
            H[b:b + nd, a:b] += c
            H[a:b, b:b + nd] += c.T
    E, V = np.linalg.eigh(0.5 * (H + H.T))
    na = cistring.num_strings(norb, nelec[0])
    nb = cistring.num_strings(norb, nelec[1])
    S, T = [], []
    for k in range(1, min(80, N)):
        v = V[:, k]
        npho = sum(n * np.sum(v[n * nd:(n + 1) * nd] ** 2) for n in range(nph))
        if npho > 0.3:
            continue
        ss = 0.0
        for n in range(nph):
            c = v[n * nd:(n + 1) * nd].reshape(na, nb)
            ss += float(np.vdot(c, spin_op.contract_ss(c, norb, nelec)))
        e = (E[k] - E[0]) * EV
        if ss < 0.5:
            S.append(e)
        elif 1.5 < ss < 2.5:
            T.append(e)
    return unique(S)[:NS], unique(T)[:NT]


out = {}
for name in ('H2O', 'HF'):
    mol = build(name)
    res = {}
    for lam in LAMS:
        res[lam] = {'BSE': bse_states(mol, lam), 'FCI': fci_states(mol, lam)}
    print(f"\n{name}/STO-3G  (omega_cav = {OMEGA * EV:.2f} eV)")
    print(f"{'state':>6s} {'BSE(0)':>8s} {'FCI(0)':>8s} "
          f"{'dBSE/meV':>9s} {'dpolBSE':>9s} {'dunified':>9s} "
          f"{'dFCI/meV':>9s}")
    rows = []
    for kind, n in (('S', NS), ('T', NT)):
        for i in range(n):
            ib = (0 if kind == 'S' else 1)
            try:
                b0 = res[0.0]['BSE'][ib][i]; b1 = res[0.05]['BSE'][ib][i]
                f0 = res[0.0]['FCI'][ib][i]; f1 = res[0.05]['FCI'][ib][i]
            except IndexError:
                continue
            p0 = match(res[0.0]['BSE'][2], b0)
            p1 = match(res[0.05]['BSE'][2], b0)
            u0 = match(res[0.0]['BSE'][3], b0)
            u1 = match(res[0.05]['BSE'][3], b0)
            row = {'state': f"{kind}{i + 1}", 'BSE_0': b0, 'FCI_0': f0,
                   'dBSE_meV': 1e3 * (b1 - b0),
                   'dpolBSE_meV': 1e3 * (p1 - p0),
                   'dunified_meV': 1e3 * (u1 - u0),
                   'dFCI_meV': 1e3 * (f1 - f0)}
            rows.append(row)
            print(f"{row['state']:>6s} {b0:8.3f} {f0:8.3f} "
                  f"{row['dBSE_meV']:+9.1f} {row['dpolBSE_meV']:+9.1f} "
                  f"{row['dunified_meV']:+9.1f} {row['dFCI_meV']:+9.1f}")
    out[name] = rows

# Resonant Rabi splitting of the unified kernel (H2O, own bright A1 state;
# compare qed_bse_polaritonic_fci_results.json for BSE-explicit and FCI).
E_RES = 15.606  # eV, bright A1 root of the full BSE at lambda=0
mol = build('H2O')
out['rabi_unified_H2O'] = []
print(f"\nUnified-kernel Rabi splitting, H2O/STO-3G at {E_RES} eV")
for lam in (0.025, 0.05, 0.075):
    qh = run_qed_hf(mol, E_RES / EV, (0, 0, lam), verbose=False, tol=1e-12)
    r = unified_roots(qh)
    near = sorted([x for x in r if abs(x[0] - E_RES) < 1.5],
                  key=lambda x: -x[1])[:2]
    split = abs(near[0][0] - near[1][0])
    out['rabi_unified_H2O'].append({'lambda': lam, 'Omega_R': split})
    print(f"  lambda={lam:.3f}  Omega_R = {split:.4f} eV")

with open(os.path.join(HERE, 'qed_bse_neutral_fci_results.json'), 'w') as fp:
    json.dump(out, fp, indent=1)
print("\nwrote qed_bse_neutral_fci_results.json")
