"""Memory-lean closed-shell full QED-BSE, numerically equivalent to
OmegaQMC.addons.qed_bse.run_qed_bse(tda=False) on a restricted QED-HF.

The spin-orbital driver builds two nso^4 integral tensors (water: 22 GB in
cc-pVQZ, 209 GB in cc-pV5Z).  For a closed-shell reference with direct (dRPA)
screening the problem separates exactly:

* W: triplet / spin-flip RPA modes have zero transition densities
  (M_{pq,s} = 0), so only the singlet + photon RPA (dimension o*v+1) screens,
  exactly as in qed_gw_lean.  Its transition densities M_{pq,s} are spin
  independent.
* BSE: with v = (ai|bj) + d_ai d_bj the spin-conserving e-h exchange,
  W_{ij,ab} the screened direct term (A) and W_{ib,aj} its B counterpart,

      singlet  A = De + 2v - W_{ij,ab},   B = 2v - W_{ib,aj}
      triplet  A = De      - W_{ij,ab},   B =    - W_{ib,aj}

  (the spin-flip block of the spin-orbital problem duplicates the triplet).

Only (pm|ai) [nmo^2 o v] and (ij|ab) [o^2 v^2] are needed; both are taken
from eri_mo_transform, so a density-fitted QED-HF (auxbasis=...) runs fully
density-fitted.  The channel toggles include_dse / include_photon and the
eps_QP override follow run_qed_bse.  All orbital energies are *spatial*.
"""
import math

import numpy as np
import scipy.linalg as la

from OmegaQMC.addons.qed_hf import eri_mo_transform
from OmegaQMC.addons.qed_gw import _solve_qed_rpa_eigensystem
from qed_gw_lean import run_qed_evgw_lean

SQ2 = math.sqrt(2.0)


def build_static(qedhf):
    """Integrals shared by every BSE call on this reference (flag independent)."""
    C = qedhf['C']
    no = qedhf['nocc_spatial']
    eps_hf = np.diag(C.T @ qedhf['F'] @ C).copy()
    d = -C.T @ qedhf['dipole_x_lambda_tot'] @ C
    Co, Cv = C[:, :no], C[:, no:]
    Kb = eri_mo_transform(qedhf, C, C, Cv, Co, dse=False)      # (pm|ai)
    Koovv = eri_mo_transform(qedhf, Co, Co, Cv, Cv, dse=False)  # (ij|ab)
    return dict(eps_hf=eps_hf, d=d, Kb=Kb, Koovv=Koovv, no=no,
                w=qedhf['omega'])


def _rpa(st, eps, include_dse, include_photon):
    """Singlet + photon QED-dRPA at orbital energies eps -> (Omega, M[p,m,s])."""
    no, Kb, d, w = st['no'], st['Kb'], st['d'], st['w']
    nmo = eps.size
    nv = nmo - no
    nov = nv * no
    dse = 1.0 if include_dse else 0.0
    d_vo = d[no:, :no].reshape(-1)
    V = Kb[no:, :no].reshape(nov, nov) + dse * np.outer(d_vo, d_vo)
    de = (eps[no:, None] - eps[None, :no]).reshape(-1)
    gph = -math.sqrt(w / 2.0) if include_photon else 0.0
    g = gph * SQ2 * d_vo
    A = np.zeros((nov + 1, nov + 1))
    B = np.zeros_like(A)
    A[:nov, :nov] = np.diag(de) + 2.0 * V
    B[:nov, :nov] = 2.0 * V
    A[:nov, -1] = A[-1, :nov] = g
    B[:nov, -1] = B[-1, :nov] = g
    A[-1, -1] = w
    Om, U, Vb = _solve_qed_rpa_eigensystem(A, B)
    UpV = U + Vb
    Xe = UpV[:nov]
    M = SQ2 * (Kb.reshape(nmo * nmo, nov) @ Xe)
    if include_dse:
        M += SQ2 * np.outer(d.reshape(-1), d_vo @ Xe)
    if include_photon:
        M += np.outer(gph * d.reshape(-1), UpV[-1])
    return Om, M.reshape(nmo, nmo, -1), V


def _blocks(st, eps, include_dse, include_photon):
    """Spin-adapted singlet / triplet A and B blocks (nov x nov, (a,i) order)."""
    no, Kb, d = st['no'], st['Kb'], st['d']
    nmo = eps.size
    nv = nmo - no
    nov = nv * no
    dse = 1.0 if include_dse else 0.0
    Om, M, V = _rpa(st, eps, include_dse, include_photon)
    S = Om.size
    invO = 1.0 / Om

    # W_{ij,ab} = (ij|ab) + d_ij d_ab - 2 sum_s M_ij,s M_ab,s / Om_s
    M_oo = M[:no, :no].reshape(no * no, S)
    M_vv = M[no:, no:].reshape(nv * nv, S)
    W_ijab = (st['Koovv'].reshape(no * no, nv * nv)
              + dse * np.outer(d[:no, :no].reshape(-1), d[no:, no:].reshape(-1))
              - 2.0 * (M_oo * invO) @ M_vv.T).reshape(no, no, nv, nv)
    W_A = W_ijab.transpose(2, 0, 3, 1).reshape(nov, nov)

    # W_{ib,aj} = (ib|aj) + d_ib d_aj - 2 sum_s M_ib,s M_aj,s / Om_s, placed at
    # B_{a,i,b,j}; (ib|aj) = Kb[b,i,a,j], M_ib = M_bi.
    d_vo = d[no:, :no]
    M_vo = M[no:, :no].reshape(nov, S)
    Wc = (-2.0 * (M_vo * invO) @ M_vo.T).reshape(nv, no, nv, no)   # (b,i,a,j)
    W_bi_aj = Kb[no:, :no] + Wc
    if include_dse:
        W_bi_aj = W_bi_aj + np.einsum('bi,aj->biaj', d_vo, d_vo)
    W_B = W_bi_aj.transpose(2, 1, 0, 3).reshape(nov, nov)

    De = np.diag((eps[no:, None] - eps[None, :no]).reshape(-1))
    sym = lambda X: 0.5 * (X + X.T)  # noqa: E731
    A_S = sym(De + 2.0 * V - W_A)
    A_T = sym(De - W_A)
    B_S = sym(2.0 * V - W_B)
    B_T = sym(-W_B)
    return A_S, B_S, A_T, B_T, Om


def _full_roots(A, B):
    """Positive roots of [[A, B], [-B, -A]], ascending (as run_qed_bse)."""
    n = A.shape[0]
    big = np.block([[A, B], [-B, -A]])
    ev = la.eigvals(big)
    re = ev.real
    max_im = float(np.max(np.abs(ev.imag)))
    return np.sort(re[re > 1e-10]), max_im


def run_qed_bse_lean(qedhf, eps_QP=None, include_dse=True,
                     include_photon=True, tda=False, static=None,
                     gw_kwargs=None):
    """Lean full (tda=False) or TDA QED-BSE@QED-evGW.

    Returns dict with spatial 'eps_QP', 'E_gap', 'Omega_S1', 'Omega_T1',
    'E_b' (Ha), 'Omega_S' / 'Omega_T' (all positive roots) and 'max_imag'.
    """
    st = static if static is not None else build_static(qedhf)
    evgw = None
    if eps_QP is None:
        gw = run_qed_evgw_lean(qedhf, mode='evGW', **(gw_kwargs or {}))
        eps_QP, evgw = gw['eps_QP'], gw['evgw']
    eps_QP = np.asarray(eps_QP, dtype=float)
    no = st['no']
    A_S, B_S, A_T, B_T, Om = _blocks(st, eps_QP, include_dse, include_photon)
    if tda:
        OmS, OmT = la.eigvalsh(A_S), la.eigvalsh(A_T)
        max_im = 0.0
    else:
        OmS, imS = _full_roots(A_S, B_S)
        OmT, imT = _full_roots(A_T, B_T)
        max_im = max(imS, imT)
    E_gap = float(np.min(eps_QP[no:]) - np.max(eps_QP[:no]))
    S1, T1 = float(OmS[0]), float(OmT[0])
    return {'eps_QP': eps_QP, 'E_gap': E_gap, 'Omega_S1': S1,
            'Omega_T1': T1, 'E_b': E_gap - S1, 'Omega_S': OmS,
            'Omega_T': OmT, 'Omega_RPA': Om, 'max_imag': max_im, 'evgw': evgw}


def s1_props_lean(qedhf, eps_QP, static=None):
    """(mu_z^2(S1), Delta d_z) from the TDA singlet block with the full
    kernel, as run_qed_binding_basis.s1_props (length gauge, a.u.)."""
    st = static if static is not None else build_static(qedhf)
    no = st['no']
    A_S = _blocks(st, np.asarray(eps_QP, float), True, True)[0]
    _w, X = la.eigh(A_S)
    C = np.asarray(qedhf['C'])
    muz = C.T @ np.asarray(qedhf['mu_z_ao']) @ C
    # spin-orbital singlet amplitude X/sqrt2 on each spin -> sqrt2 * mu.X
    mu_S1 = SQ2 * float(muz[no:, :no].reshape(-1) @ X[:, 0])
    delta_dz = float(muz[no, no] - muz[no - 1, no - 1])
    return mu_S1 ** 2, delta_dz
