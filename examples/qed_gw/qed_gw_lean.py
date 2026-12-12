"""Memory-lean closed-shell QED-evGW, numerically equivalent to
OmegaQMC.addons.qed_gw.run_qed_gw(direct=True) on a restricted QED-HF.

With direct (dRPA) screening and a closed-shell reference, the triplet
spin-orbital RPA modes are uncoupled and carry zero weight in Sigma_c, so
only the singlet + photon RPA (dimension o*v+1) is needed, and only the
(pm|ai) block of the MO integrals (nmo^2*o*v) instead of two nso^4 tensors.
"""
import math

import numpy as np
from scipy import linalg as la

from OmegaQMC.addons.qed_hf import eri_mo_transform
from OmegaQMC.addons.qed_gw import _solve_qed_rpa_eigensystem


def _static(qedhf):
    C = qedhf['C']
    no = qedhf['nocc_spatial']
    eps = np.diag(C.T @ qedhf['F'] @ C).copy()
    d = -C.T @ qedhf['dipole_x_lambda_tot'] @ C
    Co, Cv = C[:, :no], C[:, no:]
    # vbar_(pm,ai) = (pm|ai) + d_pm d_ai   (spatial)
    K = eri_mo_transform(qedhf, C, C, Cv, Co, dse=False)
    K += np.einsum('pm,ai->pmai', d, d[no:, :no])
    return dict(eps=eps, d=d, K=K, no=no, w=qedhf['omega'])


def _rpa(st, eps):
    no, K, d, w = st['no'], st['K'], st['d'], st['w']
    nv = eps.size - no
    nov = nv * no
    dai = d[no:, :no]
    V = K[no:, :no].reshape(nov, nov)              # (ai|bj)+d_ai d_bj
    de = (eps[no:, None] - eps[None, :no]).reshape(-1)
    g = -math.sqrt(w / 2.0) * math.sqrt(2.0) * dai.reshape(-1)
    A = np.zeros((nov + 1, nov + 1))
    B = np.zeros_like(A)
    A[:nov, :nov] = np.diag(de) + 2.0 * V
    B[:nov, :nov] = 2.0 * V
    A[:nov, -1] = A[-1, :nov] = g
    B[:nov, -1] = B[-1, :nov] = g
    A[-1, -1] = w
    # For direct RPA, A-B is diagonal. On a stable reference, use the
    # equivalent symmetric eigenproblem of half the dimension.
    diff = np.append(de, w)
    squared = None
    if np.all(diff > 0.0):
        root = np.sqrt(diff)
        squared, vecs = la.eigh((root[:, None] * (A + B)) * root[None, :], driver='evd')
    if squared is not None and np.all(squared > 0.0):
        Om = np.sqrt(squared)
        UpV = (root[:, None] * vecs) / np.sqrt(Om)
    else:
        Om, U, Vb = _solve_qed_rpa_eigensystem(A, B)
        UpV = U + Vb
    Xe = UpV[:nov].reshape(nv, no, -1)
    M = (math.sqrt(2.0) * np.einsum('pmai,ais->pms', K, Xe, optimize=True)
         + np.einsum('pm,s->pms', -math.sqrt(w / 2.0) * d, UpV[-1]))
    return Om, M


def _newton(e0, weights, poles, eta, start, nmax, tol):
    x = float(start)
    eta2 = eta * eta
    for _ in range(nmax):
        delta = x - poles
        delta2 = delta ** 2
        inv = 1.0 / (delta2 + eta2)
        scaled = weights * inv
        s = np.dot(scaled, delta)
        ds = -np.dot(scaled, (delta2 - eta2) * inv)
        dx = -(x - e0 - s) / (1.0 - ds)
        x += dx
        if abs(dx) < tol:
            break
    return x


def run_qed_evgw_lean(qedhf, eta=1e-3, max_iter=100, tol=1e-7,
                      inner_max=50, inner_tol=1e-9, mode='evGW', max_virtual=None):
    """Solve G0W0 or evGW and report the last evGW energy changes in hartree.

    max_virtual limits updates to the lowest virtual orbitals in evGW.
    Higher virtuals retain their HF spacings and follow the highest updated
    virtual's shift. All orbitals contribute to RPA and the self-energy.
    """
    if max_iter < 1 or (max_virtual is not None and max_virtual < 1):
        raise ValueError('max_iter and max_virtual must be positive')
    st = _static(qedhf)
    no, eps_hf = st['no'], st['eps']
    nupdate = eps_hf.size
    if max_virtual is not None and mode != 'G0W0':
        nupdate = min(nupdate, no + max_virtual)
    e = eps_hf.copy()
    occ = (np.arange(e.size) < no)[:, None]
    for iteration in range(1, (1 if mode == 'G0W0' else max_iter) + 1):
        Om, M = _rpa(st, e)
        poles = (e[:, None] + np.where(occ, -Om, Om)).ravel()
        new = np.empty_like(e)
        for p in range(nupdate):
            new[p] = _newton(eps_hf[p], M[p].ravel() ** 2, poles, eta, e[p],
                             inner_max, inner_tol)
        if nupdate < e.size:
            shift = new[nupdate - 1] - eps_hf[nupdate - 1]
            new[nupdate:] = eps_hf[nupdate:] + shift
        step = np.abs(new - e)
        largest = int(np.argmax(step[:nupdate]))
        e = new
        if step[largest] < tol:
            break
    result = {'eps_HF': eps_hf, 'eps_QP': e}
    if mode != 'G0W0':
        result['evgw'] = {
            'iterations': iteration, 'max_iter': max_iter, 'tol_Ha': tol,
            'converged': bool(step[largest] < tol),
            'max_step_Ha': float(step[largest]),
            'max_step_orbital': largest + 1,
            'max_step_orbital_HF_Ha': float(eps_hf[largest]),
            'homo_step_Ha': float(step[no - 1]),
            'lumo_step_Ha': float(step[no]),
            'updated_virtuals': nupdate - no, 'total_virtuals': e.size - no,
        }
    return result
