"""Additional checks requested in the second review round (Reviewer 2).

Part A  origin (translation) test for water/cc-pVDZ: the molecule is
        rigidly translated with respect to the fixed dipole origin and
        Koopmans, Sigma_c, G0W0, evGW, Delta-QED-HF and Delta-QED-CCSD
        IP/EA shifts and the folded QED-BSE S1/T1 shifts are recomputed.
Part B  HOMO satellite of water at G0W0 and evGW, and its visibility
        when the photon-dominated pole of W is given a cavity linewidth
        kappa (Omega_ph -> Omega_ph - i kappa/2).
Part C  NH3/cc-pVDZ at omega_cav = 11.31 eV, lambda = 0.05: shift of
        the S1-connected root for kernels that differ only in where the
        photon and the DSE enter, all with the same lambda = 0.05 evGW
        quasiparticle energies.
Part D  representative g/omega_cav for the lambda values used.

Usage: python run_qed_referee2_checks.py [A] [B] [C] [D]
Results: qed_referee2_checks_results.json
"""
import json
import math
import sys

import numpy as np
import scipy.linalg as la
from pyscf import gto

from OmegaQMC.addons.qed_hf import run_qed_hf
from OmegaQMC.addons.qed_uhf import run_qed_uhf
from OmegaQMC.addons.qed_ccsd import run_qed_ccsd
from OmegaQMC.addons.qed_gw import (run_qed_gw, _build_static_quantities,
                                    _rpa_at_eps, _eval_sigma,
                                    _solve_qed_rpa_eigensystem)
from OmegaQMC.addons.qed_bse import (run_qed_bse, _eh_exchange_kernel,
                                     _W_static)

EV = 27.211386245988
OMEGA = 0.415668
ANG = 1.0 / 0.52917721092

_h2o_half = math.radians(104.5 / 2.0)
_nh3_rho, _nh3_z = 0.93786, -0.38129
_ch4_t = 1.087 / math.sqrt(3.0)
GEOM = {
    'CH4': [['C', (0.0, 0.0, 0.0)],
            ['H', (_ch4_t, _ch4_t, _ch4_t)],
            ['H', (_ch4_t, -_ch4_t, -_ch4_t)],
            ['H', (-_ch4_t, _ch4_t, -_ch4_t)],
            ['H', (-_ch4_t, -_ch4_t, _ch4_t)]],
    'H2O': [['O', (0.0, 0.0, 0.0)],
            ['H', (math.sin(_h2o_half), 0.0, -math.cos(_h2o_half))],
            ['H', (-math.sin(_h2o_half), 0.0, -math.cos(_h2o_half))]],
    'NH3': [['N', (0.0, 0.0, 0.0)],
            ['H', (_nh3_rho, 0.0, _nh3_z)],
            ['H', (-0.5 * _nh3_rho, 0.8660254 * _nh3_rho, _nh3_z)],
            ['H', (-0.5 * _nh3_rho, -0.8660254 * _nh3_rho, _nh3_z)]],
}


def build(name, basis, charge=0, spin=0, shift=(0.0, 0.0, 0.0)):
    """Nuclear centre of mass at `shift` (Angstrom) from the dipole origin."""
    mol = gto.M(atom=GEOM[name], basis=basis, unit='Angstrom',
                charge=charge, spin=spin, symmetry=False, verbose=0)
    m = mol.atom_mass_list()
    xyz = mol.atom_coords()
    com = m @ xyz / m.sum()
    mol.set_geom_(xyz - com + np.asarray(shift) * ANG, unit='Bohr',
                  symmetry=False)
    return mol


# --------------------------------------------------------------------------
# Part A
# --------------------------------------------------------------------------
def part_A(basis='cc-pVDZ', do_cc=True):
    shifts = [(0, 0, 0), (0, 0, 1.0), (0, 0, -1.0), (0, 0, 2.0), (2.0, 0, 0)]
    res = {}
    for sh in shifts:
        key = f"{sh[0]:+.1f},{sh[1]:+.1f},{sh[2]:+.1f}"
        row = {}
        for lam in (0.0, 0.05):
            cv = (0.0, 0.0, lam)
            qh = run_qed_hf(build('H2O', basis, shift=sh), OMEGA, cv, tol=1e-12)
            no = qh['nocc_spatial']
            h, l = no - 1, no
            g0 = run_qed_gw(qh, mode='G0W0', verbose=False)
            ev = run_qed_gw(qh, mode='evGW', verbose=False)
            st = _build_static_quantities(qh)
            d = st['so']['d_so']
            r = {
                'koop_IP': -g0['eps_HF'][h] * EV, 'koop_EA': -g0['eps_HF'][l] * EV,
                'g0w0_IP': -g0['eps_QP'][h] * EV, 'g0w0_EA': -g0['eps_QP'][l] * EV,
                'evgw_IP': -ev['eps_QP'][h] * EV, 'evgw_EA': -ev['eps_QP'][l] * EV,
                'sigc_g0w0_H': g0['Sigma_c'][h].real * EV,
                'sigc_g0w0_L': g0['Sigma_c'][l].real * EV,
                'd_HH': float(d[2 * h, 2 * h]), 'd_LL': float(d[2 * l, 2 * l]),
            }
            # Delta-QED-HF / CCSD with each charge sector in its own CS frame
            E_hf = qh['E_qed_hf']
            if do_cc:
                E_cc = run_qed_ccsd(qh, max_iter=300, verbose=False)['E_qed_ccsd_total']
            for lab, q in (('cat', 1), ('ani', -1)):
                u = run_qed_uhf(build('H2O', basis, charge=q, spin=1, shift=sh),
                                OMEGA, cv, verbose=False, tol=1e-12)
                sgn = 1 if q == 1 else -1
                r[f'dHF_{"IP" if q == 1 else "EA"}'] = sgn * (u['E_qed_uhf'] - E_hf) * EV
                if do_cc:
                    c = run_qed_ccsd(u, max_iter=300, verbose=False)
                    r[f'dCC_{"IP" if q == 1 else "EA"}'] = sgn * (c['E_qed_ccsd_total'] - E_cc) * EV
            b = run_qed_bse(qh, tda=False, eps_QP=ev['eps_GW_all'], verbose=False)
            r['S1'] = b['Omega_S1'] * EV
            r['T1'] = b['Omega_T1'] * EV
            r['Egap'] = b['E_gap'] * EV
            row[str(lam)] = r
            print(sh, lam, {k: round(v, 4) for k, v in r.items()}, flush=True)
        row['shift'] = {k: (row['0.05'][k] - row['0.0'][k]) * 1000.0
                        for k in row['0.0'] if not k.startswith('d_')}
        res[key] = row
    return res


# --------------------------------------------------------------------------
# Part B
# --------------------------------------------------------------------------
def _spectral(qh, eps_used, eps_anchor, p_so, grid, eta, kappa,
              drop_photon=False):
    """A_p(w) with Sigma_c built from (eps_used, W(eps_used)); the photon-
    dominated pole carries an extra half-width kappa/2."""
    st = _build_static_quantities(qh)
    Om, M, XpY_p = _rpa_at_eps(st, eps_used, full_output=True)
    pw = XpY_p ** 2
    nocc = st['so']['nocc']
    Msq = M[p_so] ** 2
    if drop_photon:
        Msq = Msq.copy()
        Msq[:, int(np.argmax(pw))] = 0.0
    eta_m = eta + 0.5 * kappa * pw
    occ = (np.arange(Msq.shape[0]) < nocc)[:, None]
    A = np.empty_like(grid)
    for k, w in enumerate(grid):
        den = np.where(occ, w - eps_used[:, None] + Om[None, :] + 1j * eta_m,
                       w - eps_used[:, None] - Om[None, :] + 1j * eta_m)
        sig = np.sum(Msq / den)
        A[k] = -(1.0 / (w - eps_anchor[p_so] - sig)).imag / np.pi
    m_ph = int(np.argmax(pw))
    return A, Om, pw, m_ph


def part_B(basis='cc-pVDZ'):
    out = {}
    grid = np.linspace(-32.0, -8.0, 24001) / EV
    for lam in (0.05, 0.10):
        qh = run_qed_hf(build('H2O', basis), OMEGA, (0, 0, lam), tol=1e-12)
        h_so = 2 * (qh['nocc_spatial'] - 1)
        st = _build_static_quantities(qh)
        eps_hf = st['eps_HF']
        ev = run_qed_gw(qh, mode='evGW', verbose=False)
        g0 = run_qed_gw(qh, mode='G0W0', verbose=False)
        flav = {'G0W0': eps_hf, 'evGW': np.asarray(ev['eps_GW_all'])}
        for name, eps_used in flav.items():
            for kappa_ev in (0.0, 0.1, 0.5, 1.0):
                A, Om, pw, m_ph = _spectral(qh, eps_used, eps_hf, h_so, grid,
                                            5e-3, kappa_ev / EV)
                win = (grid > -30 / EV) & (grid < -18 / EV)
                qpw = grid > -16 / EV
                Ab = _spectral(qh, eps_used, eps_hf, h_so, grid, 5e-3,
                               kappa_ev / EV, drop_photon=True)[0]
                Ex = A - Ab                      # satellite (photon) part
                i_sat = np.argmax(np.where(win, Ex, 0))
                i_qp = np.argmax(np.where(qpw, A, 0))
                wsat = float(np.trapezoid(Ex[win], grid[win]))
                rec = {
                    'qp_peak_eV': grid[i_qp] * EV, 'sat_peak_eV': grid[i_sat] * EV,
                    'separation_eV': (grid[i_qp] - grid[i_sat]) * EV,
                    'sat_weight': wsat, 'sat_height': float(Ex[i_sat]),
                    'background_height': float(Ab[i_sat]),
                    'sat_to_background': float(Ex[i_sat] / Ab[i_sat]),
                    'qp_height': float(A[i_qp]),
                    'height_ratio': float(Ex[i_sat] / A[i_qp]),
                    'omega_ph_eV': float(Om[m_ph] * EV),
                    'photon_weight': float(pw[m_ph]),
                    'eps_used_H_eV': float(eps_used[h_so] * EV),
                }
                out[f'{name}/lam={lam}/kappa={kappa_ev}'] = rec
                print(name, lam, kappa_ev, {k: float('%.4g' % v) for k, v in rec.items()},
                      flush=True)
        out[f'qp/lam={lam}'] = {'g0w0_H_eV': g0['eps_QP'][qh['nocc_spatial'] - 1] * EV,
                                'evgw_H_eV': ev['eps_QP'][qh['nocc_spatial'] - 1] * EV}
    return out


def part_F(basis='cc-pVDZ', lam=0.05):
    """Origin dependence of the HOMO sideband (position and weight)."""
    out = {}
    grid = np.linspace(-32.0, -8.0, 24001) / EV
    for dz in (0.0, 0.5, 1.0, -1.0):
        qh = run_qed_hf(build('H2O', basis, shift=(0, 0, dz)), OMEGA,
                        (0, 0, lam), tol=1e-12)
        h_so = 2 * (qh['nocc_spatial'] - 1)
        st = _build_static_quantities(qh)
        eps_hf = st['eps_HF']
        ev = np.asarray(run_qed_gw(qh, mode='evGW', verbose=False)['eps_GW_all'])
        for name, eps_used in (('G0W0', eps_hf), ('evGW', ev)):
            A, Om, pw, m_ph = _spectral(qh, eps_used, eps_hf, h_so, grid, 5e-3, 0.0)
            Ab = _spectral(qh, eps_used, eps_hf, h_so, grid, 5e-3, 0.0,
                           drop_photon=True)[0]
            Ex = A - Ab
            win = (grid > -30 / EV) & (grid < -18 / EV)
            i = np.argmax(np.where(win, Ex, 0))
            Om2, M = _rpa_at_eps(st, eps_used)
            rec = {'sat_peak_eV': grid[i] * EV,
                   'sat_weight': float(np.trapezoid(Ex[win], grid[win])),
                   'M2_HH_ph': float(M[h_so, h_so, m_ph] ** 2),
                   'd_HH': float(st['so']['d_so'][h_so, h_so])}
            out[f'{name}/dz={dz}'] = rec
            print(name, dz, rec, flush=True)
    return out


def part_G(basis='cc-pVDZ', lam=0.05):
    """Translation test with the orbitals held fixed at their COM-frame
    canonical form: isolates the effect of the canonical-orbital rotation
    that translation induces in the diagonal (eigenvalue-only) GW/BSE."""
    qh0 = run_qed_hf(build('H2O', basis), OMEGA, (0, 0, 0.0), tol=1e-12)
    h = qh0['nocc_spatial'] - 1
    ev0 = run_qed_gw(qh0, mode='evGW', verbose=False)
    b0 = run_qed_bse(qh0, tda=False, eps_QP=ev0['eps_GW_all'], verbose=False)
    base = dict(IP=-ev0['eps_QP'][h] * EV, EA=-ev0['eps_QP'][h + 1] * EV,
                S1=b0['Omega_S1'] * EV, T1=b0['Omega_T1'] * EV)
    C_com = np.array(run_qed_hf(build('H2O', basis), OMEGA, (0, 0, lam),
                                tol=1e-12)['C'])
    out = {}
    for dz in (0.0, 1.0, -1.0, 2.0):
        qh = run_qed_hf(build('H2O', basis, shift=(0, 0, dz)), OMEGA,
                        (0, 0, lam), tol=1e-12)
        qh['C'] = C_com.copy()     # AO functions move with the nuclei
        ev = run_qed_gw(qh, mode='evGW', verbose=False)
        b = run_qed_bse(qh, tda=False, eps_QP=ev['eps_GW_all'], verbose=False)
        r = dict(IP=-ev['eps_QP'][h] * EV, EA=-ev['eps_QP'][h + 1] * EV,
                 S1=b['Omega_S1'] * EV, T1=b['Omega_T1'] * EV)
        out[str(dz)] = {k: (r[k] - base[k]) * 1000 for k in r}
        print(dz, out[str(dz)], flush=True)
    return out


# --------------------------------------------------------------------------
# Part C
# --------------------------------------------------------------------------
def _kernel_roots(qh, eps, photon_in_W=True, dse_dir=True, dse_x=True,
                  explicit=False, rpa_dse=True):
    """Full (non-TDA) BSE on fixed QP energies `eps`.

    photon_in_W : photon pole included in the screening of W^stat
    dse_dir     : direct DSE d_ij d_ab kept in the bare part of W^stat
    dse_x       : exchange-channel DSE d_ai d_bj kept in the e-h kernel
    explicit    : photon kept as an explicit configuration (g_ai)
    The DSE blocks of the RPA that generates W are always kept."""
    st = _build_static_quantities(qh, direct=True, include_dse=rpa_dse,
                                  include_photon=photon_in_W)
    Om, M = _rpa_at_eps(st, eps)
    so = st['so']
    if not rpa_dse:          # every cavity term off in the kernel
        dse_dir = dse_x = False
    no, ns = so['nocc'], so['nso']
    nv = ns - no
    nov = nv * no
    d = so['d_so']
    dvo = d[no:, :no]
    KxA = _eh_exchange_kernel(st, 'aj,ib')
    KxB = _eh_exchange_kernel(st, 'ab,ij')
    WA = _W_static(st, Om, M, 'ij,ab').transpose(2, 0, 3, 1)
    WB = _W_static(st, Om, M, 'ib,aj').transpose(2, 0, 1, 3)
    if not dse_x and rpa_dse:
        xx = np.einsum('ai,bj->aibj', dvo, dvo)
        KxA = KxA - xx
        KxB = KxB - xx
    if not dse_dir and rpa_dse:
        WA = WA - np.einsum('ij,ab->aibj', d[:no, :no], d[no:, no:])
        WB = WB - np.einsum('ib,aj->aibj', d[:no, no:], d[no:, :no])
    A = (KxA - WA).reshape(nov, nov)
    A += np.diag((eps[no:, None] - eps[None, :no]).reshape(-1))
    B = (KxB - WB).reshape(nov, nov)
    A = 0.5 * (A + A.T)
    B = 0.5 * (B + B.T)
    if explicit:
        g = -math.sqrt(qh['omega'] / 2.0) * dvo.reshape(nov)
        Ab = np.zeros((nov + 1, nov + 1)); Bb = np.zeros_like(Ab)
        Ab[:nov, :nov], Bb[:nov, :nov] = A, B
        Ab[:nov, -1] = Ab[-1, :nov] = g
        Bb[:nov, -1] = Bb[-1, :nov] = g
        Ab[-1, -1] = qh['omega']
        W, U, V = _solve_qed_rpa_eigensystem(Ab, Bb)
        T = (U + V)
        pw = T[-1, :] ** 2
        Te = T[:nov, :]
    else:
        W, U, V = _solve_qed_rpa_eigensystem(A, B)
        Te = U + V
        pw = np.zeros_like(W)
    o = np.argsort(W)
    W, Te, pw = W[o], Te[:, o], pw[o]
    T4 = Te.reshape(nv, no, -1)
    nrm = np.sqrt(np.einsum('ain,ain->n', T4, T4)) + 1e-30
    wS = 0.5 * np.sum((T4[0::2, 0::2] + T4[1::2, 1::2]) ** 2, axis=(0, 1)) / nrm ** 2
    return W, wS, pw, T4


def _singlets(W, wS, pw, n=4):
    return [k for k in range(len(W)) if wS[k] > 0.5 and pw[k] < 0.3][:n]


def _S1(W, wS, pw):
    for k in range(len(W)):
        if wS[k] > 0.5 and pw[k] < 0.3:
            return k
    raise RuntimeError('no S1')


def part_C(basis='cc-pVDZ', name='NH3', pol=2):
    out = {}
    lam = 0.05
    cv = [0.0, 0.0, 0.0]
    cv[pol] = lam
    qh0 = run_qed_hf(build(name, basis), OMEGA, (0, 0, 0.0), tol=1e-12)
    qh = run_qed_hf(build(name, basis), OMEGA, tuple(cv), tol=1e-12)
    ev0 = np.asarray(run_qed_gw(qh0, mode='evGW', verbose=False)['eps_GW_all'])
    ev = np.asarray(run_qed_gw(qh, mode='evGW', verbose=False)['eps_GW_all'])
    variants = {
        # cavity-free kernel on the cavity-dressed QP energies: the QP
        # channel of Table 3 (all kernel cavity terms off, incl. RPA DSE)
        'elec': dict(rpa_dse=False, photon_in_W=False),
        'QP_only': dict(photon_in_W=False, dse_dir=False, dse_x=False),
        'folded': dict(photon_in_W=True, dse_dir=True, dse_x=True),
        'folded_no_dse_x': dict(photon_in_W=True, dse_dir=True, dse_x=False),
        'dse_x_only': dict(photon_in_W=False, dse_dir=False, dse_x=True),
        'explicit': dict(photon_in_W=False, dse_dir=True, dse_x=True, explicit=True),
        'combined': dict(photon_in_W=True, dse_dir=True, dse_x=True, explicit=True),
    }
    # bare reference: lambda = 0 everything
    W0, wS0, pw0, T0 = _kernel_roots(qh0, ev0, photon_in_W=False,
                                     dse_dir=False, dse_x=False)
    k0 = _S1(W0, wS0, pw0)
    out['S1_lambda0_eV'] = W0[k0] * EV
    for name, kw in variants.items():
        W, wS, pw, T = _kernel_roots(qh, ev, **kw)
        k = _S1(W, wS, pw)
        out[name] = {'S1_eV': W[k] * EV, 'photon_weight': float(pw[k]),
                     'shift_vs_bare_meV': (W[k] - W0[k0]) * EV * 1000}
    ref = out['elec']['S1_eV']
    for name in variants:
        out[name]['kernel_shift_meV'] = (out[name]['S1_eV'] - ref) * 1000
    # first-order estimate of the exchange-channel DSE and of its dynamic
    # photon-dressed counterpart for the S1 transition vector
    W, wS, pw, T = _kernel_roots(qh, ev, photon_in_W=False, dse_dir=False,
                                 dse_x=False)
    k = _S1(W, wS, pw)
    so = _build_static_quantities(qh)['so']
    dvo = so['d_so'][so['nocc']:, :so['nocc']]
    x = float(np.einsum('ai,ai->', dvo, T[:, :, k]))
    Om = W[k]
    out['first_order'] = {
        'dse_x_meV': x * x * EV * 1000,
        'photon_factor': Om ** 2 / (Om ** 2 - OMEGA ** 2),
        'dse_x_plus_photon_meV': x * x * Om ** 2 / (Om ** 2 - OMEGA ** 2) * EV * 1000,
        'g_eV': abs(math.sqrt(OMEGA / 2.0) * x) * EV,
        'mu2_S1': (x / lam) ** 2,
    }
    for kk, vv in out.items():
        print(kk, vv, flush=True)
    return out


# --------------------------------------------------------------------------
# Part D
# --------------------------------------------------------------------------
def part_D(basis='cc-pVDZ'):
    """g = lambda sqrt(omega/2) |mu_z| for the bright z transition at
    resonance (from the two-level law Omega_R = 2g)."""
    out = {}
    cases = {'H2O full-RPA A1 (11.31 eV, f=?)': None}
    # transition dipoles from the full-RPA / BSE bright states quoted in the paper
    for name, (om_ev, f) in {
            'H2O/STO-3G BSE A1 (FCI benchmark)': (15.606, 0.066),
    }.items():
        om = om_ev / EV
        mu2 = 3 * f / (2 * om)
        for lam in (0.025, 0.05, 0.075, 0.10):
            g = lam * math.sqrt(om / 2) * math.sqrt(mu2)
            out[f'{name}/lam={lam}'] = {'g_eV': g * EV, 'g_over_w': g / om}
    return out


# --------------------------------------------------------------------------
# Part H
# --------------------------------------------------------------------------
def part_H(basis='cc-pVDZ', lam=0.05):
    """Translation test of the folded, explicit, and combined kernels
    (water, z-polarized) on the evGW energies of each frame.  The explicit
    kernel has no photon in W, so the static photon term +d_ii d_aa that
    balances the polaron shifts of the evGW energies is missing."""
    variants = {
        'folded': dict(photon_in_W=True, dse_dir=True, dse_x=True),
        'explicit': dict(photon_in_W=False, dse_dir=True, dse_x=True,
                         explicit=True),
        'combined': dict(photon_in_W=True, dse_dir=True, dse_x=True,
                         explicit=True),
    }

    def roots(qh, eps, kw):
        W, wS, pw, _ = _kernel_roots(qh, eps, **kw)
        s = next(k for k in range(len(W)) if wS[k] > 0.5 and pw[k] < 0.3)
        t = next(k for k in range(len(W)) if wS[k] < 0.5 and pw[k] < 0.3)
        return W[s] * EV, W[t] * EV, float(pw[s])

    out = {}
    for dz in (0.0, 1.0, -1.0, 2.0):
        qh0 = run_qed_hf(build('H2O', basis, shift=(0, 0, dz)), OMEGA,
                         (0, 0, 0.0), tol=1e-12)
        ev0 = np.asarray(run_qed_gw(qh0, mode='evGW', verbose=False)['eps_GW_all'])
        S0, T0, _ = roots(qh0, ev0, variants['folded'])
        qh = run_qed_hf(build('H2O', basis, shift=(0, 0, dz)), OMEGA,
                        (0, 0, lam), tol=1e-12)
        ev = np.asarray(run_qed_gw(qh, mode='evGW', verbose=False)['eps_GW_all'])
        row = {}
        for name, kw in variants.items():
            S, T, pw = roots(qh, ev, kw)
            row[name] = {'dS1_meV': (S - S0) * 1000, 'dT1_meV': (T - T0) * 1000,
                         'photon_weight_S1': pw}
        out[str(dz)] = row
        print(dz, row, flush=True)
    return out


# --------------------------------------------------------------------------
# Part I
# --------------------------------------------------------------------------
def part_I(basis='cc-pVDZ'):
    """Visibility of the evGW HOMO sideband against the full valence
    spectrum: the four valence bands (1b1, 3a1, 1b2, 2a1), each with its own
    replica, all with the same Lorentzian eta as in part B."""
    out = {}
    grid = np.linspace(-32.0, -8.0, 24001) / EV
    win = (grid > -30 / EV) & (grid < -18 / EV)
    for lam in (0.05, 0.10):
        qh = run_qed_hf(build('H2O', basis), OMEGA, (0, 0, lam), tol=1e-12)
        st = _build_static_quantities(qh)
        eps_hf = st['eps_HF']
        ev = np.asarray(run_qed_gw(qh, mode='evGW', verbose=False)['eps_GW_all'])
        no = qh['nocc_spatial']
        bands = {'1b1': 2 * (no - 1), '3a1': 2 * (no - 2),
                 '1b2': 2 * (no - 3), '2a1': 2 * (no - 4)}
        spec = {b: (_spectral(qh, ev, eps_hf, p, grid, 5e-3, 0.0)[0],
                    _spectral(qh, ev, eps_hf, p, grid, 5e-3, 0.0,
                              drop_photon=True)[0]) for b, p in bands.items()}
        A, Ab = spec['1b1']
        Ex = A - Ab
        i = int(np.argmax(np.where(win, Ex, 0)))
        others = float(sum(spec[b][0][i] for b in bands if b != '1b1'))
        rec = {'sat_peak_eV': grid[i] * EV, 'sat_height': float(Ex[i]),
               'homo_background': float(Ab[i]), 'other_bands': others,
               'r_homo': float(Ex[i] / Ab[i]),
               'r_total': float(Ex[i] / (Ab[i] + others))}
        for b, p in bands.items():
            rec[f'eps_{b}_eV'] = float(ev[p] * EV)
            if b in ('3a1', '1b2'):      # 2a1 replica lies below the grid
                E = spec[b][0] - spec[b][1]
                sel = (grid < (ev[p] * EV - 8) / EV)
                j = int(np.argmax(np.where(sel, E, 0)))
                rec[f'replica_{b}_eV'] = grid[j] * EV
                rec[f'replica_{b}_height'] = float(E[j])
        out[f'lam={lam}'] = rec
        print(lam, rec, flush=True)
    return out


# --------------------------------------------------------------------------
# Part J
# --------------------------------------------------------------------------
def part_J(basis='cc-pVDZ', lam=0.05):
    """CH4 in a z-cavity: kernel shift of the z-bright component of the
    T2 exciton (largest transition dipole along z among the low singlets),
    relative to the cavity-free kernel on the same evGW energies."""
    qh = run_qed_hf(build('CH4', basis), OMEGA, (0, 0, lam), tol=1e-12)
    ev = np.asarray(run_qed_gw(qh, mode='evGW', verbose=False)['eps_GW_all'])
    so = _build_static_quantities(qh)['so']
    dvo = so['d_so'][so['nocc']:, :so['nocc']]
    variants = {
        'elec': dict(rpa_dse=False, photon_in_W=False),
        'folded': dict(photon_in_W=True, dse_dir=True, dse_x=True),
        'explicit': dict(photon_in_W=False, dse_dir=True, dse_x=True,
                         explicit=True),
        'combined': dict(photon_in_W=True, dse_dir=True, dse_x=True,
                         explicit=True),
    }
    out = {}
    for name, kw in variants.items():
        W, wS, pw, T = _kernel_roots(qh, ev, **kw)
        sing = [k for k in range(len(W)) if wS[k] > 0.5 and pw[k] < 0.3][:6]
        dz = [abs(float(np.einsum('ai,ai->', dvo, T[:, :, k]))) /
              (np.sqrt(np.einsum('ai,ai->', T[:, :, k], T[:, :, k])) + 1e-30)
              for k in sing]
        kb = sing[int(np.argmax(dz))]
        out[name] = {'zbright_eV': W[kb] * EV,
                     'S1_eV': W[sing[0]] * EV,
                     'photon_weight_zbright': float(pw[kb])}
    ref = out['elec']['zbright_eV']
    for name in variants:
        out[name]['zbright_kernel_shift_meV'] = (out[name]['zbright_eV'] - ref) * 1000
    print(out, flush=True)
    return out


if __name__ == '__main__':
    parts = sys.argv[1:] or ['A', 'B', 'C']
    fn = 'qed_referee2_checks_results' + ('_' + '_'.join(sys.argv[1:]) if sys.argv[1:] else '') + '.json'
    try:
        res = json.load(open(fn))
    except Exception:
        res = {}
    for p in parts:
        if p == 'Caug':
            res['Caug'] = part_C(basis='aug-cc-pVDZ')
            json.dump(res, open(fn, 'w'), indent=1, default=float)
            continue
        if p == 'E':      # other polarization directions
            res['E'] = {f'{m}/pol={ax}': part_C(name=m, pol=i)
                        for m, ax, i in (('H2O', 'y', 1), ('H2O', 'x', 0),
                                         ('NH3', 'x', 0), ('H2O', 'z', 2),
                                         ('CH4', 'z', 2))}
            json.dump(res, open(fn, 'w'), indent=1, default=float)
            continue
        res[p] = {'A': part_A, 'B': part_B, 'C': part_C, 'D': part_D,
                  'F': part_F, 'G': part_G, 'H': part_H, 'I': part_I, 'J': part_J}[p]()
        json.dump(res, open(fn, 'w'), indent=1, default=float)
