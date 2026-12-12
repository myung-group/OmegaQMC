"""Table 3 (tab:excitonchannel) and SI Table S11 (tab:kernelchannels) rows recomputed with folded / explicit / combined kernels.

Same geometries and conventions as run_qed_binding_ph3.py (cc-pVDZ, COM origin,
z-polarized, omega_cav = 0.415668 Ha, lambda = 0.05, full BSE on evGW QP).
All kernels at lambda = 0.05 use the same lambda = 0.05 evGW QP energies.
dE_b(variant) = dE_gap - [Omega_S1(variant, lam) - Omega_S1(lam=0)].
"""
import json, math, os, sys
import numpy as np
from pyscf import gto
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_qed_referee2_checks import _kernel_roots, _S1  # has __main__ guard
from OmegaQMC.addons.qed_hf import run_qed_hf
from OmegaQMC.addons.qed_gw import run_qed_gw, _build_static_quantities

EV = 27.211386245988
OMEGA = 0.415668
LAM = 0.05


def c3v(heavy, r, angle_deg):
    ang = math.radians(angle_deg)
    cth = math.sqrt((0.5 + math.cos(ang)) / 1.5)
    sth = math.sqrt(1.0 - cth ** 2)
    rho, z = r * sth, -r * cth
    return [[heavy, (0.0, 0.0, 0.0)], ['H', (rho, 0.0, z)],
            ['H', (-0.5 * rho, 0.8660254 * rho, z)],
            ['H', (-0.5 * rho, -0.8660254 * rho, z)]]


_h = math.radians(104.5 / 2.0)
_t = 1.087 / math.sqrt(3.0)
GEOM = {
    'H2O': [['O', (0, 0, 0)], ['H', (math.sin(_h), 0, -math.cos(_h))],
            ['H', (-math.sin(_h), 0, -math.cos(_h))]],
    'HF': [['F', (0, 0, 0)], ['H', (0, 0, 0.917)]],
    # NH3: rounded coordinates shared with run_qed_ipea_benchmark.py and the
    # Delta-QED-CCSD/DMRG anchors (r = 1.0124 A, HNH = 106.69 deg).
    'NH3': [['N', (0.0, 0.0, 0.0)],
            ['H', (0.93786, 0.0, -0.38129)],
            ['H', (-0.5 * 0.93786, 0.8660254 * 0.93786, -0.38129)],
            ['H', (-0.5 * 0.93786, -0.8660254 * 0.93786, -0.38129)]],
    'CH4': [['C', (0, 0, 0)], ['H', (_t, _t, _t)], ['H', (_t, -_t, -_t)],
            ['H', (-_t, _t, -_t)], ['H', (-_t, -_t, _t)]],
    'PH3': c3v('P', 1.4200, 93.345),
}

VARIANTS = {
    'elec': dict(rpa_dse=False, photon_in_W=False),
    'folded': dict(photon_in_W=True, dse_dir=True, dse_x=True),
    'folded_no_dse_x': dict(photon_in_W=True, dse_dir=True, dse_x=False),
    'explicit': dict(photon_in_W=False, dse_dir=True, dse_x=True, explicit=True),
    'combined': dict(photon_in_W=True, dse_dir=True, dse_x=True, explicit=True),
}


def build(name):
    mol = gto.M(atom=GEOM[name], basis='cc-pVDZ', unit='Angstrom',
                symmetry=False, verbose=0)
    m = mol.atom_mass_list(); xyz = mol.atom_coords()
    mol.set_geom_(xyz - m @ xyz / m.sum(), unit='Bohr', symmetry=False)
    return mol


out = {}
names = sys.argv[1:] or list(GEOM)
for name in names:
    mol = build(name)
    qh0 = run_qed_hf(mol, OMEGA, (0, 0, 0.0), tol=1e-12, verbose=False)
    qh1 = run_qed_hf(mol, OMEGA, (0, 0, LAM), tol=1e-12, verbose=False)
    g0 = run_qed_gw(qh0, mode='evGW', verbose=False)
    g1 = run_qed_gw(qh1, mode='evGW', verbose=False)
    e0 = np.asarray(g0['eps_GW_all']); e1 = np.asarray(g1['eps_GW_all'])
    h = qh0['nocc_spatial'] - 1
    gap0 = (e0[2 * h + 2] - e0[2 * h]) * EV     # spin-orbital LUMO - HOMO
    gap1 = (e1[2 * h + 2] - e1[2 * h]) * EV
    W0, wS0, pw0, _ = _kernel_roots(qh0, e0, photon_in_W=False, dse_dir=False, dse_x=False)
    S10 = W0[_S1(W0, wS0, pw0)] * EV
    row = {'gap0_eV': gap0, 'S1_0_eV': S10, 'Eb0_eV': gap0 - S10,
           'dgap_meV': (gap1 - gap0) * 1e3}
    for v, kw in VARIANTS.items():
        W, wS, pw, _ = _kernel_roots(qh1, e1, **kw)
        k = _S1(W, wS, pw)
        dS1 = (W[k] * EV - S10) * 1e3
        row[v] = {'S1_eV': W[k] * EV, 'photon_weight': float(pw[k]),
                  'dS1_meV': dS1, 'dEb_meV': row['dgap_meV'] - dS1}
    for v in ('folded', 'folded_no_dse_x', 'explicit', 'combined'):
        row[v]['dEb_ker_meV'] = row[v]['dEb_meV'] - row['elec']['dEb_meV']
    # first-order exchange-channel DSE and its dynamical dressing (as part_C)
    W, wS, pw, T = _kernel_roots(qh1, e1, photon_in_W=False, dse_dir=False, dse_x=False)
    k = _S1(W, wS, pw)
    so = _build_static_quantities(qh1)['so']
    x = float(np.einsum('ai,ai->', so['d_so'][so['nocc']:, :so['nocc']], T[:, :, k]))
    Om = W[k]
    row['first_order'] = {'dse_x_meV': x * x * EV * 1e3,
                          'dressed_meV': x * x * Om**2 / (Om**2 - OMEGA**2) * EV * 1e3,
                          'mu2_S1': (x / LAM) ** 2}
    out[name] = row
    print(name, json.dumps({k: (round(v['dEb_meV'], 1), round(v.get('dEb_ker_meV', 0), 1),
                                round(v['photon_weight'], 4))
                            for k, v in row.items() if isinstance(v, dict) and 'dEb_meV' in v}),
          row['first_order'], flush=True)

fn = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  'qed_table3_kernels_results' + ('_' + '_'.join(sys.argv[1:]) if sys.argv[1:] else '') + '.json')
json.dump(out, open(fn, 'w'), indent=1)
