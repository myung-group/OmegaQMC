"""Gauge-origin test of the QED-GW IP/EA shifts of NaF and NaCl.

The Delta-methods are origin-invariant; Koopmans energies are not
(re-displacement 1/2 d_pp^2). If evGW fully restores the re-displacement,
its shifts are origin-independent. Origins along z: nuclear centre of mass
(reference run in qed_nax_deprince_results.json), the QED-HF HOMO centroid,
and the LUMO centroid (both at lambda = 0.05, from
qed_nax_redisplacement_results.json). The full ipea() of
run_qed_nax_deprince.py is rerun at lambda = 0 and 0.05 for each origin.
Output: qed_nax_origin_results.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..'))
import run_qed_nax_deprince as nax  # noqa: E402

BOHR = 0.529177210903
OUT = os.path.join(HERE, 'qed_nax_origin_results.json')
_mol_at_com = nax.mol_at


def shifted(a_bohr):
    def mol_at(name, r, charge=0, spin=0):
        m = _mol_at_com(name, r, charge, spin)
        c = m.atom_coords().copy()
        c[:, 2] -= a_bohr                     # origin moved to z = a
        m.set_geom_(c, unit='Bohr', symmetry=False)
        return m
    return mol_at


def main():
    base = json.load(open(nax.OUT))
    red = json.load(open(os.path.join(HERE,
                                      'qed_nax_redisplacement_results.json')))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in ('NaF', 'NaCl'):
        r = base[name]['r_B3LYP']
        origins = {'COM': 0.0, 'HOMO': red[name]['zH_bohr'],
                   'LUMO': red[name]['zL_bohr']}
        res.setdefault(name, {})
        for lab, a in origins.items():
            if lab in res[name]:
                continue
            if lab == 'COM':
                s = base[name]['scan']
                pts = {'0': s['0'], '0.05': s['0.05']}
            else:
                nax.mol_at = shifted(a)
                pts = {str(l): nax.ipea(name, r, l) for l in (0.0, 0.05)}
                nax.mol_at = _mol_at_com
            p0 = pts.get('0', pts.get('0.0'))
            p1 = pts['0.05']
            sh = {k: (p1[k] - p0[k]) * 1e3 for k in p1
                  if k.split('_')[0] in ('koop', 'dHF', 'g0w0', 'evgw')}
            res[name][lab] = {'a_bohr': a, 'shifts_meV': sh}
            print(name, lab, f'a={a:+.2f}',
                  {k: round(v, 1) for k, v in sh.items()}, flush=True)
            json.dump(res, open(OUT, 'w'), indent=2)


if __name__ == '__main__':
    main()
