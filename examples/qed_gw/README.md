# Reproducibility Guide for QED-GW and QED-BSE Calculations

This directory contains the example scripts, input settings, and result data used to generate the results reported in the manuscript

> *GW and Bethe–Salpeter Theory for Molecular Polaritons, Quasiparticles, and Excitons*

The scripts cover the following calculations.

- QED-GW ionization-potential (IP) and electron-affinity (EA) benchmarks against the cavity $\Delta$-method ladder ($\Delta$QED-HF, $\Delta$QED-CCSD, $\Delta$QED-DMRG, $\Delta$QED-FCI)
- Cavity-induced IP/EA shifts and their relative errors
- Coupling-strength and detuning scans of the cavity-induced IP shift
- Basis-set sensitivity of the cavity-induced EA shift
- QED-RPA and polaritonic QED-BSE@evGW absorption spectra (Rabi splitting)
- QED quasiparticle spectral functions and the polariton photoemission replica
- Neutral-excitation observables and exciton binding energies from the full (non-TDA) QED-BSE@QED-evGW
- Channel decomposition of the cavity-induced exciton-binding shift (quasiparticle channel versus DSE--photon kernel residual) and the polarization criterion
- Basis-set tests through quintuple-zeta, with and without diffuse functions
- Comparison against published QED coupled-cluster cavity-modulated IPs/EAs of the sodium halides
- Neutral-excitation shifts and resonant Rabi splittings benchmarked against polaritonic FCI
- Origin, polarization, kernel, and photoemission linewidth tests

Each script is the primary reproducibility entry point for the corresponding result. It specifies the molecule, geometry, basis set, cavity parameters, electronic-structure method, and every other numerical setting.

## Common settings

Unless a script states otherwise, the calculations use the settings of Section 3 of the manuscript:

- Basis set cc-pVDZ (STO-3G for the $\Delta$QED-FCI anchors; cc-pVXZ and aug-cc-pVXZ for the basis-set series).
- Geometries recentered so that the nuclear centre of mass sits at the coordinate origin, with the principal symmetry axis along $z$. This matters because the dipole operator is origin-dependent for the charged species.
- A single cavity mode with $\omega_\mathrm{cav} = 0.415668$ $E_h$ ($11.31$ eV), $z$-polarized coupling, and $\lambda \in \{0, 0.05\}$ a.u. (the scans extend $\lambda$ to $0.10$ and vary $\omega_\mathrm{cav}$).
- Charged species treated as doublets on a QED-UHF reference; the $\Delta$-method energies are ground states of the same Pauli--Fierz Hamiltonian.
- Neutral excitations from the full (non-TDA) QED-BSE of Eqs. (13)–(14) on evGW quasiparticle energies; the polaritonic spectra use the explicit-photon QED-BSE of Eq. (16).

## Running the examples

Use the Python environment where OmegaQMC and its dependencies are installed. From the repository root, run

```bash
cd examples/qed_gw
```

Run the calculation commands below from this directory. Some scripts update existing JSON files or replace them. Save a copy of reference data before rerunning a calculation. The larger basis sets and dense FCI calculations can require substantial memory.

## Script-to-manuscript map

The references follow the revised manuscript and Supporting Information (SI). Some script headers use earlier numbering.

| Calculation | Script | Result |
|---|---|---|
| Hydride and aromatic IP/EA benchmarks | `run_qed_ipea_benchmark.py`, `run_qed_ipea_aromatics.py` | Table 1, Fig. 2, Tables S1, S2 and S6 |
| Water IP scans | `run_qed_ip_scans.py` | Fig. 3 |
| Water EA and IP basis tests | `run_qed_ea_basis_check.py`, `run_qed_ipea_h2o_ccpvnz.py` | Section S8, Table S7 |
| Absorption spectra | `run_qed_absorption_h2o.py`, `run_qed_absorption_nh3.py`, `run_qed_absorption_naph_singlet.py` | Figs. 4, 5 and S1 |
| Water HOMO spectral function | `run_qed_spectral_h2o.py` | Fig. 6 |
| Exciton energies and binding shifts | `run_qed_exciton_binding.py`, `run_qed_binding_ph3.py`, `run_qed_table3_kernels.py` | Tables 2 and 3, Fig. 7 |
| Retuning the cavity | `run_qed_exciton_binding_compare.py` | Fig. S2 |
| Binding-energy basis series | `run_qed_binding_basis.py`, `run_qed_binding_basis_lean.py` | Table S3, Sections S6 and S8 |
| Neutral FCI benchmarks | `run_qed_bse_neutral_fci_benchmark.py`, `run_qed_bse_polaritonic_fci_benchmark.py` | Tables S4 and S5 |
| Kernel and polarization tests | `run_qed_table3_kernels.py`, `run_qed_referee2_checks.py` | Tables S8 and S8a |
| NaF and NaCl | `run_qed_nax_deprince.py`, `run_qed_nax_redisplacement.py`, `run_qed_nax_origin.py` | Table S10 |
| Water translation tests and sidebands | `run_qed_referee2_checks.py` | Tables S11–S13 |

## Reproducing the QED-GW IP/EA benchmarks (Table 1 and Tables S1–S2, Fig. 2)

The IP/EA benchmark evaluates vertical charged excitations with the self-energy methods (Koopmans, G$_0$W$_0$, evGW) and the $\Delta$-method rungs ($\Delta$QED-HF, $\Delta$QED-CCSD, $\Delta$QED-FCI) on the same Pauli--Fierz Hamiltonian.

For the four ten-electron hydrides (cc-pVDZ) and the STO-3G $\Delta$QED-FCI anchors:

```bash
python run_qed_ipea_benchmark.py
```

For the aromatic molecules, the basis defaults to STO-3G so the script runs on small machines. Reproducing the paper's cc-pVDZ rows requires:

```bash
QED_IPEA_BASIS=cc-pVDZ python run_qed_ipea_aromatics.py
```

The naphthalene quasiparticle columns of the manuscript use the spin-adapted singlet implementation with density-fitted integrals and an auxiliary-basis dielectric, and omit the $\Delta$QED-CCSD rung (Section 3). This corresponds to:

```bash
QED_IPEA_BASIS=cc-pVDZ QED_IPEA_SINGLET_GW=1 QED_IPEA_DO_CCSD=0 python run_qed_ipea_aromatics.py
```

The environment variables `QED_IPEA_GW_SCREENING` (`aux-pade`, `aux-cd`, or `dense`) and `QED_IPEA_MEM_GB` select the dielectric backend and the memory budget above which a molecule is skipped.

Use the unrounded results for the shifts in Table 1 and the relative errors in Fig. 2. The two benchmark drivers write `qed_ipea_results.json` and `qed_ipea_aromatics_results.json`.

## Coupling-strength and detuning scans (Fig. 3)

The $\lambda$-scan ($\lambda = 0.02$ to $0.10$ at fixed $\omega_\mathrm{cav}$) and the detuning scan ($\omega_\mathrm{cav}$ varied at $\lambda = 0.05$) of the cavity-induced IP shift of H$_2$O/cc-pVDZ:

```bash
python run_qed_ip_scans.py
```

This produces the data showing that the evGW overestimate is $\lambda$-independent and that the shift is DSE-driven rather than resonance-driven (Section 4.3).

## Basis-set sensitivity of the EA shift (Section S8)

The cavity-induced EA shift of H$_2$O at cc-pVDZ and aug-cc-pVDZ, for $\Delta$QED-HF, $\Delta$QED-CCSD, and evGW:

```bash
python run_qed_ea_basis_check.py
```

This reproduces the statement that the EA shifts depend on the basis even when evGW and ΔQED-CCSD agree within each basis. The script imports `run_molecule()` from `run_qed_ipea_benchmark.py`.

## Absorption spectra (Figs. 4, 5 and S1)

The QED-RPA spectra (photon explicit in the RPA excitation space) and the polaritonic QED-BSE@evGW spectra [Eq. (16)] at $\lambda = 0$, $0.05$, and $0.10$:

```bash
python run_qed_absorption_h2o.py
python run_qed_absorption_nh3.py
python run_qed_absorption_naph_singlet.py
```

For each molecule the cavity is tuned, at $\lambda = 0$ where the photon is decoupled, to the lowest bright root of the respective solver. The naphthalene calculation uses the spin-adapted singlet modules (`OmegaQMC.addons.qed_polariton_singlet`), which bring the working set down to a few GB. `run_qed_absorption_naph.py` is the spin-orbital version of the same calculation and requires a large-memory machine. The `plot_qed_absorption_naph_singlet*.py` scripts re-render the naphthalene spectra from `qed_absorption_naph_singlet_results.json` with different energy windows.

## Quasiparticle spectral function (Fig. 6)

The HOMO spectral function of H$_2$O at the G$_0$W$_0$ level and the $\lambda^2$-scaling polariton replica:

```bash
python run_qed_spectral_h2o.py
```

## Exciton binding energies and channel decomposition (Tables 2–3, Fig. S2)

The neutral-excitation observables ($E_\mathrm{gap}$, $\Omega_{S_1}$, $\Omega_{T_1}$, $\Delta E_\mathrm{ST}$, $E_b$) from the full QED-BSE@QED-evGW for H$_2$O, HF, NH$_3$, and CH$_4$, including the water $\lambda$-scan and its QP/DSE/photon channel decomposition:

```bash
python run_qed_exciton_binding.py
```

The folded-kernel decomposition of Table 3 (quasiparticle channel $\delta_\lambda E_b^\mathrm{elec}$ and kernel residual $\delta_\lambda E_b^\mathrm{ker}$), together with the transition-dipole and dipole-change descriptors $\mu_z^2(S_1)$ and $\Delta d_z$, for all five hydrides including PH$_3$:

```bash
python run_qed_binding_ph3.py
```

PH$_3$ provides a test of the polarization criterion of Section 4.6 and does not enter the IP/EA benchmark.

The side-by-side H$_2$O versus NH$_3$ comparison of Fig. S2, with each cavity tuned to the molecule's own BSE optical gap ($S_1$-resonant) and the default RPA-resonant water scan overlaid:

```bash
python run_qed_exciton_binding_compare.py
```

`run_qed_exciton_binding_nh3.py` and `run_qed_exciton_resonant.py` are the single-molecule NH$_3$ decomposition and the exciton-resonant water scan that the comparison script combines.

## Basis-set robustness of the channel decomposition (Table S3, Fig. 7)

The full QED-BSE@QED-evGW observables and the two-channel decomposition in cc-pVDZ and aug-cc-pVDZ:

```bash
python run_qed_binding_basis.py
```

The default run covers water and ammonia in both double-zeta bases. To include HF and the larger bases in Table S3, run

```bash
python run_qed_binding_basis.py H2O HF NH3 --basis cc-pVDZ aug-cc-pVDZ cc-pVTZ
python run_qed_binding_basis_lean.py H2O HF NH3 --basis cc-pVQZ:cc-pvqz-ri cc-pV5Z:cc-pv5z-ri aug-cc-pVTZ:aug-cc-pvtz-ri aug-cc-pVQZ:aug-cc-pvqz-ri aug-cc-pV5Z:aug-cc-pv5z-ri
```

The two drivers accumulate results in `qed_binding_basis_results.json` and `qed_binding_basis_lean_results.json`, respectively. The second uses the closed-shell implementation in `qed_gw_lean.py` and `qed_bse_lean.py`. A `BASIS:AUX` argument selects the corresponding density-fitting basis.

### Water IP/EA series and convergence tests (Section S8)

For Table S7, cc-pVQZ uses unfitted integrals. The binding calculation above uses density fitting at that basis size. The IP/EA driver writes a separate `qed_ipea_h2o_*_com_nz*.json` file for each basis and update window.

```bash
python run_qed_ipea_h2o_ccpvnz.py cc-pVDZ cc-pVTZ cc-pVQZ cc-pV5Z:cc-pv5z-ri aug-cc-pVDZ aug-cc-pVTZ:aug-cc-pvtz-ri aug-cc-pVQZ:aug-cc-pvqz-ri aug-cc-pV5Z:aug-cc-pv5z-ri
```

Check the `evgw` records for both couplings before interpreting the last iterate. Eight of the 18 full-spectrum calculations for water, HF and ammonia in the three largest augmented bases reached the 100-iteration limit. Section S8 reports the frontier-orbital changes. The following water tests restrict eigenvalue updates while retaining all virtual orbitals in screening and the BSE.

```bash
for n in 24 48; do
  python run_qed_binding_basis_lean.py H2O --max-virtual "$n" --basis aug-cc-pVTZ:aug-cc-pvtz-ri aug-cc-pVQZ:aug-cc-pvqz-ri
  python run_qed_ipea_h2o_ccpvnz.py --max-virtual "$n" aug-cc-pVTZ:aug-cc-pvtz-ri aug-cc-pVQZ:aug-cc-pvqz-ri
done
```

## Sodium-halide comparison with published QED-CC results (Table S10)

NaF and NaCl in the setup of DePrince, J. Chem. Phys. 154, 094112 (2021): def2-TZVPPD, $\omega_\mathrm{cav} = 2.0$ eV polarized along the molecular axis, $\lambda$ from $0$ to $0.05$.

```bash
python run_qed_nax_deprince.py
```

For the translation tests, generate `qed_nax_deprince_results.json` with the preceding command first. Then run these scripts in order.

```bash
python run_qed_nax_redisplacement.py
python run_qed_nax_origin.py
```

The first writes the orbital centroids to `qed_nax_redisplacement_results.json`. The second reads both files and writes `qed_nax_origin_results.json` for the center of mass and the HOMO and LUMO centroids.

## Neutral FCI benchmarks (Section S7)

```bash
python run_qed_bse_neutral_fci_benchmark.py
python run_qed_bse_polaritonic_fci_benchmark.py
```

- `qed_bse_neutral_fci_results.json` contains the water and HF STO-3G shifts in Table S4. The code calls the combined kernel `unified`. Use `rabi_unified_H2O` for the combined column of Table S5.
- `qed_bse_polaritonic_fci_results.json` gives the explicit-photon and FCI Rabi splittings in Table S5. Each method is tuned to its own bright water transition at zero coupling.

## Kernel, translation and sideband tests

```bash
python run_qed_table3_kernels.py
python run_qed_referee2_checks.py C E
python run_qed_referee2_checks.py Caug
python run_qed_referee2_checks.py J
python run_qed_referee2_checks.py A
python run_qed_referee2_checks.py G
python run_qed_referee2_checks.py H
python run_qed_referee2_checks.py B
python run_qed_referee2_checks.py F
python run_qed_referee2_checks.py I
```

The first command writes `qed_table3_kernels_results.json` and imports helpers from `run_qed_referee2_checks.py`. For the other commands, the part names determine the output filename. For example, `C E` writes `qed_referee2_checks_results_C_E.json`. With no arguments the driver runs A, B and C and writes `qed_referee2_checks_results.json`.

| Part | Calculation | Where to compare |
|---|---|---|
| C, Caug | Ammonia kernel contributions in cc-pVDZ and aug-cc-pVDZ | Tables S8 and S8a |
| E, J | Polarization tests and the bright methane component | Table S8 |
| A, G | Water translations with canonical and fixed orbitals | Tables S11 and S12 |
| H | Translation dependence of the three BSE kernels | Section S13 |
| B, F, I | Sideband position and broadening, origin dependence, and visibility against the four valence projections | Section S14 and Table S13 |
| D (optional) | Two-level coupling estimate for the water STO-3G BSE transition | Section S10, illustrative calculation |

## Regenerating the manuscript figures

Run the following plot drivers from `OmegaQMC/paper_gw/`. The IP scan and binding plots use a `ROOT` setting that must point to the local repository. The TeX files read the final PDFs from `OmegaQMC/paper_gw/figures/`.

| Script | Input data | Output |
|---|---|---|
| `make_qed_gw_overview.py` | Schematic | Fig. 1, `qed_gw_overview.pdf` |
| `make_qed_gw_shifts.py` | `qed_ipea_results.json`, `qed_ipea_aromatics_results.json` | Fig. 2, `qed_gw_shift.pdf` |
| `make_qed_gw_ipscan.py` | `qed_ip_scans_results.json` | Fig. 3, `qed_gw_ipscan.pdf` |
| `make_qed_gw_exciton_binding.py` | `qed_binding_basis_results.json`, `qed_table3_kernels_results.json`, `qed_referee2_checks_results_Caug.json` | Fig. 7, `qed_gw_binding.pdf` |

The example scripts for Figs. 4–6 and S1–S2 also generate plots. Check the output paths before copying the selected PDFs into the manuscript figure directory. For Fig. S3, `plot_charge_state_density.py --plot --nax` uses cached charge-density data.

## QED-DMRG calculations

The $\Delta$QED-DMRG columns of Table 1 and Tables S1–S2 were computed with the MOLMPS program:

https://gitlab.com/molmps/scalable

The cavity mode is represented as an additional lattice site with the photon-number basis truncated at $n_\mathrm{ph}^{\max} = 10$, all molecular orbitals are correlated, localized with the Pipek--Mezey scheme, and ordered along the DMRG lattice with the Fiedler algorithm; the bond dimension is adapted to a truncation-error threshold of $10^{-6}$ (Section 3). The $\Delta$QED-DMRG energies provide the near-exact cc-pVDZ reference for the four hydrides, where the dense polaritonic FCI is out of reach, and agree with $\Delta$QED-CCSD to within 1 meV on the cavity-induced shifts.

## Supporting and diagnostic scripts

Additional diagnostics include the following scripts.

- `run_qed_ip_frozen_orbital.py`: frozen-orbital $\Delta$-method, separating orbital relaxation from differential correlation in the cavity-induced IP shift.
- `run_qed_cost_benchmark.py`: wall-clock comparison of one QED-evGW spectrum against one QED-CCSD energy for benzene and naphthalene.
- `run_qed_ccsd_naph.py`: spin-adapted QED-CCSD ground-state energy of naphthalene.
- `run_qed_ip_benchmark_h2o.py`: earlier water-only IP benchmark superseded by `run_qed_ipea_benchmark.py`.
- `run_qed_exciton_dynamical.py`: dynamical-kernel BSE check, not part of the present manuscript.

## Reproducibility notes

All numerical parameters necessary to reproduce the principal calculations are specified in the example scripts. Follow the input dependencies above after installation of OmegaQMC and its dependencies (PySCF, JAX, NumPy, SciPy; Matplotlib for the figures).

Computational cost varies substantially between systems and methods. The hydride benchmarks and the exciton analyses run on a laptop-class machine. The cc-pVDZ aromatics, in particular the $\Delta$QED-CCSD rung for benzene and the spin-orbital naphthalene calculations, require tens of GB of memory; the spin-adapted singlet paths (`QED_IPEA_SINGLET_GW=1`, `run_qed_absorption_naph_singlet.py`) are the memory-lean routes used for the manuscript's naphthalene results. The $\Delta$QED-FCI anchors use a dense polaritonic solver and are limited to the minimal basis for H$_2$O and HF.

## Citation

If you use the implementation or reproducibility materials provided in this repository, please cite the associated manuscript:

```bibtex
@article{Willow2026QEDGW,
  title   = {GW and Bethe--Salpeter Theory for Molecular Polaritons, Quasiparticles, and Excitons},
  author  = {Willow, Soohaeng Yoo and Sim, Gi Beom and Park, Tae Hyeon and Kim, Tae In
             and Yang, D. ChangMo and Matou{\v{s}}ek, Mikul{\'a}{\v{s}} and Brabec, Ji{\v{r}}{\'i}
             and Veis, Libor and Myung, Chang Woo},
  year    = {2026},
  note    = {Journal, volume, and DOI to be added upon publication}
}
```
