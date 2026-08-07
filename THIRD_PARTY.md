# Third-party components, licensing & citations

`fes2xyz` builds on external work. This file documents what is bundled or required, under which
licenses, and how to cite it.

## Bundled (redistributed) software

### MEPSAnd v1.7 — `MEPSAnd-v1.7/MEPSAnd.py`
- **Authors:** Íñigo Marcos-Alcalde, Eduardo López-Viñas, Paulino Gómez-Puertas (CBM-CSIC).
- **License:** GNU General Public License v3 (see `MEPSAnd-v1.7/LICENSE`).
- **Use here:** `fes2xyz` imports its analysis classes (`surface_handler`, `connectivity_handler`,
  `propagation_handler`) and drives them headlessly. **The upstream file is redistributed unmodified.**
- **Cite:** Marcos-Alcalde, Í., López-Viñas, E. & Gómez-Puertas, P. (2020). *MEPSAnd: minimum energy
  path surface analysis over n-dimensional surfaces.* Bioinformatics 36, 956–958.
  doi:10.1093/bioinformatics/btz649

### MEPSA v1.4 — `mepsa_1.4_3.x.py`
- **Authors:** Íñigo Marcos-Alcalde *et al.* (CBM-CSIC).
- **License:** GNU General Public License v3 (see `LICENSE`).
- **Use here:** included for reference (2-D predecessor of MEPSAnd); not required at runtime.
- **Cite:** Marcos-Alcalde, Í., Setoain, J., Mendieta-Moreno, J. I., Mendieta, J. & Gómez-Puertas, P.
  (2015). *MEPSA: minimum energy pathway analysis for energy landscapes.* Bioinformatics 31,
  3853–3855. doi:10.1093/bioinformatics/btv453

Because `fes2xyz` links to and redistributes GPL-3.0 code, **`fes2xyz` as a whole is distributed under
GPL-3.0-or-later** (see `LICENSE`).

## Runtime dependencies (not bundled)

- **NumPy, SciPy, pandas, Matplotlib, PyYAML** — BSD / Matplotlib (BSD-style) / MIT-compatible
  licenses; installed via `pip`/`requirements.txt`.

## Tools that typically produce the inputs (cite as appropriate for your study)

- **PLUMED** (FES via `sum_hills`, COLVAR, CVs): Tribello, G. A., Bonomi, M., Branduardi, D.,
  Camilloni, C. & Bussi, G. (2014). *PLUMED 2: New feathers for an old bird.* Comput. Phys. Commun.
  185, 604–613; and The PLUMED consortium (2019). *Promoting transparency and reproducibility in
  enhanced molecular simulations.* Nat. Methods 16, 670–673.
- **CP2K** (MLIP-MD trajectory), and the specific machine-learned potential you used.
