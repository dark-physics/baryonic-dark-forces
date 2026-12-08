# Baryonic dark forces

Predict exclusive photo- and electroproduction of a new gauge boson $X$ as functions of $m_X$ and $\alpha_X$ in GeV-scale, high-luminosity electron-beam fixed-target experiments. Assume zero direct $X$ coupling to electrons. The electron supplies a photon, and $X$ is produced on the proton through mixing with QCD vector mesons. Measured vector-meson cross sections constrain the hadronic production amplitudes.

## Current priority

Model the resonant background $\gamma p\to p\rho^{0*}\to p\pi^+\pi^-$ as a $2\to3$ process. Reuse the production vertices, exchange phases, form factors, and fitted parameters already used in the project. Contract the production amplitude with the off-shell $\rho^0$ propagator and the $\rho^0\pi^+\pi^-$ decay vertex. The dipion mass varies over $2m_{\pi^\pm}\le m_{\pi\pi}\le W-m_p$ in three-body phase space. The module's `m_pi` is the **neutral** pion mass used for exchange. A normalization check is recovery of on-shell $\rho^0$ production times the charged-pion branching fraction in the narrow-width limit above threshold.

## Existing model and conventions

- `photoproductionmodel.py` implements two-body $\gamma^{(*)}p\to Vp$ for $V=\rho^0,\omega,\phi$. For real photons, `dsig_dt_rho_plus` includes tensor pomeron and optional coherent $f_2$ Reggeon exchange following Ewerz et al. (arXiv:1309.3478). `dsig_dt_rho_minus` combines $\pi^0$ and $\eta$ exchange. The unpolarized cross section sums the natural- and unnatural-parity contributions. The code flags limitations of the $\rho^0$ model at low $W$.
- The `*_B` routines implement the baryon-number benchmark through coherent $\omega$ and $\phi$ mixing with Breit–Wigner factors. Their production cross sections are normalized to $\alpha_B=1$ and scale linearly with $\alpha_B$.
- $W^2=s_{\gamma p}$, $t=(p'-p)^2$, and $Q^2=-q^2$ for the incident photon. Energies are in GeV, $\sigma$ in μb, and $d\sigma/dt$ in μb/GeV². `Tutorial.ipynb` illustrates differential and integrated cross sections and the transverse and longitudinal virtual-photon components.

## Fits and references

- `MCMC example omega phi rho data.ipynb` records a 23-parameter chain mean in the MCMC scan output. Its likelihood uses the selected $\omega,\phi$ data, Ballam $\rho^0$ photoproduction, priors, and inclusive $\gamma p$ constraints. The Joos electroproduction term is defined but omitted from the fitted likelihood. Preserve the module's parameter ordering. Entries 15–19 are $\rho$ production parameters and 20–22 control $f_2$ exchange (zero-based).
- The $\rho$ entries in `default_params` are guesses. The checked-in `chain.npy` has only 15 columns for the earlier $\omega,\phi$ model. Raw $\rho$ data tables and their provenance are in `rho_hepdata/` and its `manifest.csv`.
- `references/main.tex` and `references/New_dark_forces.pdf` document the current amplitudes, kinematics, and fit priors. The draft's $X$ production section is unfinished. `references/2311.00043v2.pdf` is the predecessor paper by Ben Othman, Jalooli, and Tulin on the baryon-number benchmark and the $\omega,\phi$ fit.

Lead with the physics result. Keep explanations concise and use established particle-physics terminology.
