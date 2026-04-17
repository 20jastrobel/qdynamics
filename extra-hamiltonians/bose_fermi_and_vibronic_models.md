# Mixed-species Hamiltonians beyond standard Hubbard-Holstein

This note proposes mixed-species Hamiltonians that stay structurally compatible with the repo’s current operator strategy:

- fermions remain in second quantization and map by Jordan-Wigner (JW),
- bosonic modes are truncated to finite occupancy and then encoded with the existing binary or unary boson registers from `MATH/Math.md`,
- representative Pauli words use the repo’s internal `e/x/y/z` letters, with printed order `q_(N_q-1)...q_0` and qubit `q_0` rightmost.

The goal here is not a full derivation of every term, but a repo-facing shortlist of candidate Hamiltonians that could plausibly live on the same `fermions + truncated bosons` backbone as HH.

## Repo mapping template

For a fermion mode `p`, the repo conventions give

$$
\hat n_p = \hat c_p^\dagger \hat c_p = \frac{e-z_p}{2},
$$

and for `p<q`,

$$
\hat c_p^\dagger \hat c_q + \hat c_q^\dagger \hat c_p
\mapsto
\frac{1}{2}\Bigl(x_p z_{p+1}\cdots z_{q-1} x_q + y_p z_{p+1}\cdots z_{q-1} y_q\Bigr).
$$

For a truncated boson mode `\mu` with cutoff `N_\mu`, reuse the existing boson encodings from `MATH/Math.md §4`:

- **binary:** embed `\hat b_\mu`, `\hat b_\mu^\dagger`, `\hat n_{b,\mu}` as matrices on the truncated binary code space;
- **unary:** represent local occupation `n=0,...,N_\mu` by a one-hot chain, giving

$$
\hat n_{b,\mu}
\mapsto
\sum_{n=0}^{N_\mu} n\,\frac{e-z_{q^{(b)}_{\mu,n}}}{2},
$$

$$
\hat x_{b,\mu} \equiv \hat b_\mu + \hat b_\mu^\dagger
\mapsto
\sum_{n=0}^{N_\mu-1} \frac{\sqrt{n+1}}{2}
\Bigl(x_{q^{(b)}_{\mu,n}}x_{q^{(b)}_{\mu,n+1}} + y_{q^{(b)}_{\mu,n}}y_{q^{(b)}_{\mu,n+1}}\Bigr).
$$

So every candidate below reduces, after truncation, to sums of:

1. fermion hopping strings,
2. fermion density products,
3. boson number / boson displacement operators,
4. products of fermion operators with encoded boson operators.

### Default register / index guidance for this note

Unless a section says otherwise, use a **blocked** default layout

$$
[\\text{all fermion modes first}\\;|\\;\\text{all encoded boson blocks after them}],
$$

with fermion-mode labels flattened to `p,q,...` before JW and boson-mode labels kept as site/mode-local symbols such as `q^{(b)}_{i,n}` until the final Pauli word is flattened. All representative Pauli words below therefore assume this blocked default and are printed in the repo order

$$
q_{N_q-1}\\cdots q_0,
$$

with **qubit `q_0` rightmost**.

---

## 1. Bose-Fermi Hubbard (BFH)

### Name
Spinful Bose-Fermi Hubbard mixture.

### Second-quantized Hamiltonian
$$
\hat H_{\mathrm{BFH}} =
-t_f\sum_{\langle i,j\rangle,\sigma}
\bigl(\hat c_{i\sigma}^\dagger \hat c_{j\sigma}+\mathrm{h.c.}\bigr)
-t_b\sum_{\langle i,j\rangle}
\bigl(\hat b_i^\dagger \hat b_j+\mathrm{h.c.}\bigr)
+U_{ff}\sum_i \hat n_{i\uparrow}\hat n_{i\downarrow}
+\frac{U_{bb}}{2}\sum_i \hat n_{b,i}(\hat n_{b,i}-e)
+U_{bf}\sum_i \hat n_i\hat n_{b,i}
+\sum_i\bigl(v_i^{(f)}\hat n_i+v_i^{(b)}\hat n_{b,i}\bigr),
$$
with
$$
\hat n_i=\hat n_{i\uparrow}+\hat n_{i\downarrow},
\qquad
\hat n_{b,i}=\hat b_i^\dagger \hat b_i.
$$

### Structural JW + boson map
- Fermion hopping is exactly the existing Hubbard/JW pattern.
- Bosons sit on the same kind of truncated local registers already used for phonons.
- The mixed density term is especially repo-friendly:
  $$
  \hat n_i\hat n_{b,i}
  \mapsto
  \Bigl(e-\tfrac12(z_{p(i,\uparrow)}+z_{p(i,\downarrow)})\Bigr)\,\tilde n_{b,i},
  $$
  so representative Pauli terms are diagonal products such as `z_{p(i,σ)} z_{q^{(b)}_{i,n}}`.
- Boson hopping is the main genuinely new primitive: `\tilde b_i^\dagger \tilde b_j+\mathrm{h.c.}` on encoded boson registers.

### Fit-to-repo note
This is the cleanest **mixed-particle** extension of current HH machinery: keep the fermion stack, reuse boson truncation/encoding, but reinterpret bosons as a conserved species rather than lattice vibrations.

### Parameters
`L`, geometry/boundary, `t_f`, `t_b`, `U_ff`, `U_bb`, `U_bf`, fermion filling, boson filling, boson cutoff `n_{b,max}`, boson encoding.

### Feasibility
**Medium-high.** Static exact/variational studies look realistic at small `L`; the main implementation cost is boson hopping between sites rather than local phonon-like terms.

---

## 2. Fermi-Bose Hubbard with on-site conversion

### Name
Fermi-Bose Hubbard / Feshbach-conversion lattice model.

### Second-quantized Hamiltonian
Let `\hat m_i` denote a bosonic molecular mode on site `i`.

$$
\hat H_{\mathrm{FBconv}} =
-t_f\sum_{\langle i,j\rangle,\sigma}(\hat c_{i\sigma}^\dagger \hat c_{j\sigma}+\mathrm{h.c.})
-t_m\sum_{\langle i,j\rangle}(\hat m_i^\dagger \hat m_j+\mathrm{h.c.})
+U_{ff}\sum_i \hat n_{i\uparrow}\hat n_{i\downarrow}
+\frac{U_{mm}}{2}\sum_i \hat n_{m,i}(\hat n_{m,i}-e)
+U_{fm}\sum_i \hat n_i\hat n_{m,i}
+\nu\sum_i \hat n_{m,i}
+g_{\mathrm{conv}}\sum_i\bigl(\hat m_i^\dagger \hat c_{i\downarrow}\hat c_{i\uparrow}+\hat c_{i\uparrow}^\dagger \hat c_{i\downarrow}^\dagger \hat m_i\bigr).
$$

### Structural JW + boson map
- The new ingredient is the local conversion term:
  `boson ladder × fermion pair annihilation/creation`.
- In JW form this becomes a sum of **encoded boson-register pieces** times two-fermion products. For a cutoff-`N_m` unary molecular mode on site `i`, representative terms are of the form
  `x_{q^{(b)}_{i,n}}x_{q^{(b)}_{i,n+1}} x_p z... x_q`,
  `x_{q^{(b)}_{i,n}}x_{q^{(b)}_{i,n+1}} y_p z... y_q`,
  `y_{q^{(b)}_{i,n}}y_{q^{(b)}_{i,n+1}} x_p z... x_q`, and
  `y_{q^{(b)}_{i,n}}y_{q^{(b)}_{i,n+1}} y_p z... y_q`,
  while the binary case uses the Pauli decomposition of the truncated local boson ladder on the binary block for mode `m_i` rather than a bare single-qubit boson `x/y`.
- Because the fermion pair is local, blocked/interleaved ordering can keep the JW string short.
- Separate `N_f` and `N_m` are not conserved, but
  $$
  N_{\mathrm{tot}}=\sum_i \hat n_i + 2\sum_i \hat n_{m,i}
  $$
  is conserved, so sector ED is still possible.

### Fit-to-repo note
This is a natural cold-atom extension if one wants **coherent transmutation** between fermion pairs and bosons. It remains fully expressible with fermion operators plus truncated boson modes.

### Parameters
All BFH parameters plus detuning `\nu`, conversion strength `g_{\mathrm{conv}}`, and molecular boson cutoff `n_{m,max}`.

### Feasibility
**Medium.** Algebraically compatible, but more invasive than BFH because the conserved-sector logic and ansatz design both change.

---

## 3. Extended Fröhlich / finite-range Hubbard-Holstein

### Name
Finite-range or multimode density-boson coupling model.

### Second-quantized Hamiltonian
$$
\hat H_{\mathrm{Fr/HH}} =
\hat H_{\mathrm{Hub}}
+\sum_{j,\alpha} \omega_\alpha \, \hat b_{j\alpha}^\dagger \hat b_{j\alpha}
+\sum_{i,j,\alpha} g_{ij}^{(\alpha)}\bigl(\hat n_i-\bar n_i e\bigr)
\bigl(\hat b_{j\alpha}^\dagger+\hat b_{j\alpha}\bigr).
$$

Here `\alpha` indexes boson branches or normal-mode families; standard local HH is recovered by `g_{ij}^{(\alpha)} \propto \delta_{ij}` with one mode per site.

### Structural JW + boson map
- This is the most direct generalization of current HH.
- After JW, every coupling term looks like
  $$
  \Bigl(e-\tfrac12(z_{p(i,\uparrow)}+z_{p(i,\downarrow)})-\bar n_i e\Bigr)\,\tilde x_{b,j\alpha}.
  $$
- In unary form, representative Pauli terms are
  `z_{p(i,σ)} x_{q^{(b)}_{j,α,n}}x_{q^{(b)}_{j,α,n+1}}`
  and
  `z_{p(i,σ)} y_{q^{(b)}_{j,α,n}}y_{q^{(b)}_{j,α,n+1}}`.
- Compared with local HH, only the coupling table `g_{ij}^{(\alpha)}` becomes denser.

### Fit-to-repo note
If the repo wants **the least disruptive path beyond local Holstein**, this is probably the best first target. It preserves the present “fermion density × boson displacement” structure and mainly swaps a local coupling scalar for a kernel.

### Parameters
`L`, orbital/site layout, `t`, `U`, static potentials, mode count `M`, frequencies `\omega_\alpha`, coupling kernel `g_{ij}^{(\alpha)}`, density shift `\bar n_i`, cutoff per mode, boson encoding.

### Feasibility
**High.** Static ED/VQE and even time dynamics should port relatively naturally once the coupling kernel and multi-register bookkeeping are in place.

---

## 4. Peierls / SSH-Hubbard with bond phonons

### Name
Bond-coupled Peierls-Hubbard or SSH-Hubbard model.

### Second-quantized Hamiltonian
Let bond bosons live on `\ell=(i,j)` rather than on sites.

$$
\hat H_{\mathrm{SSHH}} =
-\sum_{\langle i,j\rangle,\sigma}
\Bigl[t_{ij}+\alpha_{ij}\bigl(\hat a_{ij}^\dagger+\hat a_{ij}\bigr)\Bigr]
\bigl(\hat c_{i\sigma}^\dagger \hat c_{j\sigma}+\mathrm{h.c.}\bigr)
+U\sum_i \hat n_{i\uparrow}\hat n_{i\downarrow}
+\Omega\sum_{\langle i,j\rangle}\hat a_{ij}^\dagger \hat a_{ij}
+V\sum_{\langle i,j\rangle}\hat n_i\hat n_j.
$$

### Structural JW + boson map
- The undressed hop is the usual JW string.
- The phonon dressing multiplies that hop by a bond-displacement operator `\tilde x_{a,ij}`.
- Representative Pauli monomials therefore look like
  $$
  \bigl(x_p z\cdots x_q + y_p z\cdots y_q\bigr)
  \bigl(x_{q^{(b)}_{\ell,n}}x_{q^{(b)}_{\ell,n+1}} + y_{q^{(b)}_{\ell,n}}y_{q^{(b)}_{\ell,n+1}}\bigr).
  $$
- This creates longer-support Pauli products than local HH because the boson is attached to a bond operator, not a density operator.

### Fit-to-repo note
This is the natural route if the repo wants **bond phonons**, dimerization physics, or polyacetylene-like electron-lattice structure rather than purely on-site Holstein coupling.

### Parameters
`L`, geometry/boundary, `t_{ij}`, `U`, optional `V`, bond-phonon frequency `\Omega`, bond coupling `\alpha_{ij}`, bond-mode cutoff `n_{\ell,max}`, boson encoding.

### Feasibility
**Medium-high for small 1D systems.** More invasive than local HH because boson registers are bond-centered and the generator support is broader, but still structurally clean after truncation.

---

## 5. Generic multimode vibronic active-space model

### Name
Linear vibronic coupling (LVC) / Jahn-Teller-ready active-space Hamiltonian.

### Second-quantized Hamiltonian
Let `a,b` label active electronic orbitals or diabatic electronic states and `m` label vibrational modes.

$$
\hat H_{\mathrm{vib}} =
\sum_a \varepsilon_a \hat d_a^\dagger \hat d_a
+\sum_{a\neq b} V_{ab} \hat d_a^\dagger \hat d_b
+\sum_m \omega_m \hat b_m^\dagger \hat b_m
+\sum_{m,a} \kappa_{m,a}(\hat b_m^\dagger+\hat b_m)\hat d_a^\dagger \hat d_a
+\sum_{m,a<b} \lambda_{m,ab}(\hat b_m^\dagger+\hat b_m)
\bigl(\hat d_a^\dagger \hat d_b + \hat d_b^\dagger \hat d_a\bigr)
+\hat H_{\mathrm{ee}}.
$$

A local Jahn-Teller specialization is obtained by grouping orbitals into nearly degenerate pairs and writing the boson couplings against orbital pseudospins such as `\tau^z` and `\tau^x`.

### Structural JW + boson map
- Diagonal vibronic couplings map like HH density-displacement terms.
- Interstate/orbital-mixing couplings map like fermion hopping strings multiplied by boson displacement operators.
- Representative Pauli terms are therefore
  `z_{p(a)} x_{q^{(b)}_{m,n}}x_{q^{(b)}_{m,n+1}}`,
  `z_{p(a)} y_{q^{(b)}_{m,n}}y_{q^{(b)}_{m,n+1}}`,
  and
  `(x_{p(a)} z\cdots x_{p(b)} + y_{p(a)} z\cdots y_{p(b)}) (x_{q^{(b)}_{m,n}}x_{q^{(b)}_{m,n+1}} + y_{q^{(b)}_{m,n}}y_{q^{(b)}_{m,n+1}})`.
- If the active space is one-electron or few-electron, the mapping is especially direct.

### Fit-to-repo note
This is the best bridge from the repo’s HH algebra to **molecular vibronics / cavity chemistry style models**. It keeps everything in fermions plus truncated bosons, but the boson modes are now generic normal modes rather than strictly site phonons.

### Parameters
Active orbital/state count, electron number, orbital energies `\varepsilon_a`, interstate couplings `V_{ab}`, electronic interaction block `\hat H_{\mathrm{ee}}`, mode frequencies `\omega_m`, diagonal couplings `\kappa_{m,a}`, interstate couplings `\lambda_{m,ab}`, per-mode cutoff, boson encoding.

### Feasibility
**Medium-high for small active spaces.** Excellent conceptual fit for exact diagonalization and small variational experiments; scaling becomes hard only when both the active electronic space and the mode count grow together.

---

## 6. Cavity-coupled Hubbard / cavity-electron surrogate

### Name
Single-mode cavity-Hubbard or cavity-Holstein surrogate.

### Second-quantized Hamiltonian
A gauge-aware lattice form starts from Peierls substitution in the hopping:

$$
\hat H_{\mathrm{cav}} =
-\sum_{\langle i,j\rangle,\sigma}
\Bigl(t_{ij} e^{i\lambda_{ij}(\hat a^\dagger+\hat a)} \hat c_{i\sigma}^\dagger \hat c_{j\sigma}+\mathrm{h.c.}\Bigr)
+U\sum_i \hat n_{i\uparrow}\hat n_{i\downarrow}
+\Omega_c \hat a^\dagger \hat a.
$$

For small `\lambda_{ij}`, one can use the surrogate expansion

$$
\hat H_{\mathrm{cav}} \approx \hat H_{\mathrm{Hub}} + \Omega_c \hat a^\dagger \hat a
+\sum_{\langle i,j\rangle,\sigma} g_{ij}(\hat a^\dagger+\hat a)
\, i\bigl(\hat c_{i\sigma}^\dagger \hat c_{j\sigma}-\hat c_{j\sigma}^\dagger \hat c_{i\sigma}\bigr)
+\sum_{\langle i,j\rangle,\sigma} \kappa_{ij}(\hat a^\dagger+\hat a)^2
\bigl(\hat c_{i\sigma}^\dagger \hat c_{j\sigma}+\mathrm{h.c.}\bigr).
$$

### Structural JW + boson map
- The single cavity mode is just one more truncated boson register.
- The linear current coupling gives antisymmetric JW strings such as
  `x_p z\cdots y_q - y_p z\cdots x_q`, multiplied by encoded cavity displacement.
- The quadratic term produces boson-only factors from `(\hat a+\hat a^\dagger)^2` multiplying the usual fermion hopping strings.
- Representative mixed terms therefore look like
  `(x_p z\cdots y_q - y_p z\cdots x_q)(x_{q^{(c)}_n}x_{q^{(c)}_{n+1}} + y_{q^{(c)}_n}y_{q^{(c)}_{n+1}})`.

### Fit-to-repo note
This is the cleanest path to **cavity-electron surrogates** while staying inside the repo’s core language. A single global boson mode is cheaper than one mode per site/bond and is a good first light-matter extension.

### Parameters
Geometry, `t_{ij}`, `U`, cavity frequency `\Omega_c`, polarization pattern / Peierls coefficients `\lambda_{ij}`, optional surrogate couplings `g_{ij}` and `\kappa_{ij}`, cavity cutoff `n_{cav,max}`, boson encoding.

### Feasibility
**Medium-high for one or a few cavity modes.** Attractive because the boson count is low; the main care point is preserving a sensible gauge-aware truncation when moving beyond the linearized surrogate.

---

## Short implementation ranking for this repo

If the goal is “extend HH with the smallest conceptual jump,” the most repo-aligned order is:

1. **Extended Fröhlich / finite-range HH** — closest to current `density × displacement` structure.
2. **Bose-Fermi Hubbard** — same local boson encodings, but bosons become a conserved species.
3. **Single-mode cavity surrogate** — only one new boson register and clear physics payoff.
4. **SSH / Peierls-Hubbard** — still clean, but bond-centered bosons widen support.
5. **Generic vibronic active-space model** — chemistry-rich, best for small active spaces first.
6. **Fermi-Bose conversion model** — algebraically valid but sector handling is the most different.

## Repo-local anchors used for notation

- `README.md`
- `MATH/Math.md` sections on internal Pauli alphabet, JW ordering, boson encodings, and HH substitution.

## External references and links

1. M. Lewenstein, L. Santos, M. A. Baranov, and H. Fehrmann, *Mixtures of Bosonic and Fermionic Atoms in Optical Lattices* (standard Bose-Fermi Hubbard derivation).  
   https://arxiv.org/abs/cond-mat/0304223
2. L. D. Carr and M. J. Holland, *Quantum phase transitions in the Fermi-Bose Hubbard model* (on-site fermion-boson conversion / Feshbach lattice model).  
   https://arxiv.org/abs/cond-mat/0501156  
   https://doi.org/10.1103/PhysRevA.72.031604
3. T. Golež, M. Eckstein, and P. Werner, *One-dimensional Hubbard-Holstein model with finite-range electron-phonon coupling* (finite-range density-boson coupling).  
   https://arxiv.org/abs/1811.07811  
   https://doi.org/10.1103/PhysRevB.99.075108
4. P. Sengupta, A. W. Sandvik, and D. K. Campbell, *Peierls transition in the presence of finite-frequency phonons in the one-dimensional extended Peierls-Hubbard model at half-filling* (bond-phonon / Peierls-Hubbard reference).  
   https://doi.org/10.1103/PhysRevB.67.245103
5. S. Malkaruge Costa, B. Cohen-Stead, A. T. Ly, J. Neuhaus, and S. Johnston, *Comparative determinant quantum Monte Carlo study of the acoustic and optical variants of the Su-Schrieffer-Heeger model* (modern SSH-family comparison).  
   https://doi.org/10.1103/PhysRevB.108.165138
6. S. Mai, P. Marquetand, and L. González, *Highly efficient surface hopping dynamics using a linear vibronic coupling model* (generic LVC active-space/vibronic reference).  
   https://pubs.rsc.org/en/content/articlehtml/2019/cp/c8cp05662e
7. A. Atkins and F. Plasser, *Surface Hopping Dynamics on Vibronic Coupling Models* (compact review of vibronic coupling model usage).  
   https://pubs.acs.org/doi/10.1021/acs.accounts.1c00485
8. M. Kiffner, J. Coulthard, F. Schlawin, A. Ardavan, and D. Jaksch, *Mott polaritons in cavity-coupled quantum materials* (single-mode cavity-coupled Hubbard reference).  
   https://arxiv.org/abs/1905.02044  
   https://doi.org/10.1088/1367-2630/ab31c7
9. T. Weber, A. Keleş, and F. Parisen Toldin, *Cavity-renormalized quantum criticality in a honeycomb bilayer antiferromagnet* (gauge-aware Peierls-substitution cavity starting point).  
   https://www.nature.com/articles/s42005-023-01359-x
