# Spin-boson, polaritonic, and cavity-QED Hamiltonians beyond the current mixed boson/fermion shortlist

This note complements `bose_fermi_and_vibronic_models.md` rather than repeating it.

That existing file already covers:

- Bose-Fermi Hubbard mixtures,
- fermion-boson conversion models,
- finite-range / Fröhlich-style density-boson couplings,
- SSH / Peierls-Hubbard bond-phonon models,
- generic vibronic active-space Hamiltonians,
- cavity-coupled Hubbard surrogates built around lattice-current coupling.

The focus here is different: **bosonic-inclusive models where the matter sector is a two-level system, an emitter ensemble, or an active electronic space coupled to cavity/bath bosons**, plus one mixed vibronic-polaritonic family that explicitly carries more than one boson species.

As in the rest of this folder:

- Hamiltonians are written **first in second-quantized form**,
- fermions use the repo’s existing **Jordan-Wigner (JW)** conventions,
- bosons are truncated and then encoded with the repo’s existing **binary or unary boson encodings**,
- Pauli letters stay internal as **`e/x/y/z`**,
- printed Pauli words follow **`q_(N_q-1)...q_0` with `q_0` rightmost**.

This is a structural shortlist, not a full term-by-term Pauli decomposition for every candidate.

---

## Shared index and register guidance

Use the following index roles throughout this note.

### Matter indices

- `i,j = 0,\dots,L-1` for lattice cells / emitters / molecules
- `\alpha,\beta` for local matter labels such as `g,e` or active orbitals `a,b`
- `p,q = 0,\dots,N_f-1` for the **flattened fermion-mode order actually fed to JW**

For two-level matter, a convenient repo-facing choice is to represent emitter `i` with **two fermion modes**:

$$
(i,g),\qquad (i,e),
$$

with the physical one-particle constraint

$$
\hat n_{i,g} + \hat n_{i,e} = e.
$$

That way, emitter flips are ordinary fermion bilinears, so the same JW machinery used elsewhere still applies.

### Boson indices

- `\mu,\nu = 0,\dots,M-1` for boson modes in general
- `n = 0,\dots,N_\mu` for truncated occupation level on boson mode `\mu`
- `d_\mu = N_\mu + 1` for the truncated local boson dimension

Useful families to keep distinct in notation:

- `\hat a_\mu` for cavity / photon-like modes
- `\hat b_\mu` for phonon / vibrational / bath modes

### Qubit-register guidance

A clean **default** layout for this note is

$$
[\text{fermion block(s)}\;|\;\text{boson block(s)}],
$$

with all fermion modes ordered first and all encoded boson blocks ordered after them. If a later implementation wants local interleaving to shorten a specific JW string, that should be treated as an explicit deviation from this default rather than the default itself. All representative Pauli words below assume the blocked default and are read in the repo order

$$
q_{N_q-1}\cdots q_0,
$$

with **qubit `q_0` the rightmost character**.

For unary boson mode `\mu`, let the one-hot qubits be

$$
q^{(b)}_{\mu,0},\dots,q^{(b)}_{\mu,N_\mu}.
$$

For binary boson mode `\mu`, let its block size be

$$
q_{\mathrm{pb}}(\mu)=\max\{1,\lceil\log_2 d_\mu\rceil\}.
$$

---

## Shared mapping primitives

### Fermions: JW rules to reuse

For fermion mode `p`,

$$
\hat c_p^\dagger = \frac{1}{2}(x_p-i y_p)\prod_{r=0}^{p-1} z_r,
\qquad
\hat c_p = \frac{1}{2}(x_p+i y_p)\prod_{r=0}^{p-1} z_r.
$$

Number operators map as

$$
\hat n_p = \hat c_p^\dagger \hat c_p = \frac{e-z_p}{2}.
$$

For `p<q`,

$$
\hat c_p^\dagger \hat c_q + \hat c_q^\dagger \hat c_p
\mapsto
\frac{1}{2}\Bigl(x_p z_{p+1}\cdots z_{q-1} x_q + y_p z_{p+1}\cdots z_{q-1} y_q\Bigr).
$$

For a two-level emitter encoded as adjacent fermion modes `(i,g),(i,e)`, two especially useful reductions are

$$
\hat c_{i,g}^\dagger \hat c_{i,e} + \hat c_{i,e}^\dagger \hat c_{i,g}
\mapsto
\frac{1}{2}\bigl(x_{i,g}x_{i,e}+y_{i,g}y_{i,e}\bigr),
$$

$$
\hat n_{i,e}-\hat n_{i,g}
\mapsto
\frac{z_{i,g}-z_{i,e}}{2},
$$

provided those two local modes are adjacent in the JW ordering.

### Bosons: truncated binary / unary encodings to reuse

For boson mode `\mu`, let the truncated number and displacement operators be

$$
\tilde n_{b,\mu} = \tilde b_\mu^\dagger \tilde b_\mu,
\qquad
\tilde x_{\mu} = \tilde b_\mu + \tilde b_\mu^\dagger.
$$

#### Binary encoding

Store

$$
|n\rangle \mapsto |\operatorname{bin}(n)\rangle,
$$

and interpret `\tilde n_{b,\mu}`, `\tilde b_\mu`, `\tilde b_\mu^\dagger`, and `\tilde x_\mu` as truncated local matrices embedded on the binary code space and then Pauli-decomposed.

#### Unary encoding

Store

$$
|n\rangle \mapsto |0\cdots010\cdots0\rangle,
$$

and reuse the standard one-hot reductions

$$
\tilde n_{b,\mu} = \sum_{n=0}^{N_\mu} n\,\frac{e-z_{q^{(b)}_{\mu,n}}}{2},
$$

$$
\tilde x_\mu
= \frac{1}{2}\sum_{n=0}^{N_\mu-1}\sqrt{n+1}
\Bigl(x_{q^{(b)}_{\mu,n}}x_{q^{(b)}_{\mu,n+1}} + y_{q^{(b)}_{\mu,n}}y_{q^{(b)}_{\mu,n+1}}\Bigr).
$$

If a Hamiltonian uses `\tilde b_\mu` or `\tilde b_\mu^\dagger` separately rather than only `\tilde x_\mu`, unary still stays on the same adjacent-level one-hot chain; the resulting Pauli pieces are built from the same local `xx`, `yy`, `xy`, and `yx` combinations between levels `n` and `n+1`.

---

## 1. Generalized quantum Rabi model in two-orbital fermion form

### Name
Single-emitter Rabi / biased Rabi / longitudinal-transverse spin-boson surrogate.

### Second-quantized Hamiltonian

Let one emitter be represented by fermion modes `g,e` with the physical sector

$$
\hat n_g + \hat n_e = e.
$$

Then a generalized single-mode Rabi form is

$$
\hat H_{\mathrm{Rabi}} =
\varepsilon_g \hat n_g + \varepsilon_e \hat n_e
+ \Omega \hat a^\dagger \hat a
+ g_x(\hat a^\dagger + \hat a)
\bigl(\hat c_g^\dagger \hat c_e + \hat c_e^\dagger \hat c_g\bigr)
+ g_z(\hat a^\dagger + \hat a)(\hat n_e-\hat n_g).
$$

The standard transverse Rabi model is the `g_z=0` case; the extra `g_z` term gives a convenient longitudinal/bias extension.

### Structural JW + boson map

- `\hat n_g` and `\hat n_e` map to local `e/z` factors.
- The emitter flip is a short JW hopping block if `g,e` are adjacent.
- The cavity mode is one truncated boson register.
- So the mixed terms reduce to `\tilde x_a` multiplying either a local orbital-flip block or a local `z`-difference block.

Unary representative terms look like

$$
\tilde x_a\,(x_g x_e + y_g y_e),
\qquad
\tilde x_a\,(z_g-z_e),
$$

which, after substituting the unary form of `\tilde x_a`, become sums of products such as

`x_{q^{(b)}_{a,n}}x_{q^{(b)}_{a,n+1}} x_g x_e`,
`y_{q^{(b)}_{a,n}}y_{q^{(b)}_{a,n+1}} y_g y_e`,
`x_{q^{(b)}_{a,n}}x_{q^{(b)}_{a,n+1}} z_g`, and
`y_{q^{(b)}_{a,n}}y_{q^{(b)}_{a,n+1}} z_e`.

### Fit-to-repo note

This is the cleanest boson-coupled model if the goal is to test **one boson register plus a minimal fermionic matter sector** without the full lattice/Hubbard burden.

### Parameters

`\varepsilon_g`, `\varepsilon_e`, `\Omega`, `g_x`, optional `g_z`, cavity cutoff `n_{a,\max}`, boson encoding, and fermion-mode ordering.

### Feasibility

**High.** Very small matter sector, clear JW map, and only one boson register.

---

## 2. Multimode spin-boson bath model

### Name
Multimode spin-boson / dissipative two-level system in fermionic two-orbital form.

### Second-quantized Hamiltonian

Using the same two-orbital emitter representation,

$$
\hat H_{\mathrm{SB}} =
\varepsilon_g \hat n_g + \varepsilon_e \hat n_e
+ \sum_{\mu} \omega_\mu \hat b_\mu^\dagger \hat b_\mu
+ \sum_{\mu} \lambda_\mu^{(x)} (\hat b_\mu^\dagger + \hat b_\mu)
\bigl(\hat c_g^\dagger \hat c_e + \hat c_e^\dagger \hat c_g\bigr)
+ \sum_{\mu} \lambda_\mu^{(z)} (\hat b_\mu^\dagger + \hat b_\mu)(\hat n_e-\hat n_g).
$$

The bath spectral density is then encoded by the chosen mode set `{\omega_\mu,\lambda_\mu}`.

### Structural JW + boson map

- The matter map is the same as in Candidate 1.
- Each bath mode `\mu` is just another local boson register.
- The only extra burden relative to the single-mode case is multiple boson blocks and the corresponding coefficient bookkeeping.

Representative mapped terms are

$$
\tilde x_\mu\,(x_g x_e + y_g y_e),
\qquad
\tilde x_\mu\,(z_g-z_e),
$$

with the same unary/binary substitutions as above, repeated over `\mu`.

### Fit-to-repo note

This is a strong bosonic-inclusive benchmark if the repo wants **many boson modes but a tiny fermionic core**. It is especially useful when the question is how truncation and encoding behave as the boson count grows.

### Parameters

Bath mode count `M`, frequencies `\omega_\mu`, couplings `\lambda_\mu^{(x)}`, `\lambda_\mu^{(z)}`, emitter splitting/bias, per-mode cutoffs, boson encoding, and optional spectral-density discretization scheme.

### Feasibility

**High** for a few explicit bath modes; **medium** once the bath discretization becomes dense.

---

## 3. Tavis-Cummings / Dicke ensemble with fermionic emitters

### Name
Many-emitter cavity model in two-orbital fermionic form.

### Second-quantized Hamiltonian

For emitter `i`, use fermion modes `(i,g),(i,e)` with

$$
\hat n_{i,g}+\hat n_{i,e}=e.
$$

A rotating-wave Tavis-Cummings form is

$$
\hat H_{\mathrm{TC}} =
\Omega \hat a^\dagger \hat a
+ \sum_i \bigl(\varepsilon_{i,g}\hat n_{i,g} + \varepsilon_{i,e}\hat n_{i,e}\bigr)
+ \sum_i g_i\Bigl(\hat a^\dagger \hat c_{i,g}^\dagger \hat c_{i,e} + \hat a\,\hat c_{i,e}^\dagger \hat c_{i,g}\Bigr).
$$

A Dicke-style counter-rotating extension replaces the last line by

$$
\sum_i g_i(\hat a^\dagger+\hat a)
\bigl(\hat c_{i,g}^\dagger \hat c_{i,e} + \hat c_{i,e}^\dagger \hat c_{i,g}\bigr).
$$

### Structural JW + boson map

- Each emitter contributes only a short local orbital-flip block if `(i,g),(i,e)` are adjacent.
- The cavity stays a single shared boson register.
- For the rotating-wave form, one uses encoded `\tilde a` and `\tilde a^\dagger`; in unary, these expand into adjacent-level `xx/yy/xy/yx` pieces.
- For the Dicke form, everything can be written directly with `\tilde x_a` times local emitter-flip blocks.

Representative Dicke-style Pauli factors are

$$
\tilde x_a\,(x_{i,g}x_{i,e}+y_{i,g}y_{i,e}),
$$

while the rotating-wave form breaks the same structure into separate creation and annihilation pieces.

### Fit-to-repo note

This is the most direct route to **collective boson-coupled matter** without introducing itinerant fermion hopping. It is a clean intermediate target between single-emitter Rabi and full polaritonic lattices.

### Parameters

Emitter count `L`, level splittings, cavity frequency `\Omega`, couplings `g_i`, optional detunings/disorder, cavity cutoff, boson encoding, and emitter ordering in the JW chain.

### Feasibility

**Medium-high.** One shared boson register keeps the bosonic cost low even when the emitter count grows.

---

## 4. Jaynes-Cummings-Hubbard / Rabi-Hubbard lattice

### Name
Polaritonic lattice with local emitter-cavity coupling and boson hopping between cells.

### Second-quantized Hamiltonian

Let each cell `i` contain a cavity mode `\hat a_i` and a two-orbital emitter `(i,g),(i,e)`.

A Jaynes-Cummings-Hubbard form is

$$
\hat H_{\mathrm{JCH}} =
\sum_i \Bigl[
\Omega_i \hat a_i^\dagger \hat a_i
+ \varepsilon_{i,g}\hat n_{i,g}
+ \varepsilon_{i,e}\hat n_{i,e}
+ g_i\bigl(\hat a_i^\dagger \hat c_{i,g}^\dagger \hat c_{i,e} + \hat a_i\hat c_{i,e}^\dagger \hat c_{i,g}\bigr)
\Bigr]
- t_a\sum_{\langle i,j\rangle}\bigl(\hat a_i^\dagger \hat a_j + \hat a_j^\dagger \hat a_i\bigr),
$$

again with `\hat n_{i,g}+\hat n_{i,e}=e` on each cell.

A Rabi-Hubbard variant uses

$$
\sum_i g_i(\hat a_i^\dagger+\hat a_i)
\bigl(\hat c_{i,g}^\dagger \hat c_{i,e} + \hat c_{i,e}^\dagger \hat c_{i,g}\bigr)
$$

instead of the rotating-wave local coupling.

### Structural JW + boson map

- Local emitter-cavity coupling maps exactly as in Candidates 1 and 3, but now separately for each site `i`.
- Photon hopping `\tilde a_i^\dagger \tilde a_j + \mathrm{h.c.}` reuses the same boson-hopping primitive already needed in boson-only and Bose-Fermi lattice candidates.
- If an implementation later switches away from the blocked default, a site-local interleaving such as `[(i,g),(i,e),a_i]` is an attractive alternative for keeping the emitter flip short while placing each cavity block nearby.

Representative mapped structures therefore include:

1. purely bosonic intercell terms from `\tilde a_i^\dagger \tilde a_j + \mathrm{h.c.}`;
2. local mixed terms such as `\tilde x_{a_i}(x_{i,g}x_{i,e}+y_{i,g}y_{i,e})` in the Rabi-Hubbard form;
3. diagonal local level terms built only from `e/z` and boson-number blocks.

### Fit-to-repo note

This is the cleanest **many-body polariton lattice** extension that still respects the repo’s current “second quantization first, then encode bosons” workflow.

### Parameters

Cell count `L`, geometry/boundary, `\Omega_i`, `\varepsilon_{i,g}`, `\varepsilon_{i,e}`, `g_i`, boson hopping `t_a`, cavity cutoffs, boson encoding, and local-vs-blocked qubit ordering.

### Feasibility

**Medium.** Local couplings are easy; the cost comes from carrying one boson register per cell plus intercell boson hopping.

---

## 5. Pauli-Fierz active-space electron-photon Hamiltonian

### Name
Dipole-gauge active-space electron-photon model with explicit dipole self-energy.

### Second-quantized Hamiltonian

Let `a,b` label active fermionic orbitals and `\alpha` cavity/photon modes. Write

$$
\hat H_{\mathrm{PF}} =
\hat H_{\mathrm{el}}
+ \sum_\alpha \omega_\alpha \hat a_\alpha^\dagger \hat a_\alpha
+ \sum_\alpha \lambda_\alpha (\hat a_\alpha^\dagger+\hat a_\alpha)\hat D_\alpha
+ \sum_\alpha \frac{\lambda_\alpha^2}{2}\hat D_\alpha^2,
$$

with one-body dipole operator

$$
\hat D_\alpha = \sum_{a,b} d_{ab}^{(\alpha)} \hat c_a^\dagger \hat c_b.
$$

Here `\hat H_{\mathrm{el}}` can already include one- and two-electron active-space terms.

### Structural JW + boson map

- `\hat D_\alpha` is a sum of fermion number terms and fermion hopping/orbital-mixing blocks.
- Under JW, each `\hat c_a^\dagger \hat c_b` piece becomes the usual `xzx + yzy` string or a local `z` if `a=b`.
- The photon coupling is therefore just `\tilde x_\alpha` multiplying a fermionic one-body operator.
- The dipole self-energy `\hat D_\alpha^2` is boson-free after expansion and becomes a purely fermionic combination of constants, one-body pieces, and two-body products.

Representative mapped mixed terms are of the form

$$
\tilde x_\alpha\, z_a,
\qquad
\tilde x_\alpha\,(x_a z\cdots x_b + y_a z\cdots y_b).
$$

In unary photon encoding these become products of adjacent-level photon `xx+yy` pieces with the corresponding fermionic JW blocks.

### Fit-to-repo note

This is the right bosonic-inclusive target if the repo wants **explicit cavity-QED chemistry / active-space photon coupling** rather than the lattice-current surrogate already listed in `bose_fermi_and_vibronic_models.md`.

### Parameters

Active orbital count, electron number, `\hat H_{\mathrm{el}}`, photon mode count, frequencies `\omega_\alpha`, dipole matrices `d_{ab}^{(\alpha)}`, couplings `\lambda_\alpha`, photon cutoffs, boson encoding, and orbital ordering for JW.

### Feasibility

**Medium-high** for small active spaces and one/few photon modes. The main algebraic novelty is the explicit `\hat D_\alpha^2` bookkeeping, not the encoding layer.

---

## 6. Holstein-Tavis-Cummings / vibronic-polariton model

### Name
Molecular polariton model with both local vibrational bosons and a shared cavity boson.

### Second-quantized Hamiltonian

Let each molecule `i` have two fermion modes `(i,g),(i,e)` with one-particle constraint and one local vibration `\hat b_i`, while a shared cavity mode is `\hat a`.

A compact Holstein-Tavis-Cummings form is

$$
\hat H_{\mathrm{HTC}} =
\Omega_c \hat a^\dagger \hat a
+ \sum_i \Bigl[
\varepsilon_{i,g}\hat n_{i,g}
+ \varepsilon_{i,e}\hat n_{i,e}
+ \omega_{v,i}\hat b_i^\dagger \hat b_i
+ g_{v,i}(\hat b_i^\dagger+\hat b_i)\hat n_{i,e}
\Bigr]
+ \sum_i g_{c,i}\Bigl(\hat a^\dagger \hat c_{i,g}^\dagger \hat c_{i,e} + \hat a\hat c_{i,e}^\dagger \hat c_{i,g}\Bigr).
$$

One can add disorder in `\varepsilon_{i,e}` or `g_{v,i}` without changing the operator types.

### Structural JW + boson map

This candidate mixes **two distinct boson families**:

1. local vibrational bosons `\hat b_i`, which couple diagonally to local excited-state occupation;
2. a shared cavity boson `\hat a`, which couples through emitter flips.

So after JW and boson encoding, the model contains both:

- HH-like local density-displacement blocks,
- TC-like cavity-emitter exchange blocks.

Representative mapped structures are therefore

$$
\tilde x_{b_i}\, z_{i,e},
\qquad
\tilde a\,\hat c_{i,e}^\dagger \hat c_{i,g} + \tilde a^\dagger \hat c_{i,g}^\dagger \hat c_{i,e},
$$

or, in a Rabi-like variant,

$$
\tilde x_a\,(x_{i,g}x_{i,e}+y_{i,g}y_{i,e}).
$$

In unary form this means one local one-hot chain per vibrational mode, plus one more one-hot chain for the cavity mode.

### Fit-to-repo note

This is the most explicitly **mixed-bosonic** candidate in this note. It is a good target if the repo wants one Hamiltonian that simultaneously exercises local phonon-style bosons and global cavity-style bosons.

### Parameters

Emitter count `L`, cavity frequency `\Omega_c`, local vibration frequencies `\omega_{v,i}`, electronic splittings, vibronic couplings `g_{v,i}`, cavity couplings `g_{c,i}`, local vibrational cutoffs, cavity cutoff, boson encoding, and emitter ordering.

### Feasibility

**Medium.** All pieces are individually compatible with the repo conventions, but this is the first candidate here that combines two boson families at once.

---

## Short implementation ranking for this repo

If the goal is “add bosonic-inclusive models with the smallest conceptual jump away from the current repo contracts,” a practical order is:

1. **Generalized Rabi** — one boson mode, tiny fermionic core, clearest JW story.
2. **Multimode spin-boson bath** — same matter core, more boson registers.
3. **Tavis-Cummings / Dicke** — collective boson-coupled matter with only one shared cavity register.
4. **Pauli-Fierz active-space** — strongest chemistry-facing extension beyond the current cavity-Hubbard surrogate.
5. **Jaynes-Cummings-Hubbard / Rabi-Hubbard** — true many-body polariton lattice, but one boson block per cell.
6. **Holstein-Tavis-Cummings** — most mixed bosonic structure because local vibrations and cavity photons both remain explicit.

## Bottom-line fit summary

- **Best minimal boson-coupled benchmark:** generalized Rabi in two-orbital fermion form.
- **Best bath/discretization benchmark:** multimode spin-boson.
- **Best collective light-matter benchmark:** Tavis-Cummings / Dicke.
- **Best chemistry-facing cavity extension:** Pauli-Fierz active-space electron-photon model.
- **Best explicitly mixed-bosonic target:** Holstein-Tavis-Cummings.

## Repo-local anchors used for notation

- `README.md`
- `MATH/Math.md` sections on JW ordering, internal `e/x/y/z` Pauli letters, and binary/unary boson encodings
- `extra-hamiltonians/bose_fermi_and_vibronic_models.md`
- `extra-hamiltonians/fermion_phonon_models.md`

## Selected references and repo sources

### Repo-local sources

- `README.md`
- `MATH/Math.md`
- `extra-hamiltonians/bose_fermi_and_vibronic_models.md`
- `extra-hamiltonians/phonon_only_models.md`

### External references

1. A. J. Leggett, S. Chakravarty, A. T. Dorsey, M. P. A. Fisher, A. Garg, and W. Zwerger, *Dynamics of the dissipative two-state system*, **Rev. Mod. Phys.** 59, 1 (1987).  
   https://doi.org/10.1103/RevModPhys.59.1
2. M. Tavis and F. W. Cummings, *Approximate Solutions for an N-Molecule-Radiation-Field Hamiltonian*, **Phys. Rev.** 188, 692 (1969).  
   https://doi.org/10.1103/PhysRev.188.692
3. M. J. Hartmann, F. G. S. L. Brandão, and M. B. Plenio, *Strongly interacting polaritons in coupled arrays of cavities*, **Nature Physics** 2, 849-855 (2006).  
   https://doi.org/10.1038/nphys462
4. A. D. Greentree, C. Tahan, J. H. Cole, and L. C. L. Hollenberg, *Quantum phase transitions of light*, **Nature Physics** 2, 856-861 (2006).  
   https://doi.org/10.1038/nphys466
5. D. Sidler, C. Schäfer, M. Ruggenthaler, and A. Rubio, *Chemistry in Quantum Cavities: Exact Results, the Impact of Thermal Velocities, and Modified Dissociation*, **J. Phys. Chem. Lett.** 11, 7525-7530 (2020).  
   https://doi.org/10.1021/acs.jpclett.0c01556
6. J. Feist, J. Galego, and F. J. Garcia-Vidal, *A Theoretical Perspective on Molecular Polaritonics*, **ACS Photonics** 9, 205-216 (2022).  
   https://doi.org/10.1021/acsphotonics.2c00048
