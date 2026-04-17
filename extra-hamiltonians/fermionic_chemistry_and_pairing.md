# Fermionic chemistry and pairing Hamiltonians compatible with this repo

This note proposes **pure fermionic** Hamiltonian families that fit the repo’s existing
**second-quantized -> Jordan-Wigner (JW) -> PauliPolynomial** workflow without introducing bosons or changing the operator layer.

## Repo-aligned conventions

- Start from the **second-quantized Hamiltonian**.
- Then map with the repo’s existing JW source of truth:
  - `fermion_plus_operator(repr_mode="JW", nq, j)`
  - `fermion_minus_operator(repr_mode="JW", nq, j)`
- Use internal Pauli letters **`e/x/y/z`**.
- Printed Pauli words are ordered left-to-right as `q_(N_q-1) ... q_0`, with qubit `q_0` the **rightmost** character.
- The canonical number primitive is
  $$
  \hat n_p = \hat c_p^\dagger \hat c_p = \frac{e-z_p}{2}.
  $$
- For real coefficients and `p < q`, the Hermitian one-body hopping primitive has the JW structure
  $$
  \hat c_p^\dagger \hat c_q + \hat c_q^\dagger \hat c_p
  \;\mapsto\;
  \frac{1}{2}\Bigl(x_p z_{p+1}\cdots z_{q-1} x_q + y_p z_{p+1}\cdots z_{q-1} y_q\Bigr),
  $$
  with the interval understood relative to the chosen fermion ordering.
- The current repo chemistry prototype is already closest to **blocked** spin-orbital ordering (`ordering="blocked"`).

A good practical rule: if a candidate can be written entirely as sums of
1. number terms `n_p`,
2. one-body transfers `c_p^\dagger c_q + h.c.`, and/or
3. quartic fermion terms `c_p^\dagger c_q^\dagger c_s c_r`,

then it already fits the repo’s algebraic contract.

---

## 1) General electronic-structure Hamiltonian

**Category:** ab initio / active-space molecular chemistry

### Second-quantized Hamiltonian

$$
\hat H_{\mathrm{mol}}
=
E_{\mathrm{nuc}} e
+ \sum_{pq} h_{pq}\, \hat c_p^\dagger \hat c_q
+ \frac{1}{2}\sum_{pqrs} g_{pqrs}\, \hat c_p^\dagger \hat c_q^\dagger \hat c_s \hat c_r.
$$

This is the same structural family already present in `src/quantum/chemistry/molecular_hamiltonian.py`.

### JW-mapped structural form / representative mapped terms

- Constant term:
  $$
  E_{\mathrm{nuc}}\, e\cdots e.
  $$
- Diagonal one-body term:
  $$
  h_{pp}\, \hat n_p
  = \frac{h_{pp}}{2}(e-z_p).
  $$
- Off-diagonal one-body term (`p<q`, real coefficient):
  $$
  h_{pq}(\hat c_p^\dagger \hat c_q + h.c.)
  \mapsto
  \frac{h_{pq}}{2}\Bigl(x_p z_{p+1}\cdots z_{q-1} x_q + y_p z_{p+1}\cdots z_{q-1} y_q\Bigr).
  $$
- Density-density piece inside the two-body tensor:
  $$
  \hat n_p \hat n_q
  = \frac{1}{4}(e-z_p)(e-z_q).
  $$
- Generic exchange / double-excitation quartic terms map to sums of 4-body `x/y` strings with JW parity strings, i.e. `xxxx`, `xxyy`, `yyxx`, `yyyy`, plus the appropriate `z` bridges.

### Why it fits this repo

- The repo already has a chemistry Hamiltonian builder in `src/quantum/chemistry/`.
- It uses exactly the same second-quantized fermion objects and JW encoding as the rest of the operator layer.
- It is the most direct non-lattice extension because no new algebra is required, only different integral tensors.

### Likely knobs / parameters

- active-space size
- frozen-core choice
- basis set / orbital basis
- one-body integrals `h_{pq}`
- two-body integrals `g_{pqrs}`
- electron number, spin sector, symmetry sector
- orbital ordering before JW

### Feasibility note

**Highest-feasibility / nearest-term target.** The repo already has the skeleton for this family, so this is more extension/curation than invention.

---

## 2) Pariser-Parr-Pople (PPP) Hamiltonian

**Category:** semi-empirical π-electron chemistry

### Second-quantized Hamiltonian

A repo-friendly PPP form is
$$
\hat H_{\mathrm{PPP}}
=
\sum_i \alpha_i \hat n_i
- \sum_{i<j,\sigma} t_{ij}\bigl(\hat c_{i\sigma}^\dagger \hat c_{j\sigma} + h.c.\bigr)
+ \sum_i U_i \hat n_{i\uparrow}\hat n_{i\downarrow}
+ \sum_{i<j} V_{ij}(\hat n_i-n_i^{(\mathrm{ref})} e)(\hat n_j-n_j^{(\mathrm{ref})} e),
$$
with
$$
\hat n_i = \hat n_{i\uparrow}+\hat n_{i\downarrow}.
$$
A common neutral choice is `n_i^(ref)=1` for one π orbital per site/atom.

### JW-mapped structural form / representative mapped terms

- Onsite number term:
  $$
  \alpha_i \hat n_i
  \mapsto
  \alpha_i\Bigl(e - \frac{z_{i\uparrow}+z_{i\downarrow}}{2}\Bigr).
  $$
- Hopping term:
  $$
  -t_{ij}(\hat c_{i\sigma}^\dagger \hat c_{j\sigma}+h.c.)
  \mapsto
  -\frac{t_{ij}}{2}\Bigl(x_{i\sigma} z\cdots z x_{j\sigma} + y_{i\sigma} z\cdots z y_{j\sigma}\Bigr).
  $$
- Onsite repulsion:
  $$
  U_i \hat n_{i\uparrow}\hat n_{i\downarrow}
  = \frac{U_i}{4}(e-z_{i\uparrow})(e-z_{i\downarrow}).
  $$
- Intersite Coulomb term:
  $$
  V_{ij}(\hat n_i-n_i^{(\mathrm{ref})} e)(\hat n_j-n_j^{(\mathrm{ref})} e)
  $$
  becomes a sparse polynomial containing only `e`, `z`, and `zz` pieces after expanding the densities.

### Why it fits this repo

- It is still a pure fermionic Hamiltonian in second quantization.
- It is chemistry-facing, but far lighter than full ab initio molecular integrals.
- In an atomic-orbital / π-orbital basis it is structurally sparse, which is attractive for PauliPolynomial generation and ADAPT/HVA-style operator pools.
- It is a natural bridge between simple model Hamiltonians and full chemistry.

### Likely knobs / parameters

- molecular graph / π-orbital graph
- onsite energies `\alpha_i`
- hopping amplitudes `t_{ij}`
- onsite repulsions `U_i`
- long-range Coulomb parameters `V_{ij}` (often distance-dependent)
- charge offsets `n_i^(ref)`
- electron count / spin sector

### Feasibility note

**Very high feasibility.** Easier than full electronic structure, but still chemically meaningful and closer to the repo’s current JW workflow than adding a wholly new algebraic sector.

---

## 3) Reduced BCS / Richardson pairing Hamiltonian

**Category:** number-conserving pairing model

### Second-quantized Hamiltonian

Let `p` label paired time-reversed orbitals. Define
$$
\hat N_p = \hat n_{p\uparrow}+\hat n_{p\downarrow},
\qquad
\hat P_p^\dagger = \hat c_{p\uparrow}^\dagger \hat c_{p\downarrow}^\dagger,
\qquad
\hat P_p = \hat c_{p\downarrow}\hat c_{p\uparrow}.
$$
Then the standard reduced BCS form is
$$
\hat H_{\mathrm{rBCS}}
=
\sum_p \varepsilon_p \hat N_p
- \sum_{pq} g_{pq}\, \hat P_p^\dagger \hat P_q.
$$
The simplest Richardson case takes `g_{pq}=g`.

### JW-mapped structural form / representative mapped terms

- Pair occupancy term:
  $$
  \varepsilon_p \hat N_p
  \mapsto
  \varepsilon_p\Bigl(e - \frac{z_{p\uparrow}+z_{p\downarrow}}{2}\Bigr).
  $$
- Diagonal pairing term:
  $$
  \hat P_p^\dagger \hat P_p = \hat n_{p\uparrow}\hat n_{p\downarrow}
  = \frac{1}{4}(e-z_{p\uparrow})(e-z_{p\downarrow}).
  $$
- Hermitian same-orbital pair field carries a two-qubit `x/y` structure with a JW bridge; in blocked ordering it has representative terms of the form
  $$
  x_{p\uparrow} z\cdots z x_{p\downarrow} - y_{p\uparrow} z\cdots z y_{p\downarrow}.
  $$
- Pair transfer `\hat P_p^\dagger \hat P_q + h.c.` becomes a sum of 4-body strings built from `x/y` on the four spin-orbitals involved, with the required JW `z` strings in between. Representative families are `xxxx`, `xxyy`, `yyxx`, `yyyy` dressed by parity strings.

### Why it fits this repo

- It is pure fermionic second quantization, no bosons needed.
- It is a compact pairing benchmark with a much more structured quartic sector than full chemistry.
- It stresses exactly the pieces this repo already knows how to encode: number operators, pair creation/annihilation, and quartic fermion products.
- It gives a clean benchmark between “chemistry-like” and “correlated pairing” without requiring a spatial lattice.

### Likely knobs / parameters

- single-particle energies `\varepsilon_p`
- constant or level-dependent pairing matrix `g_{pq}`
- number of active paired orbitals
- number of pairs / total particle number
- orbital ordering (blocked vs interleaved)

### Feasibility note

**High feasibility.** Algebraically simpler than full chemistry, though in the repo’s current blocked ordering the same-orbital pair operators are not as local as they would be in interleaved ordering.

---

## 4) Anderson impurity model

**Category:** impurity / embedding / correlated quantum dot

### Second-quantized Hamiltonian

For one interacting impurity orbital coupled to a fermionic bath,
$$
\hat H_{\mathrm{AIM}}
=
\sum_{k,\sigma} \epsilon_k \hat c_{k\sigma}^\dagger \hat c_{k\sigma}
+ \epsilon_d \sum_\sigma \hat d_\sigma^\dagger \hat d_\sigma
+ U\, \hat n_{d\uparrow}\hat n_{d\downarrow}
+ \sum_{k,\sigma}\Bigl(V_k \hat c_{k\sigma}^\dagger \hat d_\sigma + V_k^* \hat d_\sigma^\dagger \hat c_{k\sigma}\Bigr).
$$

### JW-mapped structural form / representative mapped terms

- Bath and impurity occupations map to `e/z` pieces:
  $$
  \epsilon_k \hat n_{k\sigma} \mapsto \frac{\epsilon_k}{2}(e-z_{k\sigma}),
  \qquad
  \epsilon_d \hat n_{d\sigma} \mapsto \frac{\epsilon_d}{2}(e-z_{d\sigma}).
  $$
- Local impurity interaction:
  $$
  U\hat n_{d\uparrow}\hat n_{d\downarrow}
  = \frac{U}{4}(e-z_{d\uparrow})(e-z_{d\downarrow}).
  $$
- Hybridization with real `V_k`:
  $$
  V_k(\hat c_{k\sigma}^\dagger \hat d_\sigma + h.c.)
  \mapsto
  \frac{V_k}{2}\Bigl(x_{k\sigma} z\cdots z x_{d\sigma} + y_{k\sigma} z\cdots z y_{d\sigma}\Bigr).
  $$
- If `V_k` is complex, the Hermitian mapped term also includes the usual `yx-xy` combination.

### Why it fits this repo

- It is still only fermions, and every term is built from the same primitives the repo already uses.
- It is a natural non-lattice benchmark for VQE / ADAPT because the bath size can be dialed continuously.
- It connects cleanly to embedding / impurity-solver style workflows, which are conceptually close to active-space chemistry.

### Likely knobs / parameters

- number of bath orbitals
- bath energies `\epsilon_k`
- impurity level `\epsilon_d`
- local interaction `U`
- hybridizations `V_k`
- chemical potential / filling
- spin symmetry constraints

### Feasibility note

**High feasibility for small bath discretizations.** This is a very good “medium complexity” target: richer than reduced BCS, but still much lighter than a generic molecular two-electron tensor.

---

## 5) Multi-orbital Anderson / Slater-Kanamori impurity Hamiltonian

**Category:** multi-orbital impurity with Hund physics

### Second-quantized Hamiltonian

A compact way to write the local correlated shell is
$$
\hat H_{\mathrm{loc}}
=
\sum_{ab,\sigma} t_{ab}\, \hat d_{a\sigma}^\dagger \hat d_{b\sigma}
+ \frac{1}{2}\sum_{abcd,\sigma\sigma'} V_{abcd}\,
\hat d_{a\sigma}^\dagger \hat d_{b\sigma'}^\dagger \hat d_{d\sigma'} \hat d_{c\sigma},
$$
with `V` restricted to the rotationally invariant **Kanamori** form parameterized by `U` and `J` (equivalently `U`, `U'=U-2J`, `J`).

The full impurity model adds a bath and hybridization:
$$
\hat H
=
\hat H_{\mathrm{loc}}
+ \sum_{\ell a\sigma} \epsilon_{\ell a}\, \hat c_{\ell a\sigma}^\dagger \hat c_{\ell a\sigma}
+ \sum_{\ell a\sigma}\Bigl(V_{\ell a}\hat c_{\ell a\sigma}^\dagger \hat d_{a\sigma} + h.c.\Bigr).
$$

### JW-mapped structural form / representative mapped terms

- One-body crystal-field and bath terms map exactly like the general chemistry one-body sector.
- Density-density Kanamori pieces map to `e/z/zz` polynomials.
- Representative local **pair-hopping** term,
  $$
  \hat d_{a\uparrow}^\dagger \hat d_{a\downarrow}^\dagger \hat d_{b\downarrow} \hat d_{b\uparrow} + h.c.,
  $$
  maps to a sum of 4-body `x/y` strings with two JW parity bridges; structurally it is the same kind of object as the reduced-BCS pair-transfer term.
- Representative local **spin-flip** term,
  $$
  \hat d_{a\uparrow}^\dagger \hat d_{b\downarrow}^\dagger \hat d_{a\downarrow} \hat d_{b\uparrow} + h.c.,
  $$
  also becomes a Hermitian sum of `xxxx/xxyy/yyxx/yyyy`-type strings, again dressed by the needed `z` strings.
- Bath hybridization is just the usual one-body `xx+yy` JW transfer structure.

### Why it fits this repo

- It stays entirely inside the repo’s fermionic second-quantized + JW framework.
- It is a strong benchmark for operator pools because it mixes density, exchange, pair-hopping, and bath-coupling structure in one model.
- It is relevant if the repo ever wants to test ADAPT/VQE on impurity-solver style problems beyond single-orbital AIM.

### Likely knobs / parameters

- number of correlated orbitals
- crystal-field matrix `t_{ab}`
- `U`, `J` (and `U'` if exposed separately)
- bath size and bath energies
- hybridization amplitudes
- target filling / spin sector / orbital symmetry

### Feasibility note

**Medium feasibility.** Still fully compatible with the current operator layer, but materially denser than single-orbital AIM or reduced BCS. Best treated as a later-stage benchmark after the simpler chemistry/PPP/AIM cases.

---

## Recommendation order for this repo

If the goal is “new fermionic Hamiltonians with maximum reuse of the current second-quantized + JW stack”, the most natural order is:

1. **General electronic-structure Hamiltonian**
2. **PPP Hamiltonian**
3. **Anderson impurity model**
4. **Reduced BCS / Richardson pairing**
5. **Multi-orbital Anderson / Kanamori impurity**

Rationale:

- **(1) and (2)** are closest to the repo’s existing chemistry path.
- **(3)** is a very good non-lattice impurity benchmark with modest implementation overhead.
- **(4)** is excellent for pairing physics and compact quartic structure.
- **(5)** is powerful but should come after the simpler cases because the local quartic sector is denser.

## Bottom line

All five candidates are compatible with the repo’s existing fermionic contract because they can be assembled from the same primitives already used elsewhere:

- `\hat c_p^\dagger`, `\hat c_p`
- `\hat n_p=(e-z_p)/2`
- one-body transfers `\hat c_p^\dagger \hat c_q + h.c.`
- quartic terms `\hat c_p^\dagger \hat c_q^\dagger \hat c_s \hat c_r`

So from the repo’s point of view, these are not “new algebra” Hamiltonians; they are **new coefficient tensors / connectivity patterns on the same JW fermion backbone**.

---

## References and links

### Repo anchors

- `MATH/Math.md` — JW ladder operators, number primitive, qubit/Pauli-word ordering.
- `src/quantum/chemistry/molecular_hamiltonian.py` — existing repo chemistry Hamiltonian builder.
- `src/quantum/hubbard_latex_python_pairs.py` — internal `e/x/y/z` and printed-string placement conventions.

### External references

1. Ryan Babbush et al., *Exponentially more precise quantum simulation of fermions I: Quantum chemistry in second quantization* (NJP 2016 / arXiv:1506.01020). https://arxiv.org/abs/1506.01020
2. Marcel D. Fabian, Nina Glaser, Gemma C. Solomon, *The PPP model – a minimum viable parametrisation of conjugated chemistry for modern computing applications* (Digital Discovery, 2026). https://doi.org/10.1039/D5DD00445D
3. Rudolph Pariser and Robert G. Parr, *A Semi-Empirical Theory of the Electronic Spectra and Electronic Structure of Complex Unsaturated Molecules. I.* (J. Chem. Phys. 1953). https://doi.org/10.1063/1.1698929
4. J. A. Pople, *Electron interaction in unsaturated hydrocarbons* (Trans. Faraday Soc. 1953). https://doi.org/10.1039/TF9534901375
5. P. W. Anderson, *Localized Magnetic States in Metals* (Phys. Rev. 1961). https://doi.org/10.1103/PhysRev.124.41
6. R. W. Richardson, *Exact eigenstates of the pairing-force Hamiltonian* (Nuclear Physics, 1964). https://www.sciencedirect.com/science/article/pii/002955826490687X
7. Olga Goulko et al., *Comparative study of adaptive variational quantum eigensolvers for multi-orbital impurity models* (Communications Physics, 2022). https://www.nature.com/articles/s42005-022-01089-6
