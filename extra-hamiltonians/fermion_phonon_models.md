# Fermion+phonon Hamiltonian candidates compatible with repo JW fermions and binary/unary phonons

This note proposes fermion+phonon / electron-phonon Hamiltonians that stay structurally compatible with the repo’s existing conventions:

- fermions mapped by Jordan-Wigner (JW),
- phonons truncated locally with either binary or unary encoding,
- internal Pauli letters written as `e/x/y/z`,
- Pauli-word order left-to-right as `q_(N_q-1)...q_0`, with qubit `q_0` the rightmost character.

The rule used throughout is:

1. write the Hamiltonian in second-quantized form,
2. then map its fermion pieces with JW,
3. then map each phonon mode with the existing binary or unary truncation.

This is a structural design note, not a full term-by-term Pauli expansion for every model.

---

## Shared mapping primitives

### Fermions: JW primitives

For fermion mode `p`,

$$
\hat c_p^\dagger = \frac{1}{2}(x_p - i y_p)\prod_{r=0}^{p-1} z_r,
\qquad
\hat c_p = \frac{1}{2}(x_p + i y_p)\prod_{r=0}^{p-1} z_r.
$$

Number operators map as

$$
\hat n_p = \hat c_p^\dagger \hat c_p = \frac{e - z_p}{2}.
$$

A Hermitian hopping block for `p<q` maps as

$$
\hat c_p^\dagger \hat c_q + \hat c_q^\dagger \hat c_p
\mapsto
\frac{1}{2}\Big(x_p z_{p+1}\cdots z_{q-1} x_q + y_p z_{p+1}\cdots z_{q-1} y_q\Big).
$$

So every candidate below reduces to combinations of:

- density factors `((e-z_p)/2)`,
- density differences `((z_a-z_b)/2)` up to constants,
- JW hopping strings,
- products of those fermionic pieces with encoded phonon displacement/number operators.

### Phonons: local truncation and encoding

Let each phonon mode have cutoff

$$
d = n_{\mathrm{ph,max}} + 1.
$$

#### Binary encoding

Each local occupation is stored as

$$
|n\rangle \mapsto |\operatorname{bin}(n)\rangle,
\qquad
q_{\mathrm{pb}} = \lceil \log_2 d\rceil.
$$

Then the truncated local operators are

$$
\tilde n_b = \sum_{n=0}^{d-1} n\,|n\rangle\langle n|,
$$

$$
\tilde x_b = \tilde b + \tilde b^\dagger = \sum_{n=0}^{d-2} \sqrt{n+1}\Big(|n+1\rangle\langle n| + |n\rangle\langle n+1|\Big),
$$

understood on the binary code space. In practice, binary encoding keeps the same algebraic model form but changes the local qubit realization of `\tilde n_b` and `\tilde x_b`.

#### Unary encoding

Each local occupation is stored one-hot:

$$
|n\rangle \mapsto |0\cdots 010\cdots 0\rangle.
$$

For unary qubits `q_{\mu,n}^{(b)}` attached to phonon mode `\mu`,

$$
\tilde n_{b,\mu} = \sum_{n=0}^{d-1} n\,\frac{e-z_{\mu,n}}{2},
$$

and

$$
\tilde x_{\mu} = \tilde b_\mu + \tilde b_\mu^\dagger
= \frac{1}{2}\sum_{n=0}^{d-2}\sqrt{n+1}\Big(x_{\mu,n}x_{\mu,n+1}+y_{\mu,n}y_{\mu,n+1}\Big).
$$

This makes density-displacement models especially natural: they become sums of `z`-type fermion factors times nearest-neighbor `xx+yy` hopping on the unary occupation chain.

---

## Candidate 1: spinful Hubbard-Holstein / onsite Holstein

### Second-quantized Hamiltonian

$$
\hat H_{\mathrm{HH}}
=
-t\sum_{\langle i,j\rangle,\sigma}
\Big(\hat c_{i\sigma}^\dagger \hat c_{j\sigma}+\hat c_{j\sigma}^\dagger \hat c_{i\sigma}\Big)
+U\sum_i \hat n_{i\uparrow}\hat n_{i\downarrow}
+\sum_{i,\sigma} v_i \hat n_{i\sigma}
+\omega_0\sum_i \hat b_i^\dagger \hat b_i
+g\sum_i (\hat b_i+\hat b_i^\dagger)(\hat n_i-\bar n),
$$

with `\hat n_i = \hat n_{i\uparrow}+\hat n_{i\downarrow}`.

### Structural JW + boson map

- fermion hopping: standard JW hopping strings,
- onsite repulsion: products of local `((e-z)/2)` factors,
- phonon energy: encoded `\tilde n_{b,i}`,
- electron-phonon coupling: encoded displacement `\tilde x_i` times local density.

Using the repo convention at half filling, `\hat n_i-1` becomes a pure `z` combination.

Unary representative term:

$$
-\frac{g}{4}\sum_{i}\sum_{n=0}^{d-2}\sqrt{n+1}
\big(z_{i\uparrow}+z_{i\downarrow}\big)
\Big(x_{i,n}^{(b)}x_{i,n+1}^{(b)}+y_{i,n}^{(b)}y_{i,n+1}^{(b)}\Big),
$$

plus constant/identity shifts from the chosen density reference.

Binary representative term:

$$
g\sum_i \tilde x_i\Big(\sum_\sigma \frac{e-z_{i\sigma}}{2}-\bar n\,e\Big).
$$

### Fit-to-repo note

Highest-fit candidate. This is the direct extension/generalization of the repo’s present HH conventions and should remain the anchor model family.

### Parameters

- `t`, `U`, `v_i`
- `\omega_0`, `g`
- filling reference `\bar n`
- cutoff `n_{\mathrm{ph,max}}`
- ordering, boundary, boson encoding

### Feasibility

**Very high.** Already native in spirit and notation.

---

## Candidate 2: extended / breathing-mode Holstein variant

### Second-quantized Hamiltonian

A compact nonlocal-density variant is

$$
\hat H
=
\hat H_{\mathrm{Hub}}
+\omega_0\sum_i \hat b_i^\dagger \hat b_i
+\sum_{i,j} g_{ij}(\hat b_i+\hat b_i^\dagger)(\hat n_j-\bar n_j).
$$

A breathing-mode choice is a signed short-range kernel, e.g.

$$
g_{ij} =
\begin{cases}
 g_0, & i=j,\\
-g_1, & j\in \mathcal N(i),\\
0, & \text{otherwise.}
\end{cases}
$$

### Structural JW + boson map

Nothing new is needed beyond density-displacement blocks; only the coupling matrix changes.

Unary representative term:

$$
-\frac{1}{4}\sum_{i,j,\sigma}\sum_{n=0}^{d-2} g_{ij}\sqrt{n+1}
\,z_{j\sigma}
\Big(x_{i,n}^{(b)}x_{i,n+1}^{(b)}+y_{i,n}^{(b)}y_{i,n+1}^{(b)}\Big),
$$

again up to constants from `\bar n_j`.

Binary representative term:

$$
\sum_{i,j} g_{ij}\,\tilde x_i\Big(\sum_\sigma \frac{e-z_{j\sigma}}{2}-\bar n_j e\Big).
$$

### Fit-to-repo note

Very good fit if phonons remain site-indexed. This is the easiest next family after onsite HH because it only generalizes the coupling stencil from local to short-range/nonlocal.

### Parameters

- Hubbard-sector parameters as above
- phonon frequency `\omega_0`
- coupling kernel `g_{ij}` or `(g_0,g_1,...)`
- optional site-dependent `\bar n_j`

### Feasibility

**High.** Same primitives as HH; only more coefficient channels.

---

## Candidate 3: SSH / Peierls bond-coupled model

### Second-quantized Hamiltonian

For bond phonons on nearest-neighbor bonds `\langle i,j\rangle`,

$$
\hat H_{\mathrm{SSH}}
=
-\sum_{\langle i,j\rangle,\sigma}
\Big[t-\alpha(\hat b_{ij}+\hat b_{ij}^\dagger)\Big]
\Big(\hat c_{i\sigma}^\dagger \hat c_{j\sigma}+\hat c_{j\sigma}^\dagger \hat c_{i\sigma}\Big)
+\omega_0\sum_{\langle i,j\rangle}\hat b_{ij}^\dagger \hat b_{ij}
+U\sum_i \hat n_{i\uparrow}\hat n_{i\downarrow},
$$

or equivalently

$$
\hat H_{\mathrm{SSH}} = \hat H_{\mathrm{Hub}} + \omega_0\sum_{\langle i,j\rangle}\hat b_{ij}^\dagger \hat b_{ij}
+\alpha\sum_{\langle i,j\rangle,\sigma}(\hat b_{ij}+\hat b_{ij}^\dagger)
\Big(\hat c_{i\sigma}^\dagger \hat c_{j\sigma}+\hat c_{j\sigma}^\dagger \hat c_{i\sigma}\Big).
$$

### Structural JW + boson map

This is the first genuinely different structure: the phonon displacement multiplies a JW hopping block rather than a density block.

For a bond phonon `\mu=(i,j)` and fermion modes `p<q`,

$$
\tilde x_{\mu}
\cdot
\frac{1}{2}\Big(x_p z_{p+1}\cdots z_{q-1} x_q + y_p z_{p+1}\cdots z_{q-1} y_q\Big).
$$

Unary representative term:

$$
\frac{\alpha}{4}\sum_{\langle i,j\rangle,\sigma}\sum_{n=0}^{d-2}\sqrt{n+1}
\Big(x_{\mu,n}^{(b)}x_{\mu,n+1}^{(b)}+y_{\mu,n}^{(b)}y_{\mu,n+1}^{(b)}\Big)
\Big(x_p z\cdots z x_q + y_p z\cdots z y_q\Big).
$$

In blocked order and for adjacent same-spin lattice modes, the fermion string can simplify to `x_p x_q + y_p y_q`.

### Fit-to-repo note

Good conceptual fit for 1D chain workflows, but it wants bond-indexed phonon registers instead of site-indexed ones. Still fully compatible with the existing JW fermion layer and both boson encodings.

### Parameters

- `t`, `U`
- `\omega_0`
- bond coupling `\alpha`
- bond set / boundary choice
- cutoff and boson encoding

### Feasibility

**Medium-high.** Algebraically clean; implementation cost comes from bond phonon bookkeeping rather than new operator theory.

---

## Candidate 4: truncated lattice Fröhlich-type model

### Second-quantized Hamiltonian

A lattice truncation of long-range density-displacement coupling can be written as

$$
\hat H_{\mathrm{Fr}} = \hat H_f + \sum_j \omega_j \hat b_j^\dagger \hat b_j
+\sum_{i,j} M_{ij}(\hat b_j+\hat b_j^\dagger)(\hat n_i-\bar n_i),
$$

with a long-range kernel such as

$$
M_{ij} = \frac{g\,e^{-|R_i-R_j|/\xi}}{(|R_i-R_j|^2+a^2)^{\nu/2}},
$$

then truncated to the finite lattice/window actually retained.

### Structural JW + boson map

Structurally this is still density-displacement, so it is closer to Holstein than SSH. The only change is that the phonon mode and density site need not coincide.

Unary representative term:

$$
-\frac{1}{4}\sum_{i,j,\sigma}\sum_{n=0}^{d-2} M_{ij}\sqrt{n+1}
\,z_{i\sigma}
\Big(x_{j,n}^{(b)}x_{j,n+1}^{(b)}+y_{j,n}^{(b)}y_{j,n+1}^{(b)}\Big),
$$

up to the reference-density constants.

Binary representative term:

$$
\sum_{i,j} M_{ij}\,\tilde x_j\Big(\sum_\sigma \frac{e-z_{i\sigma}}{2}-\bar n_i e\Big).
$$

### Fit-to-repo note

Good fit if treated as a coefficient-matrix generalization of HH. It keeps site phonons and site densities, so the main extension is a denser coupling graph.

### Parameters

- fermion Hamiltonian `\hat H_f` (Hubbard-like or simpler)
- phonon frequencies `\omega_j`
- coupling scale `g`
- decay length `\xi`, short-distance regulator `a`, exponent `\nu`
- truncation radius / retained mode set

### Feasibility

**High** for small/medium `L`; **medium** if a very dense long-range kernel is kept, because Pauli-term count grows quickly.

---

## Candidate 5: two-orbital Jahn-Teller / vibronic lattice form

### Second-quantized Hamiltonian

A linear `E\otimes e`-style lattice form can be written using two orbitals `a,b` per site and two local phonon modes `Q_2,Q_3`:

$$
\hat H_{\mathrm{JT}}
=
\hat H_f^{(2\mathrm{orb})}
+\omega\sum_i\Big(\hat b_{i,2}^\dagger \hat b_{i,2}+\hat b_{i,3}^\dagger \hat b_{i,3}\Big)
+g\sum_i\Big[(\hat b_{i,2}+\hat b_{i,2}^\dagger)\hat \tau_i^x + (\hat b_{i,3}+\hat b_{i,3}^\dagger)\hat \tau_i^z\Big],
$$

where

$$
\hat \tau_i^x = \sum_\sigma \Big(\hat c_{ia\sigma}^\dagger \hat c_{ib\sigma}+\hat c_{ib\sigma}^\dagger \hat c_{ia\sigma}\Big),
$$

$$
\hat \tau_i^z = \sum_\sigma \Big(\hat n_{ia\sigma}-\hat n_{ib\sigma}\Big).
$$

### Structural JW + boson map

- `\hat \tau_i^z` is just a difference of number operators, hence a sum of `z` terms.
- `\hat \tau_i^x` is an orbital-flip hopping block, hence a standard JW `xzx + yzy` object.
- each phonon mode again contributes either unary `xx+yy` chain terms or a binary truncated displacement operator.

Representative `Q_3` unary term:

$$
\frac{g}{4}\sum_{i,\sigma}\sum_{n=0}^{d-2}\sqrt{n+1}
\Big(z_{ib\sigma}-z_{ia\sigma}\Big)
\Big(x_{i,3,n}^{(b)}x_{i,3,n+1}^{(b)}+y_{i,3,n}^{(b)}y_{i,3,n+1}^{(b)}\Big).
$$

Representative `Q_2` unary term:

$$
\frac{g}{4}\sum_{i,\sigma}\sum_{n=0}^{d-2}\sqrt{n+1}
\Big(x_{ia\sigma} z\cdots z x_{ib\sigma}+y_{ia\sigma} z\cdots z y_{ib\sigma}\Big)
\Big(x_{i,2,n}^{(b)}x_{i,2,n+1}^{(b)}+y_{i,2,n}^{(b)}y_{i,2,n+1}^{(b)}\Big).
$$

### Fit-to-repo note

Compatible at the operator level, but it requires a broader fermion index map than the current single-orbital HH surface. Good candidate if the repo ever expands from single-band HH to multi-orbital vibronic physics.

### Parameters

- orbital hopping / crystal-field / interaction terms inside `\hat H_f^{(2\mathrm{orb})}`
- phonon frequency `\omega`
- Jahn-Teller coupling `g`
- one or two local mode families (`Q_2,Q_3`)
- cutoff and boson encoding per mode

### Feasibility

**Medium.** Fully compatible with JW + binary/unary bosons, but materially broader than the present lattice data model.

---

## Candidate 6: Anderson-Holstein impurity model

### Second-quantized Hamiltonian

$$
\hat H_{\mathrm{AH}}
=
\epsilon_d\sum_\sigma \hat n_{d\sigma}
+U\hat n_{d\uparrow}\hat n_{d\downarrow}
+\sum_{k,\sigma} \epsilon_k \hat c_{k\sigma}^\dagger \hat c_{k\sigma}
+\sum_{k,\sigma} V_k\Big(\hat c_{k\sigma}^\dagger \hat d_\sigma + \hat d_\sigma^\dagger \hat c_{k\sigma}\Big)
+\omega_0 \hat b^\dagger \hat b
+g(\hat b+\hat b^\dagger)(\hat n_d-\bar n_d),
$$

with `\hat n_d = \hat n_{d\uparrow}+\hat n_{d\downarrow}`.

### Structural JW + boson map

- impurity and bath orbitals are just fermion modes in one JW chain,
- hybridization is standard JW hopping,
- impurity-phonon coupling is a one-register density-displacement block.

Unary representative term:

$$
-\frac{g}{4}\sum_{\sigma}\sum_{n=0}^{d-2}\sqrt{n+1}
\,z_{d\sigma}
\Big(x_{n}^{(b)}x_{n+1}^{(b)}+y_{n}^{(b)}y_{n+1}^{(b)}\Big),
$$

again up to constant shifts from `\bar n_d`.

Binary representative term:

$$
g\,\tilde x_b\Big(\sum_\sigma \frac{e-z_{d\sigma}}{2}-\bar n_d e\Big).
$$

### Fit-to-repo note

Lower fit to the current lattice-first HH pipelines, but still extremely compatible with the repo’s operator layer. It would make a useful impurity benchmark surface because it is small, expressive, and uses exactly the same JW and boson-encoding primitives.

### Parameters

- impurity level `\epsilon_d`
- onsite repulsion `U`
- bath energies `\epsilon_k`
- hybridizations `V_k`
- phonon frequency `\omega_0`
- coupling `g`
- cutoff / boson encoding

### Feasibility

**Medium-high.** Very feasible as a small benchmark family; less aligned with the present lattice workflow surface.

---

## Practical ranking for this repo

If the goal is “most compatible with current repo structure per unit implementation pain,” the natural order is:

1. **onsite Hubbard-Holstein / Holstein**,
2. **extended / breathing-mode Holstein**,
3. **truncated lattice Fröhlich**,
4. **SSH / Peierls**,
5. **Anderson-Holstein** as a compact benchmark family,
6. **two-orbital Jahn-Teller / vibronic** as the most ambitious structural extension.

Reason:

- candidates 1, 2, and 4 reuse the same density-displacement backbone,
- candidate 3 reuses the same boson encodings but couples them to JW hopping blocks,
- candidate 6 changes geometry more than algebra,
- candidate 5 changes both geometry and fermion flavor structure.

---

## Minimal implementation guidance implied by the mappings

Across all six models, the reusable operator building blocks are the same:

- fermion densities `\hat n_p = (e-z_p)/2`,
- fermion hopping blocks `\hat c_p^\dagger \hat c_q + h.c.`,
- encoded phonon number operators `\tilde n_b`,
- encoded phonon displacement operators `\tilde x_b = \tilde b + \tilde b^\dagger`.

So the main design choice per model is not the algebra layer; it is the **coupling graph**:

- site density ↔ site phonon,
- site density ↔ nonlocal phonon,
- bond hopping ↔ bond phonon,
- orbital pseudospin ↔ local vibronic mode,
- impurity density ↔ single local phonon.

That is why all six models are structurally compatible with the repo’s JW fermion mapping and its binary/unary boson truncations.

---

## Sources and citations

### Repo-local anchors

- `README.md`
- `MATH/Math.md`, especially the JW and boson-encoding sections and the explicit HH substitutions.

### External model references

1. T. Holstein, *Studies of polaron motion: Part II. The “small” polaron*, **Annals of Physics** 8 (1959) 343-389. https://doi.org/10.1016/0003-4916(59)90003-X
2. W. P. Su, J. R. Schrieffer, A. J. Heeger, *Solitons in Polyacetylene*, **Phys. Rev. Lett.** 42 (1979) 1698-1701. https://doi.org/10.1103/PhysRevLett.42.1698
3. H. Fröhlich, *Electrons in lattice fields*, **Advances in Physics** 3 (1954) 325-361. https://doi.org/10.1080/00018735400101213
4. R. Requist, C. R. Proetto, E. K. U. Gross, *Asymptotic analysis of the Berry curvature in the Jahn-Teller model*, **Phys. Rev. A** 96 (2017) 062503. https://doi.org/10.1103/PhysRevA.96.062503
5. A. C. Hewson, D. Meyer, *Numerical renormalization group study of the Anderson-Holstein impurity model*, **J. Phys.: Condens. Matter** 14 (2002) 427-445. https://doi.org/10.1088/0953-8984/14/3/312
6. H. C. Lee, H.-Y. Choi, *Path integral approach to the Anderson-Holstein model*, **Phys. Rev. B** 69 (2004) 075109. https://doi.org/10.1103/PhysRevB.69.075109
