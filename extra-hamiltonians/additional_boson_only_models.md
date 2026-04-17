# Additional boson-only Hamiltonian candidates

This note is a **supplement** to `phonon_only_models.md`. It intentionally focuses on boson-only candidates that were **not** already covered there, while keeping the same repo-facing rules:

- write each model first in **second-quantized form**,
- map bosons using the repo’s existing **binary** or **unary** boson encodings,
- use internal Pauli letters **`e/x/y/z`**,
- and print Pauli words in the repo order
  $$
  q_{N_q-1}\cdots q_0,
  $$
  with **`q_0` the rightmost character**.

The goal is to make the operator content and index usage unambiguous before any code work exists.

## Shared boson-register and index conventions

Let the local boson cutoff be

$$
N_b = n_{\mathrm{ph,max}},
\qquad
d = N_b + 1.
$$

For a boson-only system with `L` sites,

$$
N_q = L q_{\mathrm{pb}},
\qquad
q_{\mathrm{pb}}=
\begin{cases}
\max\{1,\lceil \log_2 d\rceil\}, & \text{binary},\\
d, & \text{unary}.
\end{cases}
$$

Use the following indices throughout:

- site indices: $$i,j \in \{0,1,\dots,L-1\},$$
- local occupation labels: $$n,m \in \{0,1,\dots,N_b\},$$
- nearest-neighbor sums `\sum_{\langle i,j\rangle}` count each bond once,
- when a model uses directed hopping phases, write the bond set as `\mathcal B` and sum over ordered pairs `(i,j) \in \mathcal B` once.

For site `i`, denote the boson number operator by

$$
\hat n_i = \hat b_i^\dagger \hat b_i.
$$

### Binary block labels

For binary encoding, let the qubits belonging to site `i` be the block

$$
\beta(i,0),\beta(i,1),\dots,\beta(i,q_{\mathrm{pb}}-1).
$$

Take `\beta(i,0)` to be the **least-significant bit** of the binary codeword for local occupation `n`, with increasing block index moving toward more significant bits on that site block. All local boson operators on site `i` are first written as truncated `d\times d` matrices in the local occupation basis `|0\rangle,\dots,|N_b\rangle`, then zero-padded if needed into the binary code space, then Pauli-decomposed on that site block using only `e/x/y/z`.

### Unary block labels

For unary encoding, let the qubits belonging to site `i` be

$$
u(i,0),\nu(i,1),\dots,\nu(i,N_b),
$$

where `\nu(i,n)` is the qubit corresponding to local occupation level `n` on site `i`.

On the physical one-hot subspace,

$$
\hat n_i = \sum_{n=0}^{N_b} n\,\frac{e-z_{\nu(i,n)}}{2},
$$

$$
\hat b_i^\dagger + \hat b_i
= \frac12\sum_{n=0}^{N_b-1}\sqrt{n+1}\,
\bigl(x_{\nu(i,n)}x_{\nu(i,n+1)} + y_{\nu(i,n)}y_{\nu(i,n+1)}\bigr),
$$

and the local two-boson Hermitian ladder combination is

$$
(\hat b_i^\dagger)^2 + \hat b_i^2
= \frac12\sum_{n=0}^{N_b-2}\sqrt{(n+1)(n+2)}\,
\bigl(x_{\nu(i,n)}x_{\nu(i,n+2)} + y_{\nu(i,n)}y_{\nu(i,n+2)}\bigr).
$$

So:

- diagonal functions of `\hat n_i` stay in the local `e/z` sector,
- single-boson transitions `\hat b_i^\dagger`, `\hat b_i` connect levels `n \leftrightarrow n+1`,
- two-boson transitions `(\hat b_i^\dagger)^2`, `\hat b_i^2` connect levels `n \leftrightarrow n+2`.

### Qubit-order note restated explicitly

Whenever a representative Pauli factor such as

$$
x_{\nu(i,n)} y_{\nu(j,m+1)}
$$

is expanded to a full word, place each factor on its absolute qubit slot, fill every untouched qubit with `e`, and then print the final string in the global order

$$
q_{N_q-1}\cdots q_0,
$$

with **qubit `q_0` rightmost**. This note uses labeled site/block qubits to avoid ambiguity before flattening to absolute indices.

---

## 1. Pair-hopping / pair-superfluid boson lattice

### Second-quantized Hamiltonian

$$
\hat H_{\mathrm{pair}} =
-J_1\sum_{\langle i,j\rangle}\bigl(\hat b_i^\dagger \hat b_j + \hat b_j^\dagger \hat b_i\bigr)
-J_2\sum_{\langle i,j\rangle}\bigl((\hat b_i^\dagger)^2 \hat b_j^2 + (\hat b_j^\dagger)^2 \hat b_i^2\bigr)
+ \frac{U}{2}\sum_i \hat n_i(\hat n_i-e)
+ \sum_i \epsilon_i \hat n_i.
$$

### Binary / unary mapping notes

- The `J_1` and onsite `U, \epsilon_i` terms use the same bosonic primitives already familiar from the standard Bose-Hubbard note.
- The genuinely new term is the **pair hop**
  $$
  (\hat b_i^\dagger)^2 \hat b_j^2 + (\hat b_j^\dagger)^2 \hat b_i^2.
  $$
- In unary, `(\hat b_i^\dagger)^2 + \hat b_i^2` is a next-nearest-level transition inside site block `i`, so pair hopping becomes products of two such local pair ladders across blocks `i` and `j`.
- Representative unary Pauli monomials therefore involve factors such as
  $$
  x_{\nu(i,n)}x_{\nu(i,n+2)}x_{\nu(j,m)}x_{\nu(j,m+2)},
  $$
  together with the corresponding `xxyy`, `yyxx`, and `yyyy` combinations coming from multiplying the two local Hermitian pair ladders.
- In binary, build local truncated matrices for `\hat b_i^2` and `(\hat b_i^\dagger)^2` on block `\beta(i,\cdot)` and then form the two-block PauliPolynomial exactly as for ordinary hopping, just with a denser local operator.

### Index guidance

- `\sum_{\langle i,j\rangle}` counts each unordered bond once.
- The unary sums above use `n=0,\dots,N_b-2` and `m=0,\dots,N_b-2` because pair ladders need room for `n+2` and `m+2`.
- Total boson number `\sum_i \hat n_i` is conserved.

### Why this is a distinct candidate

This is the cleanest boson-only route to **pair-superfluid** or **boson-pair transport** physics without introducing fermions or new degrees of freedom.

---

## 2. Density-assisted / correlated-hopping boson chain

### Second-quantized Hamiltonian

$$
\hat H_{\mathrm{corr}} =
-\sum_{\langle i,j\rangle}
\Bigl[J + \alpha\bigl(\hat n_i + \hat n_j - e\bigr)\Bigr]
\bigl(\hat b_i^\dagger \hat b_j + \hat b_j^\dagger \hat b_i\bigr)
+ \frac{U}{2}\sum_i \hat n_i(\hat n_i-e)
+ V\sum_{\langle i,j\rangle}\hat n_i\hat n_j
+ \sum_i \epsilon_i \hat n_i.
$$

### Binary / unary mapping notes

- Relative to ordinary Bose-Hubbard, the new ingredient is that the hopping amplitude is **dressed by occupation**.
- In unary, `\hat n_i` and `\hat n_j` are diagonal `e/z` operators on the site blocks, so the correlated-hopping term is just the usual off-diagonal hopping PauliPolynomial multiplied by extra local `z` factors from the same two site blocks.
- Representative unary strings therefore look like a standard hopping pattern on `i` and `j`, dressed by additional diagonal factors such as `z_{\nu(i,r)}` or `z_{\nu(j,s)}`.
- In binary, the construction is the same idea: multiply the diagonal block polynomial for `\hat n_i + \hat n_j - e` by the already-encoded two-site hopping polynomial.
- The `V\hat n_i\hat n_j` term remains diagonal in both encodings.

### Index guidance

- `\langle i,j\rangle` is again an unordered nearest-neighbor bond counted once.
- The occupation-dependent prefactor acts on the **same two site blocks** as the hopping term; no extra sites are introduced.
- Setting `\alpha=0` reduces this model back toward a standard extended Bose-Hubbard form.

### Why this is a distinct candidate

This is a good candidate if the repo wants bosonic transport where tunneling strength depends on local occupation, while still staying entirely inside the current boson register story.

---

## 3. Quadratic pairing / squeezing boson chain

### Second-quantized Hamiltonian

For real pairing amplitudes,

$$
\hat H_{\mathrm{sq}} =
\sum_i \omega_i \hat n_i
- \sum_{\langle i,j\rangle} J_{ij}\bigl(\hat b_i^\dagger \hat b_j + \hat b_j^\dagger \hat b_i\bigr)
+ \sum_{\langle i,j\rangle} \lambda_{ij}\bigl(\hat b_i^\dagger \hat b_j^\dagger + \hat b_i \hat b_j\bigr)
+ \frac12\sum_i g_i\bigl((\hat b_i^\dagger)^2 + \hat b_i^2\bigr).
$$

### Binary / unary mapping notes

- The hopping and number terms are standard.
- The intersite pairing term
  $$
  \hat b_i^\dagger \hat b_j^\dagger + \hat b_i \hat b_j
  $$
  is number non-conserving but still built only from the already-encoded single-boson ladders on the two site blocks.
- In unary, this creates level changes `n \leftrightarrow n+1` on site `i` and `m \leftrightarrow m+1` on site `j` simultaneously, so representative Pauli monomials include products such as
  $$
  x_{\nu(i,n)}x_{\nu(i,n+1)}x_{\nu(j,m)}x_{\nu(j,m+1)},
  $$
  together with the corresponding `xxyy`, `yyxx`, and `yyyy` combinations.
- The onsite parametric term `(\hat b_i^\dagger)^2 + \hat b_i^2` uses the local `n \leftrightarrow n+2` formula given in the shared conventions above.
- In binary, no new encoding rule is needed: use the truncated local matrices for `\hat b_i`, `\hat b_i^\dagger`, and `\hat b_i^2` on each site block and Pauli-decompose the resulting local or two-site operators.

### Index guidance

- The intersite pairing sum uses the same nearest-neighbor bond set as hopping, unless a longer-range pairing graph is specified.
- The unary single-ladder pieces use `n,m=0,\dots,N_b-1`.
- Total boson number is **not** conserved, but boson parity may still be conserved if only even-boson onsite terms are present.

### Why this is a distinct candidate

This is the most natural boson-only candidate if the target is **squeezing**, **Bogoliubov-type pairing**, or number-nonconserving bosonic dynamics on the same encoded Hilbert space.

---

## 4. Three-body / constrained Bose-Hubbard chain

### Second-quantized Hamiltonian

$$
\hat H_{\mathrm{3b}} =
-J\sum_{\langle i,j\rangle}\bigl(\hat b_i^\dagger \hat b_j + \hat b_j^\dagger \hat b_i\bigr)
+ \frac{U}{2}\sum_i \hat n_i(\hat n_i-e)
+ \frac{W}{6}\sum_i \hat n_i(\hat n_i-e)(\hat n_i-2e)
+ V\sum_{\langle i,j\rangle}\hat n_i\hat n_j
+ \sum_i \epsilon_i \hat n_i.
$$

### Binary / unary mapping notes

- The new ingredient is the **three-body onsite interaction**
  $$
  \hat n_i(\hat n_i-e)(\hat n_i-2e),
  $$
  which is still purely diagonal in the local occupation basis.
- In unary, this means the entire new term stays in the local `e/z` sector on each site block, just like `\hat n_i` and `\hat n_i(\hat n_i-e)`.
- In binary, it remains a diagonal polynomial on block `\beta(i,\cdot)` and decomposes only into `e/z/zz/\dots` strings on that block.
- The off-diagonal content is still only the ordinary boson hopping term.

### Index guidance

- This model is only nontrivial when the local cutoff allows occupations above `2`, so in practice it is most meaningful for `N_b \ge 3`.
- Large positive `W` penalizes triple occupancy and can approximate a three-body constraint without changing the encoding.
- If a stricter hard constraint is desired later, it should still be implemented as a restriction inside the **same** truncated local occupation basis, not via a new encoding.

### Why this is a distinct candidate

This is the cleanest boson-only way to study **occupancy constraints** and higher-body local interactions while keeping the mapping almost entirely diagonal.

---

## 5. Peierls-phase / synthetic-flux boson chain

### Second-quantized Hamiltonian

Let `\mathcal B` be an oriented bond set, containing each nearest-neighbor bond once with a chosen direction. Then

$$
\hat H_{\mathrm{flux}} =
-\sum_{(i,j)\in\mathcal B}
\Bigl(J_{ij} e^{i\phi_{ij}} \hat b_i^\dagger \hat b_j
+ J_{ij} e^{-i\phi_{ij}} \hat b_j^\dagger \hat b_i\Bigr)
+ \frac{U}{2}\sum_i \hat n_i(\hat n_i-e)
+ \sum_i \epsilon_i \hat n_i.
$$

Equivalently,

$$
\hat H_{\mathrm{flux}} =
-\sum_{(i,j)\in\mathcal B} J_{ij}
\Bigl[\cos\phi_{ij}\,\bigl(\hat b_i^\dagger \hat b_j + \hat b_j^\dagger \hat b_i\bigr)
+ i\sin\phi_{ij}\,\bigl(\hat b_i^\dagger \hat b_j - \hat b_j^\dagger \hat b_i\bigr)\Bigr]
+ \frac{U}{2}\sum_i \hat n_i(\hat n_i-e)
+ \sum_i \epsilon_i \hat n_i.
$$

### Binary / unary mapping notes

- The `\cos\phi_{ij}` piece is the familiar Hermitian hopping term.
- The genuinely new structure is the **current-like antisymmetric term**
  $$
  i\bigl(\hat b_i^\dagger \hat b_j - \hat b_j^\dagger \hat b_i\bigr).
  $$
- In unary, the symmetric hopping part gives the usual `xx+yy`-type two-block strings, while the antisymmetric current part gives `xy-yx`-type combinations across the two site blocks.
- In binary, the same separation holds after matrix embedding: complex hopping phases produce two-site PauliPolynomials containing both symmetric and antisymmetric `x/y` structures.
- The onsite interaction and potential terms remain diagonal exactly as before.

### Index guidance

- Because phases are directional, `(i,j)\in\mathcal B` is an **ordered** bond, included once.
- The reverse bond is not separately summed; its contribution is already the Hermitian conjugate term shown explicitly.
- If the model is specialized to a 1D chain, one can simply take `\mathcal B = \{(0,1),(1,2),\dots,(L-2,L-1)\}`.

### Why this is a distinct candidate

This is the simplest boson-only candidate for **synthetic gauge fields**, **currents**, and phase-sensitive transport without leaving the repo’s encoded boson framework.

---

## Compact fit summary

- **Best for pair transport / pair superfluidity:** pair-hopping lattice.
- **Best for occupation-dependent tunneling:** density-assisted / correlated-hopping chain.
- **Best for squeezing and number-nonconserving bosonic dynamics:** quadratic pairing / squeezing chain.
- **Best for diagonal higher-body constraints:** three-body / constrained Bose-Hubbard.
- **Best for currents and synthetic gauge structure:** Peierls-phase / synthetic-flux boson chain.

## Bottom-line note

Together with `phonon_only_models.md`, this gives a broader boson-only menu:

1. standard number-conserving boson transport,
2. phonon-like coordinate couplings,
3. pair motion,
4. occupation-dressed tunneling,
5. number-nonconserving squeezing,
6. higher-body occupancy penalties,
7. phase-sensitive bosonic currents.

All of these remain expressible on the repo’s existing **truncated local boson Hilbert space** with the existing **binary/unary encodings**, and all representative Pauli content stays in the repo’s internal `e/x/y/z` notation.
