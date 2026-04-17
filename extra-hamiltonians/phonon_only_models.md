# Phonon-only / boson-only Hamiltonian candidates

This note proposes boson-only Hamiltonians that fit the repo’s existing boson encodings (`binary` or `unary`) and require **no fermions**. The goal is not to pick a single winner yet, but to identify bosonic model families that can reuse the repo’s local truncated-boson machinery with minimal conceptual drift.

## Repo-local encoding conventions to preserve

Let the local boson cutoff be

$$
N_b = n_{\mathrm{ph,max}},\qquad d=N_b+1.
$$

For a boson-only chain with $L$ sites, the qubit count is naturally

$$
N_q = L q_{\mathrm{pb}},\qquad
q_{\mathrm{pb}}=
\begin{cases}
\max\{1,\lceil \log_2 d\rceil\}, & \text{binary},\\
d, & \text{unary}.
\end{cases}
$$

A boson-only register can therefore be viewed as site blocks

$$
[\text{site-0 bosons}\;|\;\cdots\;|\;\text{site-(L-1) bosons}],
$$

with printed Pauli-word order still taken as left-to-right $= q_{N_q-1}\cdots q_0$, and qubit $0$ the rightmost character.

For each site $i$, use the standard bosonic operators

$$
\hat n_i = \hat b_i^\dagger \hat b_i,
\qquad
\hat x_i = \hat b_i + \hat b_i^\dagger,
\qquad
\hat P_i = i(\hat b_i^\dagger-\hat b_i).
$$

### Binary encoding

$$
|n\rangle \mapsto |\operatorname{bin}(n)\rangle,
$$

with local operators understood as truncated $d\times d$ boson matrices zero-padded into the $2^{q_{\mathrm{pb}}}$ qubit space and then Pauli-decomposed. This is the most qubit-economical option.

### Unary encoding

$$
|n\rangle \mapsto |0\cdots 010\cdots 0\rangle,
$$

with one-hot occupation on each site block. On the physical one-hot subspace, representative local reductions are

$$
\hat n_i = \sum_{n=0}^{N_b} n\,\frac{e-z_{i,n}}{2},
$$

$$
\hat x_i = \frac12\sum_{n=0}^{N_b-1}\sqrt{n+1}\,\bigl(x_{i,n}x_{i,n+1}+y_{i,n}y_{i,n+1}\bigr),
$$

and hence diagonal number terms stay in the `e/z` sector while displacement terms become nearest-level `xx+yy` couplings inside one site block.

### Very small-cutoff binary example

For $N_b=1$ (`d=2`, one qubit per site), binary gives the especially simple reductions

$$
\hat n_i = \frac{e-z_i}{2},
\qquad
\hat x_i = x_i,
\qquad
\hat b_i^\dagger + \hat b_i = x_i.
$$

So any boson-only model built only from $\hat n_i$, $\hat x_i$, $\hat b_i$, and $\hat b_i^\dagger$ already sits inside the repo’s current operator vocabulary.

---

## 1. Bose-Hubbard chain

**Hamiltonian**

$$
\hat H_{\mathrm{BH}} =
-J\sum_{\langle i,j\rangle}\bigl(\hat b_i^\dagger \hat b_j + \hat b_j^\dagger \hat b_i\bigr)
+ \frac{U}{2}\sum_i \hat n_i(\hat n_i-1)
+ \sum_i \epsilon_i \hat n_i.
$$

**Mapping notes**

- The onsite pieces $\hat n_i$ and $\hat n_i(\hat n_i-1)$ are diagonal in the local occupation basis.
- In unary, diagonal pieces stay in local `e/z` strings only.
- In binary, they remain diagonal and decompose into local `e/z/zz/...` strings on the $q_{\mathrm{pb}}$-qubit site block.
- The hopping term uses only existing boson ladder operators $\hat b_i,\hat b_i^\dagger$; in unary this expands into products of local `xx`, `yy`, `xy`, `yx` pieces across two site blocks.

**Fit-to-repo note**

- This is the cleanest number-conserving boson-only analog of the repo’s lattice Hamiltonian style.
- It reuses local truncated boson encodings directly and needs no Jordan-Wigner layer.
- If a first boson-only benchmark is wanted, this is arguably the safest choice.

**Parameters**

- $J$: nearest-neighbor boson hopping
- $U$: onsite repulsion/attraction
- $\epsilon_i$: site potential / chemical-potential offset
- $L$, boundary condition, and local cutoff $N_b$

**Feasibility**

- **High**.
- Binary is attractive when qubit count is the bottleneck.
- Unary is attractive when transparent local Pauli structure matters more than qubit count.

---

## 2. Extended Bose-Hubbard chain

**Hamiltonian**

$$
\hat H_{\mathrm{EBH}} =
-J\sum_{\langle i,j\rangle}\bigl(\hat b_i^\dagger \hat b_j + \hat b_j^\dagger \hat b_i\bigr)
+ \frac{U}{2}\sum_i \hat n_i(\hat n_i-1)
+ V\sum_{\langle i,j\rangle} \hat n_i \hat n_j
+ \sum_i \epsilon_i \hat n_i.
$$

**Mapping notes**

- Relative to Bose-Hubbard, the new ingredient is $\hat n_i\hat n_j$, which is still diagonal.
- In unary, this remains a product of local `e/z` operators only.
- In binary, it remains a diagonal multi-qubit operator on two site blocks.
- The only genuinely off-diagonal ingredient is still the standard hopping term.

**Fit-to-repo note**

- This is a low-risk extension if one wants richer bosonic phase structure (density-wave / supersolid tendencies) without introducing new local operator types.
- It is especially natural if the repo later wants longer-range boson-boson couplings but still keep a local truncated Fock basis.

**Parameters**

- $J$, $U$, $V$, $\epsilon_i$
- lattice geometry / boundary
- local cutoff $N_b$

**Feasibility**

- **High**.
- This is nearly as implementation-friendly as standard Bose-Hubbard because the new term is diagonal.

---

## 3. Harmonic phonon chain with coordinate coupling

**Hamiltonian**

$$
\hat H_{\mathrm{harm}} =
\sum_i \omega_i\Bigl(\hat n_i + \frac12 e\Bigr)
+ \sum_{\langle i,j\rangle} \kappa_{ij}\,\hat x_i \hat x_j
+ \sum_i f_i\,\hat x_i.
$$

A simpler undriven version just drops the $f_i\hat x_i$ term.

**Mapping notes**

- The local harmonic term uses only $\hat n_i$.
- The intersite coupling is built from the existing displacement operator $\hat x_i=\hat b_i+\hat b_i^\dagger$.
- In unary,
  $$
  \hat x_i\hat x_j
  = \frac14\sum_{n,m}\sqrt{(n+1)(m+1)}
  \bigl(x x + y y\bigr)_{i;n,n+1}
  \bigl(x x + y y\bigr)_{j;m,m+1},
  $$
  so the result is a sum of two-site-block Pauli strings built from internal `x/y` letters only.
- In binary, each local $\hat x_i$ is obtained by the same local matrix-to-Pauli decomposition already used in the repo.

**Fit-to-repo note**

- This is the most literal phonon-only candidate: no particles hopping between sites is required if one wants to stay close to lattice-vibration language.
- It matches the repo’s existing $\hat x_i$ primitive very directly.
- If the target is “phonons without electrons,” this is the most on-brand baseline.

**Parameters**

- $\omega_i$: local oscillator frequencies
- $\kappa_{ij}$: spring-like / displacement couplings
- $f_i$: optional static linear displacement bias or drive term
- $L$, boundary, cutoff $N_b$

**Feasibility**

- **High** for static spectra and short-to-moderate dynamics.
- Unary is especially interpretable here because $\hat x_i$ has a sparse nearest-level structure.

---

## 4. Anharmonic (Duffing / Kerr-like) phonon chain

**Hamiltonian**

A coordinate-space anharmonic version is

$$
\hat H_{\mathrm{anh}} =
\sum_i \left[\omega_i\Bigl(\hat n_i + \frac12 e\Bigr) + \lambda_i \hat x_i^4\right]
+ \sum_{\langle i,j\rangle} \kappa_{ij}\,\hat x_i\hat x_j.
$$

A normal-ordered surrogate with simpler diagonal structure is

$$
\hat H_{\mathrm{Kerr}} =
\sum_i \left[\omega_i \hat n_i + \frac{K_i}{2}\hat n_i(\hat n_i-1)\right]
+ \sum_{\langle i,j\rangle} \kappa_{ij}\,\hat x_i\hat x_j.
$$

**Mapping notes**

- The Kerr-like surrogate is easy: it only adds diagonal $\hat n_i(\hat n_i-1)$ terms.
- The more phonon-native Duffing term $\hat x_i^4$ is still compatible with the repo’s boson encodings because it is built from repeated products of the already-defined local $\hat x_i$ operator.
- In unary, $\hat x_i^4$ stays local to one site block but produces a denser local `x/y` PauliPolynomial than plain $\hat x_i$.
- In binary, $\hat x_i^4$ can be treated as a local truncated-boson matrix before Pauli decomposition.

**Fit-to-repo note**

- This is the best candidate if the physical emphasis is genuinely “anharmonic phonons,” not just interacting lattice bosons.
- It preserves the boson-only Hilbert-space story and keeps all nonlinearity local.
- Compared with the plain harmonic chain, it is more expressive but more term-heavy.

**Parameters**

- $\omega_i$, $\kappa_{ij}$
- either $\lambda_i$ (Duffing) or $K_i$ (Kerr-like normal-ordered version)
- optional disorder in any of the above
- $L$, boundary, cutoff $N_b$

**Feasibility**

- **Medium** for the $\hat x_i^4$ version because local Pauli term count grows quickly.
- **High** for the Kerr-like surrogate.
- Good candidate after a simpler harmonic or Bose-Hubbard baseline exists.

---

## 5. Disordered phonon / boson chain

**Hamiltonian**

A flexible disordered template is

$$
\hat H_{\mathrm{dis}} =
\sum_i \left[\omega_i\Bigl(\hat n_i + \frac12 e\Bigr) + \frac{K_i}{2}\hat n_i(\hat n_i-1) + f_i\hat x_i\right]
+ \sum_{\langle i,j\rangle} \left[\kappa_{ij}\hat x_i\hat x_j - J_{ij}(\hat b_i^\dagger \hat b_j + \hat b_j^\dagger \hat b_i)\right].
$$

Special cases include disordered harmonic chains ($K_i=J_{ij}=0$) and disordered Bose-Hubbard chains ($\kappa_{ij}=f_i=0$).

**Mapping notes**

- Disorder changes coefficients, not operator types.
- That means all local encoding rules from the previous models carry over verbatim.
- Diagonal disorder in $\omega_i$ or $K_i$ is especially cheap because it only rescales already-diagonal operators.
- Bond disorder in $J_{ij}$ or $\kappa_{ij}$ only changes the weights of already-allowed two-site bosonic couplings.

**Fit-to-repo note**

- This is attractive if the repo wants localization / robustness / transport diagnostics without adding new local degrees of freedom.
- It is also a natural stress test for encoding choices because disorder breaks clean translational shortcuts but leaves the operator basis unchanged.

**Parameters**

- site-dependent $\omega_i, K_i, f_i$
- bond-dependent $J_{ij}, \kappa_{ij}$
- disorder distribution / seed
- $L$, boundary, cutoff $N_b$

**Feasibility**

- **High**.
- Computationally, disorder is mostly a bookkeeping change on top of already-compatible bosonic operators.

---

## 6. Driven Kerr / coupled cavity or phonon array

**Hamiltonian**

A boson-only rotating-frame model is

$$
\hat H_{\mathrm{drv}}(t) =
\sum_i \left[\Delta_i \hat n_i + \frac{K_i}{2}\hat n_i(\hat n_i-1)\right]
- J\sum_{\langle i,j\rangle}(\hat b_i^\dagger \hat b_j + \hat b_j^\dagger \hat b_i)
+ \sum_i \left[\Omega_i(t)\hat b_i^\dagger + \Omega_i^*(t)\hat b_i\right].
$$

For real drive amplitude, the last term is simply

$$
\sum_i \Omega_i(t)\,\hat x_i.
$$

**Mapping notes**

- Static terms are the same bosonic building blocks as Bose-Hubbard/Kerr.
- The drive term is especially convenient because it is linear in the existing displacement operator $\hat x_i$.
- In unary, each driven site contributes sparse local `xx+yy` structure within the one-hot block.
- In binary, the drive is whatever local Pauli decomposition the truncated $\hat x_i$ matrix yields.

**Fit-to-repo note**

- This is the strongest time-dynamics-facing boson-only candidate because it matches the repo’s existing pattern “fixed Pauli operator labels with time-dependent coefficients.”
- It also naturally covers effective bosonic cavity arrays without explicitly introducing two-level atoms or fermions.
- If the goal is to test drive/control logic on a pure boson surface, this is the most natural option.

**Parameters**

- $\Delta_i$: rotating-frame detuning / onsite frequency
- $K_i$: onsite Kerr nonlinearity
- $J$: intercavity / intermode hopping
- $\Omega_i(t)$: coherent drive envelope, amplitude, phase, frequency content
- $L$, boundary, cutoff $N_b$

**Feasibility**

- **High** for closed-system driven dynamics at moderate cutoff.
- Open-system loss channels would require an additional Lindblad layer, but the Hamiltonian part alone is already repo-compatible.

---

## Practical recommendation order

If the repo eventually adds boson-only model builders, the lowest-risk sequence is:

1. **Harmonic phonon chain** — most literal phonon-only baseline, directly uses $\hat n_i$ and $\hat x_i$.
2. **Bose-Hubbard chain** — simplest standard interacting boson lattice model.
3. **Disordered variants** — same operator basis, richer diagnostics.
4. **Driven Kerr / cavity array** — best pure-boson testbed for existing drive machinery.
5. **Extended Bose-Hubbard** — easy diagonal extension.
6. **Full anharmonic $\hat x^4$ chain** — most expressive, but also the densest local Pauli expansion.

## Bottom-line fit summary

- **Best “literal phonon-only” candidate:** harmonic phonon chain with $\hat x_i\hat x_j$ coupling.
- **Best “standard bosonic many-body benchmark” candidate:** Bose-Hubbard.
- **Best “reuse current drive logic” candidate:** driven Kerr / cavity array.
- **Best “minimal extra implementation burden” extension:** disordered or extended Bose-Hubbard.

## Selected references and repo sources

### Repo-local sources

- `README.md` (repo scope and boson-encoding context)
- `MATH/Math.md`, especially Sections 4 and 6.1–6.2.3 (local boson Hilbert space, binary/unary encodings, phonon number/displacement reductions)
- `src/quantum/hubbard_latex_python_pairs.py` (existing boson operator helpers and unary Pauli reductions)

### External references

- M. P. A. Fisher, P. B. Weichman, G. Grinstein, and D. S. Fisher, “Boson localization and the superfluid-insulator transition,” *Physical Review B* **40**, 546–570 (1989). https://journals.aps.org/prb/abstract/10.1103/PhysRevB.40.546
- D. Jaksch, C. Bruder, J. I. Cirac, C. W. Gardiner, and P. Zoller, “Cold bosonic atoms in optical lattices,” *Physical Review Letters* **81**, 3108 (1998). arXiv: https://arxiv.org/abs/cond-mat/9805329
- C. Lagoin *et al.*, “Extended Bose–Hubbard model with dipolar excitons,” *Nature* **609**, 485–489 (2022). https://doi.org/10.1038/s41586-022-05123-z
- H. Matsuda and K. Ishii, “Localization of Normal Modes and Energy Transport in the Disordered Harmonic Chain,” *Progress of Theoretical Physics Supplement* **45**, 56–86 (1970). https://doi.org/10.1143/PTPS.45.56
- M. J. Hartmann, F. G. S. L. Brandão, and M. B. Plenio, “Strongly interacting polaritons in coupled arrays of cavities,” *Nature Physics* **2**, 849–855 (2006). https://doi.org/10.1038/nphys462
- A. D. Greentree, C. Tahan, J. H. Cole, and L. C. L. Hollenberg, “Quantum phase transitions of light,” *Nature Physics* **2**, 856 (2006). arXiv: https://arxiv.org/abs/cond-mat/0609050
