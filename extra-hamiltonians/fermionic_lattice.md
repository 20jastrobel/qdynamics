# Pure fermionic lattice Hamiltonians worth shortlisting here

This note is intentionally **repo-convention first**:

- `README.md` says the public production focus remains **Hubbard-Holstein (HH)**, so the models below should be read as **shared fermionic-core add-ons** that could plug into existing builder / exact-bench / VQE / time-dynamics surfaces, not as a proposal to replace HH as the repo headline.
- I write each candidate in **second-quantized form first**, then in **Jordan-Wigner (JW) structural form**.
- For Pauli words I use the repo’s internal letters **`e/x/y/z`**.
- Printed Pauli words follow the repo ordering convention from `MATH/Math.md`: words are written left-to-right as `q_{N_q-1} ... q_0`, with **qubit `q_0` the rightmost symbol**.
- JW primitives, rewritten in the repo letter style, are
  
  $$
  \hat c_p^\dagger = \frac{1}{2}(x_p - i y_p)\prod_{r=0}^{p-1} z_r,
  \qquad
  \hat c_p = \frac{1}{2}(x_p + i y_p)\prod_{r=0}^{p-1} z_r,
  \qquad
  \hat n_p = \frac{e-z_p}{2}.
  $$
  
  Hence for any two modes `p < q`,
  
  $$
  \hat c_p^\dagger \hat c_q + \hat c_q^\dagger \hat c_p
  =
  \frac12\left(x_p z_{p+1}\cdots z_{q-1} x_q + y_p z_{p+1}\cdots z_{q-1} y_q\right).
  $$

## Recommended implementation order

1. **Ionic Hubbard** — almost a preset over current Hubbard + site-potential machinery.
2. **Extended spinful Hubbard (`t-U-V`)** — closest true Hamiltonian extension of the existing fermionic core.
3. **Spinless `t-V` chain / lattice** — cheap qubit count, good exact/VQE benchmark.
4. **`t-t'-U` Hubbard** — same symmetries, longer JW strings, good stress-test.
5. **Falicov-Kimball** — multicomponent but still number-conserving and diagonal in one species.
6. **Kitaev chain** — strongest stretch target because pairing breaks fixed-particle-number assumptions.

---

## 1) Ionic Hubbard model

- **Name / category**: spinful lattice fermions; Hubbard variant with staggered onsite potential.

- **Second-quantized Hamiltonian**:
  
  $$
  \hat H_{\mathrm{ionic}}
  =
  -t\sum_{\langle i,j\rangle,\sigma}
  \left(
  \hat c_{i\sigma}^\dagger \hat c_{j\sigma}
  +
  \hat c_{j\sigma}^\dagger \hat c_{i\sigma}
  \right)
  +
  U\sum_i \hat n_{i\uparrow}\hat n_{i\downarrow}
  +
  \frac{\Delta}{2}\sum_i (-1)^i \hat n_i,
  \qquad
  \hat n_i = \hat n_{i\uparrow}+\hat n_{i\downarrow}.
  $$

- **JW-mapped structural form / representative mapped terms**:
  - hopping is the same repo-standard JW hopping block,
    
    $$
    \frac12\left(x_p z_{p+1}\cdots z_{q-1} x_q + y_p z_{p+1}\cdots z_{q-1} y_q\right);
    $$
  - onsite interaction is diagonal,
    
    $$
    \hat n_{i\uparrow}\hat n_{i\downarrow}
    =
    \frac14(e-z_{i\uparrow})(e-z_{i\downarrow});
    $$
  - the ionic term is also diagonal,
    
    $$
    \frac{\Delta}{4}(-1)^i\left[(e-z_{i\uparrow})+(e-z_{i\downarrow})\right].
    $$

- **Why it fits this repo’s algorithm surfaces**:
  - It is the cleanest pure-fermion extension because the repo already has Hubbard kinetic + onsite + site-potential structure.
  - It stays compatible with the current JW / PauliPolynomial / exact-reference / VQE / time-dynamics story.
  - It is especially attractive because `README.md` already describes site-potential and driven-potential handling as active repo concepts.

- **Likely knobs / parameters**:
  - `dims`, `edges`, `pbc`, `indexing` (`interleaved` or `blocked`), `t`, `U`, `Delta`, filling / chemical potential, optional disorder on top of the staggered pattern.

- **Implementation feasibility note**:
  - **Very high**. This is almost a structured special case of the current Hubbard builder with a staggered `v_i` pattern.
  - If the goal is “first new fermionic Hamiltonian with minimal repo friction,” this is the best candidate.

---

## 2) Extended spinful Hubbard model (`t-U-V`)

- **Name / category**: spinful interacting lattice fermions; nearest-neighbor-density extended Hubbard family.

- **Second-quantized Hamiltonian**:
  
  $$
  \hat H_{\mathrm{extH}}
  =
  -t\sum_{\langle i,j\rangle,\sigma}
  \left(
  \hat c_{i\sigma}^\dagger \hat c_{j\sigma}
  +
  \hat c_{j\sigma}^\dagger \hat c_{i\sigma}
  \right)
  +
  U\sum_i \hat n_{i\uparrow}\hat n_{i\downarrow}
  +
  V\sum_{\langle i,j\rangle} \hat n_i \hat n_j
  -
  \sum_i \mu_i \hat n_i.
  $$

- **JW-mapped structural form / representative mapped terms**:
  - hopping and onsite `U` map exactly as in the current Hubbard core;
  - the new ingredient is nearest-neighbor density-density coupling,
    
    $$
    \hat n_i \hat n_j
    =
    \left[\sum_{\sigma}\frac{e-z_{i\sigma}}{2}\right]
    \left[\sum_{\sigma'}\frac{e-z_{j\sigma'}}{2}\right],
    $$
    
    so the Pauli image is purely diagonal and expands into `e`, single-`z`, pairwise `zz`, and four-body `zzzz` pieces.

- **Why it fits this repo’s algorithm surfaces**:
  - It is the closest nontrivial extension of the existing Hubbard fermion core.
  - All new terms are still JW-friendly and Hermitian, and most of the extra structure is diagonal, which is friendly to exact reference evolution and Pauli-action caching.
  - It keeps particle-number conservation and the usual spinful sector structure, so the current exact-sector and Hartree-Fock style assumptions survive much better than in pairing models.

- **Likely knobs / parameters**:
  - `t`, `U`, `V`, `mu_i` or site potentials, geometry / edges / `pbc`, filling, spin ordering convention, optional longer-range `V_2`, `V_3` later.

- **Implementation feasibility note**:
  - **High**. The main addition is a reusable density-density builder over edges.
  - Good candidate if the aim is to enrich physics without disturbing the current algorithm contracts too much.

---

## 3) Spinless `t-V` chain / lattice

- **Name / category**: spinless interacting fermions; minimal charge-order / Luttinger-liquid style lattice model.

- **Second-quantized Hamiltonian**:
  
  $$
  \hat H_{tV}
  =
  -t\sum_{\langle i,j\rangle}
  \left(
  \hat c_i^\dagger \hat c_j + \hat c_j^\dagger \hat c_i
  \right)
  +
  V\sum_{\langle i,j\rangle} \hat n_i \hat n_j
  -
  \mu\sum_i \hat n_i.
  $$

- **JW-mapped structural form / representative mapped terms**:
  - for adjacent spinless modes under a simple chain ordering,
    
    $$
    \hat c_i^\dagger \hat c_{i+1} + \hat c_{i+1}^\dagger \hat c_i
    =
    \frac12(x_i x_{i+1}+y_i y_{i+1});
    $$
  - density-density is
    
    $$
    \hat n_i\hat n_j = \frac14(e-z_i)(e-z_j)
    =
    \frac14\left(e - z_i - z_j + z_i z_j\right);
    $$
  - the chemical-potential term is diagonal,
    
    $$
    -\mu\hat n_i = -\frac{\mu}{2}(e-z_i).
    $$

- **Why it fits this repo’s algorithm surfaces**:
  - It cuts the fermionic qubit count roughly in half versus spinful Hubbard for the same site count.
  - That makes it a very practical exact-bench and time-dynamics benchmark surface before going back to heavier HH / spinful runs.
  - It keeps the repo’s preferred “sum of explicit Pauli words / Pauli polynomials” structure intact.

- **Likely knobs / parameters**:
  - `t`, `V`, `mu`, filling, `pbc`, open vs periodic chain, optional `V_2` / `t'`, disorder, quasiperiodic onsite potentials.

- **Implementation feasibility note**:
  - **Very high**. The main work is not algebraic; it is API and reference-state plumbing for a one-mode-per-site problem.
  - Strong choice for a small-qubit sanity surface.

---

## 4) Hubbard model with next-nearest-neighbor hopping (`t-t'-U`)

- **Name / category**: spinful interacting fermions; longer-range-hopping Hubbard variant.

- **Second-quantized Hamiltonian**:
  
  $$
  \hat H_{t t' U}
  =
  -t\sum_{\langle i,j\rangle,\sigma}
  \left(
  \hat c_{i\sigma}^\dagger \hat c_{j\sigma}
  +
  \hat c_{j\sigma}^\dagger \hat c_{i\sigma}
  \right)
  -
  t'\sum_{\langle\!\langle i,j\rangle\!\rangle,\sigma}
  \left(
  \hat c_{i\sigma}^\dagger \hat c_{j\sigma}
  +
  \hat c_{j\sigma}^\dagger \hat c_{i\sigma}
  \right)
  +
  U\sum_i \hat n_{i\uparrow}\hat n_{i\downarrow}.
  $$

- **JW-mapped structural form / representative mapped terms**:
  - nearest-neighbor hopping is the familiar repo-standard term;
  - next-nearest-neighbor hopping uses the same formula but now typically with a longer parity string,
    
    $$
    \frac12\left(x_p z_{p+1}\cdots z_{q-1} x_q + y_p z_{p+1}\cdots z_{q-1} y_q\right),
    \qquad p<q,
    $$
    
    so compared with plain Hubbard, the genuinely new feature is more frequent nontrivial `z...z` bridges.

- **Why it fits this repo’s algorithm surfaces**:
  - It keeps the same global symmetries and fermion-number structure as the current Hubbard core.
  - It is an especially good stress-test for the compiled Pauli-action / cached-JW path because the Hamiltonian remains simple conceptually but generates longer parity strings.
  - It broadens physics toward frustration, particle-hole asymmetry, and richer band structure without leaving the current algorithm family.

- **Likely knobs / parameters**:
  - `t`, `t'`, `U`, geometry, `pbc`, filling, optional site potential / disorder, maybe anisotropic `t'_x`, `t'_y` on non-1D lattices.

- **Implementation feasibility note**:
  - **High**. The existing Hubbard builder already accepts explicit edge lists, so this is mostly “multiple weighted edge sets” rather than new algebra.
  - Good medium-step after plain / ionic / extended Hubbard.

---

## 5) Falicov-Kimball lattice model

- **Name / category**: multicomponent pure-fermion lattice model with itinerant and localized fermion species.

- **Second-quantized Hamiltonian**:
  
  A simple spinless form is
  
  $$
  \hat H_{\mathrm{FK}}
  =
  -t\sum_{\langle i,j\rangle}
  \left(
  \hat c_i^\dagger \hat c_j + \hat c_j^\dagger \hat c_i
  \right)
  +
  U\sum_i \hat n_i^{(c)} \hat n_i^{(f)}
  +
  E_f\sum_i \hat n_i^{(f)}
  -
  \mu_c\sum_i \hat n_i^{(c)}
  -
  \mu_f\sum_i \hat n_i^{(f)}.
  $$

- **JW-mapped structural form / representative mapped terms**:
  - itinerant `c`-fermion hopping maps like ordinary hopping;
  - the local interspecies interaction is diagonal,
    
    $$
    \hat n_i^{(c)}\hat n_i^{(f)}
    =
    \frac14(e-z_{i,c})(e-z_{i,f});
    $$
  - the `f` species contributes only diagonal one-body `z` terms if kept immobile.

- **Why it fits this repo’s algorithm surfaces**:
  - It stays purely fermionic while introducing a useful “mobile + localized” contrast that is absent from plain Hubbard.
  - Since one species is static, much of the extra cost is diagonal rather than parity-string-heavy.
  - It is a good bridge model between single-band Hubbard-style physics and richer multi-orbital / mixed-species problems.

- **Likely knobs / parameters**:
  - `t`, `U`, `E_f`, `mu_c`, `mu_f`, geometry, filling, spinless vs spinful generalization, optional disorder on `E_f`.

- **Implementation feasibility note**:
  - **Medium-high**. The algebra is still easy; the main task is choosing a clean species ordering map and updating sector bookkeeping.
  - Easier than a full pairing model; harder than ionic / extended Hubbard.

---

## 6) Kitaev `p`-wave chain

- **Name / category**: spinless paired fermions; superconducting / topological lattice model.

- **Second-quantized Hamiltonian**:
  
  $$
  \hat H_{\mathrm{Kitaev}}
  =
  -\mu\sum_i \hat n_i
  -
  t\sum_i \left(\hat c_i^\dagger \hat c_{i+1} + \hat c_{i+1}^\dagger \hat c_i\right)
  +
  \Delta\sum_i \left(\hat c_i \hat c_{i+1} + \hat c_{i+1}^\dagger \hat c_i^\dagger\right).
  $$

- **JW-mapped structural form / representative mapped terms**:
  - chemical potential remains diagonal: `-(mu/2)(e-z_i)` per mode;
  - hopping is the familiar `xx + yy` JW block;
  - the pairing term is still local under JW and for adjacent modes becomes
    
    $$
    \hat c_i \hat c_{i+1} + \hat c_{i+1}^\dagger \hat c_i^\dagger
    =
    \frac12\left(x_i x_{i+1} - y_i y_{i+1}\right),
    $$
    
    while nonadjacent pairing would pick up the same kind of intermediate `z...z` parity string as longer-range hopping.

- **Why it fits this repo’s algorithm surfaces**:
  - At the Pauli-word level it is still a short explicit sum of Hermitian terms, so it matches the repo’s PauliPolynomial / exact evolution / `exp(-i theta P)` primitives very naturally.
  - It is an excellent stretch benchmark for time-dynamics and topological-edge-state studies.
  - It broadens the repo from number-conserving fermions to JW-local superconducting fermions without introducing bosons.

- **Likely knobs / parameters**:
  - `t`, `Delta`, `mu`, open vs periodic boundary conditions, disorder, longer-range pairing / hopping, quenches in `mu(t)` or `Delta(t)`.

- **Implementation feasibility note**:
  - **Medium** for Hamiltonian construction itself, but **lower overall** than the models above because the current Hubbard-style exact-sector / reference-state assumptions are largely fixed-particle-number-based.
  - Best viewed as the first deliberately non-`U(1)` fermionic extension, not the first easy extension.

---

## Practical takeaways

- If the target is **lowest implementation friction**, prioritize:
  1. ionic Hubbard,
  2. extended spinful Hubbard,
  3. spinless `t-V`.
- If the target is **good stress-testing of longer JW strings without changing symmetry class**, add `t-t'-U` next.
- If the target is **new qualitative physics with moderate plumbing cost**, use Falicov-Kimball.
- If the target is **a deliberate stretch beyond fixed-particle-number workflows**, use Kitaev after the number-sector assumptions are surfaced explicitly.

## References and links

### Repo anchors
- `README.md`
- `MATH/Math.md` (especially the ordering and JW primitive sections)

### External model references
- Ionic Hubbard: M. Fabrizio, A. O. Gogolin, A. A. Nersesyan, *From Band Insulator to Mott Insulator in One Dimension*, Phys. Rev. Lett. 83, 2014 (1999). https://doi.org/10.1103/PhysRevLett.83.2014
- Extended Hubbard (`U` + nearest-neighbor `V`, with `t'` also discussed): B. Chattopadhyay, D. M. Gaitonde, *Phase diagram of the half-filled extended Hubbard model in two dimensions*, Phys. Rev. B 55, 15364 (1997). https://doi.org/10.1103/PhysRevB.55.15364
- Spinless `t-V`: P. P. Bendt, *Nearest-neighbor correlation effects in spinless one-dimensional conductors*, Phys. Rev. B 30, 3951 (1984). https://doi.org/10.1103/PhysRevB.30.3951
- `t-t'-U` Hubbard: J. A. Riera, *Binding of holes in the Hubbard model with next-nearest-neighbor hopping*, Phys. Rev. B 40, 833(R) (1989). https://doi.org/10.1103/PhysRevB.40.833
- Falicov-Kimball: L. M. Falicov, J. C. Kimball, *Simple Model for Semiconductor-Metal Transitions: SmB6 and Transition-Metal Oxides*, Phys. Rev. Lett. 22, 997 (1969). https://doi.org/10.1103/PhysRevLett.22.997
- Kitaev chain: A. Y. Kitaev, *Unpaired Majorana fermions in quantum wires* (2001). https://arxiv.org/abs/cond-mat/0010440
