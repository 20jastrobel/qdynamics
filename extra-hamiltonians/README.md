# extra-hamiltonians

Research-only Hamiltonian shortlist for this repo.

These files were generated as **docs only**. They do **not** modify operator code, pipelines, or tests.

## Shared conventions used in this folder

- write each candidate **first in second-quantized form**
- map fermions with the repo’s existing **Jordan-Wigner (JW)** conventions
- map bosons / phonons with the repo’s existing **binary or unary boson encodings**
- use internal Pauli letters **`e/x/y/z`**
- printed Pauli words follow the repo ordering `q_(N_q-1) ... q_0`, with **qubit `q_0` rightmost**

## Files

| File | Scope | Notes |
|---|---|---|
| `fermionic_lattice.md` | Pure fermionic lattice models | Best near-term fermion-core extensions of existing Hubbard machinery |
| `fermionic_chemistry_and_pairing.md` | Pure fermionic chemistry / impurity / pairing models | Includes chemistry, PPP, reduced BCS, Anderson-style impurity families |
| `fermion_phonon_models.md` | Electron/fermion + phonon models | Closest to current HH machinery; strong practical implementation targets |
| `phonon_only_models.md` | Boson-only / phonon-only models | Good if we want bosonic benchmarks without fermions |
| `additional_boson_only_models.md` | Additional boson-only models | Adds pair-hopping, squeezing, correlated-hopping, constrained, and flux-style boson candidates |
| `bose_fermi_and_vibronic_models.md` | Mixed-species, vibronic, and boson-fermion models | Broader stretch targets beyond standard HH |
| `spin_boson_and_polaritonic_models.md` | Spin-boson, polaritonic, and cavity-QED models | Bosonic-inclusive matter-light and bath-coupled candidates beyond the mixed Hubbard-style shortlist |

## Recommended first-pass implementation order

If the goal is to add new Hamiltonians with minimal friction against current repo assumptions, start here:

1. **Ionic Hubbard** — basically current Hubbard plus structured site potential
2. **Extended Hubbard (`t-U-V`)** — adds diagonal density-density couplings without changing the fermion backbone
3. **Finite-range / generalized Hubbard-Holstein** — keeps the current HH density-displacement structure while widening the coupling kernel
4. **Harmonic phonon chain** or **Bose-Hubbard** — simplest boson-only benchmark surfaces
5. **Generic vibronic active-space model** — strongest bridge from current HH algebra to chemistry/vibronic use cases

## Higher-risk / stretch targets

These are still compatible with the repo’s second-quantized + encoding story, but they stress more assumptions:

- **Kitaev / pairing-chain models** — challenge fixed-particle-number assumptions
- **Fermi-Bose conversion models** — change conserved-sector logic
- **SSH / Peierls bond-phonon models** — broaden operator support because phonons dress hopping rather than density
- **Boson-hopping mixed-species models** — require more than local phonon-like boson terms

## Use this folder

- Read the category file first
- pick 1–2 candidate Hamiltonians
- decide whether the target is **fermionic only**, **fermion+phonon**, **phonon / boson only**, or **spin-boson / polaritonic**
- then translate the chosen model into repo builders using the existing JW and boson encoding contracts rather than inventing a new mapping layer
