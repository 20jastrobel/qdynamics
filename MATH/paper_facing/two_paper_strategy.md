# Framing Two Complementary Papers from the Manuscript

Created: 2026-05-09  
Role: paper-facing strategy memo for future writing agents.  
Scope: Paper I static scaffold construction and Paper II checkpoint-adaptive dynamics.  
Do not treat this file as source-of-truth mathematics; use `MATH/Math.md` for formalism.

## Executive summary

The manuscript is most publishable as two deliberately non-overlapping papers rather than one omnibus paper.

- **Paper I** is the static scaffold-construction paper: geometry- and cost-aware ADAPT ansatz construction with candidate-position scoring, Schur reranking, batching, beam continuation, and rollback-safe pruning.
- **Paper II** is the dynamics paper: checkpointed bidirectional McLachlan dynamics in which the live variational support can both grow and shrink during real-time propagation.

If the goal is to maximize both perceived novelty and acceptance probability, the dynamics paper should carry the conceptual first claim: **reversible scaffold editing for adaptive McLachlan dynamics**, with append confirmed by Schur-complement tangent gain and prune accepted only through rollback-safe verification. The static paper should carry the enabling scaffold-construction claim: **geometry-, measurement-, and cost-aware ADAPT that ranks candidate-position records rather than bare appended generators**, and uses reduced-window Schur reranking to estimate post-refit marginal value instead of relying on raw gradient alone.

The most important procedural constraint is overlap control. The static paper should own ground-state scaffold acquisition and static Pareto/resource claims. The dynamics paper should own trajectory maintenance, checkpoint control, and real-time observable/spectral error claims. Figures, tables, and main benchmark narratives should be disjoint.

## Non-overlap rule

Do not recycle the same benchmark tables with merely different captions.

Paper I should **not** contain:

- full real-time trajectory tables;
- spectral-response panels;
- checkpoint-control ablations;
- detailed stay/append/prune/repair dynamics logic.

Paper II should **not** contain:

- a rederivation of the full three-phase static ranking pipeline;
- long operator-pool engineering sections;
- static Pareto tables as its primary result;
- pages of Paper I scaffold-construction detail.

One sentence and one companion-paper citation are enough when either paper needs to point to the other.

## Paper I frame: geometry- and cost-aware ADAPT scaffold construction

### Recommended framing

The static paper should be framed as a new **admission calculus** for ADAPT ansatz construction. It ranks candidate-position records by conservative geometric gain under explicit hardware and measurement cost, reranks with a reduced-window Schur estimate of post-refit marginal value, and keeps the support compact with rollback-safe pruning.

This differentiates the paper from append-only ADAPT, qubit-/QEB-ADAPT, TETRIS-style batching, overlap-guided ADAPT, Geo-ADAPT-VQE, and recent ADAPT resource-reduction papers. Those works improve parts of the ADAPT landscape; Paper I centers the candidate-position / Schur / cost / pruning combination.

### Recommended final title

**Geometry- and Cost-Aware ADAPT Ansatz Construction for Mixed Fermion--Boson Systems**

Short variants:

- Cost-Aware ADAPT Ansatz Construction for Mixed Fermion--Boson Systems
- Geometry-Aware ADAPT Scaffold Construction for Mixed Fermion--Boson Systems

Long variants:

- Geometry- and Cost-Aware ADAPT Ansatz Construction with Schur-Reranked Admission and Rollback-Safe Pruning for Mixed Fermion--Boson Systems
- Measurement-, Geometry-, and Cost-Aware ADAPT Scaffold Construction for Mixed Fermion--Boson Systems

### Recommended 2--3 sentence abstract draft

Preparing low-energy states of mixed fermion--boson Hamiltonians on NISQ hardware requires not just expressive generators but an ansatz-construction rule that buys the right operator support under finite depth and measurement budgets. We present a geometry- and cost-aware ADAPT procedure that scores candidate-position records using lower-confidence Fubini--Study trust-region gain, measurement and compilation penalties, tangent novelty, reduced-window Schur reranking, batching, beam continuation, and rollback-safe pruning. Across fermionic, bosonic, and mixed fermion--boson benchmarks, the intended claim is an improved accuracy--resource Pareto frontier relative to fixed ansätze and append-only ADAPT variants.

### One-sentence abstract insert

Rather than ranking bare appended generators by local gradient alone, we score candidate-position records by conservative Fubini--Study gain under explicit measurement and compilation cost and confirm admission through reduced-window Schur reranking.

### Key novelty claims

- The key object is the **candidate-position record**, not the bare generator.
- Admission uses a **conservative geometric surrogate**: lower-confidence Fubini--Study trust-region gain penalized by explicit compilation and shot proxies.
- Phase III is the paper's highest-value principle: **reduced-window Schur reranking** estimates candidate value after nearby refit relaxation.
- The support is not only grown; it is **maintained** through rollback-safe pruning.
- Encoding/layout are part of the method claim, not hidden preprocessing.

### Suggested section structure

1. Introduction: mixed fermion--boson state preparation as a resource-allocation problem.
2. Method: candidate-position records; Phase I geometric lower-confidence gain and cost penalty; Phase II novelty; Phase III Schur reranking.
3. Maintenance tools: batching, beam continuation, iteration-dependent shortlist/shot schedule, rollback-safe pruning.
4. Benchmark suite: fermionic, bosonic, and mixed fermion--boson families; encoding/layout panel; compiler and measurement allocator.
5. Results: accuracy--resource Pareto fronts, paired ablations, selector overhead, finite-shot/noise robustness if available.
6. Discussion: essential ingredients, scaling, and how the static support transfers to dynamics.

### Reviewer selling points

- The contribution is easy to summarize: **ADAPT should rank marginal post-refit value under cost, not raw local gradient.**
- The paper addresses three VQE pain points at once: geometry, measurement burden, and compiled depth.
- Mixed fermion--boson systems make hardware/resource tradeoffs more acute than pure-fermion toy chemistry examples.
- The ablation matrix is naturally strong because every expensive mechanism has a disabled variant.

## Paper II frame: checkpointed bidirectional McLachlan dynamics

### Recommended framing

The dynamics paper should be framed as the missing reversible-control step in adaptive variational quantum dynamics. AVQDS and adaptive pVQD already legitimize append-only manifold growth, and compressed-circuit follow-ups show that resource control matters. The crisp novelty here is a checkpointed policy that can both admit and ablate tangent blocks online, with admission tied to a Schur-complement gain test rather than residual size alone and pruning protected by rollback-safe verification.

### Recommended final title

**Checkpointed Bidirectional McLachlan Dynamics for Mixed Fermion--Boson Systems**

Short variants:

- Bidirectional McLachlan Dynamics for Mixed Fermion--Boson Systems
- Checkpointed Grow--Prune McLachlan Dynamics for Mixed Fermion--Boson Systems

Long variants:

- Checkpointed Bidirectional McLachlan Dynamics with Reversible Scaffold Editing for Mixed Fermion--Boson Systems
- Checkpointed McLachlan Dynamics with Schur-Gain Append and Rollback-Safe Pruning for Mixed Fermion--Boson Systems

### Recommended 2--3 sentence abstract draft

Real-time simulation of driven mixed fermion--boson systems requires a variational manifold that remains expressive without monotonically accumulating redundant generators, measurement overhead, and ill-conditioned tangent modes. We introduce a checkpointed, bidirectionally adaptive McLachlan procedure that propagates parameters by a regularized projective solve on open intervals and edits the support at checkpoints through Schur-gain-confirmed append, rollback-safe pruning, and a conditional Euler/RK4 policy. Across fermionic, bosonic, and mixed fermion--boson benchmarks, the target claim is lower trajectory error at comparable or lower two-qubit, depth, and shot cost than fixed-scaffold McLachlan/TDVP and append-only adaptive baselines.

### One-sentence abstract insert

Unlike existing append-dominated adaptive McLachlan schemes, the checkpoint policy performs reversible support editing: diagnostics may either append a zero-initialized tangent block or prune a verified redundant block while preserving state continuity and rollback safety.

### Key novelty claims

- The main claim is not adaptive McLachlan in general; it is **bidirectional adaptive McLachlan**, meaning reversible grow--prune manifold control during time evolution.
- Append is **not residual-only**. It is confirmed by a **Schur-complement tangent-gain** criterion that estimates marginal projected-velocity benefit after accounting for overlap with the current tangent span.
- Pruning is **not heuristic deletion**. It is a **rollback-safe verified ablation** protocol with projection/shadow checks, persistence, cooldown, and exact rollback.
- The paper is stronger if it preserves the encoding-aware mixed fermion--boson angle in the results.

### Suggested section structure

1. Introduction: gap relative to AVQDS/adaptive pVQD/compressed adaptive dynamics.
2. Method: regularized projective McLachlan solve, supported pseudoinverse, residual split.
3. Checkpoint policy: stay/append/prune/repair lanes, Schur-gain admission, rollback-safe pruning, Euler/RK4 switching.
4. Benchmark suite: mixed fermion--boson Hamiltonians, encodings, layouts, observables, resource accounting.
5. Results: time-domain energy and observable error, spectral error, two-qubit/depth/shot totals, finite-shot robustness, noise-model validation, ablations.
6. Discussion: what is genuinely new, what remains heuristic, and what scales.

### Reviewer selling points

- Existing adaptive variational dynamics mostly **grows**; practical NISQ trajectory control also needs **verified shrinkage**.
- The method is physics-motivated rather than optimizer-motivated: it is designed around mixed fermion--boson observables, drive-induced stiffness, and encoding/layout resource consequences.
- The benchmark claim is Pareto-style: lower error at controlled two-qubit, depth, and measurement burden.
- Append, prune, Schur admission, supported inverse, and integrator switching can all be ablated independently.

## Venue strategy

### Static paper

Recommended first targets:

- **Quantum**: strongest overall fit for a technically deep but specialized algorithmic paper, provided the contribution is reproducible and the scope/limitations are honest.
- **Physical Review A**: best acceptance-likelihood fallback if the mixed fermion--boson physics and compiled-resource consequences are foregrounded.
- **npj Quantum Information**: strong if the paper reads as hardware-conscious quantum-algorithm methodology with realistic measurement/compilation accounting.

Stretch:

- **PRX Quantum** only if the static paper becomes a general principle for adaptive manifold acquisition with broad baselines, cross-family evidence, and realistic noise/shot support.
- **Nature Communications** is high-risk and not a primary recommendation unless the paper teaches a broader lesson beyond ADAPT subroutine design with compelling validation.

### Dynamics paper

Recommended first targets:

- **Physical Review A**: best acceptance-likelihood target if the paper is physics-first and benchmark-heavy.
- **Quantum**: best if the contribution is technically sharp, reproducible, and self-contained.
- **PRX Quantum**: ambition target if the paper looks like a platform-level advance rather than a benchmarked variant.
- **npj Quantum Information**: strong if measurement burden, resource accounting, and NISQ execution are foregrounded.

Stretch:

- **Physical Review Letters** only if the story compresses to one crisp principle—reversible adaptive McLachlan dynamics—with theorem-level or hardware-facing evidence.

## Representative papers by venue to emulate

These are style and packaging exemplars, not all same-topic comparators. Verify metadata and current publication status before final BibTeX work.

### PRX Quantum

- Tang et al., *Qubit-ADAPT-VQE* (2021).
- Yao et al., *Adaptive Variational Quantum Dynamics Simulations* (2021).
- Puig et al., *Variational Quantum Simulation: A Case Study for Understanding Warm Starts* (2025), if retained after verification.

Emulate: clean reduction to one main claim and strong benchmark discipline.

### Quantum

- Yuan et al., *Theory of Variational Quantum Simulation* (2019).
- Shkolnikov et al., *Avoiding Symmetry Roadblocks and Minimizing the Measurement Overhead of Adaptive Variational Quantum Eigensolvers* (2023), if retained after verification.
- Chen and Lidar, *Adaptive Variational Simulation for Open Quantum Systems* (2024), if retained after verification.

Emulate: technical precision, reproducibility, and explicit assumptions/limitations.

### npj Quantum Information

- Sawaya et al., *Resource-Efficient Digital Quantum Simulation of d-Level Systems for Photonic, Vibrational, and Spin-s Hamiltonians* (2020).
- Grimsley et al., *Adaptive, Problem-Tailored Variational Quantum Eigensolver Mitigates Rough Parameter Landscapes and Barren Plateaus* (2023), if retained after verification.
- Ramôa et al., *Reducing the Resources Required by ADAPT-VQE Using Coupled Exchange Operators and Improved Subroutines* (2025).

Emulate: hardware-aware algorithm narrative and explicit resource accounting.

### Physical Review A

- Gyawali and Lawler, *Adaptive Variational Preparation of the Fermi-Hubbard Model* (2022), if retained after verification.
- Long et al., *Layering and Subpool Exploration for Adaptive Variational Quantum Eigensolvers* (2024), if retained after verification.
- Yanakiev et al., *Dynamic Adaptive Quantum Approximate Optimization Algorithm for Shallow, Noise-Resilient Circuits* (2024), if retained after verification.

Emulate: physics-motivated method/results balance.

### Physical Review Letters

- Endo et al., *Variational Quantum Simulation of General Processes* (2020).
- Warren et al., *Exact Ansatz of Fermion-Boson Systems for a Quantum Device* (2024), if retained after verification.
- Bond et al., *Fast Quantum State Preparation and Bath Dynamics Using Time-Dependent Variational Ansatz* (2024), if retained after verification.

Emulate: one idea, one main figure, one dramatic result.

### Nature Communications

- Grimsley et al., *An Adaptive Variational Algorithm for Exact Molecular Simulations on a Quantum Computer* (2019).
- Wang et al., *Noise-Induced Barren Plateaus in Variational Quantum Algorithms* (2021), if retained after verification.
- Koh et al., *Realization of Higher-Order Topological Lattices on a NISQ Processor* (2024), if retained after verification.

Emulate: broad framing plus immediately legible significance.

## Submission order and decision rules

If the dynamic benchmark matrix is close to complete, with finite-shot/noise studies nearly in hand, submit the dynamics paper first because it stakes the cleaner reversible adaptive McLachlan novelty claim. If that matrix is incomplete, submit the static paper first because it is already a self-contained story and can become the citable initialization source for the dynamics companion.

Do not submit both simultaneously with overlapping main figures/tables unless the conceptual separation is very sharp and explicitly disclosed.

### Decision flow

```mermaid
flowchart TD
    A[Which manuscript has the stronger evidence package now?] --> B{Full dynamic benchmark matrix, finite-shot/noise study, and clear append/prune ablations ready?}
    B -- Yes --> C[Submit dynamics paper first]
    B -- No --> D{Static paper has clean Pareto tables, ablations, and encoding/layout study?}
    D -- Yes --> E[Submit static paper first]
    D -- No --> F[Finish the paper with the sharper single-claim story first]
    C --> G{Need stretch prestige attempt?}
    G -- Yes --> H[Try PRX Quantum or PRL only with theorem-level or hardware-facing evidence]
    G -- No --> I[Go to Quantum or PRA for higher acceptance likelihood]
    E --> J{Want algorithmic rather than physics read?}
    J -- Yes --> K[Quantum or npj Quantum Information]
    J -- No --> L[PRA]
```

## Required-experiments checklist template

| Experiment/analysis | Purpose | Section placement | Minimal acceptable result |
|---|---|---|---|
| Direct baseline comparison on matched scaffold/time grid | Establish non-incrementality | Main results | Clear win on at least one load-bearing metric |
| Full ablation matrix | Isolate each method ingredient | Main results or appendix | At least one indispensable ingredient shows material degradation when removed |
| Finite-shot perturbation study | Show NISQ robustness | Main results or appendix | Ranking/control decisions remain stable over relevant shot range |
| Fake-backend or calibrated noise study | Hardware plausibility | Main results | Relative ranking preserved or degradation characterized honestly |
| Encoding/layout panel | Support hardware-aware claim | Results | Method conclusions are meaningfully sensitive to mapping/layout |
| Complexity/resource accounting | Prevent heuristic-black-box criticism | Method or appendix | Transparent cost model correlated with final compiled resources |
| Safety/guarantee lemma | Preempt only-heuristics criticism | Theory appendix | One precise theorem/proposition with empirical corroboration |
| Reproducibility package | Improve Quantum/PRX/npj odds | Data/code statement | Benchmark registry and method settings ready for release |

## Open questions and limitations

The static paper is easier to place immediately because that manuscript is already substantively drafted. The dynamics paper's best venue depends on evidence that must be checked before final routing: whether the full benchmark matrix is complete, whether finite-shot studies are quantitative, and whether any QPU-facing validation is actually available.

If QPU access is unavailable, say so explicitly and lean harder into calibrated noise, fake-backend scheduling, and reproducibility. That remains compatible with PRA, Quantum, and often npj Quantum Information, but it makes PRL and Nature Communications materially less likely.

## Additional venue rules and packaging targets

The venue rule is simple:

- If the paper's selling point is technical control, derivational transparency, and a deep ablation stack, prefer **Quantum** or **Physical Review A**.
- If the paper's selling point is a clean, broadly relevant adaptive-dynamics advance with unusually clear state-of-the-art separation, move the dynamics paper up to **PRX Quantum**.
- If the paper is broad physics but not obviously flagship-selective, use **Physical Review Research** as the clean fallback.
- Use **PRL**, **PRX**, or **Nature Communications** only if the manuscript can be reduced to one dominant message with field-level consequences rather than a careful method paper with many moving parts.

| Venue | Practical editorial bar | Static paper fit | Dynamics paper fit | Packaging target |
|---|---|---|---|---|
| PRX Quantum | Very high; needs clean conceptual advance plus strong comparative evidence. | Stretch only if broader than ADAPT engineering. | Primary stretch if append--prune checkpoint control clearly dominates strong baselines. | ~5,500--7,500 main-text words, 5--7 display items, one-sentence claim visible by abstract end. |
| Physical Review A | High but field-normal; room for technical detail. | Primary recommendation. | Primary/secondary recommendation. | ~6,500--9,500 words, 6--8 figures, appendices encouraged. |
| Quantum | Selective on technical substance, less prestige-driven; main results/assumptions early. | Primary method-friendly recommendation. | Primary if theorem/algorithm/ablation-heavy. | ~7,500--11,000 words, 6--10 figures, contributions paragraph on pages 1--2. |
| npj Quantum Information | High; broad QI readership, short title/abstract, data/code statements. | Secondary/stretch if resource-efficient quantum-algorithm angle dominates. | Secondary if more quantum-algorithmic than condensed-matter-specific. | ~4,500--6,500 words, 5--7 figures, title <=15 words, abstract <=150 words. |
| Physical Review Research | Solid broad-physics fallback. | Strong fallback. | Strong fallback. | ~6,000--8,500 words, 5--7 figures, early physics-motivation paragraph. |
| Physical Review Letters | Extremely demanding short-letter format. | Usually not right. | Only if one theorem-like result dominates. | ~3,100--3,500 words, 3--4 figures, almost no method sprawl. |
| Physical Review X | Extreme stretch; needs durable field-level impact. | Not recommended unless much broader. | Only if definitive adaptive-VQS paper. | ~5,000--7,000 words, 5--6 high-information figures. |
| Nature Communications | Very high; broad specialist legibility and compressed story. | Stretch only if broad quantum-simulation resource paper. | Stretch only if general beyond immediate model class. | ~4,200--5,000 words, 5--8 display items, minimal jargon in title/abstract. |

Timing note: where any page advertises editorial timing, treat it as volatile and verify on the official journal page before submission.

## Static paper title/abstract package

The static title should avoid leading with ADAPT if the target venue should read the paper as scaffold design rather than a pool tweak. Keep ADAPT in the abstract and keywords for discoverability.

| Title option | Best venue family | Why it works |
|---|---|---|
| Geometry-Aware Adaptive Scaffolds for Mixed Fermion--Boson Simulation | PRA / Quantum / npj | Puts scaffold design before implementation lineage. |
| Adaptive Scaffold Construction for Mixed Fermion--Boson Variational States | PRA / Quantum | Clean technical method-paper title. |
| Hardware-Efficient Adaptive Scaffolds for Mixed Fermion--Boson Hamiltonians | PRA / PRR / npj | Best if resource--accuracy Pareto plots are strongest. |
| Local-Geometric Scaffold Construction for Mixed Fermion--Boson Simulation | Quantum | Best if local refit/novelty criterion is mathematically central. |
| Compact Adaptive Scaffolds for Mixed Fermion--Boson Simulation | npj / Nature-family style | Short and title-economical. |

Defensible static abstract opener:

> Adaptive variational ansätze can reduce circuit depth, but current growth rules do not directly optimize scaffold structure under local geometric gain and hardware cost.

Static novelty sentence:

> We introduce a scaffold-construction procedure that scores generator-position records using local geometric diagnostics, refit-aware gains, and compiled-resource proxies for mixed fermion--boson systems.

Static result sentence template:

> Across held-out fermionic, bosonic, and mixed benchmarks, the resulting scaffolds reach comparable or lower error with fewer parameters, lower compiled depth, or both.

Static reviewer anxieties and responses:

- **Incrementalism:** answer that the contribution is not a new pool alone but a new scaffold decision rule over operator-position records under local geometric and compiled-cost evidence.
- **Mixed fermion--boson specificity is decorative:** answer that bosonic truncation and cross-sector operators alter both geometry and hardware cost, so the encoding/resource surface is part of the claim.
- **Proxy metrics may not track real hardware burden:** validate proxy scores against compiled resource accounting on held-out instances.
- **Missing stronger ADAPT descendants:** benchmark against the strongest practical descendants: qubit-ADAPT, TETRIS, CEO-ADAPT, and the nearest pool/batching method.

## Dynamics paper title/abstract package

The dynamics title should use **bidirectional**, **append--prune**, or **reversible scaffold adaptation** rather than **non-monotonic rank**.

| Title option | Best venue family | Why it works |
|---|---|---|
| Checkpoint-Bidirectional McLachlan Dynamics for Mixed Fermion--Boson Systems | PRX Quantum / PRA / Quantum | Strong balance of novelty, searchability, precision. |
| Bidirectional Adaptive McLachlan Dynamics for Driven Mixed Fermion--Boson Systems | PRX Quantum / PRA | Strong if driven dynamics is central. |
| Append--Prune McLachlan Dynamics on Adaptive Variational Manifolds | Quantum / PRA | Mechanistically explicit for method-heavy audiences. |
| Reversible Scaffold Adaptation in McLachlan Dynamics | Quantum / PRX Quantum | Best if rollback safety/prune verification is formalized cleanly. |
| Checkpoint-Adaptive McLachlan Dynamics with Bidirectional Scaffold Control | PRA / PRR | Explicit, if longer. |

Dynamics abstract opener:

> Adaptive variational quantum dynamics methods expand the ansatz when the current tangent space becomes insufficient, but they do not actively compress the manifold once directions become redundant.

Dynamics method sentence:

> We introduce a checkpointed bidirectional McLachlan controller that appends zero-amplitude tangent blocks under Schur-confirmed gain and prunes verified redundant blocks under projection, short-horizon shadow checks, persistence, cooldown, and rollback.

Dynamics result sentence template:

> Across driven mixed fermion--boson benchmarks, the controller reduces trajectory error and resource accumulation relative to fixed-scaffold McLachlan/TDVP, adaptive projected dynamics, and digital baselines.

Dynamics reviewer anxieties and responses:

- **Incremental over AVQDS/adaptive pVQD:** prior adaptive dynamics expands the ansatz; this contribution is checkpoint-local bidirectional manifold control with rollback-safe contraction.
- **Heuristic rather than principled:** append uses Schur-complement gain and prune requires explicit verification tests.
- **Pruning may destabilize trajectories:** use state continuity on append, calm-regime gating on prune, short-horizon verification, and exact rollback.
- **Too many knobs:** report an ablation matrix that separately disables append, prune, and integrator policy.
- **No hardware relevance:** add finite-shot perturbation and noise-model results if targeting PRX Quantum or npj Quantum Information.

## Phrasing bank

| Venue family | Opening move | Novelty sentence template | Results sentence template |
|---|---|---|---|
| PRX Quantum / PRX / PRL / Nature Communications | Start from field limitation, not algorithm. | Here we show / introduce a method that resolves this limitation by ... | Across ... benchmarks, the method ... relative to the strongest existing approaches. |
| PRA / PRR | Start from the technical object and precise gap. | We present a ... procedure/controller that ... | We benchmark the method against ... and isolate the roles of ... via ablations. |
| Quantum | State main result and assumptions immediately. | Under ... assumptions, we construct / derive / prove / introduce ... | The resulting method exhibits ... and we provide detailed derivations and benchmark evidence. |
| npj Quantum Information | Keep title and abstract short and broad-QI-readable. | We report / introduce a ... | The approach offers ... for ... and is relevant to ... |

## Submission package guidance

Cover-letter needs differ by venue:

- **Quantum:** cover letter not necessary; invest effort in the first two pages.
- **npj / Nature-family:** cover letter required; explain why the work matters to a diverse readership.
- **PRL:** requires a compelling short justification paragraph.
- **PRX / PRX Quantum:** prepare the popular-summary layer and data-availability statement.

Static cover-letter sentence:

> This manuscript introduces a geometry- and cost-aware adaptive scaffold construction procedure for mixed fermion--boson simulation, addressing a gap left by current ADAPT-style methods, which optimize ansatz growth without directly optimizing scaffold structure under local geometric and compiled-resource evidence.

Dynamics cover-letter sentence:

> This manuscript introduces a checkpointed bidirectional McLachlan controller that resolves a limitation shared by current adaptive variational dynamics methods: ansatz growth is permitted, but verified contraction of redundant structure is not.

Suggested static keywords:

- adaptive variational quantum algorithms;
- ADAPT-VQE;
- mixed fermion--boson systems;
- electron--phonon simulation;
- hardware-efficient ansatz design;
- operator-pool methods;
- encoding-aware quantum simulation;
- compact variational scaffolds.

Suggested dynamics keywords:

- variational quantum simulation;
- McLachlan variational principle;
- time-dependent variational principle;
- adaptive quantum dynamics;
- pVQD;
- AVQDS;
- checkpoint control;
- electron--phonon dynamics;
- mixed fermion--boson simulation.

## Actionable checklist

- Lock the static paper's contribution around scaffold decision rules, not generic ADAPT growth.
- Remove title language that makes the static paper sound like a pool tweak unless the pool is the real contribution.
- Rename the dynamics novelty with **bidirectional**, **append--prune**, or **reversible scaffold adaptation**, not **non-monotonic rank**.
- Make the strongest dynamics benchmark table compare against fixed McLachlan/TDVP, pVQD, adaptive pVQD, AVQDS, and at least one serious digital baseline family.
- Add a finite-shot or noise-perturbation slice if targeting PRX Quantum.
- Keep the two manuscripts benchmark-distinct.
- Package the static manuscript first for PRA or Quantum.
- Package the dynamics manuscript second for PRX Quantum only if the benchmark evidence earns that jump; otherwise use PRA or Quantum.
- Write venue-specific abstracts rather than one universal abstract.
