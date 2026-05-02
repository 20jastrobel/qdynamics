
We should make the <The refined benchmark reference path is the high-resolution piecewise-constant
surrogate
𝛿𝜏𝑘 ∶= Δ𝜏𝑘/𝑀 ref𝑘 , 𝑡♯
𝑘,𝑚 ∶= 𝑡𝑘 + (𝑚 + 𝜎𝑘)𝛿𝜏𝑘, 𝐻♯
𝑘,𝑚 ∶= 𝐻(𝑡♯
𝑘,𝑚),
|𝜓ref𝑘,𝑚+1⟩ ∶= exp(−𝑖𝛿𝜏𝑘𝐻♯
𝑘,𝑚)|𝜓ref𝑘,𝑚⟩.
It is a benchmark/debug path for the sampled piecewise-constant surrogate; the
live controller uses local drift quantities rather than future reference states.> a footnote. It does not belong in this main quantum algorithm body. 



\[
17A_{\mathrm{rewritten}}
\;\approx\;
(17A.1\text{--}17A.5,\;17A.9,\;17A.10)
\;+\;
(17B.2,\;17B.4,\;17B.5,\;17B.6)
\;+\;
(17C.2\text{--}17C.10,\;17C.12)
\;-\;
(17A.7,\;17A.8,\;17B.7,\;17C.19,\;17C.20).
\]

The useful comparison is subsection-to-subsection, not symbol-to-symbol. `17B` and `17C` are worth treating as donor sections before deletion.

**Carry Over Before Deleting**
- [17B.2](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:3120): this has the real live checkpoint logic that `17A.4` currently does not. In math terms, `17A.4` has only a small calmness gate, while `17B.2` adds the richer checkpoint telemetry
\[
\delta_k,\;\alpha_k,\;\rho_k^{\mathrm{rate}},\;c_k^{\mathrm{dir}},\;c_k^{\mathrm{curv}},\;d_k^{\mathrm{pred}},
\]
and then the derived reversal/flip/kink/calm indicators plus shortlist pressure. If you want 17A to sound like the actual local-projective controller rather than a stripped toy law, this is useful.

- [17B.4](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:3298) and [17B.5](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:3471): this is the biggest loss if deleted too early. `17A.5` already has the exact Schur gain
\[
\Delta_{r,k}^{\mathrm{exact}}=w_{r,k}^{\top}S_{r,k}^{+}w_{r,k},
\]
but it does not yet contain the full staged live doctrine
\[
\text{scout} \;\rightarrow\; \text{confirm} \;\rightarrow\; \text{commit},
\]
nor the zero-init old-old geometry transport, capped probe-position set, measurement-bank augmentation, scout lower bound, or monotone compressed confirm ladder. Those are real additions, not restatements.

- [17B.6](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:3607): `17A.9` has a thinner prune acceptance test, but `17B.6` has the stronger live prune story:
\[
\text{protect} \;+\; \text{cooldown} \;+\; \text{stagnation window} \;+\; \text{cached nomination} \;+\; \text{short rollback probe}.
\]
If you delete this without harvesting, 17A keeps only the narrow final accept test and loses the full prune-controller structure.

- [17C.2](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:3881) through [17C.7](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:4030): this is the clean geometric explanation that 17A currently uses but does not explain. The most valuable pieces are
\[
Q_\psi = I-|\psi\rangle\langle\psi|,
\qquad
T_\psi\mathcal M_{\mathcal O}
=
\{\bar T\dot\theta:\dot\theta\in\mathbb R^{n_\theta}\},
\qquad
P_{\bar T}^{\mathbb R}v=\bar T\,\bar G^{+}\Re(\bar T^\dagger v),
\]
and the statement that `\bar r` is the instantaneous derivative-mismatch. If you want 17A to be self-justifying rather than formula-first only, this material matters.

- [17C.8](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:4051) through [17C.10](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:4123): this gives the best conceptual explanation of what a candidate record actually is at zero init and what
\[
S_r,\;w_r,\;\Delta_{\mathrm{McL}}(r;\tau)
\]
mean. `17A.5` has the algebra, but these subsections supply the interpretation.

- [17C.12](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:4156): this has the clean one-line live trigger
\[
\text{adapt if }\rho_{\mathrm{miss}}>\tau_{\mathrm{miss}},
\]
which is exactly the doctrinal center you said you want. `17A` has the quantity, but not yet this clean controller statement.

**Safe To Drop**
- [17A.7](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:2439) and [17A.8](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:2472): these are the exact/oracle parts that should go.
- [17B.7](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:3779): future branch/beam extension. Useful historically, not needed for the live 17A rewrite.
- [17C.19](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:4393) and [17C.20](/Users/jakestrobel/Documents/Holstein_implementation/Holstein_test_fullclone_3/MATH/Math.md:4591): implementation-difference commentary and spectral postprocessing. They are not core 17A doctrine.

\[
\text{Bottom line}
\quad
17B,17C
\text{ do contain useful material not yet in }17A,
\]
and the non-overlap is mostly controller structure and geometric explanation, not new physics. If you want, I can next reduce this one step further to a tight donor list of subsections only: “must harvest”, “nice to harvest”, “safe to delete now.”