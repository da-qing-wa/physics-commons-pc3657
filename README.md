# PC-3657 (FDU3 below q = 4): partial / negative results

Physics Commons problem PC-3657, "Minimum local dimension and gate classification in the full dual-unitary
hierarchy" (https://openrsi.foundation/openrsi-physics/#commons/p/PC-3657). Checked question: give an FDU3 gate
for q = 2 or q = 3 whose two mirrored two-layer one-site channels both differ from complete depolarization.
The published record is q = 4 (gate C1, arXiv:2606.23803, Table II(a) and Eq. (E1)).

**No q = 2 or q = 3 certificate was found.** Results:

> **Update (2026-12-13).** The q = 3 question is settled by concurrent work of M. Cárdenes Wuttig, J. Sous and
> G. M. Sommers, "All Gates in the Two-Qutrit Dual-Unitary Hierarchy", arXiv:2612.13676 (submitted 2026-12-08).
> Their Prop. S10 states that for q = 2 and q = 3 every FDU_k gate (k finite) satisfies D₂ = 0 and/or D̃₂ = 0,
> i.e. the DU2 staircase condition for U and/or Uᵀ. That is, no qubit or qutrit FDU_k gate goes beyond DU2 in
> both directions. The checker's two channels are contractions of the two DU2 residuals (Eq. (18) of
> arXiv:2606.23803), so this is a general no-go for the checked question at q = 3 and agrees with item 1 at q = 2.
> The mirror calculation below matches their (U, Uᵀ) to the checker’s (U, SUS) at level two.
> I have not independently verified the full classification proof.
> The results below are independent and narrower: a proof for q = 2, and exhaustive exclusions for two q = 3 families.
>
> **Correction (2026-12-13).** The first version of the monomial screen (item 2) quotiented permutations by
> U → Uᵀ, which is not a symmetry of the checked conditions (Y and the channels are imposed only for U and SUS).
> So 8,316 permutations with both channels nonzero were never screened. The screen now tests every permutation
> separately. The conclusion is unchanged (no monomial qutrit gate passes), and the counts below are corrected.

1. **q = 2 is impossible (proof).** No two-qubit unitary satisfies DU*3 for V = U and also has
   chan_U ≠ 0. So no q = 2 certificate can pass the checker. The proof is in the next section.
2. **q = 3, exhaustive exclusions (computer-checked):**
   - no two-qutrit Clifford gate (all |Sp(4,F3)| × 81 = 4,199,040 gates, up to phase) is a nontrivial FDU3 gate;
   - no monomial qutrit gate Diag(φ)·Perm, for any phases φ, is a nontrivial FDU3 gate (all 9! permutations, each tested
     separately).
3. **Perfect transmission on two subalgebras requires q ≥ 4.** This conditional lemma applies when
   Λ and Ψ each transmit a nontrivial unital *-subalgebra perfectly. The saved q = 4 candidate
   provides numerical evidence against requiring both **whole maps** to be partial isometries.
   It leaves open whether perfect transmission on subalgebras is necessary.
4. **Numerics (weak evidence; see the caveat).** Searches over U(9) and over structured families
   never got the q = 3 residual to zero while both channels stayed ≥ 0.1. But the same local-search
   methods also fail from random starts at q = 4, where solutions exist, so this is not evidence of
   non-existence.

**Status.** q = 2 is impossible (proved, item 1). For q = 3 this work excludes only Clifford and monomial gates (item 2);
the general q = 3 case is settled by arXiv:2612.13676 (see the update above), not by anything here.

Thanks to Xinglang Zhang and Zhiqing Cui for [review #2750](https://github.com/OpenRSI-Foundation/physics-commons/issues/2750).
The integer phase test, Clifford argument, mirror calculation and q = 4 clarification below follow their review.
The [listed results](https://github.com/OpenRSI-Foundation/physics-commons/issues/677#issuecomment-7768427931)
are unchanged.

## The q = 2 argument

Notation as in the package's task.md. Λ_V(A) = tr_0[V(A⊗I/q)V†] maps the left input to the right output,
and Ψ_V(B) = tr_2[V(B⊗I/q)V†] maps the left input to the left output. The checker's channel difference
(1/q²) Σ_a δ_a X_abc equals Ψ_V∘Λ_V − 𝒟, where 𝒟(A) = tr(A) I/q. This was checked numerically against the
physical two-gate definition for random q = 2, 3 gates (difference 3e-16).

* **Step 1** (App. A of arXiv:2606.23803, re-derived for the checker's Z).
  Let D_V be the realignment, D_{(a0 b0),(j0 i0)} = V_{a0 j0, b0 i0}. Its rank is the operator Schmidt rank (OSR).
  The folded map (a,b) ← (j,i) given by F is D⊗conj(D). If D is invertible, then Z_V = 0 gives
  Σ_{k,l} F_{ckjl} E_{gk} X_{idl} = 0. Inverting the same map again gives E⊗X_V = 0. Since Σ_a δ_a E_ab = q δ_b, E ≠ 0,
  so X_V = 0 and chan_V = 0. **Hence chan_U ≠ 0 and Z_U = 0 force OSR(U) < q².**
* **Step 2.** Every two-qubit unitary is (a⊗b)·exp(i(c1 XX + c2 YY + c3 ZZ))·(c⊗d) (Kraus & Cirac,
  arXiv:quant-ph/0011050, App. A). The core equals Σ_k λ_k σ_k⊗σ_k with
  λ_0 = c1c2c3 + i s1s2s3, λ_1 = c1s2s3 + i s1c2c3, λ_2 = s1c2s3 + i c1s2c3, λ_3 = s1s2c3 + i c1c2s3 (c_i = cos, s_i = sin).
  This was verified symbolically. The OSR is the number of nonzero λ_k. Checking all cases (each angle has sin = 0,
  cos = 0, or neither) shows the OSR is never 3. It also shows that OSR ≤ 2 leaves at most one angle with both
  sin and cos nonzero. Then U = (a⊗b)·exp(iθ ZZ)·(c⊗d) up to local unitaries.
* **Step 3.** exp(iθZZ) = |0⟩⟨0|⊗e^{iθZ} + |1⟩⟨1|⊗e^{−iθZ} is a controlled gate. With the right input maximally
  mixed, the right output is W_a(I/2)W_a† = I/2 whatever the left input, so Λ is completely depolarizing.
  Local dressings preserve this. Ψ is unital, so chan_U = Ψ∘𝒟 − 𝒟 = 0.
* **Conclusion.** For q = 2, Z_U = 0 and chan_U ≠ 0 cannot both hold. The same argument applies to SUS.

Scripts: `code/q2_proof_checks.py` (symbolic check of the λ_k, the case analysis, the channel identity,
and 200 random OSR-2 samples).

## Mirror conventions

Use the realignment M[(i,j),(b,a)] = V[aj,bi] of [Cárdenes Wuttig, Sous and Sommers](https://arxiv.org/pdf/2612.13676v1)
and set A = M†M, B = MM†. The unnormalized level-two defect is

    D(V) = (M† ⊗ I) [I ⊗ (A − I)] (M ⊗ I).

Its entry [(B′,A′,C′),(b,a,c)] equals X[(a,A′),(b,B′),(c,C′)] in the folded convention.
Summing the common first index gives P, and the middle factor gives E − δδᵀ.
Expanding the squared Frobenius norm and using tr₃(A₂₃) = qI by unitarity gives

    ‖D(V)‖² = Tr(B₁₂ A₂₃ B₁₂ A₂₃) − q Tr(B²).

For SUS the realignment is Mᵀ, and for Uᵀ it is SMS, with S the swap and M computed for U.
Transposing the trace product in the first case and reversing the sites in the second gives
Tr(A₁₂ B₂₃ A₁₂ B₂₃) in both cases by cyclicity. Also Tr(A²) = Tr(B²). Thus D(Uᵀ) vanishes
exactly when X(SUS) does. This matches the level-two alternatives in Prop. S10. It gives no
transpose symmetry for the joint Y and channel tests.

## q = 3 exclusions

* **Clifford.** A first-site Pauli label v has output labels Av and Cv over the field of three
  elements. Preservation of the symplectic form gives AᵀJA + CᵀJC = J. Each block is 2×2, so
  det A + det C = 1. If A is invertible, tracing out the first site kills every nonidentity input
  Pauli and Λ = 𝒟. If C is invertible, Ψ = 𝒟. At least one holds, so Ψ∘Λ = 𝒟 regardless of
  Pauli phases. The independent enumeration in `code/clifford_q3.py` gives 51,840 symplectic
  classes with OSR counts {1: 576, 3: 18,432, 9: 32,832}.
* **Monomial** ([integer screen](code/perm_exact.py)). Test all 362,880 permutations, including
  full term rank, separately in both directions. Write the gate as a permutation with one phase
  per input. On a diagonal matrix unit there are nine equally weighted paths. Depolarization
  requires three paths per output value, independent of phases. On an off-diagonal matrix unit
  the target is zero. With all phase factors set to one, each pair with matching traced outputs contributes
  +1 to the unnormalized entry. A zero count therefore means there are no terms at any phases.
  A failed test there proves the channel difference is a nonzero trigonometric polynomial,
  hence generically nonzero. This decides identical vanishing with integers.
  - For diagonal folded input b, the permutation and the common environment input force both
    outputs of P to be diagonal. This propagates through E and X, then through Y. In Z, diagonal d
    forces i and l diagonal in X, so both remaining gates have diagonal inputs too. All phases cancel.
  - 324,648 permutations have both channel differences generically nonzero. Among them the minimum
    sum of squares is **4 for diagonal Y alone**, 88 for diagonal Z alone and 92 combined.
    Thus Y already excludes all of them at **every** phase choice. Zero permutations survive.
  - The earlier numerical scripts `code/perm_screen.py` and `code/perm_classical_screen.py`
    remain for comparison. For 354,096 permutations of term rank below 9 the exact channel flags
    agree with both saved draws. None of the 8,784 full-term-rank permutations passes both channels.
  - *Correction.* The first version quotiented by local-permutation gauge × {U, SUS, Uᵀ, SUᵀS} and screened one
    representative per class (2,837 classes, of which 2,610 were nontrivial). U → Uᵀ does not preserve the condition set,
    so 272 classes mixed trivial and nontrivial channels. As a result, 8,316 permutations with both channels nonzero
    were never screened, e.g. (1,8,5,6,2,4,7,0,3). They all fail under the corrected screen.
    `code/perm_quotient_audit.py` reproduces this. It is a diagnostic only; nothing is excluded by symmetry.

## Numerics

`code/fdu.py` implements the residuals and gives exactly 0 on C1, with |chan| = 1 for both orientations.
The official checker returns L2 on our transcription of C1 (`results/C1/gate.json`, `check_output_C1.txt`).
`log.md` lists every run. Summary for q = 3 (c is the enforced channel norm):

| method | best Y/Z residual (c = 0.1) | q = 4 calibration |
|---|---|---|
| unrestricted U(9), penalty | 10.05 (near-DU, OSR 9) | fails (30.4) |
| scale-free log objective | slides to DU, res ≈ 1134·|chanU||chanSUS| | fails (slides to DU) |
| OSR ≤ 8 / 7 / 6 / 5 penalty | 150.6 / 184.0 / 520 / 552 | OSR ≤ 4: fails (1070) |
| zero-block (rank-1 kernel; excludes DU) | 184.000 (19/30 restarts) | fails (501), though it contains C1 up to gauge |
| block-bit-swap family | 10.05 (slides to DU) | – |
| Levenberg–Marquardt, zero-block | 185.2 | – |

Around C1 at q = 4 (`code/tangent_c1.py`): the sampled Jacobian has a 42-dimensional null space, 31 of it
gauge or phase, so there are 11 non-gauge tangent directions. Plain L-BFGS from ε = 0.003–0.03 perturbations
converges slowly, which points to a degenerate solution set and may explain why random-start searches fail.

**Ṽ4** (`code/vtilde4.py`): the paper's ten-Hadamard network (Eq. `4pyr_chm`), rebuilt from its figure, has residual 0
with real Hadamards. With random-phase complex Hadamards the residual is ≤ 5e-26 and the channel norms range over 0.08–0.999,
while in these samples Λ has singular values (1,1,0,…) and Ψ has (1,1,1,1,0,…).

### What the q = 4 candidate shows

For a bistochastic channel, preservation of the Hilbert–Schmidt norm gives equality in both
Schwarz inequalities because their positive differences have trace zero. This characterizes
the [multiplicative domain](https://arxiv.org/pdf/1701.06205#page=4) (Rahaman, Theorem 1.1).
A partial isometry on the whole space requires **every** singular value to be 0 or 1. For example, averaging the identity channel with diagonal pinching preserves the
diagonal algebra while halving off-diagonal entries. Conversely, averaging the identity with
complete depolarization preserves only scalars perfectly while retaining half of each traceless input.

**Conditional lemma.** Suppose Λ and Ψ preserve nontrivial unital *-subalgebras 𝒜 and ℬ perfectly.
Normalized partial trace followed by reinserting identity is an orthogonal projection. Equality of
norms forces U(A⊗I)U† = I⊗Λ(A) and U(B⊗I)U† = Ψ(B)⊗I on the respective algebras. These images
commute and act faithfully on separate sites, so multiplication embeds 𝒜⊗ℬ into M_q.
A nonzero proper projection and its complement in each factor yield four nonzero orthogonal
projections in M_q. Thus q ≥ 4.

**Numerical evidence.** The saved [near-C1 candidate](results/conjH/d0.05_s1_gn.npy) has a summed
squared Y/Z residual of about 1.4×10⁻²⁶ in float64. After subtracting complete depolarization,
the first two singular values of each map are as follows (rounded).

| Map | First | Second |
|---|---:|---:|
| Ψ_U | 1.00000000 | 0.99995997 |
| Λ_U | 1.00000000 | 0.99934730 |
| Ψ_SUS | 1.00000000 | 0.99939062 |
| Λ_SUS | 1.00000000 | 0.99934730 |

The intermediate values weigh against whole-map partial isometry. The leading values remain
consistent with perfect transmission on nontrivial subalgebras. Floating-point residuals and
spectra certify neither an exact FDU3 gate nor the presence or absence of such subalgebras.

## Reproduction

```
OMP_NUM_THREADS=4 python3 code/validate_record.py           # C1/C2 residuals; writes results/C1/gate.json
# copy tests/verifier/check.py and records.json of the PC-3657 package into check_run/ first
python3 -I check_run/check.py "$PWD/results/C1"              # official checker on C1 -> L2
python3 code/q2_proof_checks.py                              # q=2 argument checks
python3 code/clifford_q3.py                                  # exhaustive qutrit Clifford
python3 code/perm_exact.py                                  # integer monomial exclusion, NumPy only
python3 code/perm_screen.py && python3 code/perm_classical_screen.py   # historical numerical comparison
python3 code/perm_quotient_audit.py                          # diagnostic: what the old quotient skipped
python3 code/search.py --kind full --q 3 --seeds 0:10 --w 1e4 --c 0.1  # example search
python3 code/tangent_c1.py 300000                            # tangent space at C1
python3 code/vtilde4.py                                      # Ṽ4 family: residual and spectra
python3 code/conjH_point.py 0.05 1 && python3 code/refine_gn.py results/conjH/d0.05_s1.npy out.npy  # numerical candidate
python3 code/chan_spectra.py results/conjH/d0.05_s1_gn.npy   # saved candidate, traceless spectra
```
Requires numpy, scipy, sympy, torch (CPU).

## Sources (all opened)

- P. Rampp, S. A. Rather, P. W. Claeys, "Infinite-Level Hierarchy of Solvable Quantum Circuits", arXiv:2606.23803
  (https://arxiv.org/abs/2606.23803): Secs. I A, II A, IV B, V, Apps. A and E, Eqs. (E1) and (E2).
- B. Bertini, P. W. Claeys, T. Prosen, "Exactly solvable many-body dynamics from space-time duality", arXiv:2505.11489
  (https://arxiv.org/abs/2505.11489): Sec. XI.3 (hierarchical dual-unitarity, qubit DU2 family) and Sec. XIII.
- M. Cárdenes Wuttig, J. Sous, G. M. Sommers, "All Gates in the Two-Qutrit Dual-Unitary Hierarchy", arXiv:2612.13676
  (https://arxiv.org/abs/2612.13676), v1, 2026-12-08: abstract, main text on FDU_k, Supplement Sec. XIII (Prop. S10, statement read;
  proof not checked). Concurrent with this work.
- B. Kraus, J. I. Cirac, "Optimal creation of entanglement using a two-qubit gate", arXiv:quant-ph/0011050
  (https://arxiv.org/abs/quant-ph/0011050): App. A and Eq. (Ud), the two-qubit canonical decomposition.
- PC-3657 package (statement, checker): HF dataset OpenPhysics-Bench/physics-commons-tasks, tasks/PC-003657
  (the solution/ folder was not downloaded).
