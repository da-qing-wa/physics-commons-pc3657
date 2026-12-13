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
> I have not checked their proof, or the leg conventions that match their (U, Uᵀ) to the checker's (U, SUS).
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
3. **C1's mechanism needs q ≥ 4 (lemma), but other mechanisms exist.**
   - If the one-site maps Λ_U and Ψ_U both act perfectly (as *-isomorphisms) on nontrivial subalgebras 𝒜 and ℬ,
     then 𝒜⊗ℬ embeds unitally in M_q, which needs q ≥ 4.
   - C1 and the Ṽ4 family of the paper (which we reconstructed and checked) are of this type.
   - However, I numerically found a q = 4 FDU3 gate near C1 (full residual 1.4e-26 at float64 precision) whose
     maps are *not* partial isometries. Ψ_SUS has singular values (1, 1, 0.99939, 0.99939, 0.0349, …).
     So perfect transmission is not necessary for FDU3, and the lemma gives no general bound below 4.
4. **Numerics (weak evidence; see the caveat).** Searches over U(9) and over structured families
   never got the q = 3 residual to zero while both channels stayed ≥ 0.1. But the same local-search
   methods also fail from random starts at q = 4, where solutions exist, so this is not evidence of
   non-existence.

**Status.** q = 2 is impossible (proved, item 1). For q = 3 this work excludes only Clifford and monomial gates (item 2);
the general q = 3 case is settled by arXiv:2612.13676 (see the update above), not by anything here.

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

## q = 3 exclusions

* **Clifford** (`code/clifford_q3.py`). A breadth-first search from F⊗I, I⊗F, S⊗I, I⊗S, CSUM gives |Sp(4,3)| = 51,840.
  OSR and whether each channel vanishes do not depend on the Pauli factor. OSR distribution: {1: 576, 3: 18,432, 9: 32,832}.
  None of the OSR-3 classes has both channels nonzero, and OSR 9 is excluded by step 1. App. E of the paper sampled
  10^5 Clifford gates; this check is exhaustive, for the checker's nontriviality condition.
* **Monomial** (`code/perm_screen.py`, `code/perm_classical_screen.py`). Every permutation is tested on its own;
  no symmetry quotient is used.
  - With generic phases, a permutation gate's OSR is the term rank of a 9-edge bipartite graph.
    Full term rank means the 9 edges form a single perfect matching, so OSR = 9 for every choice of phases.
  - 354,096 of the 9! = 362,880 permutations have OSR < 9 (OSR 3/4/5/6/7: 2,556 / 5,508 / 88,128 / 132,192 / 125,712).
  - 324,648 of them have both channels nonzero at generic phases (OSR 5/6/7: 80,136 / 130,464 / 114,048).
    This was checked at two independent random phase draws, which agree. Nonzero channel norms are ≥ 3.2e-3, and
    vanishing ones are ≤ 1.2e-16.
  - If all external folded legs are diagonal, every internal leg is forced diagonal and the phases cancel.
    So those Y and Z components do not depend on φ (checked: max difference 7e-13 over 2,000 random gates and phases).
  - Every one of the 324,648 has such a component that is nonzero (smallest sum of squares: 92). So none passes,
    for any phases. Output: `results/perm/*.log`, `results/perm/q3_perm_all.npz`.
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
while Λ always has singular values (1,1,0,…) and Ψ has (1,1,1,1,0,…).

**Non-partial-isometry FDU3 gate** (`code/test_conjecture_H.py`, `code/refine_gn.py`):
- Method: minimize residual + 10⁴·relu(δ − dist01)², where dist01 measures how far the Λ/Ψ spectra are from {0,1}.
  Then refine with pseudo-inverse Gauss–Newton.
- Result for δ = 0.05: full residual (all six Y/Z blocks) 1.4e-26, unitarity defect 9e-16, |chan| = 0.99935, dist01 = 0.051.
  Saved as `results/conjH/d0.05_s1_gn.npy`.

## Reproduction

```
OMP_NUM_THREADS=4 python3 code/validate_record.py           # C1/C2 residuals; writes results/C1/gate.json
# copy tests/verifier/check.py and records.json of the PC-3657 package into check_run/ first
python3 -I check_run/check.py "$PWD/results/C1"              # official checker on C1 -> L2
python3 code/q2_proof_checks.py                              # q=2 argument checks
python3 code/clifford_q3.py                                  # exhaustive qutrit Clifford
python3 code/perm_screen.py && python3 code/perm_classical_screen.py   # monomial qutrit gates (all permutations)
python3 code/perm_quotient_audit.py                          # diagnostic: what the old quotient skipped
python3 code/search.py --kind full --q 3 --seeds 0:10 --w 1e4 --c 0.1  # example search
python3 code/tangent_c1.py 300000                            # tangent space at C1
python3 code/vtilde4.py                                      # Ṽ4 family: residual and spectra
python3 code/conjH_point.py 0.05 1 && python3 code/refine_gn.py results/conjH/d0.05_s1.npy out.npy  # non-0/1 FDU3 gate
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
