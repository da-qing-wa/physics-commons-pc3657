# PC-3657 work log

Workspace: `~/projects/toys/physics_commons_pc3657/` (paths below are relative to it).

## 2026-12-12 Setup
- `gh issue list --repo OpenRSI-Foundation/physics-commons --state all --search "PC-3657"` → no issues (also searched "3657": none).
- Downloaded package `tasks/PC-003657/**` from HF dataset `OpenPhysics-Bench/physics-commons-tasks`, with `solution/**` excluded. `solution/` was never downloaded or opened.
- Read `environment/task/task.md`, `tests/verifier/check.py`, `problem.yaml`, `records.json` (record q=4).
- Downloaded the arXiv source of 2606.23803 (`refs/src2606/main.tex`). Gate C1 is Eq. (E1) = label `eq:FDU3_cliff_rank_4` (App. E, Table II(a)).
- Key facts from the paper:
  - App. A: a DU*k gate must have a rank-deficient operator Schmidt decomposition (OSR < q^2).
    Checked against the checker's Z contraction: if gate 1's folded dual (a,b)->(j,i) is invertible,
    Z=0 implies sum F_{ckjl}E_{gk}X_{idl}=0, and inverting gate 2's dual gives E⊗X=0, so X=0 (DU2 in that
    orientation). So a nontrivial FDU3 gate needs OSR(U) < q^2.
  - App. E: no 2-qubit Clifford gate is DU*3 (exhaustive); no FDU3 among 1e5 sampled 2-qutrit Cliffords.
  - Sec. V B: "The existence of FDU_k gates for qubits remains an open question."
  - Sec. V A/App. E: unrestricted search over U(q^2) "struggles".

## Validation of my residual implementation (code/fdu.py, code/validate_record.py)
- C1 and C2 transcribed from the LaTeX source (Eqs. E1, E2). C1: all Y, Z residuals exactly 0, |chan_U| = |chan_SUS| = 1.0, OSR 4 (flat, values 2).
  C2: residuals ~1e-14 but |chan_SUS| = 2e-16, so C2 would FAIL the checker's both-channels requirement.
- Official checker on C1 (`results/C1/gate.json`, Gaussian rationals, D=2): `{"valid": true, "milestone": "L2", "score": 4, ...}`.
- Gauge (u⊗v)U(v†⊗u†) leaves all residuals unchanged; a generic local (u⊗v)U(u†⊗v†) does not.
- SWAP: all residuals and channels 0 (DU).

## q=2: rigorous no-go for the checked question (code/q2_proof_checks.py)
Argument:
1. (App. A of 2606.23803, re-derived for the checker's Z) If the realignment D_V (rows (a0,b0)=left legs, cols (j0,i0)=right legs) is invertible,
   then the folded dual F:(a,b)->(j,i) = D⊗conj(D) is invertible; Z_V=0 gives sum_{k,l} F_{ckjl} E_{gk} X_{idl}=0, inverting again gives E⊗X_V=0,
   and E≠0 (sum_a δ_a E_ab = q δ_b), so X_V = 0, hence chan_V = 0. So chan_U≠0 & Z_U=0 needs OSR(U) < q^2.
2. Two-qubit KAK: core = sum_k λ_k σ_k⊗σ_k with λ_k as in the script (verified symbolically). Casework over (sin=0 | cos=0 | generic)
   per angle: OSR is never 3, and OSR<=2 forces at most one generic angle. So OSR(U)<=2 ⇒ U = (a⊗b) exp(iθ ZZ) (c⊗d) up to phase.
3. Physical channel = Ψ∘Λ with Λ(A)=tr_0[U(A⊗I/q)U†], Ψ(B)=tr_2[U(B⊗I/q)U†]; checked equal to the checker's folded channel formula for random q=2,3 gates (diff 3e-16).
4. exp(iθZZ) = |0><0|⊗e^{iθZ} + |1><1|⊗e^{-iθZ} is controlled, so Λ is completely depolarizing (right output = W_a (I/2) W_a† = I/2);
   local dressings preserve that; Ψ is unital ⇒ chan_U = 0. (Also checked numerically on 200 random OSR-2 gates: max 1.5e-15.)
⇒ For q=2 no gate satisfies DU*3 for V=U with chan_U ≠ 0. **No q=2 certificate can exist.**
Numerics agree: the OSR-2 family search (code/search.py --kind osr2q2) gives |chan| = 0 identically.

## q=2 side observation (paper-level notion "FDU3 but not DU2")
- `code/search.py --kind osr2q2 --q 2 --pen X --c 0.3 --w 1e4` (penalty keeps sqrt(|X_U|^2+|X_SUS|^2) >= c instead of the channels):
  60/60 restarts feasible, best Y/Z residual 2.8e-20 with |X| >= 0.3. Example saved `results/q2_nonDU2/osr2q2_q2_s0.npy`:
  OSR values (√2, √2) (CZ class), |X_U| = 4, |X_SUS| = 0, all Y, Z ≈ 1e-9 (not polished), chan_U = chan_SUS = 0 (as the theorem requires).
  So numerically there seem to be qubit gates that satisfy FDU3 and violate DU2 in one orientation, but their two-layer channels are exactly depolarizing.
  NOT verified exactly yet; not claimed.

## q=3 full U(9) search (code/search.py --kind full --q 3 --w 1e4 --c 0.1 --iters 1500)
- Each restart ~20 s. First restarts: Y/Z residual 10.05–10.18 with both channel norms pinned at the constraint (~0.095).
  Random q=3 gate has total residual ~1e3; so restarts sit near the trivial (DU2) manifold, residual/c^2 ≈ 1e3.
- Calibration run at q=4 (same settings, 6 restarts) launched to see whether the optimiser can find FDU3 where solutions exist.

## Calibration at q=4 (where FDU3 solutions exist)
- Penalty search `--kind full --q 4 --w 1e4 --c 0.1 --iters 1000`, seeds 0–2: res 30.44, 30.49, 30.52 with chan ≈ 0.081 → FAILED to find the known solutions.
  So plain random-start penalty search is not informative; q=3 failures of the same method are not evidence. (Run stopped after 3 seeds.)

## q=3 searches (all fail to reach zero; see calibration caveat)
- Plain full search, 10 restarts: res 10.05–10.18 at chan≈0.095; optima have OSR spectrum (1.069,1.069,1,1,1,1,1,0.926,0.926) ≈ perturbed DU gate.
  The value 10.0502 is reached from different starting points (also from the partial-swap core with random dressing, `--kind near`).
- Scale-free objective `--obj ratio --alpha 1` (log res − log|chanU| − log|chanSUS|), 4 restarts: all converge to loss 7.0335,
  i.e. res ≈ 1134·|chanU||chanSUS| while sliding to the DU manifold (chan→1e-6…1e-8). No nontrivial branch leaves DU along the directions found.
- OSR-tail penalty (`--osr r --osrw 1e3`, c=0.1), 6 restarts each, best res: r=8: 150.6; r=7: 184.000 (all 6 identical); r=6: 520; r=5: 552;
  r=4, 3: channel constraint not met (res ≈ 30.5, 27.8 with chan ≈ 0.07).

## q=3 monomial gates Diag(φ)·Perm: rigorous exclusion (code/perm_screen.py, code/perm_classical_screen.py)
- **[Superseded 2026-12-13, see "Monomial screen corrected" below: the U→Uᵀ quotient used here is not a symmetry of the checked conditions.]**
- 9! = 362880 permutations; with generic phases OSR = term rank; OSR<9 for 354096 of them (full term rank ⇔ the 9 edges are a perfect matching ⇒ det is a single
  monomial ⇒ OSR=9 for ALL phases ⇒ excluded by App. A).
- Reduced by local-permutation gauge × 4 orientations: 2837 classes; 2610 have both channels ≠ 0 at generic phases (the rest have a channel identically 0,
  since channel entries are trigonometric polynomials in φ).
- Phase-independent necessary condition: with all external folded legs diagonal, every internal leg is forced diagonal for a permutation gate, so these Y/Z
  components do not depend on φ (checked numerically: diff 3e-15 over random φ). **All 2610 classes have a nonzero such component** ⇒ no monomial qutrit gate
  (any phases, up to gauge) is a nontrivial FDU3 gate.

## Exhaustive two-qutrit Clifford check (code/clifford_q3.py, results/clifford_q3.log)
- Two-qutrit Clifford (mod phase) = U_S · P, S ∈ Sp(4,F3), P one of 81 Paulis. BFS from F⊗I, I⊗F, S⊗I, I⊗S, CSUM gives |Sp(4,3)| = 51840 (correct order).
- OSR and the (non)vanishing of chan_U, chan_SUS are independent of P (Λ's right input is maximally mixed; a left-input Pauli only conjugates the input).
- OSR distribution over Sp(4,3): {1: 576, 3: 18432, 9: 32832}. OSR-9 classes are excluded by App. A; OSR 1 are local.
- **Among the 18432 OSR-3 classes none has both channels nonzero** ⇒ no two-qutrit Clifford gate is a nontrivial FDU3 gate (checker sense), exhaustively.
  (Paper App. E: 1e5 uniform samples, none DU*3; this is an exhaustive strengthening for the checker's nontriviality notion.)

## More q=3 / q=4 searches (22:20–22:35)
- Block-bit-swap family U=(u1⊗u2)S(P1⊗W1+G6)(v1⊗v2) (perfect transmission of the 1|2 block label; derived from the commutant lemma below):
  12 restarts → same near-DU values 10.05/10.12/10.16/10.17; with OSR-tail penalty (w=100) 11.65–15.66 (penalty not enforced).
- Zero-block family (exact rank-1 kernel of the realignment, via CS decomposition; excludes DU): q=3, 30 restarts: 19× res=184.000 (chan=2/9 exactly,
  a structured critical point: Ψ sv (1,2/3), ΨΛ sv (1,2/9)), 11× 256.6–261.7. LM (code/lm.py) gives the same values (185.2, 265.6).
  C1's realignment kernel contains a rank-1 matrix (ALS, 7e-17), so the q=4 zero-block family contains gauge copies of C1 — but the q=4 zero-block
  calibration also FAILED (seed 0: res 501).
- Basin test around C1 (q=4, U=C1·exp(iεH)): ε=0.003 → res 3.4e-7, 4.3e-7 after 300 L-BFGS iterations (slow convergence even next to a solution:
  degenerate/singular solution set). ε=0.1 (‖H‖~1) and 0.3 → res ≈ 30 (lost).
- Conclusion: none of the local-search methods is calibrated (all fail at q=4), so q=3 search failures are only weak evidence.

## Structural observations
- Perfect-transmission lemma: if Λ_U (left-in→right-out) is a *-isomorphism on a unital *-subalgebra 𝒜 and Ψ_U (left-in→left-out) on ℬ, then
  U(A⊗I)U† = I⊗Λ(A), U(B⊗I)U† = Ψ(B)⊗I (proof: if Y unitary and tr_0(Y)/q unitary W then (I⊗W†)Y has all diagonal blocks = I, hence = I),
  so [𝒜,ℬ]=0 and A⊗B ↦ AB is injective: 𝒜⊗ℬ embeds unitally in M_q. For q ≤ 3 at least one algebra must be scalar.
  Correction following [#2750](https://github.com/OpenRSI-Foundation/physics-commons/issues/2750):
  a scalar multiplicative domain alone does not imply depolarization. For instance, averaging the identity channel
  with complete depolarization halves all traceless inputs.
  For q=4, C1 realises 𝒜 ≅ ℬ ≅ M2 (Λ, Ψ have singular values 1,1,1,1,0,…).
- Observation: in every FDU3 gate examined (C1, C2, the q=2 non-DU2 gates, DU2 qubit gates, DU gates) Ψ has singular values in {0,1};
  Λ too except for DU gates (where Ψ = depol, chan = 0). Conjecture (H): FDU3 with chan_V ≠ 0 ⇒ Λ_V, Ψ_V partial isometries ⇒ (lemma) q ≥ 4.
  Being tested next on non-Clifford deformations of C1.

## Tangent space at C1 (code/tangent_c1.py 300000; results/tangent_c1.log)
- U = C1·exp(iH), Jacobian of the Y/Z residual on 300k randomly sampled real rows (of 8.65M), 256 params.
  Singular values: ... 5.13, then 7e-13 and below → numerical null space 42, with a clean gap. Gauge + global phase span 31, |J·gauge| = 0.
  ⇒ 11 non-gauge tangent directions. (Paper reports tangent dims 38/40 for Ṽ4/W̃4 with sampled rows; C1 not analysed there.)
- First-order test of (H) on the Zariski tangent space: some directions would break the 0/1 spectra at first order
  (Ψ_U violation singular values 1.0, 0.9998, 0.076; Λ_U 0.063). Because the solution set looks singular (slow convergence),
  tangent directions need not be curve directions; so this is not conclusive.
- Basin runs from ε = 0.01 / 0.03 perturbations converged to res 3e-9 … 5e-12 (ε=0.03 seed 0: 5.4e-12).
  Regenerated with output: `results/q4_nearC1/near_q4_s0.npy`, res 1.7e-12, |chan| ≈ 1, distance 0.305 from C1 and 0.086 from the
  gauge orbit of C1 (6 restarts of an orbit fit) ⇒ a candidate non-gauge deformation of C1. Its spectra:
  Λ_U sv (1, 1, 0.9998, 0.9998, 0, …), Ψ_U sv (1,1,1,1,0,…) — 0/1 up to 2e-4, which is within what an unpolished point near a singular
  variety can show (residual norm 1.3e-6). Polishing run + direct test (code/test_conjecture_H.py) started.
- q=3 non-DU2 FDU3 search (penalty on |X|≥0.3, 12 restarts): min res 1.885 (all equal) — none found (method uncalibrated).
- q=3 non-DU DU2 search (|R|≥0.5, 6 restarts): |X|^2 stuck at 1.44 — none found.
- One-sided DU2 qubit gates exp(iπ/4 ZZ)(v1⊗v2) with only one v mapping Z into the x-y plane satisfy only half of the FDU3 equations;
  the q=2 non-DU2 FDU3 gates found earlier are more special. (Side remark, not verified exactly.)
- Note: two commands were accidentally launched with OMP_NUM_THREADS=8 (one ran; one was blocked). All later runs use 4.

## Ṽ4 family (paper Eq. 4pyr_chm), reconstructed from figs/chm_4pyr_labeled_v2.pdf (code/vtilde4.py)
- U_{abcd,efgh} ∝ Σ_{x,y} H1_ae H2_ax H3_xf H4_xy H5_yg H6_yd H7_dh H8_xb H9_yc H10_bc, ten 2×2 complex Hadamards; site 1=(a,b), site 2=(c,d).
- Real Hadamards: unitary, Y/Z residual exactly 0, |chan_U| = |chan_SUS| = 1 → a second q=4 nontrivial FDU3 family, not Clifford-restricted
  (each CHM D1·H·D2 has two free phases).
- Random-phase CHMs (3 draws × 2 site orderings): residual ≤ 5e-26, channel norms vary continuously (0.08 … 0.999),
  yet the spectra stay exactly Λ sv (1,1,0,…), Ψ sv (1,1,1,1,0,…) in both orientations.
  → strong support for conjecture (H) on a continuous non-Clifford family. Here 𝒜 ≅ C², ℬ ≅ M2 (or C⁴): dim 𝒜⊗ℬ ≤ 16 = q², consistent with q ≥ 4.

## Polished near-C1 point and direct test of (H)  [23:0x]
- Polish (4000 L-BFGS its, results/q4_nearC1_polish/near_q4_s0.npy): res 4.9e-14 (norm 2.2e-7), |chan| 0.9998 / 0.9999.
  Λ sv (1, 1, 0.99979164, 0.99979164, 0…), Ψ sv (1,1,1,1, 3e-8, …). The Λ deviation 2.1e-4 did NOT shrink while res fell 1.7e-12 → 4.9e-14.
- code/test_conjecture_H.py: minimise res + 1e4·relu(δ − dist01)^2 from C1·exp(iH), H ~ 0.01.
  δ = 0.02: seed 0 res 4.7e-7 (dist01 0.0201); **seed 1 res 1.0e-16 with dist01 0.0207, minchan 0.9999**.
  → candidate counterexample to (H). Being checked: unconstrained refinement to machine precision (code/refine_conjH.py),
  and δ = 0.05, 0.1 runs. Caveat until then: on a singular variety the residual can vanish to high order in the distance.

## Numerical evidence against whole-map partial isometry (H)  [~23:25]
- δ=0.05 seed 1 point regenerated (results/conjH/d0.05_s1.npy), then Gauss–Newton with pseudo-inverse on fresh 200k-row subsamples
  (code/refine_gn.py): the first step (‖dx‖ = 2.1e-9) takes the FULL Y/Z residual (all 6 blocks, 8.65M real rows) from 7.7e-18 to 1.4e-26
  (float64 floor); later steps ~2e-16 and res stays 1.2e-26. Unitarity defect 8.9e-16. |chan_U| = |chan_SUS| = 0.99935.
  Spectra (results/conjH/d0.05_s1_gn.npy):
    Λ_U = Λ_SUS sv (1, 1, 0.99934730, 0.99934730, 3.12e-4, 3.12e-4, …)
    Ψ_U sv (1, 1, 0.99995997, 0.99995997, 8.95e-3, 8.95e-3, …);  Ψ_SUS sv (1, 1, 0.99939062, 0.99939062, 3.49e-2, 3.49e-2, …)
  Correction following #2750: after subtracting complete depolarization, all four maps still have a leading
  singular value numerically equal to one. The intermediate values weigh against whole-map partial isometry,
  but allow perfect transmission on a subalgebra. The saved point is a numerical candidate only.
- Consistent with the δ=0.02/0.05/0.1 constrained runs (res 1e-16 / 8e-18 / 7e-14 at dist01 0.021 / 0.051 / 0.100).
  The first-order tangent test was right to flag violating directions.

## Wrap-up  [2026-12-12 ~23:35 EST; ~1 h 50 min wall time since 21:46]
- Outcome: no q=2/3 certificate. q=2 impossible (proof in README). q=3: Clifford and monomial excluded exhaustively; generic searches failed but are uncalibrated
  (they also fail at q=4 from random starts). The near-C1 candidate gives numerical evidence against (H) at q=4, squared residual 1.4e-26.
- Stopped here rather than spend the remaining time-box on more uncalibrated q=3 searches; the most useful next step would be a search method that
  finds q=4 nontrivial solutions from random starts (then its q=3 failure would mean something), or an algebraic attack on OSR<9 qutrit gates.
- refine_conjH.py (L-BFGS polishing of the δ=0.02 point) was stopped deliberately (exit 143) in favour of refine_gn.py.
- Materials prepared: README.md, check_output.txt (C1 validation only), submission/ (C1 validation JSON + note), trace/trajectory.md
  (export_trace.py + an extra redaction pass kept in private/, since the export tool's own regex source escapes its patterns). .gitignore excludes
  private/, pkg/, refs/ (third-party sources), PROMPT.md, check_run/. Nothing has been published.

## Review of the listed results [2026-12-18]

- [Xinglang Zhang and Zhiqing Cui, #2750](https://github.com/OpenRSI-Foundation/physics-commons/issues/2750)
  supplied the path-count test, Clifford argument, mirror identity and q=4 qualification. See the corrected README.
- `python3 code/perm_exact.py` tested all 362,880 permutations including full term rank. Of these, 324,648
  passed both generic channel tests. Minimum diagonal squared sums were 4 (Y), 88 (Z) and 92 (combined).
  Zero survivors. Both channel flags matched both saved draws on every one of the 354,096 earlier cases.
- `python3 code/chan_spectra.py results/conjH/d0.05_s1_gn.npy` reproduces the spectra after removing the
  depolarizing component. The three listed exclusions are unchanged.

## Published  [2026-12-12]
- Public repo da-qing-wa/physics-commons-pc3657 at edd41b7d2931d5f42f17e593353ea4a613a2fa9a; issue OpenRSI-Foundation/physics-commons#677 (approved by the user before posting).

## Monomial screen corrected; concurrent q=3 no-go  [2026-12-13]
- Maintainer feedback on #677: perm_screen.py quotiented by U → Uᵀ, but the checked conditions (Y_U, Y_SUS, chan_U, chan_SUS plus Z for all four
  orientations) are not invariant under Uᵀ (Y and chan are imposed only for U, SUS). Valid permutations were dropped, e.g. (1,8,5,6,2,4,7,0,3).
- Fix: perm_screen.py / perm_classical_screen.py now test every permutation separately, with no quotient. Reruns (OMP_NUM_THREADS=4; logs in results/perm/):
  - 9! = 362880; OSR<9: 354096 (OSR 3/4/5/6/7: 2556/5508/88128/132192/125712).
  - Both channels ≠ 0 at generic phases: 324648 (OSR 5/6/7: 80136/130464/114048). Two independent phase draws agree on which channels vanish;
    nonzero norms ≥ 3.2e-3, vanishing ≤ 1.2e-16.
  - Phase-independent diagonal Y/Z screen: nonzero for all 324648 (min sum of squares 92; 353916 of all 354096). Phase independence checked: max diff 7e-13
    over 2000 random perms × random phases. The batched screen equals the diagonal part of fdu.residuals exactly on 31 perms, including the example.
    → 0 permutations survive. The conclusion (no nontrivial monomial qutrit FDU3 gate, any phases) is unchanged; only the counts change.
  - The example (1,8,5,6,2,4,7,0,3): OSR 7, both channels ≠ 0, full residuals Y_U 4.90, Z_U 11.40 (same at 3 phase choices) → fails.
- Audit of the old quotient (code/perm_quotient_audit.py; diagnostic only, reproduces the old 2837 classes / 2610 nontrivial reps and matches the old canon()
  on 400 random perms): 272 of the 2837 classes mix trivial and nontrivial channel verdicts. 8316 permutations with both channels ≠ 0 had a trivial representative
  and were never screened. Without the transpose (gauge × {U, SUS}), there are 4995 classes and the verdict is constant on each, but that is empirical and not used.
- Concurrent result: M. Cárdenes Wuttig, J. Sous, G. M. Sommers, "All Gates in the Two-Qutrit Dual-Unitary Hierarchy", arXiv:2612.13676 (v1 2026-12-08).
  Supplement Sec. XIII, Prop. S10: "For q=2 and q=3, and k finite, all FDU_k gates satisfy D_2=0 and/or D̃_2=0" (DU2 staircase for U and/or Uᵀ).
  Main text: Ref. [40] (= arXiv:2606.23803) "found examples ... with q as small as 4". Since the checker's channels are contractions of the two DU2
  residuals (Eq. (18) of 2606.23803), this settles the checked question for q = 3 in the negative, and agrees with our q = 2 proof.
  Read: abstract, main text, the Prop. S10 statement and the end of its proof. Not checked: the full proof, or the map from their (U, Uᵀ) defects to the
  checker's (U, SUS) orientations. An attempt to rebuild D_2 from Eq. (S9.13) with Φ_{U,1} = Λ_U was wrong: it vanishes when X_U ≠ 0, so that is not their Φ.
  Their diagrams were not machine-readable, so I stopped there.
- README updated: update/correction notes at the top, corrected monomial counts, new source.
