/-
The normalizations (N1) to (N7) of the best-matrix census (`best_hkt2.c`, reductions R1, R2, R4,
R5, R7, R8, R9).

Every best quadruple `(a, b, c, d)` can be carried, by the moves (T1) negate `d`, (T2) one
multiplier `j ↦ t j` on all four rows, (T3) permute `a, b, c`, (T4) reverse one row, to a best
quadruple with

* (N1) `Σ d = +√(4n - 3)`;
* (N2) the code of `d` (bit `j` set when `d_j = -1`, `0 ≤ j ≤ m`, `m = (n - 1)/2`) is least among
  the codes of `j ↦ d_{tj}` over all units `t`;
* (N3) `PSD_a(k*) ≥ (4n - PSD_d(k*))/3`, where `k*` is the least frequency at which `PSD_d` is
  smallest;
* (N4) `a_1 = 1`;
* (N5) `σ_1 = 0`, where `σ_j = β_j + γ_j` over `GF(2)` with `b_j = (-1)^{β_j}`,
  `c_j = (-1)^{γ_j}`;
* (N6) `β_1 = 0`;
* (N7) the code of `b` is at most that of `c` (bit `j - 1` set when `x_j = -1`, `1 ≤ j ≤ m`).

The normalizations are made in this order and each keeps the earlier ones: (N2) keeps row sums,
(N3) does not touch `d`, (N4) reverses `a`, which keeps `PSD_a`, (N5) reverses `c` alone, (N6)
reverses `b` and `c` together, which keeps `σ`, and (N7) swaps `b` and `c`, which keeps `σ` and,
because `σ_1 = 0`, keeps (N6).

`exists_normalForm_of_rule` proves this for any rule choosing a character from `d` alone in
place of `k*`; `exists_normalForm` is the case of the paper's `k*` (`kstar`).
-/
import GoethalsSeidel.Census.Symmetry
import GoethalsSeidel.Census.Spectral
import GoethalsSeidel.Census.StageSkewCode

namespace GoethalsSeidel.Census

open Finset

set_option linter.unusedSectionVars false

variable {n : ℕ} [NeZero n]

/-! ### Codes, pattern and frequencies -/

/-- The code of a symmetric row: bit `j` is set when `x_j = -1`, for `0 ≤ j ≤ m`. -/
def codeSymm (x : ZMod n → ℤ) : ℤ :=
  ∑ j ∈ range ((n - 1) / 2 + 1), bit x (j : ZMod n) * 2 ^ j

/-- The code of a skew row: bit `j - 1` is set when `x_j = -1`, for `1 ≤ j ≤ m`. -/
def codeSkew (x : ZMod n → ℤ) : ℤ :=
  ∑ j ∈ Icc 1 ((n - 1) / 2), bit x (j : ZMod n) * 2 ^ (j - 1)

/-- The pattern `σ_j = β_j + γ_j` over `GF(2)` of the pair `(b, c)`. -/
def pattern (b c : ZMod n → ℤ) (j : ZMod n) : ℤ := xr (bit b j) (bit c j)

/-- The character `j ↦ ω^{kj}`, `ω = e^{2πi/n}`, of frequency `k`. -/
noncomputable def freqChar (k : ℕ) : AddChar (ZMod n) ℂ :=
  (ZMod.stdAddChar : AddChar (ZMod n) ℂ).mulShift (k : ZMod n)

theorem exists_min_freq (d : ZMod n → ℤ) :
    ∃ k, k < n ∧ ∀ k' < n, psd (freqChar k) d ≤ psd (freqChar k') d := by
  obtain ⟨k, hk, hmin⟩ := Finset.exists_min_image (range n) (fun k => psd (freqChar k) d)
    ⟨0, Finset.mem_range.mpr (Nat.pos_of_ne_zero (NeZero.ne n))⟩
  exact ⟨k, Finset.mem_range.mp hk, fun k' hk' => hmin k' (Finset.mem_range.mpr hk')⟩

/-- `k*`: the least frequency in `0, …, n - 1` at which `PSD_d` is smallest. -/
noncomputable def kstar (d : ZMod n → ℤ) : ℕ :=
  @Nat.find _ (Classical.decPred _) (exists_min_freq d)

theorem kstar_spec (d : ZMod n → ℤ) :
    kstar d < n ∧ (∀ k' < n, psd (freqChar (kstar d)) d ≤ psd (freqChar k') d) ∧
      ∀ k < kstar d, ¬ (k < n ∧ ∀ k' < n, psd (freqChar k) d ≤ psd (freqChar k') d) := by
  classical
  have hs := @Nat.find_spec _ (Classical.decPred _) (exists_min_freq d)
  exact ⟨hs.1, hs.2, fun k hk => @Nat.find_min _ (Classical.decPred _) (exists_min_freq d) k hk⟩

/-! ### The moves (T1) to (T4) -/

/-- A quadruple of rows `(a, b, c, d)`. -/
abbrev Quad (n : ℕ) := (ZMod n → ℤ) × (ZMod n → ℤ) × (ZMod n → ℤ) × (ZMod n → ℤ)

/-- One move: (T1) negate `d`; (T2) a multiplier on all four rows; (T3) a transposition of
`a, b` or of `b, c`, which generate the permutations of `a, b, c`; (T4) reverse one row. -/
inductive Move : Quad n → Quad n → Prop
  | negD (a b c d : ZMod n → ℤ) : Move (a, b, c, d) (a, b, c, fun j => -d j)
  | mul (u : (ZMod n)ˣ) (a b c d : ZMod n → ℤ) :
      Move (a, b, c, d) (mulRow u a, mulRow u b, mulRow u c, mulRow u d)
  | swapAB (a b c d : ZMod n → ℤ) : Move (a, b, c, d) (b, a, c, d)
  | swapBC (a b c d : ZMod n → ℤ) : Move (a, b, c, d) (a, c, b, d)
  | revA (a b c d : ZMod n → ℤ) : Move (a, b, c, d) (rev a, b, c, d)
  | revB (a b c d : ZMod n → ℤ) : Move (a, b, c, d) (a, rev b, c, d)
  | revC (a b c d : ZMod n → ℤ) : Move (a, b, c, d) (a, b, rev c, d)
  | revD (a b c d : ZMod n → ℤ) : Move (a, b, c, d) (a, b, c, rev d)

/-- Reachable by a finite sequence of moves. -/
def Reach : Quad n → Quad n → Prop := Relation.ReflTransGen Move

/-- The best property of a quadruple of rows. -/
def IsBestQ (q : Quad n) : Prop := IsBest q.1 q.2.1 q.2.2.1 q.2.2.2

section preserve
variable {a b c d : ZMod n → ℤ}

theorem IsBest.rev_b (h : IsBest a b c d) : IsBest a (rev b) c d :=
  h.swap_ab.rev_a.swap_ab

theorem IsBest.rev_c (h : IsBest a b c d) : IsBest a b (rev c) d :=
  h.swap_bc.swap_ab.rev_a.swap_ab.swap_bc

theorem IsBest.rev_d (h : IsBest a b c d) : IsBest a b c (rev d) := by
  rw [isSymmetric_rev h.2.2.2.2]; exact h

/-- Each move maps best quadruples to best quadruples. -/
theorem Move.isBestQ {p q : Quad n} (hm : Move p q) (hp : IsBestQ p) : IsBestQ q := by
  cases hm with
  | negD => exact IsBest.neg_d hp
  | mul u => exact IsBest.mulRow u hp
  | swapAB => exact IsBest.swap_ab hp
  | swapBC => exact IsBest.swap_bc hp
  | revA => exact IsBest.rev_a hp
  | revB => exact IsBest.rev_b hp
  | revC => exact IsBest.rev_c hp
  | revD => exact IsBest.rev_d hp

theorem Reach.isBestQ {p q : Quad n} (hr : Reach p q) (hp : IsBestQ p) : IsBestQ q := by
  induction hr with
  | refl => exact hp
  | tail _ hm ih => exact hm.isBestQ ih

end preserve

/-! ### What the moves do to the quantities in (N1) to (N7) -/

theorem rowSum_neg (x : ZMod n → ℤ) : rowSum (fun j => -x j) = -rowSum x := by
  unfold rowSum; simp

theorem rowSum_mulRow (u : (ZMod n)ˣ) (x : ZMod n → ℤ) : rowSum (mulRow u x) = rowSum x := by
  unfold rowSum mulRow
  exact Fintype.sum_equiv (Units.mulLeft u) _ _ (fun j => rfl)

theorem mulRow_mulRow (u s : (ZMod n)ˣ) (x : ZMod n → ℤ) :
    mulRow s (mulRow u x) = mulRow (u * s) x := by
  funext j; simp [mulRow, mul_assoc]

/-- `t` and `-t` act alike on a symmetric row. -/
theorem mulRow_neg_symm (u : (ZMod n)ˣ) {x : ZMod n → ℤ} (hx : IsSymmetric x) :
    mulRow (-u) x = mulRow u x := by
  funext j; simp only [mulRow, Units.val_neg, neg_mul]; exact hx _

theorem dft_rev (ψ : AddChar (ZMod n) ℂ) (x : ZMod n → ℤ) :
    dft ψ (rev x) = starRingEnd ℂ (dft ψ x) := by
  unfold dft rev
  rw [map_sum]
  refine Fintype.sum_equiv (Equiv.neg (ZMod n)) _ _ (fun j => ?_)
  simp [AddChar.map_neg_eq_conj]

/-- Reversal keeps the spectrum. -/
theorem psd_rev (ψ : AddChar (ZMod n) ℂ) (x : ZMod n → ℤ) : psd ψ (rev x) = psd ψ x := by
  unfold psd; rw [dft_rev, Complex.normSq_conj]

theorem skew_one_of_one_eq_zero {x : ZMod n → ℤ} (hx : IsSkew x) (h1 : (1 : ZMod n) = 0) :
    x 1 = 1 := by
  rw [h1]; exact hx.1

theorem rev_one_skew {x : ZMod n → ℤ} (hx : IsSkew x) (h1 : (1 : ZMod n) ≠ 0) :
    rev x 1 = -x 1 :=
  hx.2 1 h1

/-- Reversing `b` and `c` together keeps the pattern (N6). -/
theorem pattern_rev_rev {b c : ZMod n → ℤ} (hbs : IsSign b) (hb : IsSkew b) (hcs : IsSign c)
    (hc : IsSkew c) (j : ZMod n) : pattern (rev b) (rev c) j = pattern b c j := by
  by_cases hj : j = 0
  · subst hj; simp only [pattern, bit, rev, neg_zero]
  · unfold pattern
    rw [bit_rev_skew hbs hb hj, bit_rev_skew hcs hc hj, xr_one_sub]

/-- Reversing `c` alone complements the pattern off `0` (N5). -/
theorem pattern_rev_c {b c : ZMod n → ℤ} (hcs : IsSign c) (hc : IsSkew c) {j : ZMod n}
    (hj : j ≠ 0) : pattern b (rev c) j = 1 - pattern b c j := by
  unfold pattern xr
  rw [bit_rev_skew hcs hc hj]
  ring

/-- Swapping `b` and `c` keeps the pattern (N7). -/
theorem pattern_swap (b c : ZMod n → ℤ) (j : ZMod n) : pattern c b j = pattern b c j :=
  xr_comm _ _

theorem pattern_eq_zero_iff {b c : ZMod n → ℤ} (hb : IsSign b) (hc : IsSign c) (j : ZMod n) :
    pattern b c j = 0 ↔ b j = c j := by
  unfold pattern xr bit
  rcases hb j with h1 | h1 <;> rcases hc j with h2 | h2 <;> simp [h1, h2]

/-! ### The normal form -/

/-- (N1) to (N7) for a quadruple `(a, b, c, d)`, with `K d` the character of (N3). -/
structure NormalForm (K : (ZMod n → ℤ) → AddChar (ZMod n) ℂ) (a b c d : ZMod n → ℤ) : Prop where
  n1 : (rowSum d : ℝ) = Real.sqrt (4 * n - 3)
  n2 : ∀ t : (ZMod n)ˣ, codeSymm d ≤ codeSymm (mulRow t d)
  n3 : (4 * n - psd (K d) d) / 3 ≤ psd (K d) a
  n4 : a 1 = 1
  n5 : pattern b c 1 = 0
  n6 : bit b 1 = 0
  n7 : codeSkew b ≤ codeSkew c

theorem reach_single {p q : Quad n} (h : Move p q) : Reach p q := Relation.ReflTransGen.single h

theorem Reach.trans {p q r : Quad n} (h1 : Reach p q) (h2 : Reach q r) : Reach p r :=
  Relation.ReflTransGen.trans h1 h2

theorem Reach.move {p q r : Quad n} (h1 : Reach p q) (h2 : Move q r) : Reach p r :=
  Relation.ReflTransGen.tail h1 h2

/-- (N1): negating `d` if needed. -/
theorem step1 {a b c d : ZMod n → ℤ} (h : IsBest a b c d) :
    ∃ d', Reach (a, b, c, d) (a, b, c, d') ∧ IsBest a b c d' ∧ 0 < rowSum d' := by
  have hs := h.1.best_rowSum h.2.1 h.2.2.1 h.2.2.2.1
  have hne : rowSum d ≠ 0 := by
    intro e; rw [e] at hs
    have : (1 : ℤ) ≤ n := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr (NeZero.ne n)
    nlinarith
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · refine ⟨fun j => -d j, reach_single (Move.negD a b c d), h.neg_d, ?_⟩
    rw [rowSum_neg]; linarith
  · exact ⟨d, Relation.ReflTransGen.refl, h, hgt⟩

/-- (N2): the multiplier that minimises the code of `d`. -/
theorem step2 {a b c d : ZMod n → ℤ} (h : IsBest a b c d) :
    ∃ t : (ZMod n)ˣ, Reach (a, b, c, d) (mulRow t a, mulRow t b, mulRow t c, mulRow t d) ∧
      IsBest (mulRow t a) (mulRow t b) (mulRow t c) (mulRow t d) ∧
      rowSum (mulRow t d) = rowSum d ∧
      ∀ s : (ZMod n)ˣ, codeSymm (mulRow t d) ≤ codeSymm (mulRow s (mulRow t d)) := by
  obtain ⟨t, -, ht⟩ := Finset.exists_min_image (univ : Finset (ZMod n)ˣ)
    (fun t => codeSymm (mulRow t d)) ⟨1, Finset.mem_univ _⟩
  refine ⟨t, reach_single (Move.mul t a b c d), h.mulRow t, rowSum_mulRow t d, fun s => ?_⟩
  rw [mulRow_mulRow]
  exact ht _ (Finset.mem_univ _)

/-- (N3): putting the skew row with the largest spectrum at `ψ` first. -/
theorem step3 {a b c d : ZMod n → ℤ} (h : IsBest a b c d) (ψ : AddChar (ZMod n) ℂ) :
    ∃ a' b' c', Reach (a, b, c, d) (a', b', c', d) ∧ IsBest a' b' c' d ∧
      (4 * n - psd ψ d) / 3 ≤ psd ψ a' := by
  have hsum := h.1.psd_sum ψ
  by_cases ha : (4 * n - psd ψ d) / 3 ≤ psd ψ a
  · exact ⟨a, b, c, Relation.ReflTransGen.refl, h, ha⟩
  by_cases hb : (4 * n - psd ψ d) / 3 ≤ psd ψ b
  · exact ⟨b, a, c, reach_single (Move.swapAB a b c d), h.swap_ab, hb⟩
  refine ⟨c, a, b, (reach_single (Move.swapBC a b c d)).move (Move.swapAB a c b d),
    h.swap_bc.swap_ab, ?_⟩
  rw [not_le] at ha hb
  linarith

/-- (N4): reversing `a` if `a_1 = -1`. -/
theorem step4 {a b c d : ZMod n → ℤ} (h : IsBest a b c d) :
    ∃ a', Reach (a, b, c, d) (a', b, c, d) ∧ IsBest a' b c d ∧ a' 1 = 1 ∧
      ∀ ψ, psd ψ a' = psd ψ a := by
  by_cases h1 : a 1 = 1
  · exact ⟨a, Relation.ReflTransGen.refl, h, h1, fun _ => rfl⟩
  have h0 : (1 : ZMod n) ≠ 0 := fun e => h1 (skew_one_of_one_eq_zero h.2.1 e)
  refine ⟨rev a, reach_single (Move.revA a b c d), h.rev_a, ?_, fun ψ => psd_rev ψ a⟩
  rw [rev_one_skew h.2.1 h0]
  rcases h.1.signA 1 with e | e
  · exact absurd e h1
  · rw [e]; norm_num

/-- (N5): reversing `c` alone if `b_1 ≠ c_1`. -/
theorem step5 {a b c d : ZMod n → ℤ} (h : IsBest a b c d) :
    ∃ c', Reach (a, b, c, d) (a, b, c', d) ∧ IsBest a b c' d ∧ b 1 = c' 1 := by
  by_cases h1 : b 1 = c 1
  · exact ⟨c, Relation.ReflTransGen.refl, h, h1⟩
  have h0 : (1 : ZMod n) ≠ 0 := fun e =>
    h1 (by rw [skew_one_of_one_eq_zero h.2.2.1 e, skew_one_of_one_eq_zero h.2.2.2.1 e])
  refine ⟨rev c, reach_single (Move.revC a b c d), h.rev_c, ?_⟩
  rw [rev_one_skew h.2.2.2.1 h0]
  rcases h.1.signB 1 with e1 | e1 <;> rcases h.1.signC 1 with e2 | e2 <;>
    rw [e1, e2] at h1 ⊢ <;> simp_all

/-- (N6): reversing `b` and `c` together if `b_1 = -1`; this keeps `b_1 = c_1`. -/
theorem step6 {a b c d : ZMod n → ℤ} (h : IsBest a b c d) (hbc : b 1 = c 1) :
    ∃ b' c', Reach (a, b, c, d) (a, b', c', d) ∧ IsBest a b' c' d ∧ b' 1 = c' 1 ∧ b' 1 = 1 := by
  by_cases h1 : b 1 = 1
  · exact ⟨b, c, Relation.ReflTransGen.refl, h, hbc, h1⟩
  have h0 : (1 : ZMod n) ≠ 0 := fun e => h1 (skew_one_of_one_eq_zero h.2.2.1 e)
  refine ⟨rev b, rev c, (reach_single (Move.revB a b c d)).move (Move.revC a (rev b) c d),
    h.rev_b.rev_c, ?_, ?_⟩
  · rw [rev_one_skew h.2.2.1 h0, rev_one_skew h.2.2.2.1 h0, hbc]
  · rw [rev_one_skew h.2.2.1 h0]
    rcases h.1.signB 1 with e | e
    · exact absurd e h1
    · rw [e]; norm_num

/-- (N7): swapping `b` and `c` if `code(b) > code(c)`; this keeps `b_1 = c_1 = 1`. -/
theorem step7 {a b c d : ZMod n → ℤ} (h : IsBest a b c d) (hbc : b 1 = c 1) (hb1 : b 1 = 1) :
    ∃ b' c', Reach (a, b, c, d) (a, b', c', d) ∧ IsBest a b' c' d ∧ b' 1 = c' 1 ∧ b' 1 = 1 ∧
      codeSkew b' ≤ codeSkew c' := by
  by_cases hle : codeSkew b ≤ codeSkew c
  · exact ⟨b, c, Relation.ReflTransGen.refl, h, hbc, hb1, hle⟩
  exact ⟨c, b, reach_single (Move.swapBC a b c d), h.swap_bc, hbc.symm, hbc ▸ hb1,
    (lt_of_not_ge hle).le⟩

/-- Every best quadruple reaches, by the moves (T1) to (T4), a best quadruple satisfying (N1) to
(N7), for any rule `K` choosing the character of (N3) from `d` alone. -/
theorem exists_normalForm_of_rule (K : (ZMod n → ℤ) → AddChar (ZMod n) ℂ)
    {a b c d : ZMod n → ℤ} (h : IsBest a b c d) :
    ∃ a' b' c' d', Reach (a, b, c, d) (a', b', c', d') ∧ IsBest a' b' c' d' ∧
      NormalForm K a' b' c' d' := by
  obtain ⟨d1, r1, h1, hpos⟩ := step1 h
  obtain ⟨t, r2, h2, hsum2, hmin⟩ := step2 h1
  set d2 := mulRow t d1
  obtain ⟨a3, b3, c3, r3, h3, hn3⟩ := step3 h2 (K d2)
  obtain ⟨a4, r4, h4, hn4, hpsd4⟩ := step4 h3
  obtain ⟨c5, r5, h5, hn5⟩ := step5 h4
  obtain ⟨b6, c6, r6, h6, hbc6, hb6⟩ := step6 h5 hn5
  obtain ⟨b7, c7, r7, h7, hbc7, hb7, hn7⟩ := step7 h6 hbc6 hb6
  refine ⟨a4, b7, c7, d2, r1.trans (r2.trans (r3.trans (r4.trans (r5.trans (r6.trans r7))))),
    h7, ⟨?_, hmin, ?_, hn4, ?_, ?_, hn7⟩⟩
  · have hs := h7.1.best_rowSum h7.2.1 h7.2.2.1 h7.2.2.2.1
    have hpos2 : (0 : ℝ) ≤ rowSum d2 := by rw [hsum2]; exact_mod_cast hpos.le
    rw [← Real.sqrt_sq hpos2]
    congr 1
    exact_mod_cast hs
  · rw [hpsd4]; exact hn3
  · exact (pattern_eq_zero_iff h7.1.signB h7.1.signC 1).mpr hbc7
  · unfold bit; simp [hb7]

/-- The rule of (N3): the character of frequency `k*`. -/
noncomputable def kstarChar (d : ZMod n → ℤ) : AddChar (ZMod n) ℂ := freqChar (kstar d)

/-- Every best quadruple can be transformed by (T1) to (T4) into a best quadruple satisfying
(N1) to (N7), with `k*` in (N3) the least frequency at which `PSD_d` is smallest. -/
theorem exists_normalForm {a b c d : ZMod n → ℤ} (h : IsBest a b c d) :
    ∃ a' b' c' d', Reach (a, b, c, d) (a', b', c', d') ∧ IsBest a' b' c' d' ∧
      NormalForm kstarChar a' b' c' d' :=
  exists_normalForm_of_rule kstarChar h

end GoethalsSeidel.Census
