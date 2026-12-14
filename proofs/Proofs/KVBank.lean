/-
Statements behind the shared K/V bank experiment (`lb/ink_diag.py kv`, papers/hyp/KV1_sources.md, section 7).

  * `key_read_map`, `value_read_map`: a linear read map of the bank costs no memory. For the keys it moves to the query,
    for the values it moves to the output of the attention sum.
  * `logit_error_sq`, `metric_sqrt`: the query-weighted squared logit error of a key error `d` is a quadratic form in `d`,
    and with a symmetric square root `S` of that form it is the squared length of `S d` (the metric of the key PCA).
  * `attention_kl_exact`: the KL divergence between two attention rows whose logits differ by `e` equals
    `log (∑ a exp e) - ∑ a e` exactly.
  * `kl_curve_deriv`, `kl_curve_deriv2_zero`: along `t ↦ t • e` this function has value 0 and derivative 0 at `t = 0` and second
    derivative `∑ a e² - (∑ a e)²` there, i.e. KL = ½ · Var_a(e) · t² to the second order.

  * `top_directions_optimal`: the inequality at the core of "the top eigenvectors give the best bank of a given rank": weights in
    `[0, 1]` that sum to `r` never collect more than the `r` largest eigenvalues.

Not proved here: that a bank of rank `r` has such weights in the eigenbasis (the linear-algebra half of Eckart–Young / Ky Fan;
Mathlib has no such theorem), and the Taylor remainder of the KL curve (only its value and two derivatives at zero).
-/
import Mathlib

open Matrix Finset

namespace KVBank

variable {n r T : Type*} [Fintype n] [Fintype r] [Fintype T]

/-- Keys: reading the bank entry `z` through the map `E` and scoring it with the query `q` is scoring `z` with the query
mapped by `Eᵀ`. -/
theorem key_read_map (q : n → ℝ) (E : Matrix n r ℝ) (z : r → ℝ) :
    q ⬝ᵥ (E *ᵥ z) = (Eᵀ *ᵥ q) ⬝ᵥ z := by
  rw [dotProduct_mulVec, ← vecMul_transpose, transpose_transpose]

omit [Fintype n] in
/-- Values: the attention-weighted sum of the values read through the map `D` is `D` applied to the attention-weighted sum of
the bank entries. -/
theorem value_read_map (a : T → ℝ) (D : Matrix n r ℝ) (z : T → r → ℝ) :
    ∑ j, a j • (D *ᵥ z j) = D *ᵥ (∑ j, a j • z j) := by
  rw [mulVec_sum]
  exact Finset.sum_congr rfl fun j _ => (mulVec_smul D (a j) (z j)).symm

/-- The weighted squared logit error of a key error `d` over the queries `q t` with weights `w t` is the quadratic form of
the weighted second moment of the queries. -/
theorem logit_error_sq (w : T → ℝ) (q : T → n → ℝ) (d : n → ℝ) :
    ∑ t, w t * (q t ⬝ᵥ d) ^ 2 = d ⬝ᵥ ((∑ t, w t • vecMulVec (q t) (q t)) *ᵥ d) := by
  rw [sum_mulVec, dotProduct_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [smul_mulVec, vecMulVec_mulVec, dotProduct_smul, op_smul_eq_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul,
    dotProduct_comm d (q t)]
  ring

/-- With a symmetric `S` such that `S * S` is the second moment `C`, the quadratic form of `C` is the squared length of `S d`:
the PCA of the keys multiplied by `S` minimises the query-weighted logit error. -/
theorem metric_sqrt (S C : Matrix n n ℝ) (hS : Sᵀ = S) (hC : S * S = C) (d : n → ℝ) :
    d ⬝ᵥ (C *ᵥ d) = (S *ᵥ d) ⬝ᵥ (S *ᵥ d) := by
  rw [← hC, ← mulVec_mulVec, dotProduct_mulVec, ← vecMul_transpose, hS]

/-! ### Why the top eigen-directions: the weight inequality behind the best bank of a given rank -/

/-- In the eigenbasis of the covariance a bank of rank `r` keeps the energy `∑ lam i * p i`, where `p i ∈ [0, 1]` is the share of
direction `i` it keeps and `∑ p i = r`. That energy never exceeds the sum of the `r` largest eigenvalues: `s` is the set of the top
directions (every eigenvalue in `s` is at least `c`, every other one at most `c`). -/
theorem top_directions_optimal [DecidableEq n] (lam p : n → ℝ) (s : Finset n) (c : ℝ)
    (hs : ∀ i ∈ s, c ≤ lam i) (hns : ∀ i ∉ s, lam i ≤ c)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∀ i, p i ≤ 1) (hsum : ∑ i, p i = s.card) :
    ∑ i, lam i * p i ≤ ∑ i ∈ s, lam i := by
  have h1 : ∑ i, lam i * p i = ∑ i ∈ s, lam i * p i + ∑ i ∈ sᶜ, lam i * p i :=
    (Finset.sum_add_sum_compl s _).symm
  have h2 : (s.card : ℝ) = ∑ i ∈ s, p i + ∑ i ∈ sᶜ, p i := by
    rw [Finset.sum_add_sum_compl, hsum]
  have e1 : ∑ i ∈ s, (lam i - c) * (1 - p i)
      = ∑ i ∈ s, lam i - ∑ i ∈ s, lam i * p i - c * s.card + c * ∑ i ∈ s, p i := by
    have h : ∀ i ∈ s, (lam i - c) * (1 - p i) = lam i - lam i * p i - c + c * p i := fun i _ => by ring
    rw [Finset.mul_sum, Finset.sum_congr rfl h, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
      Finset.sum_const, nsmul_eq_mul]
    ring
  have e2 : ∑ i ∈ sᶜ, (c - lam i) * p i = c * ∑ i ∈ sᶜ, p i - ∑ i ∈ sᶜ, lam i * p i := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have key : ∑ i ∈ s, lam i - ∑ i, lam i * p i
      = ∑ i ∈ s, (lam i - c) * (1 - p i) + ∑ i ∈ sᶜ, (c - lam i) * p i := by
    rw [e1, e2, h1, h2]
    ring
  have n1 : 0 ≤ ∑ i ∈ s, (lam i - c) * (1 - p i) :=
    Finset.sum_nonneg fun i hi => mul_nonneg (sub_nonneg.2 (hs i hi)) (sub_nonneg.2 (hp1 i))
  have n2 : 0 ≤ ∑ i ∈ sᶜ, (c - lam i) * p i :=
    Finset.sum_nonneg fun i hi => mul_nonneg (sub_nonneg.2 (hns i (Finset.mem_compl.1 hi))) (hp0 i)
  linarith

/-! ### KL divergence of two attention rows -/

/-- An attention row: softmax of the logits `s`. -/
noncomputable def softmax (s : T → ℝ) (j : T) : ℝ := Real.exp (s j) / ∑ i, Real.exp (s i)

theorem softmax_pos [Nonempty T] (s : T → ℝ) (j : T) : 0 < softmax s j :=
  div_pos (Real.exp_pos _) (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty)

theorem softmax_sum [Nonempty T] (s : T → ℝ) : ∑ j, softmax s j = 1 := by
  have h : (∑ i, Real.exp (s i)) ≠ 0 :=
    (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty).ne'
  simp only [softmax]
  rw [← Finset.sum_div, div_self h]

/-- Exact form: KL(softmax s ‖ softmax (s + e)) = log (∑ a exp e) − ∑ a e, where `a = softmax s`. -/
theorem attention_kl_exact [Nonempty T] (s e : T → ℝ) :
    ∑ j, softmax s j * (Real.log (softmax s j) - Real.log (softmax (fun i => s i + e i) j))
      = Real.log (∑ j, softmax s j * Real.exp (e j)) - ∑ j, softmax s j * e j := by
  have hZ : 0 < ∑ i, Real.exp (s i) := Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have hZ' : 0 < ∑ i, Real.exp (s i + e i) := Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have hratio : ∑ j, softmax s j * Real.exp (e j) = (∑ i, Real.exp (s i + e i)) / ∑ i, Real.exp (s i) := by
    simp only [softmax]
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Real.exp_add]; ring
  have hterm : ∀ j, Real.log (softmax s j) - Real.log (softmax (fun i => s i + e i) j)
      = Real.log (∑ i, Real.exp (s i + e i)) - Real.log (∑ i, Real.exp (s i)) - e j := by
    intro j
    simp only [softmax]
    rw [Real.log_div (Real.exp_pos _).ne' hZ.ne', Real.log_div (Real.exp_pos _).ne' hZ'.ne', Real.log_exp, Real.log_exp]
    ring
  rw [hratio, Real.log_div hZ'.ne' hZ.ne']
  simp only [hterm, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, softmax_sum, one_mul]

/-- The KL divergence along the direction `e`: `t ↦ log (∑ a exp (t e)) − t ∑ a e`. -/
noncomputable def klCurve (a e : T → ℝ) (t : ℝ) : ℝ :=
  Real.log (∑ j, a j * Real.exp (t * e j)) - t * ∑ j, a j * e j

/-- Its derivative written out: the mean of `e` under the tilted row minus the mean under `a`. -/
noncomputable def klCurve' (a e : T → ℝ) (t : ℝ) : ℝ :=
  (∑ j, a j * e j * Real.exp (t * e j)) / (∑ j, a j * Real.exp (t * e j)) - ∑ j, a j * e j

theorem hasDerivAt_g (a e : T → ℝ) (t : ℝ) :
    HasDerivAt (fun t => ∑ j, a j * Real.exp (t * e j)) (∑ j, a j * e j * Real.exp (t * e j)) t := by
  have h : ∀ j ∈ (Finset.univ : Finset T),
      HasDerivAt (fun t => a j * Real.exp (t * e j)) (a j * e j * Real.exp (t * e j)) t := by
    intro j _
    have h1 : HasDerivAt (fun t : ℝ => t * e j) (e j) t := by
      simpa using (hasDerivAt_id t).mul_const (e j)
    have h2 := (h1.exp).const_mul (a j)
    convert h2 using 1
    ring
  have := HasDerivAt.sum h
  convert this using 1
  ext x; simp

theorem hasDerivAt_g' (a e : T → ℝ) (t : ℝ) :
    HasDerivAt (fun t => ∑ j, a j * e j * Real.exp (t * e j)) (∑ j, a j * e j ^ 2 * Real.exp (t * e j)) t := by
  have := hasDerivAt_g (fun j => a j * e j) e t
  convert this using 1
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

/-- `klCurve` has the derivative `klCurve'` wherever the row has positive entries. -/
theorem kl_curve_deriv [Nonempty T] (a e : T → ℝ) (ha : ∀ j, 0 < a j) (t : ℝ) :
    HasDerivAt (klCurve a e) (klCurve' a e t) t := by
  have hg : 0 < ∑ j, a j * Real.exp (t * e j) :=
    Finset.sum_pos (fun j _ => mul_pos (ha j) (Real.exp_pos _)) Finset.univ_nonempty
  have h1 := (hasDerivAt_g a e t).log hg.ne'
  have h2 : HasDerivAt (fun t : ℝ => t * ∑ j, a j * e j) (∑ j, a j * e j) t := by
    simpa using (hasDerivAt_id t).mul_const (∑ j, a j * e j)
  exact h1.sub h2

/-- Value and first derivative at zero vanish for a row that sums to one. -/
theorem kl_curve_zero (a e : T → ℝ) (hsum : ∑ j, a j = 1) :
    klCurve a e 0 = 0 ∧ klCurve' a e 0 = 0 := by
  constructor
  · simp [klCurve, hsum]
  · simp [klCurve', hsum]

/-- The second derivative at zero is the variance of the logit error under the attention row. -/
theorem kl_curve_deriv2_zero (a e : T → ℝ) (hsum : ∑ j, a j = 1) :
    HasDerivAt (klCurve' a e) (∑ j, a j * e j ^ 2 - (∑ j, a j * e j) ^ 2) 0 := by
  have hg0 : ∑ j, a j * Real.exp (0 * e j) = 1 := by simp [hsum]
  have h1 := (hasDerivAt_g' a e 0).div (hasDerivAt_g a e 0) (by rw [hg0]; exact one_ne_zero)
  have h2 := h1.sub_const (∑ j, a j * e j)
  convert h2 using 1
  · rfl
  · simp only [zero_mul, Real.exp_zero, mul_one, hsum]
    ring

end KVBank

#print axioms KVBank.key_read_map
#print axioms KVBank.value_read_map
#print axioms KVBank.logit_error_sq
#print axioms KVBank.metric_sqrt
#print axioms KVBank.top_directions_optimal
#print axioms KVBank.attention_kl_exact
#print axioms KVBank.kl_curve_deriv
#print axioms KVBank.kl_curve_zero
#print axioms KVBank.kl_curve_deriv2_zero
