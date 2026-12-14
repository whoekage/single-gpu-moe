/-
Statements behind the hypotheses G1-G10 of papers/hyp/KV1_sources.md, section 8 (`lb/kv_refit.py`): the read maps of the shared
K/V bank fitted to what the attention reads. Continues `Proofs/KVBank.lean`.

G1, values. The bank stores `E x` of the stacked values `x` and a pass reads `D (E x)`.
  * `value_bank_output`, `value_bank_error`: the attention output read from the bank is `D E` applied to the attention-averaged
    stacked values, so its error is `(P - D E)` applied to that average and to nothing else (`P` picks the pass).
  * `weighted_parallel_axis`, `attention_error_split`: the attention-weighted energy of the per-token errors is the energy of the
    error of the output plus the spread of the errors inside the row. A fit on the tokens also pays for the spread, which the
    output never sees.

G2, keys. `attKL a e = log (∑ a exp e) - ∑ a e` is the KL of the attention row `a` and the row whose logits moved by `e`
(`KVBank.attention_kl_exact`).
  * `attKL_shift`: a shift of all logit errors by the same number changes nothing.
  * `attKL_nonneg`, `attKL_le_phi`: `0 ≤ attKL a e ≤ ∑ a (exp e - 1 - e)`; the bound is the second moment of the error to the
    second order and holds for errors of any size.
  * `lse_convex`, `rowKL_convex`, `rowKL_convex_read_map`: the KL of the row is convex in the logit error, hence in the read
    map of the keys with the bank entries fixed (and in the bank entries with the read map fixed).
  * `attention_output_deriv`, `cov_center_free`, `weighted_cauchy_schwarz`, `output_change_bound`: to the first order the
    attention output moves by the covariance of the logit error and the values under the row, and its square is at most the
    variance of the error times the variance of the values: a row whose values are alike does not care about key errors.

G3, a window of exact recent tokens.
  * `attKL_le_phi_off`: positions with an exact key drop out of the bound; only the attention outside the window pays.

G4, bits per component instead of a cut of the rank (the bank as a transform code).
  * `orthonormal_error`: in an orthonormal basis the squared error of the stack is the sum of the squared errors of the components.
  * `bit_allocation_bound`, `bit_allocation_attained`: with the distortion `s exp (-β b)` of a component of variance `s` at `b`
    bits, a budget `B` cannot go below `n` geometric means times `exp (-β B / n)`, and equal distortions reach it.
  * `support_line`, `allocation_certificate`, `certificate_of_convex`: an allocation in which every given bit removed at least
    `τ` and no further bit removes more than `τ` is the best one for its number of bits; a cut of the rank is another
    allocation with the same bits, so it is never better.
  * `output_error_le_token_error`, `noise_averages`: for the values the distortion of the tokens bounds the error of the
    attention output, and noise that is uncorrelated between the tokens is averaged down by `∑ a²`.

G5, G6, which tokens keep their exact slots (the worst entries; the first tokens of the context, the attention sinks).
  * `exact_set_optimal`: the bound is a sum of one term per token, attention received times a convex cost of the logit error;
    the best exact set of a given size is a set of the largest terms.

G7, the passes weighted by what their error costs (the same noise in the first pass of block 11 costs many times more than
in the last pass of block 17).
  * `weighted_stack_error`: the squared error of the stack with the pass times `√w` is `w` times the squared error of the pass,
    so the transform code of the weighted stack minimises the weighted sum of the errors of the passes.
  * `concave_subadditive`: a saturating response is subadditive, so the error costs least when it sits in one place.

The floor of any lossy history (measured: with the selection of the experts fixed the KL is 100 to 10000 times smaller).
  * `topk_stable`, `flip_needs_half_margin`, `flips_le_small_margins`: a top-k selection with the margin `γ` survives every move
    of the scores below `γ / 2`, so the first flips are at most the tokens with a margin below twice the move.

G8, the metric of the bank from the routers (`kv_refit.py sens`): the error of the bank is measured by how far it moves the
gaps of the selections, not by how far it moves the logits of the attention.
  * `flip_needs_gap_shift`: a selection changes only when the gap between its last expert and the best one left out closes.
  * `gap_energy_quadratic`: to the first order the squared moves of all gaps add up to the stored error in the metric `Jᵀ J`,
    `J` the Jacobian of the gaps with respect to the stored vector.
  * `card_large_le_energy`, `flips_le_gap_energy`: the selections with a gap of at least `τ` that change number at most that
    energy over `τ²`.
  * `probe_cross_moment`: the second moment of the gradient of a random-sign sum of the gaps is `Jᵀ J`, so one backward run
    per probe estimates the metric.
  Not proved: that the first order is enough (the selection is discontinuous; checked by a finite difference with the
  selection held), and what happens after the first flips (the avalanche is measured).

G9, the two parts of the cost (measured with `eval --forced`): the KL with the experts of the clean run held (`D`, the direct
part) and the rest, which goes through the changed selections (`S`). G7 and G8 count only `S`; on the probe the weights of G7
cut `S` by 12 % and multiplied `D` by 4.6.
  * `score_mean_zero`, `score_second_moment`: the score of a softmax along a move `δ` of the logits has mean zero and the
    variance of `δ` as its second moment, the Fisher metric of the output in logit coordinates.
  * `independent_scores_add`: with one token sampled per position the squared sum of the scores has the sum of these metrics
    over the positions as its mean, so `sens --what out` estimates the metric of `D` with one backward run per sample.
  * `attKL_le_sq`: for logit errors within one of any centre the KL with the experts held is at most the second moment of the
    error around the centre (half the variance to the second order): `D` is controlled by the quadratic form.
  * `tangent_step`, `rpow_tangent`, `rpow_tangent_step`: `S` is concave in the energy `E` of the gap moves (measured: about
    `E ^ 0.27`), so it lies below its tangent at the working point `E₀`; a code with the lower `D + s E`, `s` the slope
    `α S(E₀) / E₀`, has the lower `D + S(E)`. Hence the metric of the fit `(1 / 2) M_out + s M_gaps`.
  Not proved: that `S` is a function of the gap energy alone (a fit to three measured points), and the cross terms between
  the tokens, the passes, keys and values, which the per-pass metrics leave out.

Checked on the dump and rejected: the quantisation error of a token carried over to the next one (error diffusion).
  * `diffusion_by_parts`, `diffusion_energy`, `diffusion_helps_iff`: a reader then sees the differences of its attention
    weights along the history instead of the weights, and that lowers its error only when the products of neighbouring
    weights exceed half the energy of the weights. Measured: the energy of the differences is 1.39 to 1.57 times larger.

G4 and G10, the best basis. The principal directions of the whole stack have the smallest product of the variances of the
components among all orthonormal bases (Hadamard's determinant inequality, proved here through the weighted AM-GM because
Mathlib has none).
  * `mixed_variances_prod`, `mixed_variances_log`: the variances in another orthonormal basis are mixtures of the principal
    ones with doubly stochastic weights, so their product (the sum of their logarithms) is not smaller.
  * `rotated_diag`, `principal_basis_least_product`, `principal_basis_bound_le`: the same for a covariance and an orthogonal
    matrix; the bound of `bit_allocation_bound` is lowest in the principal directions at every budget. The directions of every
    pass on its own (`sep`), no transform (`raw`) and the directions of every KV head on its own (the bank of today against
    one bank for all heads of a layer, G10) are other orthonormal bases of the same space.
  * `rotated_entry`, `equal_distortion_white`, `error_covariance_le_half_spread`: the error a transform code leaves in the stored
    coordinates has the covariance `V diag(d) Vᵀ`, `d` the distortions of the components. With equal distortions it is white,
    so the errors of the heads of a joint bank are uncorrelated although every component spans all heads; with unequal ones
    the covariance of two coordinates is at most half the spread of the distortions.
  Not proved: that the distortion of a real quantiser follows `s exp (-β b)` (at 0 to 2 bits it does not) or is convex in its
  bits (checked on the tables of the fit, not in general); how much the heads share is a measurement, and so is how unequal
  the distortions of a real allocation are (a component without bits keeps its whole variance).

G11, the split of the bits between the keys and the values (closed by the held measurements of 27.11 and 29.11, no run of its
own). Between 0.75 and 1.5 slots the held KL follows one power of the weighted stored error, `A W ^ γ` with `γ ≈ 0.4` and
`W` a weighted sum of the stored errors of the keys and of the values (15 held points, rms error 6 %), and every stored error
falls by the same factor per bit, so a move of bits between two sources `a` and `b` turns `a + b` into `a t + b / t`.
  * `resplit_lower_bound`, `resplit_attained`: no move goes below `2 √(a b)`, and the move that makes the two terms equal
    reaches it.
  * `resplit_gain`, `resplit_gain_le`: the best move removes `(√a - √b)²`, at most `(a - b)² / (a + b)`. At equal bits the
    keys carry 41 % of `W` and the values 59 %: 1.6 % of `W`, under 1 % of the KL.
  * `power_law_same_order`, `exact_side_keeps`: a cost `W ^ γ`, `0 ≤ γ ≤ 1`, is lowest where `W` is, and a variant that keeps
    the share `x` of `W` keeps at least the share `x` of the cost (measured: exact values removed 23 % of the KL, exact keys 18 %).
  Not proved: the power law (a fit; it fails below 0.75 of a slot and above 1.5 slots), and that the errors of the keys and of
  the values add up in `W` without cross terms. For the two blocks the sum fails: 272 bits moved from block 17 to block 11,
  the best move by the fit, changed the held KL by +2 %.

G12, a short read of the joint bank of G10 (refuted on the dump on 29.11, no run on the GPU). A block (a head in one pass) of
a joint bank reads `c U_bᵀ`, `U_b` its 128 rows of the orthogonal matrix of the bank, so an error `D` of the entry costs the
block `D P_b Dᵀ` with `P_b = U_bᵀ U_b`; the loading of component `j` on the block is `P_b j j`.
  * `sparse_read_split`, `sparse_read_optimal`: with uncorrelated components a skipped component costs its variance instead
    of its quantisation error, times its loading; among the read sets of one size the cheapest is a set of the largest terms.
  * `heads_per_component_bounds`: the loadings of a component on the heads sum to 1, so the sum of their squares lies between
    1 / (number of heads) and 1 (measured with 8 heads: 1 / 6.6 to 1 / 7.8, nearly even).
  * `localisation_le`, `localisation_eq_iff`, `skipped_cost_lower`: the share of a head in a group of components with equal
    bits has eigenvalues in [0, 1]; `∑ μ² / ∑ μ` is 1 exactly when the group splits into components of single heads (measured:
    0.15 to 0.69); the directions skipped in a group cost at least the least gain of the group times their share.
  Not proved: Ky Fan's maximum principle (the `N` directions that carry the most of a share are those of its largest
  eigenvalues), which turns the eigenvalues into a bound for every basis rotated inside the groups; that the components stay
  uncorrelated on new text (they are on the fit).
-/
import Proofs.KVBank

open Matrix Finset

namespace KVBank

variable {n m r T : Type*} [Fintype n] [Fintype m] [Fintype r] [Fintype T]

/-! ### G1: the value bank is judged by the attention-averaged values -/

omit [Fintype m] in
/-- The attention output read from the bank: `D E` applied to the attention-weighted sum of the stacked values. -/
theorem value_bank_output (a : T → ℝ) (E : Matrix r n ℝ) (D : Matrix m r ℝ) (x : T → n → ℝ) :
    ∑ j, a j • (D *ᵥ (E *ᵥ x j)) = D *ᵥ (E *ᵥ ∑ j, a j • x j) := by
  rw [value_read_map a D (fun j => E *ᵥ x j), value_read_map a E x]

omit [Fintype m] in
/-- Its error against the exact output `P (∑ a x)` (`P` picks the values of the pass out of the stack). -/
theorem value_bank_error (a : T → ℝ) (E : Matrix r n ℝ) (D : Matrix m r ℝ) (P : Matrix m n ℝ) (x : T → n → ℝ) :
    ∑ j, a j • (P *ᵥ x j - D *ᵥ (E *ᵥ x j)) = (P - D * E) *ᵥ ∑ j, a j • x j := by
  have h1 : ∑ j, a j • (P *ᵥ x j) = P *ᵥ ∑ j, a j • x j := value_read_map a P x
  simp only [smul_sub, Finset.sum_sub_distrib]
  rw [h1, value_bank_output, sub_mulVec, mulVec_mulVec]

omit [Fintype n] [Fintype m] [Fintype r] in
/-- Weighted second moment = square of the weighted mean + weighted spread around it (weights that sum to one). -/
theorem weighted_parallel_axis (a y : T → ℝ) (hsum : ∑ j, a j = 1) :
    ∑ j, a j * y j ^ 2 = (∑ j, a j * y j) ^ 2 + ∑ j, a j * (y j - ∑ i, a i * y i) ^ 2 := by
  have h : ∀ j, a j * (y j - ∑ i, a i * y i) ^ 2
      = a j * y j ^ 2 - 2 * (∑ i, a i * y i) * (a j * y j) + (∑ i, a i * y i) ^ 2 * a j := fun j => by ring
  simp only [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hsum]
  ring

omit [Fintype m] [Fintype r] in
/-- The same for vectors: the attention-weighted energy of the per-token errors `y j` is the energy of the error of the output
`∑ a y` plus the spread of the errors inside the row. -/
theorem attention_error_split (a : T → ℝ) (y : T → n → ℝ) (hsum : ∑ j, a j = 1) :
    ∑ j, a j * (y j ⬝ᵥ y j) = (∑ j, a j • y j) ⬝ᵥ (∑ j, a j • y j)
      + ∑ j, a j * ((y j - ∑ i, a i • y i) ⬝ᵥ (y j - ∑ i, a i • y i)) := by
  have hc : ∀ i : n, ∑ j, a j * (y j i) ^ 2
      = (∑ j, a j * y j i) ^ 2 + ∑ j, a j * (y j i - ∑ k, a k * y k i) ^ 2 :=
    fun i => weighted_parallel_axis a (fun j => y j i) hsum
  have e1 : ∑ j, a j * (y j ⬝ᵥ y j) = ∑ i : n, ∑ j, a j * (y j i) ^ 2 := by
    simp only [dotProduct, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have e2 : (∑ j, a j • y j) ⬝ᵥ (∑ j, a j • y j) = ∑ i : n, (∑ j, a j * y j i) ^ 2 := by
    simp only [dotProduct, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  have e3 : ∑ j, a j * ((y j - ∑ i, a i • y i) ⬝ᵥ (y j - ∑ i, a i • y i))
      = ∑ i : n, ∑ j, a j * (y j i - ∑ k, a k * y k i) ^ 2 := by
    simp only [dotProduct, Finset.mul_sum, Pi.sub_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [e1, e2, e3, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => hc i

/-! ### G2: the KL of an attention row as a function of the logit error -/

/-- KL of the attention row `a` and the row whose logits moved by `e` (see `attention_kl_exact`). -/
noncomputable def attKL (a e : T → ℝ) : ℝ := Real.log (∑ j, a j * Real.exp (e j)) - ∑ j, a j * e j

omit [Fintype n] [Fintype m] [Fintype r] in
/-- Jensen for the exponent: the row average of `exp e` is at least `exp` of the row average. -/
theorem exp_mean_le (a e : T → ℝ) (ha : ∀ j, 0 ≤ a j) (hsum : ∑ j, a j = 1) :
    Real.exp (∑ j, a j * e j) ≤ ∑ j, a j * Real.exp (e j) := by
  have h := convexOn_exp.map_sum_le (t := Finset.univ) (w := a) (p := e) (fun j _ => ha j) hsum (fun j _ => Set.mem_univ _)
  simpa [smul_eq_mul] using h

omit [Fintype n] [Fintype m] [Fintype r] in
theorem sum_exp_pos (a e : T → ℝ) (ha : ∀ j, 0 ≤ a j) (hsum : ∑ j, a j = 1) :
    0 < ∑ j, a j * Real.exp (e j) :=
  lt_of_lt_of_le (Real.exp_pos _) (exp_mean_le a e ha hsum)

omit [Fintype n] [Fintype m] [Fintype r] in
/-- A common shift of the logit errors is free: only their differences inside the row matter. -/
theorem attKL_shift (a e : T → ℝ) (c : ℝ) (ha : ∀ j, 0 ≤ a j) (hsum : ∑ j, a j = 1) :
    attKL a (fun j => e j + c) = attKL a e := by
  have hpos := sum_exp_pos a e ha hsum
  have h1 : ∑ j, a j * Real.exp (e j + c) = Real.exp c * ∑ j, a j * Real.exp (e j) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [Real.exp_add]; ring
  have h2 : ∑ j, a j * (e j + c) = ∑ j, a j * e j + c := by
    simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hsum, one_mul]
  simp only [attKL]
  rw [h1, h2, Real.log_mul (Real.exp_pos c).ne' hpos.ne', Real.log_exp]
  ring

omit [Fintype n] [Fintype m] [Fintype r] in
/-- The KL is not negative. -/
theorem attKL_nonneg (a e : T → ℝ) (ha : ∀ j, 0 ≤ a j) (hsum : ∑ j, a j = 1) : 0 ≤ attKL a e := by
  have h := Real.log_le_log (Real.exp_pos _) (exp_mean_le a e ha hsum)
  rw [Real.log_exp] at h
  simp only [attKL]
  linarith

omit [Fintype n] [Fintype m] [Fintype r] in
/-- Upper bound for errors of any size: the row average of `exp e - 1 - e` (half the second moment of `e` to the second order). -/
theorem attKL_le_phi (a e : T → ℝ) (ha : ∀ j, 0 ≤ a j) (hsum : ∑ j, a j = 1) :
    attKL a e ≤ ∑ j, a j * (Real.exp (e j) - 1 - e j) := by
  have hlog := Real.log_le_sub_one_of_pos (sum_exp_pos a e ha hsum)
  have hsplit : ∑ j, a j * (Real.exp (e j) - 1 - e j) = ∑ j, a j * Real.exp (e j) - 1 - ∑ j, a j * e j := by
    simp only [mul_sub, Finset.sum_sub_distrib, mul_one, hsum]
  simp only [attKL]
  rw [hsplit]
  linarith

omit [Fintype n] [Fintype m] [Fintype r] in
/-- G3. Positions of the set `W` are read exactly (`e = 0` there): only the attention outside `W` pays. -/
theorem attKL_le_phi_off [DecidableEq T] (a e : T → ℝ) (W : Finset T) (ha : ∀ j, 0 ≤ a j) (hsum : ∑ j, a j = 1)
    (hW : ∀ j ∈ W, e j = 0) :
    attKL a e ≤ ∑ j ∈ Wᶜ, a j * (Real.exp (e j) - 1 - e j) := by
  have h := attKL_le_phi a e ha hsum
  have hz : ∑ j ∈ W, a j * (Real.exp (e j) - 1 - e j) = 0 :=
    Finset.sum_eq_zero fun j hj => by rw [hW j hj]; simp
  have hs : ∑ j, a j * (Real.exp (e j) - 1 - e j)
      = ∑ j ∈ W, a j * (Real.exp (e j) - 1 - e j) + ∑ j ∈ Wᶜ, a j * (Real.exp (e j) - 1 - e j) :=
    (Finset.sum_add_sum_compl W _).symm
  rw [hs, hz, zero_add] at h
  exact h

/-- Log-sum-exp of a row of logits. -/
noncomputable def lse (s : T → ℝ) : ℝ := Real.log (∑ j, Real.exp (s j))

omit [Fintype n] [Fintype m] [Fintype r] in
theorem exp_lse [Nonempty T] (s : T → ℝ) : Real.exp (lse s) = ∑ j, Real.exp (s j) :=
  Real.exp_log (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty)

omit [Fintype n] [Fintype m] [Fintype r] in
/-- Log-sum-exp is convex. -/
theorem lse_convex [Nonempty T] (u w : T → ℝ) (θ : ℝ) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) :
    lse (fun j => θ * u j + (1 - θ) * w j) ≤ θ * lse u + (1 - θ) * lse w := by
  have h1' : 0 ≤ 1 - θ := sub_nonneg.2 h1
  have hpos : 0 < ∑ j, Real.exp (θ * u j + (1 - θ) * w j) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  -- every term, divided by `exp (θ lse u + (1 - θ) lse w)`, is below the mix of the two normalised rows
  have hterm : ∀ j, Real.exp (θ * u j + (1 - θ) * w j) * Real.exp (-(θ * lse u + (1 - θ) * lse w))
      ≤ θ * (Real.exp (u j) * Real.exp (-lse u)) + (1 - θ) * (Real.exp (w j) * Real.exp (-lse w)) := by
    intro j
    have hc := convexOn_exp.2 (Set.mem_univ (u j - lse u)) (Set.mem_univ (w j - lse w)) h0 h1' (by ring)
    simp only [smul_eq_mul] at hc
    have e1 : Real.exp (θ * u j + (1 - θ) * w j) * Real.exp (-(θ * lse u + (1 - θ) * lse w))
        = Real.exp (θ * (u j - lse u) + (1 - θ) * (w j - lse w)) := by
      rw [← Real.exp_add]; congr 1; ring
    have e2 : Real.exp (u j) * Real.exp (-lse u) = Real.exp (u j - lse u) := by
      rw [← Real.exp_add]; congr 1
    have e3 : Real.exp (w j) * Real.exp (-lse w) = Real.exp (w j - lse w) := by
      rw [← Real.exp_add]; congr 1
    rw [e1, e2, e3]
    exact hc
  have hu : ∑ j, Real.exp (u j) * Real.exp (-lse u) = 1 := by
    rw [← Finset.sum_mul, ← exp_lse u, ← Real.exp_add]; simp
  have hw : ∑ j, Real.exp (w j) * Real.exp (-lse w) = 1 := by
    rw [← Finset.sum_mul, ← exp_lse w, ← Real.exp_add]; simp
  have hsum : (∑ j, Real.exp (θ * u j + (1 - θ) * w j)) * Real.exp (-(θ * lse u + (1 - θ) * lse w)) ≤ 1 := by
    rw [Finset.sum_mul]
    calc ∑ j, Real.exp (θ * u j + (1 - θ) * w j) * Real.exp (-(θ * lse u + (1 - θ) * lse w))
        ≤ ∑ j, (θ * (Real.exp (u j) * Real.exp (-lse u)) + (1 - θ) * (Real.exp (w j) * Real.exp (-lse w))) :=
          Finset.sum_le_sum fun j _ => hterm j
      _ = θ * ∑ j, Real.exp (u j) * Real.exp (-lse u) + (1 - θ) * ∑ j, Real.exp (w j) * Real.exp (-lse w) := by
          rw [Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum]
      _ = 1 := by rw [hu, hw]; ring
  have hle : ∑ j, Real.exp (θ * u j + (1 - θ) * w j) ≤ Real.exp (θ * lse u + (1 - θ) * lse w) := by
    have hE : 0 < Real.exp (θ * lse u + (1 - θ) * lse w) := Real.exp_pos _
    have := mul_le_mul_of_nonneg_right hsum hE.le
    rwa [mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one, one_mul] at this
  have := Real.log_le_log hpos hle
  rwa [Real.log_exp] at this

/-- KL of the attention row of the logits `s` and the row of the logits `s + e`, written with log-sum-exp
(equal to the left side of `attention_kl_exact`). -/
noncomputable def rowKL (s e : T → ℝ) : ℝ := lse (fun j => s j + e j) - lse s - ∑ j, softmax s j * e j

omit [Fintype n] [Fintype m] [Fintype r] in
/-- The KL of an attention row is convex in the logit error. -/
theorem rowKL_convex [Nonempty T] (s e₁ e₂ : T → ℝ) (θ : ℝ) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) :
    rowKL s (fun j => θ * e₁ j + (1 - θ) * e₂ j) ≤ θ * rowKL s e₁ + (1 - θ) * rowKL s e₂ := by
  have hl := lse_convex (fun j => s j + e₁ j) (fun j => s j + e₂ j) θ h0 h1
  have harg : (fun j => s j + (θ * e₁ j + (1 - θ) * e₂ j)) = fun j => θ * (s j + e₁ j) + (1 - θ) * (s j + e₂ j) := by
    funext j; ring
  have hlin : ∑ j, softmax s j * (θ * e₁ j + (1 - θ) * e₂ j)
      = θ * ∑ j, softmax s j * e₁ j + (1 - θ) * ∑ j, softmax s j * e₂ j := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [rowKL]
  rw [harg, hlin]
  linarith

omit [Fintype m] in
/-- Hence it is convex in the read map `D` of the keys: the bank entries `z j` and the query `q` are fixed, the logit of the key
`j` read from the bank is `q ⬝ᵥ (D *ᵥ z j)` and `c j` is the exact one. The same holds in the bank entries with `D` fixed. -/
theorem rowKL_convex_read_map [Nonempty T] (s c : T → ℝ) (q : n → ℝ) (z : T → r → ℝ) (D₁ D₂ : Matrix n r ℝ)
    (θ : ℝ) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) :
    rowKL s (fun j => q ⬝ᵥ ((θ • D₁ + (1 - θ) • D₂) *ᵥ z j) - c j)
      ≤ θ * rowKL s (fun j => q ⬝ᵥ (D₁ *ᵥ z j) - c j) + (1 - θ) * rowKL s (fun j => q ⬝ᵥ (D₂ *ᵥ z j) - c j) := by
  have harg : (fun j => q ⬝ᵥ ((θ • D₁ + (1 - θ) • D₂) *ᵥ z j) - c j)
      = fun j => θ * (q ⬝ᵥ (D₁ *ᵥ z j) - c j) + (1 - θ) * (q ⬝ᵥ (D₂ *ᵥ z j) - c j) := by
    funext j
    rw [add_mulVec, smul_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    ring
  rw [harg]
  exact rowKL_convex s _ _ θ h0 h1

/-! ### G2, value-aware weights: how far a key error moves the attention output -/

omit [Fintype n] [Fintype m] [Fintype r] in
/-- One coordinate `v` of the values: the attention output along the error direction `e`, `t ↦ ∑ a v exp (t e) / ∑ a exp (t e)`,
has at `t = 0` the derivative `∑ a v e - (∑ a v) (∑ a e)`, the covariance of the logit error and the values under the row. -/
theorem attention_output_deriv (a v e : T → ℝ) (hsum : ∑ j, a j = 1) :
    HasDerivAt (fun t => (∑ j, a j * v j * Real.exp (t * e j)) / (∑ j, a j * Real.exp (t * e j)))
      (∑ j, a j * v j * e j - (∑ j, a j * v j) * (∑ j, a j * e j)) 0 := by
  have hg0 : ∑ j, a j * Real.exp (0 * e j) = 1 := by simp [hsum]
  have hnum := hasDerivAt_g (fun j => a j * v j) e 0
  have hden := hasDerivAt_g a e 0
  have h := hnum.div hden (by rw [hg0]; exact one_ne_zero)
  convert h using 1
  simp only [zero_mul, Real.exp_zero, mul_one, hsum]
  ring

omit [Fintype n] [Fintype m] [Fintype r] in
/-- That covariance in the centred form: only the part of the error that differs inside the row and only the part of the values
that differs inside the row take part. -/
theorem cov_center_free (a e v : T → ℝ) (hsum : ∑ j, a j = 1) :
    ∑ j, a j * v j * e j - (∑ j, a j * v j) * (∑ j, a j * e j)
      = ∑ j, a j * (e j - ∑ i, a i * e i) * (v j - ∑ i, a i * v i) := by
  have h : ∀ j, a j * (e j - ∑ i, a i * e i) * (v j - ∑ i, a i * v i)
      = a j * v j * e j - (∑ i, a i * v i) * (a j * e j) - (∑ i, a i * e i) * (a j * v j)
        + (∑ i, a i * e i) * (∑ i, a i * v i) * a j := fun j => by ring
  simp only [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hsum]
  ring

omit [Fintype n] [Fintype m] [Fintype r] in
/-- Cauchy-Schwarz with non-negative weights. -/
theorem weighted_cauchy_schwarz (a x y : T → ℝ) (ha : ∀ j, 0 ≤ a j) :
    (∑ j, a j * x j * y j) ^ 2 ≤ (∑ j, a j * x j ^ 2) * (∑ j, a j * y j ^ 2) := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => Real.sqrt (a j) * x j) (fun j => Real.sqrt (a j) * y j)
  have e1 : ∀ j, Real.sqrt (a j) * x j * (Real.sqrt (a j) * y j) = a j * x j * y j := fun j => by
    have := Real.mul_self_sqrt (ha j)
    calc Real.sqrt (a j) * x j * (Real.sqrt (a j) * y j) = (Real.sqrt (a j) * Real.sqrt (a j)) * x j * y j := by ring
      _ = a j * x j * y j := by rw [this]
  have e2 : ∀ (f : T → ℝ) (j : T), (Real.sqrt (a j) * f j) ^ 2 = a j * f j ^ 2 := fun f j => by
    rw [mul_pow, Real.sq_sqrt (ha j)]
  simpa [e1, e2] using h

omit [Fintype n] [Fintype m] [Fintype r] in
/-- The first-order move of the attention output is bounded by the variance of the logit error times the variance of the values,
both under the row. -/
theorem output_change_bound (a e v : T → ℝ) (ha : ∀ j, 0 ≤ a j) (hsum : ∑ j, a j = 1) :
    (∑ j, a j * v j * e j - (∑ j, a j * v j) * (∑ j, a j * e j)) ^ 2
      ≤ (∑ j, a j * (e j - ∑ i, a i * e i) ^ 2) * (∑ j, a j * (v j - ∑ i, a i * v i) ^ 2) := by
  rw [cov_center_free a e v hsum]
  exact weighted_cauchy_schwarz a (fun j => e j - ∑ i, a i * e i) (fun j => v j - ∑ i, a i * v i) ha

/-! ### G4: bits per component instead of a cut of the rank -/

omit [Fintype m] [Fintype T] in
/-- Parseval. With orthonormal directions (the columns of `U`) the squared error of the stack is the sum of the squared errors of
its components, whatever their joint distribution: the distortions of the components simply add up. -/
theorem orthonormal_error [DecidableEq r] (U : Matrix n r ℝ) (hU : Uᵀ * U = 1) (d : r → ℝ) :
    (U *ᵥ d) ⬝ᵥ (U *ᵥ d) = d ⬝ᵥ d := by
  rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, hU, one_mulVec]

omit [Fintype n] [Fintype m] [Fintype r] in
/-- High-resolution model: the component `j` of variance `s j` coded with `b j` bits keeps the distortion `s j * exp (-β * b j)`
(`β = 2 log 2` for a scalar quantiser). Under a budget `∑ b = B` no allocation goes below the number of components times the
geometric mean of the variances times `exp (-β B / n)`. -/
theorem bit_allocation_bound [Nonempty T] (s b : T → ℝ) (β B : ℝ) (hs : ∀ j, 0 < s j) (hB : ∑ j, b j = B) :
    (Fintype.card T : ℝ) * Real.exp ((∑ j, Real.log (s j)) / Fintype.card T - β * B / Fintype.card T)
      ≤ ∑ j, s j * Real.exp (-β * b j) := by
  have hn : (0 : ℝ) < Fintype.card T := by exact_mod_cast Fintype.card_pos
  have hw : ∑ _j : T, (1 : ℝ) / Fintype.card T = 1 := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp
  have h := exp_mean_le (fun _ : T => (1 : ℝ) / Fintype.card T) (fun j => Real.log (s j) - β * b j)
    (fun _ => by positivity) hw
  have e1 : ∑ j, (1 : ℝ) / Fintype.card T * (Real.log (s j) - β * b j)
      = (∑ j, Real.log (s j)) / Fintype.card T - β * B / Fintype.card T := by
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.mul_sum, hB]; ring
  have e2 : ∀ j, Real.exp (Real.log (s j) - β * b j) = s j * Real.exp (-β * b j) := fun j => by
    have e : Real.log (s j) - β * b j = Real.log (s j) + -β * b j := by ring
    rw [e, Real.exp_add, Real.exp_log (hs j)]
  simp only [e2] at h
  rw [e1, ← Finset.mul_sum] at h
  calc (Fintype.card T : ℝ) * Real.exp ((∑ j, Real.log (s j)) / Fintype.card T - β * B / Fintype.card T)
      ≤ (Fintype.card T : ℝ) * (1 / Fintype.card T * ∑ j, s j * Real.exp (-β * b j)) := mul_le_mul_of_nonneg_left h hn.le
    _ = ∑ j, s j * Real.exp (-β * b j) := by field_simp

omit [Fintype n] [Fintype m] [Fintype r] in
/-- The bound is reached by the allocation that makes the distortions of all components equal (reverse water-filling):
`b j = B / n + (log (s j) - mean log s) / β`. It spends exactly `B` bits. -/
theorem bit_allocation_attained [Nonempty T] (s : T → ℝ) (β B : ℝ) (hβ : β ≠ 0) (hs : ∀ j, 0 < s j) :
    (∑ j, (B / Fintype.card T + (Real.log (s j) - (∑ i, Real.log (s i)) / Fintype.card T) / β) = B) ∧
    ∀ j, s j * Real.exp (-β * (B / Fintype.card T + (Real.log (s j) - (∑ i, Real.log (s i)) / Fintype.card T) / β))
      = Real.exp ((∑ i, Real.log (s i)) / Fintype.card T - β * B / Fintype.card T) := by
  have hn : (Fintype.card T : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  constructor
  · simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← Finset.sum_div,
      Finset.sum_sub_distrib]
    field_simp
    ring
  · intro j
    have h : -β * (B / Fintype.card T + (Real.log (s j) - (∑ i, Real.log (s i)) / Fintype.card T) / β)
        = (∑ i, Real.log (s i)) / Fintype.card T - β * B / Fintype.card T - Real.log (s j) := by
      field_simp
      ring
    rw [h, Real.exp_sub, Real.exp_log (hs j)]
    have := (hs j).ne'
    field_simp

/-- Bits that were not given: if each of them would remove at most `τ`, the distortion stays above the line of slope `-τ`. -/
theorem support_line_up (f : ℕ → ℝ) (b : ℕ) (τ : ℝ) (hnext : ∀ k, b ≤ k → f k - f (k + 1) ≤ τ) (d : ℕ) :
    f b - τ * d ≤ f (b + d) := by
  induction d with
  | zero => simp
  | succ d ih =>
    have h1 := hnext (b + d) (Nat.le_add_right b d)
    have e : b + (d + 1) = b + d + 1 := by omega
    rw [e]
    push_cast
    linarith

/-- Bits that were given: if each of them removed at least `τ`, taking `d` of them back costs at least `τ d`. -/
theorem support_line_down (f : ℕ → ℝ) (τ : ℝ) (d : ℕ) :
    ∀ k, (∀ i, k ≤ i → i < k + d → τ ≤ f i - f (i + 1)) → f (k + d) + τ * d ≤ f k := by
  induction d with
  | zero => intro k _; simp
  | succ d ih =>
    intro k h
    have h0 := h k le_rfl (by omega)
    have h1 := ih (k + 1) (fun i hi1 hi2 => h i (by omega) (by omega))
    have e : k + 1 + d = k + (d + 1) := by omega
    rw [e] at h1
    push_cast
    linarith

/-- One component with distortion `f k` at `k` bits. If every bit given so far removed at least `τ` and no further bit would
remove more than `τ`, the line of slope `-τ` through the current point lies below the whole curve. -/
theorem support_line (f : ℕ → ℝ) (b : ℕ) (τ : ℝ)
    (hnext : ∀ k, b ≤ k → f k - f (k + 1) ≤ τ) (hlast : ∀ k, k < b → τ ≤ f k - f (k + 1)) (k : ℕ) :
    f b - τ * ((k : ℝ) - b) ≤ f k := by
  rcases le_total b k with h | h
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
    have h1 := support_line_up f b τ hnext d
    have e : τ * (((b + d : ℕ) : ℝ) - b) = τ * d := by push_cast; ring
    rw [e]
    exact h1
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
    have h1 := support_line_down f τ d k (fun i _ hi => hlast i hi)
    have e : τ * ((k : ℝ) - ((k + d : ℕ) : ℝ)) = -(τ * d) := by push_cast; ring
    rw [e]
    linarith

omit [Fintype n] [Fintype m] [Fintype r] in
/-- Certificate of the greedy allocation. `f j k`: distortion of the component `j` with `k` bits. If under the allocation `b`
every bit that was given removed at least `τ` and no further bit would remove more than `τ`, no allocation `b'` with the same
number of bits has a smaller total distortion. A cut of the rank (`q` bits for the first components, none for the rest) is one
such `b'`, so the allocation is never worse than the cut with the same memory. -/
theorem allocation_certificate (f : T → ℕ → ℝ) (b b' : T → ℕ) (τ : ℝ)
    (hnext : ∀ j k, b j ≤ k → f j k - f j (k + 1) ≤ τ) (hlast : ∀ j k, k < b j → τ ≤ f j k - f j (k + 1))
    (hsum : ∑ j, b' j = ∑ j, b j) :
    ∑ j, f j (b j) ≤ ∑ j, f j (b' j) := by
  have h : ∀ j, f j (b j) - τ * ((b' j : ℝ) - b j) ≤ f j (b' j) :=
    fun j => support_line (f j) (b j) τ (hnext j) (hlast j) (b' j)
  have hs : ∑ j, ((b' j : ℝ) - b j) = 0 := by
    have := congrArg (Nat.cast : ℕ → ℝ) hsum
    push_cast at this
    rw [Finset.sum_sub_distrib]
    linarith
  calc ∑ j, f j (b j) = ∑ j, (f j (b j) - τ * ((b' j : ℝ) - b j)) + τ * ∑ j, ((b' j : ℝ) - b j) := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = ∑ j, (f j (b j) - τ * ((b' j : ℝ) - b j)) := by rw [hs, mul_zero, add_zero]
    _ ≤ ∑ j, f j (b' j) := Finset.sum_le_sum fun j _ => h j

/-- For a convex distortion (each further bit removes less than the one before) the two conditions of the certificate are
conditions on the next bit and on the last bit only: this is where the greedy allocation stops. -/
theorem certificate_of_convex (f : ℕ → ℝ) (hc : ∀ k, f (k + 1) - f (k + 2) ≤ f k - f (k + 1)) (b : ℕ) (τ : ℝ)
    (hnext : f b - f (b + 1) ≤ τ) (hlast : b = 0 ∨ τ ≤ f (b - 1) - f b) :
    (∀ k, b ≤ k → f k - f (k + 1) ≤ τ) ∧ (∀ k, k < b → τ ≤ f k - f (k + 1)) := by
  have hanti : Antitone (fun k => f k - f (k + 1)) := antitone_nat_of_succ_le hc
  constructor
  · intro k hk
    have h2 : f k - f (k + 1) ≤ f b - f (b + 1) := hanti hk
    linarith
  · intro k hk
    rcases hlast with h0 | h1
    · omega
    · have hk' : k ≤ b - 1 := by omega
      have h2 : f (b - 1) - f (b - 1 + 1) ≤ f k - f (k + 1) := hanti hk'
      have e : b - 1 + 1 = b := by omega
      rw [e] at h2
      linarith

omit [Fintype m] [Fintype r] in
/-- Values: the energy of the error of the attention output is at most the attention-weighted energy of the errors of the tokens,
for any attention row. So the allocation that minimises the distortion of the tokens minimises an upper bound of it. -/
theorem output_error_le_token_error (a : T → ℝ) (y : T → n → ℝ) (ha : ∀ j, 0 ≤ a j) (hsum : ∑ j, a j = 1) :
    (∑ j, a j • y j) ⬝ᵥ (∑ j, a j • y j) ≤ ∑ j, a j * (y j ⬝ᵥ y j) := by
  rw [attention_error_split a y hsum]
  have h : 0 ≤ ∑ j, a j * ((y j - ∑ i, a i • y i) ⬝ᵥ (y j - ∑ i, a i • y i)) :=
    Finset.sum_nonneg fun j _ => mul_nonneg (ha j) (by
      unfold dotProduct
      exact Finset.sum_nonneg fun i _ => mul_self_nonneg _)
  linarith

omit [Fintype n] [Fintype m] [Fintype r] in
/-- Values, quantisation noise. `Ω` is a finite set of outcomes with weights `p`, `δ j ω` the noise of one coordinate of the token
`j`. If the noises of different tokens are uncorrelated, the noise of the attention output has the energy `∑ a j ² E δ j ²`: the
row `a` averages it down by `∑ a ²` (one over the effective number of tokens read), unlike an error shared by the tokens. -/
theorem noise_averages {Ω : Type*} [Fintype Ω] [DecidableEq T] (p : Ω → ℝ) (a : T → ℝ) (δ : T → Ω → ℝ)
    (hunc : ∀ j k, j ≠ k → ∑ ω, p ω * (δ j ω * δ k ω) = 0) :
    ∑ ω, p ω * (∑ j, a j * δ j ω) ^ 2 = ∑ j, a j ^ 2 * ∑ ω, p ω * (δ j ω) ^ 2 := by
  have h1 : ∀ ω, p ω * (∑ j, a j * δ j ω) ^ 2 = ∑ j, ∑ k, a j * a k * (p ω * (δ j ω * δ k ω)) := fun ω => by
    rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun k _ => by ring
  simp only [h1]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm]
  have h2 : ∀ k, ∑ ω, a j * a k * (p ω * (δ j ω * δ k ω)) = a j * a k * ∑ ω, p ω * (δ j ω * δ k ω) := fun k => by
    rw [Finset.mul_sum]
  simp only [h2]
  rw [Finset.sum_eq_single j (fun k _ hk => by rw [hunc j k (Ne.symm hk), mul_zero]) (fun h => absurd (Finset.mem_univ j) h)]
  rw [Finset.mul_sum, Finset.mul_sum]
  exact Finset.sum_congr rfl fun ω _ => by ring

/-! ### G5, G6: which tokens keep their exact slots -/

omit [Fintype n] [Fintype m] [Fintype r] in
/-- G5 / G6. The bound of `attKL_le_phi_off` is a sum of one term per token read from the bank, `w j = a j (exp (e j) - 1 - e j)`:
the attention the token receives times a convex cost of its logit error. Among the sets of a given size the best set of exactly
read tokens is a set of the largest terms: if every term of `E` is at least `θ` and every term outside is at most `θ`, no set `F`
of the same size leaves a smaller sum. A token that takes a tenth of the attention with a tenfold error outweighs a hundred
ordinary tokens, which is why the first tokens of the context (the attention sinks) are kept exact. -/
theorem exact_set_optimal [DecidableEq T] (w : T → ℝ) (E F : Finset T) (θ : ℝ)
    (hE : ∀ j ∈ E, θ ≤ w j) (hout : ∀ j, j ∉ E → w j ≤ θ) (hcard : F.card = E.card) :
    ∑ j ∈ Eᶜ, w j ≤ ∑ j ∈ Fᶜ, w j := by
  have hEc : ∑ j ∈ E, w j + ∑ j ∈ Eᶜ, w j = ∑ j, w j := Finset.sum_add_sum_compl E w
  have hFc : ∑ j ∈ F, w j + ∑ j ∈ Fᶜ, w j = ∑ j, w j := Finset.sum_add_sum_compl F w
  have hE' : ∑ j ∈ E ∩ F, w j + ∑ j ∈ E \ F, w j = ∑ j ∈ E, w j := Finset.sum_inter_add_sum_sdiff E F w
  have hF' : ∑ j ∈ F ∩ E, w j + ∑ j ∈ F \ E, w j = ∑ j ∈ F, w j := Finset.sum_inter_add_sum_sdiff F E w
  have hlow : ((E \ F).card : ℝ) * θ ≤ ∑ j ∈ E \ F, w j := by
    have h := Finset.card_nsmul_le_sum (E \ F) w θ (fun j hj => hE j (Finset.mem_sdiff.mp hj).1)
    simpa [nsmul_eq_mul] using h
  have hup : ∑ j ∈ F \ E, w j ≤ ((F \ E).card : ℝ) * θ := by
    have h := Finset.sum_le_card_nsmul (F \ E) w θ (fun j hj => hout j (Finset.mem_sdiff.mp hj).2)
    simpa [nsmul_eq_mul] using h
  have hc : ((F \ E).card : ℝ) = ((E \ F).card : ℝ) := by
    exact_mod_cast Finset.card_sdiff_comm hcard
  rw [Finset.inter_comm F E] at hF'
  rw [hc] at hup
  linarith

/-! ### The floor: any lossy history moves the selection of the experts -/

/-- A top-k selection (the experts of one token at one visit) with the margin `γ` between the selected set `S` and the rest does
not change while every score moves by less than `γ / 2`. With the selection fixed the model answers a small error of the history
smoothly (quadratically in the measurement); the selection is the only discontinuity. -/
theorem topk_stable {ι : Type*} (s t : ι → ℝ) (S : Set ι) (γ : ℝ)
    (hmargin : ∀ i ∈ S, ∀ j, j ∉ S → s j + γ ≤ s i) (hsmall : ∀ i, |t i - s i| < γ / 2) :
    ∀ i ∈ S, ∀ j, j ∉ S → t j < t i := by
  intro i hi j hj
  have h1 := abs_lt.mp (hsmall i)
  have h2 := abs_lt.mp (hsmall j)
  have h3 := hmargin i hi j hj
  linarith

/-- The converse form: a changed selection needs a score that moved by at least half the margin. -/
theorem flip_needs_half_margin {ι : Type*} (s t : ι → ℝ) (S : Set ι) (γ : ℝ)
    (hmargin : ∀ i ∈ S, ∀ j, j ∉ S → s j + γ ≤ s i) (i j : ι) (hi : i ∈ S) (hj : j ∉ S) (hflip : t i ≤ t j) :
    ∃ l, γ / 2 ≤ |t l - s l| := by
  by_contra h
  push Not at h
  exact absurd (topk_stable s t S γ hmargin h i hi j hj) (not_lt.mpr hflip)

/-- Counting form. Tokens (and visits) `tok`, each with its scores, its selection and its margin; every score moves by less than
`ε`. The tokens whose selection changed are among those with a margin below `2 ε`: the number of first flips is at most the
number of small margins. The measured margins are small (half of them below 0.01), hence the low threshold of the avalanche. -/
theorem flips_le_small_margins {N ι : Type*} (tok flipped : Finset N) (s t : N → ι → ℝ) (S : N → Set ι) (γ : N → ℝ) (ε : ℝ)
    (hmargin : ∀ k ∈ tok, ∀ i ∈ S k, ∀ j, j ∉ S k → s k j + γ k ≤ s k i)
    (hsmall : ∀ k ∈ tok, ∀ i, |t k i - s k i| < ε)
    (hsub : flipped ⊆ tok)
    (hflip : ∀ k ∈ flipped, ∃ i ∈ S k, ∃ j, j ∉ S k ∧ t k i ≤ t k j) :
    flipped.card ≤ (tok.filter (fun k => γ k < 2 * ε)).card := by
  apply Finset.card_le_card
  intro k hk
  rw [Finset.mem_filter]
  refine ⟨hsub hk, ?_⟩
  by_contra hγ
  push Not at hγ
  obtain ⟨i, hi, j, hj, hle⟩ := hflip k hk
  have hst := topk_stable (s k) (t k) (S k) (γ k) (hmargin k (hsub hk))
    (fun l => lt_of_lt_of_le (hsmall k (hsub hk) l) (by linarith)) i hi j hj
  exact absurd hst (not_lt.mpr hle)

/-! ### G7: the passes weighted by what their error costs -/

omit [Fintype m] [Fintype r] [Fintype T] in
/-- G7. In the bank of the stack whose pass is multiplied by `√w`, the squared error of that part of the stack is `w` times the
squared error of the pass read back (divided by `√w`). So the principal directions and the bits of the weighted stack minimise
the weighted sum of the errors of the passes (`orthonormal_error`, `allocation_certificate` apply to it unchanged). -/
theorem weighted_stack_error (w : ℝ) (hw : 0 < w) (x y : n → ℝ) :
    (Real.sqrt w • x - y) ⬝ᵥ (Real.sqrt w • x - y)
      = w * ((x - (Real.sqrt w)⁻¹ • y) ⬝ᵥ (x - (Real.sqrt w)⁻¹ • y)) := by
  obtain ⟨s, hs, rfl⟩ : ∃ s : ℝ, 0 < s ∧ w = s * s :=
    ⟨Real.sqrt w, Real.sqrt_pos.mpr hw, (Real.mul_self_sqrt hw.le).symm⟩
  rw [Real.sqrt_mul_self hs.le]
  unfold dotProduct
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  field_simp

/-- A response that saturates (concave in the energy of the error, not negative at zero) is subadditive: a given total error
costs the least in one place and the most when it is spread. (Which place is the cheapest is a measurement: for the changes of
the selections it is the last pass, for the output with the experts held it is the first, see G9.) -/
theorem concave_subadditive (g : ℝ → ℝ) (hg : ConcaveOn ℝ (Set.Ici 0) g) (h0 : 0 ≤ g 0) (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    g (a + b) ≤ g a + g b := by
  rcases eq_or_lt_of_le (add_nonneg ha hb) with h | h
  · have ha0 : a = 0 := by linarith
    have hb0 : b = 0 := by linarith
    rw [ha0, hb0, add_zero]
    linarith
  · have hx : a + b ∈ Set.Ici (0 : ℝ) := Set.mem_Ici.mpr h.le
    have hy : (0 : ℝ) ∈ Set.Ici (0 : ℝ) := Set.mem_Ici.mpr le_rfl
    have ht0 : 0 ≤ a / (a + b) := div_nonneg ha h.le
    have ht1 : 0 ≤ 1 - a / (a + b) := by
      rw [sub_nonneg, div_le_one h]
      linarith
    have h1 := hg.2 hx hy ht0 ht1 (by ring)
    have h2 := hg.2 hx hy ht1 ht0 (by ring)
    have e1 : a / (a + b) * (a + b) = a := by field_simp
    have e2 : (1 - a / (a + b)) * (a + b) = b := by field_simp; ring
    simp only [smul_eq_mul, mul_zero, add_zero] at h1 h2
    rw [e1] at h1
    rw [e2] at h2
    linarith [show a / (a + b) * g (a + b) + (1 - a / (a + b)) * g (a + b) = g (a + b) by ring,
              show (1 - a / (a + b)) * g 0 + a / (a + b) * g 0 = g 0 by ring]

/-! ### G8: the metric of the bank from the routers -/

/-- The gap of a selection is the score of its last selected expert minus the best one left out. If a left-out expert `j`
overtakes a selected `i`, the gap of that pair moved by at least its size: a selection changes only when a gap closes. -/
theorem flip_needs_gap_shift {ι : Type*} (s t : ι → ℝ) (i j : ι) (γ : ℝ) (hgap : s j + γ ≤ s i) (hflip : t i ≤ t j) :
    γ ≤ (s i - s j) - (t i - t j) := by
  linarith

/-- `J` is the Jacobian of the gaps (rows: every later token and visit) with respect to a stored vector. To the first order a
stored error `e` moves the gaps by `J e`, and the sum of the squares of these moves is the energy of `e` in the metric `Jᵀ J`. -/
theorem gap_energy_quadratic {R C : Type*} [Fintype R] [Fintype C] (J : Matrix R C ℝ) (e : C → ℝ) :
    (J *ᵥ e) ⬝ᵥ (J *ᵥ e) = e ⬝ᵥ ((Jᵀ * J) *ᵥ e) := by
  have h := dotProduct_mulVec e Jᵀ (J *ᵥ e)
  rw [vecMul_transpose] at h
  rw [← mulVec_mulVec, h]

/-- Chebyshev count: of the gaps `d k` at most `(∑ d²) / τ²` moved by `τ` or more. -/
theorem card_large_le_energy {κ : Type*} (s : Finset κ) (d : κ → ℝ) (τ : ℝ) (hτ : 0 < τ) :
    ((s.filter (fun k => τ ≤ |d k|)).card : ℝ) * τ ^ 2 ≤ ∑ k ∈ s, d k ^ 2 := by
  calc ((s.filter (fun k => τ ≤ |d k|)).card : ℝ) * τ ^ 2
      = ∑ _k ∈ s.filter (fun k => τ ≤ |d k|), τ ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ ∑ k ∈ s.filter (fun k => τ ≤ |d k|), d k ^ 2 := by
        refine Finset.sum_le_sum fun k hk => ?_
        have hk' := (Finset.mem_filter.mp hk).2
        have h1 : |d k| ^ 2 = d k ^ 2 := sq_abs (d k)
        nlinarith [mul_nonneg (sub_nonneg.mpr hk') (add_pos_of_nonneg_of_pos (abs_nonneg (d k)) hτ).le]
    _ ≤ ∑ k ∈ s, d k ^ 2 :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) (fun k _ _ => sq_nonneg (d k))

/-- G8. Tokens and visits `tok`, the gap `γ k` of each selection and its move `d k`; a changed selection closed its gap
(`flip_needs_gap_shift`). Then the selections with a gap of at least `τ` that changed number at most the energy of the moves
over `τ²`. With `gap_energy_quadratic` the energy is the stored error measured in the metric `Jᵀ J`: a bank that is small in
this metric changes few selections, whatever its size in the metric of the queries. -/
theorem flips_le_gap_energy {κ : Type*} (tok flipped : Finset κ) (γ d : κ → ℝ) (τ : ℝ) (hτ : 0 < τ)
    (hsub : flipped ⊆ tok) (hmove : ∀ k ∈ flipped, γ k ≤ |d k|) :
    ((flipped.filter (fun k => τ ≤ γ k)).card : ℝ) * τ ^ 2 ≤ ∑ k ∈ tok, d k ^ 2 := by
  have hsub' : flipped.filter (fun k => τ ≤ γ k) ⊆ tok.filter (fun k => τ ≤ |d k|) := by
    intro k hk
    rw [Finset.mem_filter] at hk ⊢
    exact ⟨hsub hk.1, hk.2.trans (hmove k hk.1)⟩
  have hc : ((flipped.filter (fun k => τ ≤ γ k)).card : ℝ) ≤ ((tok.filter (fun k => τ ≤ |d k|)).card : ℝ) := by
    exact_mod_cast Finset.card_le_card hsub'
  calc ((flipped.filter (fun k => τ ≤ γ k)).card : ℝ) * τ ^ 2
      ≤ ((tok.filter (fun k => τ ≤ |d k|)).card : ℝ) * τ ^ 2 := mul_le_mul_of_nonneg_right hc (sq_nonneg τ)
    _ ≤ ∑ k ∈ tok, d k ^ 2 := card_large_le_energy tok d τ hτ

/-- How `sens` estimates the metric. Probes `u ω` with weights `p ω` whose second moments are the identity (independent random
signs are such probes): the mean over the probes of the product of two probed sums is the sum of the products. With `a`, `b`
two columns of the Jacobian, the second moment of the gradient of the probed sum of the gaps is the entry of `Jᵀ J`: one
backward run per probe instead of one per gap. -/
theorem probe_cross_moment {Ω ι : Type*} [Fintype Ω] [Fintype ι] [DecidableEq ι] (p : Ω → ℝ) (u : Ω → ι → ℝ)
    (h : ∀ i j, ∑ ω, p ω * (u ω i * u ω j) = if i = j then 1 else 0) (a b : ι → ℝ) :
    ∑ ω, p ω * ((∑ i, u ω i * a i) * (∑ j, u ω j * b j)) = ∑ i, a i * b i := by
  calc ∑ ω, p ω * ((∑ i, u ω i * a i) * (∑ j, u ω j * b j))
      = ∑ ω, ∑ i, ∑ j, (a i * b j) * (p ω * (u ω i * u ω j)) := by
        refine Finset.sum_congr rfl fun ω _ => ?_
        rw [Finset.sum_mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
    _ = ∑ i, ∑ j, (a i * b j) * ∑ ω, p ω * (u ω i * u ω j) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.mul_sum]
    _ = ∑ i, a i * b i := by
        refine Finset.sum_congr rfl fun i _ => ?_
        simp [h]

/-! ### G9: the two parts of the cost: the output with the experts held, and the changed selections -/

omit [Fintype n] [Fintype m] [Fintype r] in
/-- `p` is the output distribution, `δ` a move of the logits. The log-probability of the sampled token `y` moves by
`δ y - ∑ p δ` to the first order (the score of the softmax along `δ`); its mean over `y` is zero. -/
theorem score_mean_zero (p δ : T → ℝ) (hsum : ∑ y, p y = 1) :
    ∑ y, p y * (δ y - ∑ i, p i * δ i) = 0 := by
  have h : ∀ y, p y * (δ y - ∑ i, p i * δ i) = p y * δ y - (∑ i, p i * δ i) * p y := fun y => by ring
  simp only [h, Finset.sum_sub_distrib, ← Finset.mul_sum, hsum]
  ring

omit [Fintype n] [Fintype m] [Fintype r] in
/-- Its second moment is the variance of `δ` under `p`: the Fisher metric of the output in logit coordinates, and twice the KL
of a small move. -/
theorem score_second_moment (p δ : T → ℝ) (hsum : ∑ y, p y = 1) :
    ∑ y, p y * (δ y - ∑ i, p i * δ i) ^ 2 = ∑ y, p y * δ y ^ 2 - (∑ i, p i * δ i) ^ 2 := by
  have h := weighted_parallel_axis p δ hsum
  linarith

/-- Tokens sampled independently at two positions (`p`, `q`) with the scores `s`, `t`: the mean of the squared sum of the scores
is the sum of the two second moments; the cross term vanishes as soon as one of the scores has mean zero
(`score_mean_zero`). So the squared gradient of the log-probability of one sampled token per position has the sum over the
positions of the Fisher metrics as its mean: `sens --what out`. -/
theorem independent_scores_add {A B : Type*} [Fintype A] [Fintype B] (p s : A → ℝ) (q t : B → ℝ)
    (hp : ∑ a, p a = 1) (hq : ∑ b, q b = 1) (ht : ∑ b, q b * t b = 0) :
    ∑ a, ∑ b, p a * q b * (s a + t b) ^ 2 = ∑ a, p a * s a ^ 2 + ∑ b, q b * t b ^ 2 := by
  have h : ∀ a b, p a * q b * (s a + t b) ^ 2
      = (p a * s a ^ 2) * q b + 2 * (p a * s a) * (q b * t b) + p a * (q b * t b ^ 2) := fun a b => by ring
  have h1 : ∀ a, ∑ b, p a * q b * (s a + t b) ^ 2 = p a * s a ^ 2 + p a * ∑ b, q b * t b ^ 2 := fun a => by
    simp only [h, Finset.sum_add_distrib, ← Finset.mul_sum, hq, ht]
    ring
  simp only [h1, Finset.sum_add_distrib, ← Finset.sum_mul, hp]
  ring

omit [Fintype n] [Fintype m] [Fintype r] in
/-- The KL of a softmax row `a` whose logits moved by `e`, for moves within one of any centre `c`: at most the second moment of
the move around `c` (to the second order it is half the variance, `score_second_moment`). With `a` the output distribution
this is the direct part of the cost: it is controlled by a quadratic form of the logit error. -/
theorem attKL_le_sq (a e : T → ℝ) (c : ℝ) (ha : ∀ j, 0 ≤ a j) (hsum : ∑ j, a j = 1) (hsmall : ∀ j, |e j - c| ≤ 1) :
    attKL a e ≤ ∑ j, a j * (e j - c) ^ 2 := by
  have hs : attKL a (fun j => e j - c) = attKL a e := by
    simpa [sub_eq_add_neg] using attKL_shift a e (-c) ha hsum
  have hphi := attKL_le_phi a (fun j => e j - c) ha hsum
  rw [hs] at hphi
  refine hphi.trans (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (ha j))
  exact (abs_le.mp (Real.abs_exp_sub_one_sub_id_le (hsmall j))).2

/-- `D` is the cost with the experts held, `g E` the cost of the changed selections at the gap energy `E`. If `g` lies below
its tangent of slope `s` at the working point `E₀`, a code that lowers the linearised cost `D + s E` lowers the cost itself. -/
theorem tangent_step (g : ℝ → ℝ) (s E₀ D₀ E₁ D₁ : ℝ) (htan : ∀ E, 0 ≤ E → g E ≤ g E₀ + s * (E - E₀)) (hE₁ : 0 ≤ E₁)
    (hstep : D₁ + s * E₁ ≤ D₀ + s * E₀) : D₁ + g E₁ ≤ D₀ + g E₀ := by
  have h := htan E₁ hE₁
  have h2 : s * (E₁ - E₀) = s * E₁ - s * E₀ := by ring
  linarith

/-- The measured law `a E ^ α` with `0 ≤ α ≤ 1` lies below its tangent at every `E₀ > 0`; the slope is `α` times the cost at
`E₀` over `E₀` (Bernoulli's inequality). -/
theorem rpow_tangent (a α E₀ E : ℝ) (ha : 0 ≤ a) (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hE₀ : 0 < E₀) (hE : 0 ≤ E) :
    a * E ^ α ≤ a * E₀ ^ α + α * (a * E₀ ^ α) / E₀ * (E - E₀) := by
  have hne : E₀ ≠ 0 := hE₀.ne'
  have hs : -1 ≤ E / E₀ - 1 := by
    have := div_nonneg hE hE₀.le
    linarith
  have hb := rpow_one_add_le_one_add_mul_self hs hα0 hα1
  have h1 : 1 + (E / E₀ - 1) = E / E₀ := by ring
  rw [h1, Real.div_rpow hE hE₀.le] at hb
  have hpos : 0 < E₀ ^ α := Real.rpow_pos_of_pos hE₀ α
  have h2 : E ^ α ≤ (1 + α * (E / E₀ - 1)) * E₀ ^ α := (div_le_iff₀ hpos).mp hb
  have h3 : a * ((1 + α * (E / E₀ - 1)) * E₀ ^ α) = a * E₀ ^ α + α * (a * E₀ ^ α) / E₀ * (E - E₀) := by
    field_simp
  calc a * E ^ α ≤ a * ((1 + α * (E / E₀ - 1)) * E₀ ^ α) := mul_le_mul_of_nonneg_left h2 ha
    _ = a * E₀ ^ α + α * (a * E₀ ^ α) / E₀ * (E - E₀) := h3

/-- G9. The step of the fit for the measured law: among codes with the direct cost `D` and the gap energy `E`, one with the
lower `D + s E`, `s = α (a E₀ ^ α) / E₀`, has the lower total `D + a E ^ α`. In matrices: the bank is fitted in the metric
`(1 / 2) M_out + s M_gaps`, not in either of the two alone. -/
theorem rpow_tangent_step (a α E₀ D₀ E₁ D₁ : ℝ) (ha : 0 ≤ a) (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hE₀ : 0 < E₀) (hE₁ : 0 ≤ E₁)
    (hstep : D₁ + α * (a * E₀ ^ α) / E₀ * E₁ ≤ D₀ + α * (a * E₀ ^ α) / E₀ * E₀) :
    D₁ + a * E₁ ^ α ≤ D₀ + a * E₀ ^ α :=
  tangent_step (fun E => a * E ^ α) (α * (a * E₀ ^ α) / E₀) E₀ D₀ E₁ D₁
    (fun E hE => rpow_tangent a α E₀ E ha hα0 hα1 hE₀ hE) hE₁ hstep

/-! ### G4, G10: the principal directions are the best orthonormal basis for the bit allocation -/

/-- `lam` are the variances along the principal directions, `p i k` the squared coordinates of direction `i` of another
orthonormal basis in the principal ones (rows and columns sum to one). The variances of that basis are mixtures of `lam`, and
their product is at least the product of `lam` (weighted AM-GM in every row; Hadamard's inequality in these coordinates). -/
theorem mixed_variances_prod {ι κ : Type*} [Fintype ι] [Fintype κ] (p : ι → κ → ℝ) (lam : κ → ℝ)
    (hp : ∀ i k, 0 ≤ p i k) (hrow : ∀ i, ∑ k, p i k = 1) (hcol : ∀ k, ∑ i, p i k = 1) (hlam : ∀ k, 0 < lam k) :
    ∏ k, lam k ≤ ∏ i, ∑ k, p i k * lam k := by
  have h1 : ∀ i, ∏ k, lam k ^ p i k ≤ ∑ k, p i k * lam k := fun i =>
    Real.geom_mean_le_arith_mean_weighted Finset.univ (p i) lam (fun k _ => hp i k) (hrow i) (fun k _ => (hlam k).le)
  have h2 : ∏ i, ∏ k, lam k ^ p i k = ∏ k, lam k := by
    rw [Finset.prod_comm]
    refine Finset.prod_congr rfl fun k _ => ?_
    rw [← Real.rpow_sum_of_pos (hlam k), hcol k, Real.rpow_one]
  calc ∏ k, lam k = ∏ i, ∏ k, lam k ^ p i k := h2.symm
    _ ≤ ∏ i, ∑ k, p i k * lam k :=
        Finset.prod_le_prod₀ (fun i _ => Finset.prod_nonneg fun k _ => Real.rpow_nonneg (hlam k).le _) (fun i _ => h1 i)

/-- The mixed variances are positive. -/
lemma mixed_variances_pos {ι κ : Type*} [Fintype κ] (p : ι → κ → ℝ) (lam : κ → ℝ)
    (hp : ∀ i k, 0 ≤ p i k) (hrow : ∀ i, ∑ k, p i k = 1) (hlam : ∀ k, 0 < lam k) (i : ι) : 0 < ∑ k, p i k * lam k :=
  lt_of_lt_of_le (Finset.prod_pos fun k _ => Real.rpow_pos_of_pos (hlam k) _)
    (Real.geom_mean_le_arith_mean_weighted Finset.univ (p i) lam (fun k _ => hp i k) (hrow i) (fun k _ => (hlam k).le))

/-- The same in the form `bit_allocation_bound` uses: the sum of the logarithms of the variances is smallest in the principal
directions. -/
theorem mixed_variances_log {ι κ : Type*} [Fintype ι] [Fintype κ] (p : ι → κ → ℝ) (lam : κ → ℝ)
    (hp : ∀ i k, 0 ≤ p i k) (hrow : ∀ i, ∑ k, p i k = 1) (hcol : ∀ k, ∑ i, p i k = 1) (hlam : ∀ k, 0 < lam k) :
    ∑ k, Real.log (lam k) ≤ ∑ i, Real.log (∑ k, p i k * lam k) := by
  have hprod := mixed_variances_prod p lam hp hrow hcol hlam
  have hpos : 0 < ∏ k, lam k := Finset.prod_pos fun k _ => hlam k
  have h := Real.log_le_log hpos hprod
  have e1 : Real.log (∏ k, lam k) = ∑ k, Real.log (lam k) := by
    apply Real.log_prod
    intro k _
    exact (hlam k).ne'
  have e2 : Real.log (∏ i, ∑ k, p i k * lam k) = ∑ i, Real.log (∑ k, p i k * lam k) := by
    apply Real.log_prod
    intro i _
    exact (mixed_variances_pos p lam hp hrow hlam i).ne'
  rwa [e1, e2] at h

/-- A covariance with the principal variances `lam` and the orthogonal matrix `V` of its principal directions, seen in the
coordinates of another orthonormal basis: the variance of coordinate `i` is the mixture of `lam` with the weights `V i k ^ 2`. -/
theorem rotated_diag {κ : Type*} [Fintype κ] [DecidableEq κ] (V : Matrix κ κ ℝ) (lam : κ → ℝ) (i : κ) :
    (V * Matrix.diagonal lam * V.transpose) i i = ∑ k, V i k ^ 2 * lam k := by
  rw [Matrix.mul_apply]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Matrix.mul_diagonal, Matrix.transpose_apply]
  ring

/-- Hadamard's inequality in the form the transform code needs: among all orthonormal bases the principal directions have the
smallest product of the variances of the components. The directions of every pass on its own (`sep`), of every head on its own
(the bank of today against one bank for all heads of a layer, G10) and no transform at all (`raw`) are other orthonormal bases
of the same space, so by `bit_allocation_bound` none of them reaches a lower distortion with the same bits. -/
theorem principal_basis_least_product {κ : Type*} [Fintype κ] [DecidableEq κ] (V : Matrix κ κ ℝ) (lam : κ → ℝ)
    (hrow : V * V.transpose = 1) (hcol : V.transpose * V = 1) (hlam : ∀ k, 0 < lam k) :
    ∏ k, lam k ≤ ∏ i, (V * Matrix.diagonal lam * V.transpose) i i := by
  have hr : ∀ i, ∑ k, V i k ^ 2 = 1 := fun i => by
    have h := congrFun (congrFun hrow i) i
    rw [Matrix.mul_apply] at h
    simpa [Matrix.transpose_apply, sq] using h
  have hc : ∀ k, ∑ i, V i k ^ 2 = 1 := fun k => by
    have h := congrFun (congrFun hcol k) k
    rw [Matrix.mul_apply] at h
    simpa [Matrix.transpose_apply, sq] using h
  simp only [rotated_diag]
  exact mixed_variances_prod (fun i k => V i k ^ 2) lam (fun i k => sq_nonneg _) hr hc hlam

/-- The bound of `bit_allocation_bound` (the distortion no allocation of `B` bits goes below, reached by
`bit_allocation_attained`) is lowest in the principal directions, at every budget. -/
theorem principal_basis_bound_le {κ : Type*} [Fintype κ] [DecidableEq κ] (V : Matrix κ κ ℝ) (lam : κ → ℝ) (β B : ℝ)
    (hrow : V * V.transpose = 1) (hcol : V.transpose * V = 1) (hlam : ∀ k, 0 < lam k) :
    (Fintype.card κ : ℝ) * Real.exp ((∑ k, Real.log (lam k)) / Fintype.card κ - β * B / Fintype.card κ)
      ≤ (Fintype.card κ : ℝ) * Real.exp ((∑ i, Real.log ((V * Matrix.diagonal lam * V.transpose) i i)) / Fintype.card κ
          - β * B / Fintype.card κ) := by
  have hr : ∀ i, ∑ k, V i k ^ 2 = 1 := fun i => by
    have h := congrFun (congrFun hrow i) i
    rw [Matrix.mul_apply] at h
    simpa [Matrix.transpose_apply, sq] using h
  have hc : ∀ k, ∑ i, V i k ^ 2 = 1 := fun k => by
    have h := congrFun (congrFun hcol k) k
    rw [Matrix.mul_apply] at h
    simpa [Matrix.transpose_apply, sq] using h
  have hlog := mixed_variances_log (fun i k => V i k ^ 2) lam (fun i k => sq_nonneg _) hr hc hlam
  simp only [rotated_diag]
  refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (Nat.cast_nonneg _)
  exact sub_le_sub_right (div_le_div_of_nonneg_right hlog (Nat.cast_nonneg _)) _

/-- A general entry of the rotated covariance. With `d k` the distortion that the quantiser leaves in component `k` of a
transform code, `V * diagonal d * Vᵀ` is the covariance of the error in the stored coordinates (the errors of the components
uncorrelated). -/
theorem rotated_entry {κ : Type*} [Fintype κ] [DecidableEq κ] (V : Matrix κ κ ℝ) (d : κ → ℝ) (i j : κ) :
    (V * Matrix.diagonal d * V.transpose) i j = ∑ k, V i k * V j k * d k := by
  rw [Matrix.mul_apply]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Matrix.mul_diagonal, Matrix.transpose_apply]
  ring

/-- G10, the errors of different heads. A transform code in an orthonormal basis that leaves the same distortion `D` in every
component leaves a white error: `D` on the diagonal of its covariance and zero elsewhere. The errors of two heads of a joint
bank are then uncorrelated, although every component of the code spans all heads. -/
theorem equal_distortion_white {κ : Type*} [Fintype κ] [DecidableEq κ] (V : Matrix κ κ ℝ) (D : ℝ)
    (hrow : V * V.transpose = 1) (i j : κ) :
    (V * Matrix.diagonal (fun _ : κ => D) * V.transpose) i j = if i = j then D else 0 := by
  rw [rotated_entry]
  have h := congrFun (congrFun hrow i) j
  rw [Matrix.mul_apply] at h
  simp only [Matrix.transpose_apply] at h
  rw [← Finset.sum_mul, h, Matrix.one_apply]
  split_ifs <;> simp

/-- When the distortions of the components differ, the covariance of the errors of two stored coordinates is at most half the
spread of the distortions. (Components without bits keep their whole variance, below the distortion of the others, so for a
real allocation the spread is not small: how much the errors of the heads add up in the output is a measurement.) -/
theorem error_covariance_le_half_spread {κ : Type*} [Fintype κ] [DecidableEq κ] (V : Matrix κ κ ℝ) (d : κ → ℝ) (lo hi : ℝ)
    (hrow : V * V.transpose = 1) (hd : ∀ k, lo ≤ d k ∧ d k ≤ hi) (i j : κ) (hij : i ≠ j) :
    |(V * Matrix.diagonal d * V.transpose) i j| ≤ (hi - lo) / 2 := by
  have hr : ∀ i, ∑ k, V i k ^ 2 = 1 := fun i => by
    have h := congrFun (congrFun hrow i) i
    rw [Matrix.mul_apply] at h
    simpa [Matrix.transpose_apply, sq] using h
  have horth : ∑ k, V i k * V j k = 0 := by
    have h := congrFun (congrFun hrow i) j
    rw [Matrix.mul_apply] at h
    simpa [Matrix.transpose_apply, Matrix.one_apply, hij] using h
  have e : ∑ k, V i k * V j k * d k = ∑ k, V i k * V j k * (d k - (hi + lo) / 2) := by
    have h1 : ∑ k, V i k * V j k * (d k - (hi + lo) / 2)
        = ∑ k, V i k * V j k * d k - (hi + lo) / 2 * ∑ k, V i k * V j k := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      ring
    rw [h1, horth, mul_zero, sub_zero]
  rw [rotated_entry, e]
  calc |∑ k, V i k * V j k * (d k - (hi + lo) / 2)|
      ≤ ∑ k, |V i k * V j k * (d k - (hi + lo) / 2)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k, (V i k ^ 2 + V j k ^ 2) / 2 * ((hi - lo) / 2) := by
        refine Finset.sum_le_sum fun k _ => ?_
        rw [abs_mul]
        have h1 : |V i k * V j k| ≤ (V i k ^ 2 + V j k ^ 2) / 2 := by
          rw [abs_le]
          constructor <;> nlinarith [sq_nonneg (V i k - V j k), sq_nonneg (V i k + V j k)]
        have h2 : |d k - (hi + lo) / 2| ≤ (hi - lo) / 2 := by
          rw [abs_le]
          exact ⟨by linarith [(hd k).1], by linarith [(hd k).2]⟩
        exact mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
    _ = (hi - lo) / 2 := by
        rw [← Finset.sum_mul, ← Finset.sum_div, Finset.sum_add_distrib, hr i, hr j]
        ring

/-! ### Checked on the dump and rejected: the quantisation error of a token carried over to the next one -/

/-- Error diffusion along the tokens: the stored error of token `j` is `m j - p j`, where `m j` is what the quantiser leaves
after the carried error is added and `p j = m (j - 1)` is the carried one (`p 0 = 0`). A reader with the weights `a` over `n`
history tokens then sees the weights replaced by their differences, plus a boundary term that is zero when the reader's own
token is exact (`a n = 0`). -/
theorem diffusion_by_parts (a m p : ℕ → ℝ) (hp0 : p 0 = 0) (hp : ∀ j, p (j + 1) = m j) (n : ℕ) :
    ∑ j ∈ Finset.range n, a j * (m j - p j) = ∑ j ∈ Finset.range n, (a j - a (j + 1)) * m j + a n * p n := by
  induction n with
  | zero => simp [hp0]
  | succ k ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, ih, hp k]
    ring

/-- The energy of the differences of the weights: uncorrelated errors `m j` of one variance reach the reader with this energy
instead of `∑ a²` (`noise_averages`). -/
theorem diffusion_energy (a : ℕ → ℝ) (n : ℕ) :
    ∑ j ∈ Finset.range n, (a j - a (j + 1)) ^ 2
      = ∑ j ∈ Finset.range n, a j ^ 2 + ∑ j ∈ Finset.range n, a (j + 1) ^ 2 - 2 * ∑ j ∈ Finset.range n, a j * a (j + 1) := by
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- So the diffusion lowers the error of a reader exactly when the products of neighbouring weights exceed half the energy of
the weights: the attention has to be smooth along the history. Measured on the dump (4 train sequences, 6 loop slots): the
energy of the differences is 1.39 to 1.57 times the energy of the weights, so the diffusion would raise the error. -/
theorem diffusion_helps_iff (a : ℕ → ℝ) (n : ℕ) :
    ∑ j ∈ Finset.range n, (a j - a (j + 1)) ^ 2 < ∑ j ∈ Finset.range n, a j ^ 2
      ↔ ∑ j ∈ Finset.range n, a (j + 1) ^ 2 < 2 * ∑ j ∈ Finset.range n, a j * a (j + 1) := by
  rw [diffusion_energy]
  constructor <;> intro h <;> linarith

/-! ### G11: moving bits between the keys and the values (closed by the held measurements, no run of its own) -/

/-- Two sources of error whose energies fall by the same factor per bit: moving bits from the second to the first multiplies
the first energy by `t < 1` and divides the second by `t`. No move brings the sum below twice the geometric mean. -/
theorem resplit_lower_bound (a b t : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (ht : 0 < t) :
    2 * Real.sqrt (a * b) ≤ a * t + b / t := by
  have h1 : 0 ≤ a * t := mul_nonneg ha ht.le
  have h2 : 0 ≤ b / t := div_nonneg hb ht.le
  have h3 : a * b = a * t * (b / t) := by
    field_simp
  rw [h3, Real.sqrt_mul h1]
  nlinarith [sq_nonneg (Real.sqrt (a * t) - Real.sqrt (b / t)), Real.sq_sqrt h1, Real.sq_sqrt h2]

/-- The move that makes the two terms equal reaches the bound: with `a = s²` and `b = r²` it is `t = r / s`. -/
theorem resplit_attained (s r : ℝ) (hs : 0 < s) (hr : 0 < r) :
    s ^ 2 * (r / s) + r ^ 2 / (r / s) = 2 * (s * r) := by
  field_simp
  ring

/-- What the best move removes from the even split: the squared difference of the roots of the two energies. -/
theorem resplit_gain (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    a + b - 2 * Real.sqrt (a * b) = (Real.sqrt a - Real.sqrt b) ^ 2 := by
  rw [Real.sqrt_mul ha]
  have h1 := Real.sq_sqrt ha
  have h2 := Real.sq_sqrt hb
  linear_combination (-1 : ℝ) * h1 + (-1 : ℝ) * h2

theorem resplit_gain_le_aux (s r : ℝ) (hs : 0 ≤ s) (hr : 0 ≤ r) :
    (s - r) ^ 2 * (s ^ 2 + r ^ 2) ≤ (s ^ 2 - r ^ 2) ^ 2 := by
  nlinarith [mul_nonneg (mul_nonneg hs hr) (sq_nonneg (s - r))]

/-- It is at most the squared difference of the two energies over their sum: sources that are nearly equal leave nothing to
gain from another split. -/
theorem resplit_gain_le (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : 0 < a + b) :
    a + b - 2 * Real.sqrt (a * b) ≤ (a - b) ^ 2 / (a + b) := by
  rw [resplit_gain a b ha hb, le_div_iff₀ hab]
  have h := resplit_gain_le_aux (Real.sqrt a) (Real.sqrt b) (Real.sqrt_nonneg a) (Real.sqrt_nonneg b)
  rwa [Real.sq_sqrt ha, Real.sq_sqrt hb] at h

/-- A cost that is an increasing power of the weighted error is lowest where the weighted error is: the split that is best
for `W` is best for `W ^ γ`. -/
theorem power_law_same_order (u v γ : ℝ) (hu : 0 ≤ u) (huv : u ≤ v) (hγ : 0 ≤ γ) : u ^ γ ≤ v ^ γ :=
  Real.rpow_le_rpow hu huv hγ

/-- With an exponent of at most one, a variant that keeps the share `x` of the weighted error keeps at least the share `x` of
the cost: an exact side removes less of the cost than it carries of the error. -/
theorem exact_side_keeps (x γ : ℝ) (hx0 : 0 < x) (hx1 : x ≤ 1) (hγ1 : γ ≤ 1) : x ≤ x ^ γ := by
  have h := Real.rpow_le_rpow_of_exponent_ge hx0 hx1 hγ1
  rwa [Real.rpow_one] at h

/-! ### G12: a head reads a part of the joint bank (refuted on the dump) -/

omit [Fintype n] [Fintype m] [Fintype r] in
/-- G12. A block (a head in one pass) reads the set `S` of the components of a joint bank and skips the rest. With uncorrelated
components (`independent_scores_add`) a read component `j` costs the block its quantisation error `d j`, a skipped one its whole
variance `lam j`, both times the loading `w j` of the component on the block. The cost is the cost of the full read plus
`(lam j - d j) w j` for every skipped component. -/
theorem sparse_read_split [DecidableEq T] (lam d w : T → ℝ) (S : Finset T) :
    ∑ j ∈ S, d j * w j + ∑ j ∈ Sᶜ, lam j * w j = ∑ j, d j * w j + ∑ j ∈ Sᶜ, (lam j - d j) * w j := by
  have h := Finset.sum_add_sum_compl S (fun j => d j * w j)
  have h2 : ∑ j ∈ Sᶜ, (lam j - d j) * w j = ∑ j ∈ Sᶜ, lam j * w j - ∑ j ∈ Sᶜ, d j * w j := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  linarith

omit [Fintype n] [Fintype m] [Fintype r] in
/-- G12. Among the read sets of one size the cheapest is a set of the components with the largest `(lam j - d j) w j`
(`exact_set_optimal` with the components in place of the tokens), so the cost measured for these sets bounds every set. -/
theorem sparse_read_optimal [DecidableEq T] (lam d w : T → ℝ) (S F : Finset T) (θ : ℝ)
    (hS : ∀ j ∈ S, θ ≤ (lam j - d j) * w j) (hout : ∀ j, j ∉ S → (lam j - d j) * w j ≤ θ) (hcard : F.card = S.card) :
    ∑ j ∈ S, d j * w j + ∑ j ∈ Sᶜ, lam j * w j ≤ ∑ j ∈ F, d j * w j + ∑ j ∈ Fᶜ, lam j * w j := by
  rw [sparse_read_split lam d w S, sparse_read_split lam d w F]
  have h : ∑ j ∈ Sᶜ, (lam j - d j) * w j ≤ ∑ j ∈ Fᶜ, (lam j - d j) * w j :=
    exact_set_optimal (fun j => (lam j - d j) * w j) S F θ hS hout hcard
  linarith

/-- G12. The loadings of one component on the heads are non-negative and sum to 1 (a unit vector split into the rows of the
heads). The sum of their squares lies between 1 / (number of heads), all heads share the component evenly, and 1, the component
belongs to one head; its inverse is the effective number of heads of the component. -/
theorem heads_per_component_bounds {H : Type*} [Fintype H] [Nonempty H] (w : H → ℝ) (h0 : ∀ g, 0 ≤ w g) (h1 : ∑ g, w g = 1) :
    1 / (Fintype.card H : ℝ) ≤ ∑ g, w g ^ 2 ∧ ∑ g, w g ^ 2 ≤ 1 := by
  constructor
  · have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := w)
    rw [h1, one_pow, Finset.card_univ] at h
    have hc : (0 : ℝ) < Fintype.card H := by exact_mod_cast Fintype.card_pos
    rw [div_le_iff₀ hc, mul_comm]
    exact h
  · have hle : ∀ g, w g ≤ 1 := fun g => by
      rw [← h1]
      exact Finset.single_le_sum (fun i _ => h0 i) (Finset.mem_univ g)
    calc ∑ g, w g ^ 2 ≤ ∑ g, w g := Finset.sum_le_sum fun g _ => by nlinarith [h0 g, hle g]
      _ = 1 := h1

omit [Fintype n] [Fintype m] [Fintype r] in
/-- G12. The share of a head in a group of components (the rows of the head, restricted to the group) has eigenvalues `μ k`
between 0 and 1, because the shares of the heads sum to the identity. The sum of the squares is at most the sum: the
localisation index `∑ μ² / ∑ μ` is at most 1. Both sums do not change when the basis is rotated inside the group. -/
theorem localisation_le (μ : T → ℝ) (h0 : ∀ k, 0 ≤ μ k) (h1 : ∀ k, μ k ≤ 1) : ∑ k, μ k ^ 2 ≤ ∑ k, μ k :=
  Finset.sum_le_sum fun k _ => by nlinarith [h0 k, h1 k]

omit [Fintype n] [Fintype m] [Fintype r] in
/-- G12. The index is 1 exactly when every eigenvalue is 0 or 1: the group then has a basis in which every component belongs
to this head or does not touch it, and the head reads only its own components at no cost. -/
theorem localisation_eq_iff (μ : T → ℝ) (h0 : ∀ k, 0 ≤ μ k) (h1 : ∀ k, μ k ≤ 1) :
    ∑ k, μ k ^ 2 = ∑ k, μ k ↔ ∀ k, μ k = 0 ∨ μ k = 1 := by
  constructor
  · intro h k
    have hk : ∀ j ∈ (Finset.univ : Finset T), μ j ^ 2 ≤ μ j := fun j _ => by nlinarith [h0 j, h1 j]
    have h2 := (Finset.sum_eq_sum_iff_of_le hk).mp h k (Finset.mem_univ k)
    have h3 : μ k * (μ k - 1) = 0 := by nlinarith
    rcases mul_eq_zero.mp h3 with h4 | h4
    · exact Or.inl h4
    · exact Or.inr (by linarith)
  · intro h
    refine Finset.sum_congr rfl fun k _ => ?_
    rcases h k with h4 | h4 <;> rw [h4] <;> norm_num

omit [Fintype n] [Fintype m] [Fintype r] [Fintype T] in
/-- G12. Directions skipped in a group whose gains `g k = lam k - d k` are at least `g0`: the skipped cost is at least `g0` times
the skipped share. With `μ` the eigenvalues of the share of a head this bounds, from below, the cost of a read of `N` directions
in every basis rotated inside the groups (given that the best directions are those of the largest eigenvalues). -/
theorem skipped_cost_lower (g μ : T → ℝ) (S : Finset T) (g0 : ℝ) (hg : ∀ k, g0 ≤ g k) (hμ : ∀ k, 0 ≤ μ k) :
    g0 * ∑ k ∈ S, μ k ≤ ∑ k ∈ S, g k * μ k := by
  rw [Finset.mul_sum]
  exact Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (hg k) (hμ k)

end KVBank

#print axioms KVBank.value_bank_output
#print axioms KVBank.value_bank_error
#print axioms KVBank.weighted_parallel_axis
#print axioms KVBank.attention_error_split
#print axioms KVBank.attKL_shift
#print axioms KVBank.attKL_nonneg
#print axioms KVBank.attKL_le_phi
#print axioms KVBank.attKL_le_phi_off
#print axioms KVBank.lse_convex
#print axioms KVBank.rowKL_convex
#print axioms KVBank.rowKL_convex_read_map
#print axioms KVBank.attention_output_deriv
#print axioms KVBank.cov_center_free
#print axioms KVBank.weighted_cauchy_schwarz
#print axioms KVBank.output_change_bound
#print axioms KVBank.orthonormal_error
#print axioms KVBank.bit_allocation_bound
#print axioms KVBank.bit_allocation_attained
#print axioms KVBank.support_line
#print axioms KVBank.allocation_certificate
#print axioms KVBank.certificate_of_convex
#print axioms KVBank.output_error_le_token_error
#print axioms KVBank.noise_averages
#print axioms KVBank.exact_set_optimal
#print axioms KVBank.topk_stable
#print axioms KVBank.flip_needs_half_margin
#print axioms KVBank.flips_le_small_margins
#print axioms KVBank.weighted_stack_error
#print axioms KVBank.concave_subadditive
#print axioms KVBank.flip_needs_gap_shift
#print axioms KVBank.gap_energy_quadratic
#print axioms KVBank.card_large_le_energy
#print axioms KVBank.flips_le_gap_energy
#print axioms KVBank.probe_cross_moment
#print axioms KVBank.score_mean_zero
#print axioms KVBank.score_second_moment
#print axioms KVBank.independent_scores_add
#print axioms KVBank.attKL_le_sq
#print axioms KVBank.tangent_step
#print axioms KVBank.rpow_tangent
#print axioms KVBank.rpow_tangent_step
#print axioms KVBank.diffusion_by_parts
#print axioms KVBank.diffusion_energy
#print axioms KVBank.diffusion_helps_iff
#print axioms KVBank.mixed_variances_prod
#print axioms KVBank.mixed_variances_log
#print axioms KVBank.rotated_diag
#print axioms KVBank.principal_basis_least_product
#print axioms KVBank.principal_basis_bound_le
#print axioms KVBank.rotated_entry
#print axioms KVBank.equal_distortion_white
#print axioms KVBank.error_covariance_le_half_spread
#print axioms KVBank.resplit_lower_bound
#print axioms KVBank.resplit_attained
#print axioms KVBank.resplit_gain
#print axioms KVBank.resplit_gain_le
#print axioms KVBank.power_law_same_order
#print axioms KVBank.exact_side_keeps
#print axioms KVBank.sparse_read_split
#print axioms KVBank.sparse_read_optimal
#print axioms KVBank.heads_per_component_bounds
#print axioms KVBank.localisation_le
#print axioms KVBank.localisation_eq_iff
#print axioms KVBank.skipped_cost_lower
