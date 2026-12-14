import Mathlib

/-!
# VQ4_15: the statements behind the export of the 3.75-bit student

What is proved here (the rest of the export is measured, not proved):
* `pack_unpack`       : 8 indices of 15 bits packed into one 120-bit little-endian block are read back exactly;
* `block_lt`          : the packed block fits 120 bits (15 bytes);
* `scale_fold`        : a table stored as integers at any scale `c` with the factor folded into the row scale gives the same
                        weight as the runtime convention `value / 32`;
* `round_error`       : rounding `c * x` to the nearest integer moves the weight by at most `1 / (2 c)`;
* `clip_exact_inside` : the clip to [-127, 127] changes nothing when `|c * x| ≤ 127`;
* `no_clip_scale`     : with `c = 127 / M`, `M` the largest table magnitude, nothing is clipped.

Not proved: that a small error of the weights gives a small KL of the model (measured: it does not follow the weight error).
-/

namespace VQ15

/-- the block of 8 indices, index `j` in bits `15 j .. 15 j + 14` -/
def pack (a : Fin 8 → ℕ) : ℕ :=
  a 0 + 2 ^ 15 * a 1 + 2 ^ 30 * a 2 + 2 ^ 45 * a 3 + 2 ^ 60 * a 4 + 2 ^ 75 * a 5 + 2 ^ 90 * a 6 + 2 ^ 105 * a 7

/-- index `j` read back from the block -/
def unpack (b : ℕ) (j : Fin 8) : ℕ := b / 2 ^ (15 * j.val) % 2 ^ 15

theorem pack_unpack (a : Fin 8 → ℕ) (h : ∀ j, a j < 2 ^ 15) (j : Fin 8) : unpack (pack a) j = a j := by
  have h0 := h 0; have h1 := h 1; have h2 := h 2; have h3 := h 3
  have h4 := h 4; have h5 := h 5; have h6 := h 6; have h7 := h 7
  unfold unpack pack
  fin_cases j <;> norm_num at * <;> omega

theorem block_lt (a : Fin 8 → ℕ) (h : ∀ j, a j < 2 ^ 15) : pack a < 2 ^ 120 := by
  have h0 := h 0; have h1 := h 1; have h2 := h 2; have h3 := h 3
  have h4 := h 4; have h5 := h 5; have h6 := h 6; have h7 := h 7
  unfold pack
  norm_num at *
  omega

/-- weight = row scale × table value. Stored integer `t` at table scale `c`; the runtime computes `s' * (t / 32)`.
With `s' = s * 32 / c` this is `s * (t / c)`: the table scale is free, no change of the kernels. -/
theorem scale_fold (s c t : ℝ) (hc : c ≠ 0) : (s * 32 / c) * (t / 32) = s * (t / c) := by
  field_simp

theorem round_error (c x : ℝ) (hc : 0 < c) : |(round (c * x) : ℝ) / c - x| ≤ 1 / (2 * c) := by
  have h := abs_sub_round (c * x)
  have e : (round (c * x) : ℝ) / c - x = ((round (c * x) : ℝ) - c * x) / c := by field_simp
  rw [e, abs_div, abs_of_pos hc, abs_sub_comm, div_le_div_iff₀ hc (by positivity)]
  nlinarith [h]

theorem clip_exact_inside (z : ℤ) (h : |z| ≤ 127) : max (-127) (min 127 z) = z := by
  have := abs_le.mp h
  omega

/-- the scale without a clip: every table value `x` with `|x| ≤ M` rounds inside [-127, 127] at `c = 127 / M` -/
theorem no_clip_scale (M x : ℝ) (hM : 0 < M) (hx : |x| ≤ M) : |round (127 / M * x)| ≤ 127 := by
  have hb : |127 / M * x| ≤ 127 := by
    rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 127 / M)]
    calc 127 / M * |x| ≤ 127 / M * M := by gcongr
      _ = 127 := by field_simp
  have hb' := abs_le.mp hb
  have hr := abs_le.mp (abs_sub_round (127 / M * x))
  have h1 : (round (127 / M * x) : ℝ) < 128 := by linarith [hr.1, hb'.2]
  have h2 : (-128 : ℝ) < (round (127 / M * x) : ℝ) := by linarith [hr.2, hb'.1]
  have h1' : round (127 / M * x) < 128 := by exact_mod_cast h1
  have h2' : -128 < round (127 / M * x) := by exact_mod_cast h2
  rw [abs_le]
  constructor <;> omega

/-! ## Reading an index through a short window (what the kernels do)

`B` is the 15-byte block as a number. The kernels never touch all 120 bits: CUDA reads three bytes starting at byte
`b = min (15 j / 8) 12`, the CPU reads two overlapping 8-byte windows (bytes 0..7 and 7..14). Both give the index of `unpack`. -/

/-- CUDA `ggml_cuda_vq_index15`: a 24-bit window at byte `min (15 j / 8) 12`, shifted by `15 j - 8 b` -/
def window3 (B : ℕ) (j : Fin 8) : ℕ :=
  let b := min (15 * j.val / 8) 12
  (B / 2 ^ (8 * b) % 2 ^ 24) / 2 ^ (15 * j.val - 8 * b) % 2 ^ 15

theorem window3_eq (B : ℕ) (j : Fin 8) : window3 B j = unpack B j := by
  unfold window3 unpack
  fin_cases j <;> norm_num <;> omega

/-- CPU: indices 0-3 from the 64-bit window at byte 0, indices 4-7 from the 64-bit window at byte 7 (bit 56), shift `15 j - 56` -/
def window8 (B : ℕ) (j : Fin 8) : ℕ :=
  if j.val < 4 then (B % 2 ^ 64) / 2 ^ (15 * j.val) % 2 ^ 15
  else (B / 2 ^ 56 % 2 ^ 64) / 2 ^ (15 * j.val - 56) % 2 ^ 15

theorem window8_eq (B : ℕ) (j : Fin 8) : window8 B j = unpack B j := by
  unfold window8 unpack
  fin_cases j <;> norm_num <;> omega

/-- a faster CUDA variant: one unaligned 32-bit load at byte `15 j / 8` (no `min`, no per-byte assembly). For `j = 7` the load
covers bytes 13..16, i.e. two bytes past the block: `X` stands for whatever lies there, and the index does not depend on it. -/
theorem window4_eq (B X : ℕ) (hB : B < 2 ^ 120) (j : Fin 8) :
    ((B + 2 ^ 120 * X) / 2 ^ (8 * (15 * j.val / 8)) % 2 ^ 32) / 2 ^ (15 * j.val % 8) % 2 ^ 15 = unpack B j := by
  unfold unpack
  fin_cases j <;> norm_num at * <;> omega

end VQ15

#print axioms VQ15.pack_unpack
#print axioms VQ15.block_lt
#print axioms VQ15.scale_fold
#print axioms VQ15.round_error
#print axioms VQ15.clip_exact_inside
#print axioms VQ15.no_clip_scale
#print axioms VQ15.window3_eq
#print axioms VQ15.window8_eq
#print axioms VQ15.window4_eq
