import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Data.Real.Basic
import NoemaJEPA.FSQ

/-!
# Straight-Through Estimator (STE) & Quantization Error Bounds for FSQ

Formalization of the analytical STE surrogate gradient and quantization error
for `FSQSlotQuantizer` (`noema_jepa/models/quantizer.py`):

1. **Differential Calculus of `fsqBound`**:
   - `hasDerivAt_tanh`: `HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x`
   - `hasDerivAt_fsqBound`: exact derivative `fsqSTEDeriv` of `fsqBound`
2. **Non-Vanishing & Boundedness (No Dead Neurons, No Gradient Explosion)**:
   - `fsqSTEDeriv_pos`: `0 < fsqSTEDeriv L ε shift z` for `2 ≤ L`, `0 < ε < 1`
   - `fsqSTEDeriv_le_halfL`: `fsqSTEDeriv L ε shift z ≤ fsqHalfL L ε`
   - `fsqSTEDeriv_max_at_neg_shift`: peak gradient at `z = -shift`
3. **Rounding & Normalized Quantization Error**:
   - `fsq_round_error_le_half`: `|x - (round x : ℝ)| ≤ 1 / 2`
   - `fsq_normalized_quant_error_le`: `|x / half_w - (round x : ℝ) / half_w| ≤ 1 / (2 * half_w)`
-/

namespace NoemaJEPA.STE

open NoemaJEPA.FSQ

/-- Analytical STE surrogate derivative of `fsqBound L ε z shift` with respect to `z`. -/
noncomputable def fsqSTEDeriv (L : ℕ) (ε shift z : ℝ) : ℝ :=
  fsqHalfL L ε * (1 - Real.tanh (z + shift) ^ 2)

/-- Derivative of `Real.tanh` at `x` is `1 - Real.tanh x ^ 2`. -/
theorem hasDerivAt_tanh (x : ℝ) :
    HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
  have hcosh_ne : Real.cosh x ≠ 0 := (Real.cosh_pos x).ne'
  have hdiv : HasDerivAt (fun t : ℝ => Real.sinh t / Real.cosh t)
      ((Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x) / Real.cosh x ^ 2) x :=
    (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) hcosh_ne
  have h_eq : (fun t : ℝ => Real.sinh t / Real.cosh t) = Real.tanh := by
    ext t
    exact (Real.tanh_eq_sinh_div_cosh t).symm
  rw [h_eq] at hdiv
  have h_deriv_eq : (Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x) / Real.cosh x ^ 2 =
      1 - Real.tanh x ^ 2 := by
    rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hcosh_ne)]
    ring
  rwa [h_deriv_eq] at hdiv

/-- The analytical derivative of `t ↦ fsqBound L ε t shift` at `z` is `fsqSTEDeriv L ε shift z`. -/
theorem hasDerivAt_fsqBound (L : ℕ) (ε shift z : ℝ) :
    HasDerivAt (fun t : ℝ => fsqBound L ε t shift) (fsqSTEDeriv L ε shift z) z := by
  unfold fsqBound fsqSTEDeriv
  have h_arg : HasDerivAt (fun t : ℝ => t + shift) 1 z := (hasDerivAt_id z).add_const shift
  have h_tanh := (hasDerivAt_tanh (z + shift)).comp z h_arg
  rw [mul_one] at h_tanh
  simpa [mul_comm] using (h_tanh.mul_const (fsqHalfL L ε)).sub_const (fsqOffset L)

/-- No dead neurons: the STE surrogate gradient is strictly positive everywhere. -/
theorem fsqSTEDeriv_pos (L : ℕ) (hL : 2 ≤ L) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < 1)
    (shift z : ℝ) :
    0 < fsqSTEDeriv L ε shift z := by
  have hL_ge : (2 : ℝ) ≤ (L : ℝ) := by exact_mod_cast hL
  have hL1 : 0 < (L : ℝ) - 1 := by linarith
  have h1mε : 0 < 1 - ε := by linarith
  have h_half : 0 < fsqHalfL L ε := by
    unfold fsqHalfL
    positivity
  have htanh_lt : Real.tanh (z + shift) ^ 2 < 1 := by
    have h1 := tanh_abs_lt_one (z + shift)
    have hsq : Real.tanh (z + shift) ^ 2 = |Real.tanh (z + shift)| ^ 2 := (sq_abs _).symm
    rw [hsq]
    nlinarith [abs_nonneg (Real.tanh (z + shift))]
  unfold fsqSTEDeriv
  exact mul_pos h_half (sub_pos.mpr htanh_lt)

/-- No gradient explosion: the STE surrogate gradient is globally bounded above by `fsqHalfL L ε`. -/
theorem fsqSTEDeriv_le_halfL (L : ℕ) (hL : 2 ≤ L) {ε : ℝ} (_hε0 : 0 < ε) (hε1 : ε < 1)
    (shift z : ℝ) :
    fsqSTEDeriv L ε shift z ≤ fsqHalfL L ε := by
  have hL_ge : (2 : ℝ) ≤ (L : ℝ) := by exact_mod_cast hL
  have h_half : 0 ≤ fsqHalfL L ε := by
    unfold fsqHalfL
    have hL1 : 0 ≤ (L : ℝ) - 1 := by linarith
    have h1mε : 0 ≤ 1 - ε := by linarith
    positivity
  unfold fsqSTEDeriv
  calc
    fsqHalfL L ε * (1 - Real.tanh (z + shift) ^ 2)
      ≤ fsqHalfL L ε * 1 := by
          exact mul_le_mul_of_nonneg_left (sub_le_self 1 (sq_nonneg _)) h_half
    _ = fsqHalfL L ε := mul_one _

/-- Peak STE gradient occurs at `z = -shift`, where `tanh(0) = 0`. -/
theorem fsqSTEDeriv_max_at_neg_shift (L : ℕ) (ε shift : ℝ) :
    fsqSTEDeriv L ε shift (-shift) = fsqHalfL L ε := by
  unfold fsqSTEDeriv
  simp [Real.tanh_zero]

/-- Standard nearest-integer rounding error is at most `1 / 2`. -/
theorem fsq_round_error_le_half (x : ℝ) :
    |x - (round x : ℝ)| ≤ 1 / 2 :=
  abs_sub_round x

/-- Normalized quantization error is bounded by `1 / (2 * half_w)` for `half_w > 0`. -/
theorem fsq_normalized_quant_error_le (x half_w : ℝ) (hw : 0 < half_w) :
    |x / half_w - (round x : ℝ) / half_w| ≤ 1 / (2 * half_w) := by
  rw [← sub_div, abs_div, abs_of_pos hw]
  calc
    |x - (round x : ℝ)| / half_w
      ≤ (1 / 2) / half_w := div_le_div_of_nonneg_right (fsq_round_error_le_half x) hw.le
    _ = 1 / (2 * half_w) := by ring

end NoemaJEPA.STE
