import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Data.Real.Basic

/-!
# LayerNorm Invariance & Anti-Variance-Shrinkage

Formalization of `LayerNorm` used across `SlotAttention`, `ZeroInitResidualFiLM`,
and the VICReg projector (`vicreg_use_layernorm=True`):

1. **Moments & Normalization** (`layerMean`, `layerVar`, `layerNorm`)
2. **Shift & Scale Invariances**:
   - `layerVar_nonneg`, `layerMean_shift`, `layerVar_shift`
   - `layerNorm_shift_invariant`: invariance under additive per-slot shifts
   - `layerNorm_scale_invariant_eps_zero`: invariance under positive scaling (`ε = 0`)
3. **Output Moment Characterization**:
   - `layerNorm_mean_zero`: exact zero mean
   - `layerNorm_var_eq`: exact variance `var / (var + ε)`
   - `layerNorm_var_lt_one`: strictly bounded below 1 for `ε > 0`
   - `layerNorm_var_one_of_eps_zero`: exact unit variance for `ε = 0, var > 0`
4. **Batch-Independent Energy (Anti-Variance-Shrinkage)**:
   - `layerNorm_batch_independent_energy`: `∑ d, (layerNorm (X b) 0 d) ^ 2 = D`,
     independent of batch size `B` and cross-batch variance
-/

namespace NoemaJEPA.LayerNorm

open scoped BigOperators

section Definitions

variable {D : ℕ}

/-- Feature-wise mean across `D` channels of a single slot/sample. -/
noncomputable def layerMean (x : Fin D → ℝ) : ℝ :=
  (∑ d : Fin D, x d) / D

/-- Feature-wise variance across `D` channels of a single slot/sample. -/
noncomputable def layerVar (x : Fin D → ℝ) : ℝ :=
  (∑ d : Fin D, (x d - layerMean x) ^ 2) / D

/-- Layer Normalization with numerical stability constant `ε`. -/
noncomputable def layerNorm (x : Fin D → ℝ) (ε : ℝ) : Fin D → ℝ :=
  fun d => (x d - layerMean x) / Real.sqrt (layerVar x + ε)

end Definitions

section Properties

variable {D : ℕ} [NeZero D]

private lemma d_pos : (0 : ℝ) < D := Nat.cast_pos.mpr (NeZero.pos D)

theorem layerVar_nonneg (x : Fin D → ℝ) : 0 ≤ layerVar x := by
  unfold layerVar
  exact div_nonneg (Finset.sum_nonneg fun d _ => sq_nonneg _) d_pos.le

theorem layerMean_shift (x : Fin D → ℝ) (c : ℝ) :
    layerMean (fun d => x d + c) = layerMean x + c := by
  unfold layerMean
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_fin, nsmul_eq_mul,
    add_div, mul_div_cancel_left₀ _ d_pos.ne']

theorem layerVar_shift (x : Fin D → ℝ) (c : ℝ) :
    layerVar (fun d => x d + c) = layerVar x := by
  unfold layerVar
  simp_rw [layerMean_shift]
  have h_sub : ∀ d : Fin D, (x d + c - (layerMean x + c)) ^ 2 = (x d - layerMean x) ^ 2 := by
    intro d
    ring
  simp_rw [h_sub]

theorem layerNorm_shift_invariant (x : Fin D → ℝ) (c ε : ℝ) :
    layerNorm (fun d => x d + c) ε = layerNorm x ε := by
  ext d
  unfold layerNorm
  rw [layerMean_shift, layerVar_shift]
  ring_nf

theorem layerNorm_mean_zero (x : Fin D → ℝ) {ε : ℝ} (_hpos : 0 < layerVar x + ε) :
    layerMean (layerNorm x ε) = 0 := by
  unfold layerMean layerNorm
  rw [← Finset.sum_div]
  have h_sum_zero : ∑ d : Fin D, (x d - layerMean x) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
    unfold layerMean
    rw [mul_div_cancel₀ _ d_pos.ne', sub_self]
  rw [h_sum_zero, zero_div, zero_div]

theorem layerNorm_var_eq (x : Fin D → ℝ) {ε : ℝ} (hpos : 0 < layerVar x + ε) :
    layerVar (layerNorm x ε) = layerVar x / (layerVar x + ε) := by
  have hmean := layerNorm_mean_zero x hpos
  unfold layerVar
  simp_rw [hmean, sub_zero]
  unfold layerNorm
  have hsq : ∀ d : Fin D, ((x d - layerMean x) / Real.sqrt (layerVar x + ε)) ^ 2 =
      (x d - layerMean x) ^ 2 / (layerVar x + ε) := by
    intro d
    rw [div_pow, Real.sq_sqrt hpos.le]
  simp_rw [hsq, ← Finset.sum_div]
  have hvar_eq : (∑ d : Fin D, (x d - layerMean x) ^ 2) / (layerVar x + ε) / D =
      ((∑ d : Fin D, (x d - layerMean x) ^ 2) / D) / (layerVar x + ε) := by
    ring
  rw [hvar_eq]
  rfl

theorem layerNorm_var_lt_one (x : Fin D → ℝ) {ε : ℝ} (hε : 0 < ε) :
    layerVar (layerNorm x ε) < 1 := by
  have hpos : 0 < layerVar x + ε := add_pos_of_nonneg_of_pos (layerVar_nonneg x) hε
  rw [layerNorm_var_eq x hpos, div_lt_one hpos]
  linarith

theorem layerNorm_var_one_of_eps_zero (x : Fin D → ℝ) (hvar : 0 < layerVar x) :
    layerVar (layerNorm x 0) = 1 := by
  have hpos : 0 < layerVar x + 0 := by linarith
  rw [layerNorm_var_eq x hpos, add_zero, div_self hvar.ne']

omit [NeZero D] in
theorem layerNorm_scale_invariant_eps_zero (x : Fin D → ℝ) {a : ℝ} (ha : 0 < a) :
    layerNorm (fun d => a * x d) 0 = layerNorm x 0 := by
  have hmean : layerMean (fun d => a * x d) = a * layerMean x := by
    unfold layerMean
    rw [← Finset.mul_sum, mul_div_assoc]
  have hvar : layerVar (fun d => a * x d) = a ^ 2 * layerVar x := by
    unfold layerVar
    rw [hmean]
    have h_term : ∀ d : Fin D, (a * x d - a * layerMean x) ^ 2 = a ^ 2 * (x d - layerMean x) ^ 2 := by
      intro d
      ring
    simp_rw [h_term, ← Finset.mul_sum, mul_div_assoc]
  ext d
  unfold layerNorm
  rw [hmean, hvar, add_zero, add_zero, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq ha.le]
  have h_num : a * x d - a * layerMean x = a * (x d - layerMean x) := by ring
  rw [h_num, mul_div_mul_left _ _ ha.ne']

theorem layerNorm_batch_independent_energy {B : ℕ} (X : Fin B → Fin D → ℝ) (b : Fin B)
    (hvar : 0 < layerVar (X b)) :
    ∑ d : Fin D, (layerNorm (X b) 0 d) ^ 2 = (D : ℝ) := by
  have hpos : 0 < layerVar (X b) + 0 := by linarith
  have hmean := layerNorm_mean_zero (X b) hpos
  have hvar1 := layerNorm_var_one_of_eps_zero (X b) hvar
  unfold layerVar at hvar1
  simp_rw [hmean, sub_zero] at hvar1
  exact (div_eq_one_iff_eq d_pos.ne').mp hvar1

end Properties

end NoemaJEPA.LayerNorm
