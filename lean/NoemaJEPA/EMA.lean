import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# EMA Polyak Target Teacher & Cosine Momentum Schedule

Formalization of Section 4 of the Noema-JEPA v2 specification and
`noema_jepa/models/noema_jepa.py` (`NoemaJEPA.update_ema`):

1. **Cosine Momentum Schedule** (`emaMomentum`):
   - Exact boundary values (`ema_schedule_at_zero`, `ema_schedule_at_end`)
   - Range bounds `[τ₀, 1]` (`ema_schedule_bounds`)
   - Monotonicity on `[0, T]` (`ema_schedule_monotone`)
2. **Polyak EMA Update in Normed Space** (`emaStep`, `emaIter`):
   - Fixed point (`ema_fixed_point`)
   - Gap contraction (`ema_step_gap_contraction`)
   - Step velocity bound (`ema_step_velocity_bound`)
   - Closed-form geometric decay for constant student (`ema_iter_constant_student`)
   - Exponential convergence to student weights (`ema_iter_tendsto`)
-/

namespace NoemaJEPA.EMA

section CosineSchedule

/-- Cosine EMA momentum schedule:
`τ_t = 1 - (1 - τ₀) * (1 + cos(π * t / T)) / 2`. -/
noncomputable def emaMomentum (τ₀ t T : ℝ) : ℝ :=
  1 - (1 - τ₀) * (1 + Real.cos (Real.pi * t / T)) / 2

/-- At `t = 0` (with `T ≠ 0`), the EMA momentum equals `τ₀`. -/
theorem ema_schedule_at_zero (τ₀ T : ℝ) (_hT : T ≠ 0) :
    emaMomentum τ₀ 0 T = τ₀ := by
  unfold emaMomentum
  simp [Real.cos_zero]
  ring

/-- At `t = T` (with `T ≠ 0`), the EMA momentum reaches `1`. -/
theorem ema_schedule_at_end (τ₀ T : ℝ) (hT : T ≠ 0) :
    emaMomentum τ₀ T T = 1 := by
  unfold emaMomentum
  rw [mul_div_cancel_right₀ _ hT, Real.cos_pi]
  ring

/-- For `τ₀ ≤ 1`, the EMA momentum always stays within `[τ₀, 1]`. -/
theorem ema_schedule_bounds (τ₀ t T : ℝ) (hτ1 : τ₀ ≤ 1) :
    τ₀ ≤ emaMomentum τ₀ t T ∧ emaMomentum τ₀ t T ≤ 1 := by
  unfold emaMomentum
  have hcos_lo : -1 ≤ Real.cos (Real.pi * t / T) := Real.neg_one_le_cos _
  have hcos_hi : Real.cos (Real.pi * t / T) ≤ 1 := Real.cos_le_one _
  have h_fac_lo : 0 ≤ (1 + Real.cos (Real.pi * t / T)) / 2 := by linarith
  have h_fac_hi : (1 + Real.cos (Real.pi * t / T)) / 2 ≤ 1 := by linarith
  have h1mτ : 0 ≤ 1 - τ₀ := by linarith
  constructor <;> nlinarith

/-- The cosine EMA momentum schedule is monotonically non-decreasing for `0 ≤ t₁ ≤ t₂ ≤ T`
(with `T > 0` and `τ₀ ≤ 1`). -/
theorem ema_schedule_monotone (τ₀ t₁ t₂ T : ℝ)
    (ht1 : 0 ≤ t₁) (ht12 : t₁ ≤ t₂) (ht2 : t₂ ≤ T) (hT : 0 < T)
    (hτ1 : τ₀ ≤ 1) :
    emaMomentum τ₀ t₁ T ≤ emaMomentum τ₀ t₂ T := by
  unfold emaMomentum
  have hpi : 0 ≤ Real.pi := Real.pi_pos.le
  have h_arg1_nonneg : 0 ≤ Real.pi * t₁ / T := by positivity
  have h_arg2_le_pi : Real.pi * t₂ / T ≤ Real.pi := by
    rw [div_le_iff₀ hT]
    exact mul_le_mul_of_nonneg_left ht2 hpi
  have h_arg1_le_arg2 : Real.pi * t₁ / T ≤ Real.pi * t₂ / T := by
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left ht12 hpi) hT.le
  have h_cos : Real.cos (Real.pi * t₂ / T) ≤ Real.cos (Real.pi * t₁ / T) :=
    Real.strictAntiOn_cos.antitoneOn
      ⟨h_arg1_nonneg, h_arg1_le_arg2.trans h_arg2_le_pi⟩
      ⟨h_arg1_nonneg.trans h_arg1_le_arg2, h_arg2_le_pi⟩
      h_arg1_le_arg2
  have h1mτ : 0 ≤ 1 - τ₀ := by linarith
  nlinarith

end CosineSchedule

section PolyakContraction

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Single Polyak EMA update: `θ_T' = τ • θ_T + (1 - τ) • θ_S`. -/
def emaStep (τ : ℝ) (θ_T θ_S : E) : E :=
  τ • θ_T + (1 - τ) • θ_S

/-- Any synchronized state `θ_T = θ_S` is a fixed point of `emaStep`. -/
theorem ema_fixed_point (τ : ℝ) (θ : E) :
    emaStep τ θ θ = θ := by
  unfold emaStep
  rw [← add_smul, add_sub_cancel, one_smul]

/-- Gap contraction: `‖emaStep τ θ_T θ_S - θ_S‖ = |τ| * ‖θ_T - θ_S‖`. -/
theorem ema_step_gap_contraction (τ : ℝ) (θ_T θ_S : E) :
    ‖emaStep τ θ_T θ_S - θ_S‖ = |τ| * ‖θ_T - θ_S‖ := by
  have h : emaStep τ θ_T θ_S - θ_S = τ • (θ_T - θ_S) := by
    unfold emaStep
    rw [sub_smul, one_smul, smul_sub]
    abel
  rw [h, norm_smul, Real.norm_eq_abs]

/-- Step velocity bound: `‖emaStep τ θ_T θ_S - θ_T‖ = |1 - τ| * ‖θ_S - θ_T‖`. -/
theorem ema_step_velocity_bound (τ : ℝ) (θ_T θ_S : E) :
    ‖emaStep τ θ_T θ_S - θ_T‖ = |1 - τ| * ‖θ_S - θ_T‖ := by
  have h : emaStep τ θ_T θ_S - θ_T = (1 - τ) • (θ_S - θ_T) := by
    unfold emaStep
    module
  rw [h, norm_smul, Real.norm_eq_abs]

/-- Iterated Polyak EMA updates against a stationary student `θ_S`. -/
def emaIter (τ : ℝ) (θ_T θ_S : E) : ℕ → E
  | 0 => θ_T
  | n + 1 => emaStep τ (emaIter τ θ_T θ_S n) θ_S

/-- Closed-form geometric decay of the teacher-student gap after `n` steps. -/
theorem ema_iter_constant_student (τ : ℝ) (θ_T θ_S : E) (n : ℕ) :
    ‖emaIter τ θ_T θ_S n - θ_S‖ = |τ| ^ n * ‖θ_T - θ_S‖ := by
  induction n with
  | zero =>
      simp [emaIter]
  | succ n ih =>
      simp only [emaIter]
      rw [ema_step_gap_contraction, ih, pow_succ', mul_assoc]

/-- Exponential convergence: for `0 ≤ τ < 1`, the teacher-student distance
converges to `0` as `n → ∞`. -/
theorem ema_iter_tendsto (τ : ℝ) (θ_T θ_S : E) (hτ0 : 0 ≤ τ) (hτ1 : τ < 1) :
    Filter.Tendsto (fun n : ℕ => ‖emaIter τ θ_T θ_S n - θ_S‖)
      Filter.atTop (nhds 0) := by
  simp_rw [ema_iter_constant_student]
  have h_abs_nonneg : 0 ≤ |τ| := abs_nonneg τ
  have h_abs_lt : |τ| < 1 := abs_lt.mpr ⟨by linarith, hτ1⟩
  have h_pow : Filter.Tendsto (fun n : ℕ => |τ| ^ n) Filter.atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one h_abs_nonneg h_abs_lt
  simpa using h_pow.mul_const ‖θ_T - θ_S‖

end PolyakContraction

end NoemaJEPA.EMA
