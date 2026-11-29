import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Data.Real.Basic
import NoemaJEPA.FSQ

/-!
# Slot-Adaptive Zero-Init Residual FiLM (`ZeroInitResidualFiLM`)

Formalization of Section 3 of the Noema-JEPA v2 specification and
`noema_jepa/models/film.py` (`ZeroInitResidualFiLM`):

1. **Slot-Adaptive Sigmoid Gate** (`sigmoid`):
   - `sigmoid_pos`, `sigmoid_lt_one`
2. **Residual FiLM Modulation** (`filmModulate`):
   - Cold-start identity (`film_zero_init_identity`)
   - Watchdog collapse-shield identity (`film_zero_watchdog_identity`)
   - Zero-alpha identity (`film_zero_alpha_identity`)
   - Multiplicative scale bounds (`film_scale_bounds`) and positivity / no sign-flip (`film_scale_pos`)
   - Perturbation bound (`film_perturbation_bound`) showing why `VarianceWatchdog` damping `μ_wd`
     prevents FiLM overshadowing
-/

namespace NoemaJEPA.FiLM

/-- Logistic sigmoid function `σ(x) = (1 + exp(-x))⁻¹`. -/
noncomputable def sigmoid (x : ℝ) : ℝ :=
  (1 + Real.exp (-x))⁻¹

/-- Sigmoid output is strictly positive. -/
theorem sigmoid_pos (x : ℝ) : 0 < sigmoid x := by
  unfold sigmoid
  positivity

/-- Sigmoid output is strictly less than 1. -/
theorem sigmoid_lt_one (x : ℝ) : sigmoid x < 1 := by
  unfold sigmoid
  have hexp : 0 < Real.exp (-x) := Real.exp_pos (-x)
  exact inv_lt_one_of_one_lt₀ (by linarith)

section Modulation

variable {D : ℕ}

/-- Slot-adaptive Zero-Init Residual FiLM modulation:
`filmModulate h_norm γ β α g μ_wd d = (1 + (α d * μ_wd) * tanh(γ d) * g) * h_norm d + (α d * μ_wd) * β d * g`. -/
noncomputable def filmModulate (h_norm γ β α : Fin D → ℝ) (g μ_wd : ℝ) : Fin D → ℝ :=
  fun d => (1 + (α d * μ_wd) * Real.tanh (γ d) * g) * h_norm d + (α d * μ_wd) * β d * g

/-- Exact cold-start identity when `γ = 0` and `β = 0`. -/
theorem film_zero_init_identity (h_norm α : Fin D → ℝ) (g μ_wd : ℝ) :
    filmModulate h_norm 0 0 α g μ_wd = h_norm := by
  ext d
  simp [filmModulate]

/-- Exact identity when `VarianceWatchdog` sets `μ_wd = 0`. -/
theorem film_zero_watchdog_identity (h_norm γ β α : Fin D → ℝ) (g : ℝ) :
    filmModulate h_norm γ β α g 0 = h_norm := by
  ext d
  simp [filmModulate]

/-- Exact identity when learnable gate `α = 0`. -/
theorem film_zero_alpha_identity (h_norm γ β : Fin D → ℝ) (g μ_wd : ℝ) :
    filmModulate h_norm γ β 0 g μ_wd = h_norm := by
  ext d
  simp [filmModulate]

/-- When `0 ≤ g ≤ 1` and `|α d * μ_wd| ≤ A` (with `0 < A`), the multiplicative
FiLM scale factor lies strictly inside `(1 - A, 1 + A)`. -/
theorem film_scale_bounds (γ α : Fin D → ℝ) (g μ_wd A : ℝ) (d : Fin D)
    (hg0 : 0 ≤ g) (hg1 : g ≤ 1) (hA_pos : 0 < A) (hA : |α d * μ_wd| ≤ A) :
    1 - A < 1 + (α d * μ_wd) * Real.tanh (γ d) * g ∧
      1 + (α d * μ_wd) * Real.tanh (γ d) * g < 1 + A := by
  have htanh : |Real.tanh (γ d)| < 1 := NoemaJEPA.FSQ.tanh_abs_lt_one (γ d)
  have h_abs_prod : |(α d * μ_wd) * Real.tanh (γ d) * g| < A := by
    rw [abs_mul, abs_mul, abs_of_nonneg hg0]
    have h1 : |α d * μ_wd| * |Real.tanh (γ d)| * g ≤ |α d * μ_wd| * |Real.tanh (γ d)| :=
      mul_le_of_le_one_right (mul_nonneg (abs_nonneg _) (abs_nonneg _)) hg1
    have h2 : |α d * μ_wd| * |Real.tanh (γ d)| < A := by
      rcases eq_or_lt_of_le (abs_nonneg (α d * μ_wd)) with h0 | hpos
      · rw [← h0, zero_mul]
        exact hA_pos
      · calc
          |α d * μ_wd| * |Real.tanh (γ d)| < |α d * μ_wd| * 1 :=
            mul_lt_mul_of_pos_left htanh hpos
          _ = |α d * μ_wd| := mul_one _
          _ ≤ A := hA
    exact lt_of_le_of_lt h1 h2
  have h_open := abs_lt.mp h_abs_prod
  constructor <;> linarith

/-- Positivity (no sign flip) of the multiplicative FiLM scale factor
whenever `0 ≤ g ≤ 1` and `|α d * μ_wd| ≤ 1`. -/
theorem film_scale_pos (γ α : Fin D → ℝ) (g μ_wd : ℝ) (d : Fin D)
    (hg0 : 0 ≤ g) (hg1 : g ≤ 1) (h_bound : |α d * μ_wd| ≤ 1) :
    0 < 1 + (α d * μ_wd) * Real.tanh (γ d) * g := by
  have h := film_scale_bounds γ α g μ_wd 1 d hg0 hg1 one_pos h_bound
  linarith

/-- Perturbation bound: `|filmModulate ... d - h_norm d| ≤ |α d * μ_wd| * (|h_norm d| + |β d|)`.
Demonstrates mathematically how `VarianceWatchdog` damping `μ_wd` bounds FiLM
perturbation and prevents FiLM overshadowing. -/
theorem film_perturbation_bound (h_norm γ β α : Fin D → ℝ) (g μ_wd : ℝ) (d : Fin D)
    (hg0 : 0 ≤ g) (hg1 : g ≤ 1) :
    |filmModulate h_norm γ β α g μ_wd d - h_norm d| ≤
      |α d * μ_wd| * (|h_norm d| + |β d|) := by
  have h_diff : filmModulate h_norm γ β α g μ_wd d - h_norm d =
      (α d * μ_wd) * g * (Real.tanh (γ d) * h_norm d + β d) := by
    unfold filmModulate
    ring
  rw [h_diff, abs_mul, abs_mul, abs_of_nonneg hg0]
  have htanh : |Real.tanh (γ d)| ≤ 1 := (NoemaJEPA.FSQ.tanh_abs_lt_one (γ d)).le
  have h_inner : |Real.tanh (γ d) * h_norm d + β d| ≤ |h_norm d| + |β d| := by
    calc
      |Real.tanh (γ d) * h_norm d + β d|
        ≤ |Real.tanh (γ d) * h_norm d| + |β d| := abs_add_le _ _
      _ = |Real.tanh (γ d)| * |h_norm d| + |β d| := by rw [abs_mul]
      _ ≤ 1 * |h_norm d| + |β d| := by
            gcongr
      _ = |h_norm d| + |β d| := by rw [one_mul]
  calc
    |α d * μ_wd| * g * |Real.tanh (γ d) * h_norm d + β d|
      ≤ |α d * μ_wd| * 1 * (|h_norm d| + |β d|) := by
          gcongr
    _ = |α d * μ_wd| * (|h_norm d| + |β d|) := by rw [mul_one]

end Modulation

end NoemaJEPA.FiLM
