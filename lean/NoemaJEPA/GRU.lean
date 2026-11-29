import Mathlib.Data.Real.Basic
import NoemaJEPA.FiLM
import NoemaJEPA.FSQ

/-!
# BIBO Stability & Contraction of `GRUCell` in SAVi Slot Attention

Formalization of the recurrent `GRUCell` slot update in
`noema_jepa/models/encoder.py` (`SlotAttention.forward`):

1. **Coordinate-wise & Vector `GRUCell` Dynamics** (`gruStepCoord`, `gruCell`, `gruIter`)
2. **BIBO Stability & Positive Invariance**:
   - `gru_bound_preservation`: convex combination of bounded candidate and state
   - `gruCell_bound_preservation`: for `1 ≤ M`, `|h_prev d| ≤ M → |gruCell ... d| ≤ M`
   - `gruCell_unit_hypercube_invariant`: `[-1, 1]^D` is positively invariant
   - `gruIter_bounded`: inductive bound preservation across arbitrary sequence lengths `n : ℕ`
3. **Strict Contraction in Previous State**:
   - `gruCell_contraction_in_prev`: `|gruCell ... h₁ d - gruCell ... h₂ d| = sigmoid(z_logit d) * |h₁ d - h₂ d|`,
     strictly `< |h₁ d - h₂ d|` whenever `h₁ d ≠ h₂ d`
-/

namespace NoemaJEPA.GRU

open NoemaJEPA.FiLM
open NoemaJEPA.FSQ

section Definitions

/-- Single-coordinate GRU convex update: `(1 - z_gate) * h_cand + z_gate * h_prev`. -/
def gruStepCoord (z_gate h_cand h_prev : ℝ) : ℝ :=
  (1 - z_gate) * h_cand + z_gate * h_prev

/-- Vector `GRUCell` update with sigmoid update gate and `tanh` candidate activation. -/
noncomputable def gruCell {D : ℕ} (z_logit cand_pre h_prev : Fin D → ℝ) : Fin D → ℝ :=
  fun d => gruStepCoord (sigmoid (z_logit d)) (Real.tanh (cand_pre d)) (h_prev d)

/-- Iterated `GRUCell` trajectory across `n : ℕ` updates. -/
noncomputable def gruIter {D : ℕ} (z_seq cand_seq : ℕ → Fin D → ℝ)
    (h₀ : Fin D → ℝ) : ℕ → Fin D → ℝ
  | 0 => h₀
  | n + 1 => gruCell (z_seq n) (cand_seq n) (gruIter z_seq cand_seq h₀ n)

end Definitions

section StabilityAndContraction

theorem gru_bound_preservation {z_gate h_cand h_prev M : ℝ}
    (hz0 : 0 ≤ z_gate) (hz1 : z_gate ≤ 1)
    (hc : |h_cand| ≤ M) (hp : |h_prev| ≤ M) :
    |gruStepCoord z_gate h_cand h_prev| ≤ M := by
  unfold gruStepCoord
  have h1mz : 0 ≤ 1 - z_gate := sub_nonneg.mpr hz1
  calc
    |(1 - z_gate) * h_cand + z_gate * h_prev|
      ≤ |(1 - z_gate) * h_cand| + |z_gate * h_prev| := abs_add_le _ _
    _ = (1 - z_gate) * |h_cand| + z_gate * |h_prev| := by
          rw [abs_mul, abs_mul, abs_of_nonneg h1mz, abs_of_nonneg hz0]
    _ ≤ (1 - z_gate) * M + z_gate * M := by
          gcongr
    _ = M := by ring

theorem gruCell_bound_preservation {D : ℕ} (z_logit cand_pre h_prev : Fin D → ℝ)
    {M : ℝ} (hM : 1 ≤ M) (hp : ∀ d : Fin D, |h_prev d| ≤ M) :
    ∀ d : Fin D, |gruCell z_logit cand_pre h_prev d| ≤ M := by
  intro d
  unfold gruCell
  have hz0 : 0 ≤ sigmoid (z_logit d) := (sigmoid_pos (z_logit d)).le
  have hz1 : sigmoid (z_logit d) ≤ 1 := (sigmoid_lt_one (z_logit d)).le
  have hc : |Real.tanh (cand_pre d)| ≤ M := (tanh_abs_lt_one (cand_pre d)).le.trans hM
  exact gru_bound_preservation hz0 hz1 hc (hp d)

theorem gruCell_unit_hypercube_invariant {D : ℕ} (z_logit cand_pre h_prev : Fin D → ℝ)
    (hp : ∀ d : Fin D, |h_prev d| ≤ 1) :
    ∀ d : Fin D, |gruCell z_logit cand_pre h_prev d| ≤ 1 :=
  gruCell_bound_preservation z_logit cand_pre h_prev le_rfl hp

theorem gruIter_bounded {D : ℕ} (z_seq cand_seq : ℕ → Fin D → ℝ) (h₀ : Fin D → ℝ)
    {M : ℝ} (hM : 1 ≤ M) (h₀_bound : ∀ d : Fin D, |h₀ d| ≤ M) :
    ∀ (n : ℕ) (d : Fin D), |gruIter z_seq cand_seq h₀ n d| ≤ M := by
  intro n
  induction n with
  | zero => exact h₀_bound
  | succ n ih =>
      simp only [gruIter]
      exact gruCell_bound_preservation (z_seq n) (cand_seq n) _ hM ih

theorem gruCell_contraction_in_prev {D : ℕ} (z_logit cand_pre h₁ h₂ : Fin D → ℝ)
    (d : Fin D) :
    |gruCell z_logit cand_pre h₁ d - gruCell z_logit cand_pre h₂ d| =
      sigmoid (z_logit d) * |h₁ d - h₂ d| := by
  have h_diff : gruCell z_logit cand_pre h₁ d - gruCell z_logit cand_pre h₂ d =
      sigmoid (z_logit d) * (h₁ d - h₂ d) := by
    unfold gruCell gruStepCoord
    ring
  rw [h_diff, abs_mul, abs_of_pos (sigmoid_pos (z_logit d))]

theorem gruCell_strict_contraction_in_prev {D : ℕ} (z_logit cand_pre h₁ h₂ : Fin D → ℝ)
    {d : Fin D} (hne : h₁ d ≠ h₂ d) :
    |gruCell z_logit cand_pre h₁ d - gruCell z_logit cand_pre h₂ d| < |h₁ d - h₂ d| := by
  rw [gruCell_contraction_in_prev]
  have h_pos : 0 < |h₁ d - h₂ d| := abs_pos.mpr (sub_ne_zero.mpr hne)
  calc
    sigmoid (z_logit d) * |h₁ d - h₂ d| < 1 * |h₁ d - h₂ d| :=
      mul_lt_mul_of_pos_right (sigmoid_lt_one (z_logit d)) h_pos
    _ = |h₁ d - h₂ d| := one_mul _

end StabilityAndContraction

end NoemaJEPA.GRU
