import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Data.Matrix.Mul

/-!
# SAVi Temporal Slot Attention & Recurrent Dynamics

Formalization of Section 1 of the Noema-JEPA v2 specification and
`noema_jepa/models/encoder.py` (`SlotAttention`):

1. **Competitive Softmax over slots** (`softmaxSlot`):
   - Strictly positive (`softmax_pos`)
   - Sums to 1 across slots for every spatial patch (`softmax_sum_one`)
   - Bounded above by 1 (`softmax_le_one`)
   - Shift-invariant under per-patch constant translations (`softmax_shift_invariant`)
2. **Stabilized Renormalization over patches** (`renormAttn`):
   - Positive denominator (`renorm_denom_pos`), positivity (`renorm_pos`),
     unit upper bound (`renorm_le_one`), and unit sum (`renorm_sum_one`)
3. **Weighted Aggregation of visual evidence** (`aggregateValues`):
   - Norm preservation / convex-combination bound (`aggregate_norm_le`)
4. **SAVi Temporal Recurrent Transition** (`saviTransition`):
   - Exact cold-start identity when the final linear layer is zero-initialized
     (`savi_zero_init_identity`)
-/

namespace NoemaJEPA.SlotAttention

open scoped BigOperators

section Softmax

variable {K N : ℕ}

/-- Competitive softmax over the slot dimension `k : Fin K` for each patch `n : Fin N`.
Corresponds to `attn = dots.softmax(dim=1)` in `SlotAttention.forward`. -/
noncomputable def softmaxSlot (L : Fin K → Fin N → ℝ) (k : Fin K) (n : Fin N) : ℝ :=
  Real.exp (L k n) / ∑ j : Fin K, Real.exp (L j n)

/-- The softmax denominator over `K > 0` slots is strictly positive. -/
theorem softmax_denom_pos [NeZero K] (L : Fin K → Fin N → ℝ) (n : Fin N) :
    0 < ∑ j : Fin K, Real.exp (L j n) :=
  Finset.sum_pos (fun j _ => Real.exp_pos (L j n)) Finset.univ_nonempty

/-- Every competitive slot attention weight is strictly positive. -/
theorem softmax_pos [NeZero K] (L : Fin K → Fin N → ℝ) (k : Fin K) (n : Fin N) :
    0 < softmaxSlot L k n :=
  div_pos (Real.exp_pos (L k n)) (softmax_denom_pos L n)

/-- Competitive slot attention weights sum to 1 across all slots for every patch `n`. -/
theorem softmax_sum_one [NeZero K] (L : Fin K → Fin N → ℝ) (n : Fin N) :
    ∑ k : Fin K, softmaxSlot L k n = 1 := by
  unfold softmaxSlot
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (softmax_denom_pos L n))

/-- Every competitive slot attention weight is at most 1. -/
theorem softmax_le_one [NeZero K] (L : Fin K → Fin N → ℝ) (k : Fin K) (n : Fin N) :
    softmaxSlot L k n ≤ 1 := by
  unfold softmaxSlot
  refine div_le_one_of_le₀ ?_ (softmax_denom_pos L n).le
  exact Finset.single_le_sum (fun j _ => (Real.exp_pos (L j n)).le) (Finset.mem_univ k)

/-- Softmax is invariant under per-patch constant shifts `L k n + c n`,
justifying max-subtraction for numerical stability. -/
theorem softmax_shift_invariant (L : Fin K → Fin N → ℝ) (c : Fin N → ℝ)
    (k : Fin K) (n : Fin N) :
    softmaxSlot (fun j m => L j m + c m) k n = softmaxSlot L k n := by
  unfold softmaxSlot
  simp_rw [Real.exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (ne_of_gt (Real.exp_pos (c n)))

end Softmax

section Renormalization

variable {K N : ℕ}

/-- Stabilized renormalization over spatial patches `n : Fin N`:
`A_hat k n = (A k n + ε) / ∑ m, (A k m + ε)`.
Corresponds to `attn_norm` in `SlotAttention.forward`. -/
noncomputable def renormAttn (A : Fin K → Fin N → ℝ) (ε : ℝ) (k : Fin K) (n : Fin N) : ℝ :=
  (A k n + ε) / ∑ m : Fin N, (A k m + ε)

/-- The stabilized renormalization denominator is strictly positive for `N > 0` and `ε > 0`. -/
theorem renorm_denom_pos [NeZero N] {A : Fin K → Fin N → ℝ} {ε : ℝ} {k : Fin K}
    (hA : ∀ m : Fin N, 0 ≤ A k m) (hε : 0 < ε) :
    0 < ∑ m : Fin N, (A k m + ε) :=
  Finset.sum_pos (fun m _ => add_pos_of_nonneg_of_pos (hA m) hε) Finset.univ_nonempty

/-- Every renormalized attention weight is strictly positive. -/
theorem renorm_pos [NeZero N] {A : Fin K → Fin N → ℝ} {ε : ℝ} {k : Fin K} {n : Fin N}
    (hA : ∀ m : Fin N, 0 ≤ A k m) (hε : 0 < ε) :
    0 < renormAttn A ε k n :=
  div_pos (add_pos_of_nonneg_of_pos (hA n) hε) (renorm_denom_pos hA hε)

/-- Every renormalized attention weight is at most 1. -/
theorem renorm_le_one [NeZero N] {A : Fin K → Fin N → ℝ} {ε : ℝ} {k : Fin K} {n : Fin N}
    (hA : ∀ m : Fin N, 0 ≤ A k m) (hε : 0 < ε) :
    renormAttn A ε k n ≤ 1 := by
  unfold renormAttn
  refine div_le_one_of_le₀ ?_ (renorm_denom_pos hA hε).le
  exact Finset.single_le_sum
    (fun m _ => (add_pos_of_nonneg_of_pos (hA m) hε).le)
    (Finset.mem_univ n)

/-- Renormalized attention weights sum to 1 across all patches `n` for each slot `k`. -/
theorem renorm_sum_one [NeZero N] {A : Fin K → Fin N → ℝ} {ε : ℝ} {k : Fin K}
    (hA : ∀ m : Fin N, 0 ≤ A k m) (hε : 0 < ε) :
    ∑ n : Fin N, renormAttn A ε k n = 1 := by
  unfold renormAttn
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (renorm_denom_pos hA hε))

end Renormalization

section Aggregation

variable {K N : ℕ}

/-- Weighted aggregation of visual value vectors `V : Fin N → E` for slot `k`.
Corresponds to `updates = torch.einsum("bkn,bnd->bkd", attn_norm, v)`. -/
def aggregateValues {E : Type*} [AddCommMonoid E] [Module ℝ E]
    (A_hat : Fin K → Fin N → ℝ) (V : Fin N → E) (k : Fin K) : E :=
  ∑ n : Fin N, A_hat k n • V n

/-- Convex-combination norm bound: if all value vectors satisfy `‖V n‖ ≤ M`
and `A_hat k` is a probability distribution over patches, then `‖U k‖ ≤ M`. -/
theorem aggregate_norm_le {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (A_hat : Fin K → Fin N → ℝ) (V : Fin N → E) (k : Fin K) (M : ℝ)
    (h_nonneg : ∀ n : Fin N, 0 ≤ A_hat k n)
    (h_sum : ∑ n : Fin N, A_hat k n = 1)
    (hV : ∀ n : Fin N, ‖V n‖ ≤ M) :
    ‖aggregateValues A_hat V k‖ ≤ M := by
  unfold aggregateValues
  calc
    ‖∑ n : Fin N, A_hat k n • V n‖
      ≤ ∑ n : Fin N, ‖A_hat k n • V n‖ := norm_sum_le _ _
    _ = ∑ n : Fin N, ‖A_hat k n‖ * ‖V n‖ := by simp_rw [norm_smul]
    _ = ∑ n : Fin N, A_hat k n * ‖V n‖ := by
          refine Finset.sum_congr rfl fun n _ => ?_
          rw [Real.norm_of_nonneg (h_nonneg n)]
    _ ≤ ∑ n : Fin N, A_hat k n * M := by
          refine Finset.sum_le_sum fun n _ => ?_
          exact mul_le_mul_of_nonneg_left (hV n) (h_nonneg n)
    _ = (∑ n : Fin N, A_hat k n) * M := by rw [← Finset.sum_mul]
    _ = M := by rw [h_sum, one_mul]

end Aggregation

section SAViTransition

variable {K D : ℕ}

/-- SAVi temporal recurrent transition:
`S_init k = S_prev k + (W *ᵥ h(S_prev k) + b)`,
where `(W, b)` is the final linear projection of `temporal_transition`. -/
def saviTransition (W : Matrix (Fin D) (Fin D) ℝ) (b : Fin D → ℝ)
    (h : (Fin D → ℝ) → (Fin D → ℝ)) (S_prev : Fin K → Fin D → ℝ) :
    Fin K → Fin D → ℝ :=
  fun k d => S_prev k d + (Matrix.mulVec W (h (S_prev k)) d + b d)

/-- Exact cold-start identity: when the final linear projection of `f_trans`
is zero-initialized (`W = 0`, `b = 0`), `saviTransition` reduces to the identity
`S_init = S_prev`. -/
theorem savi_zero_init_identity (h : (Fin D → ℝ) → (Fin D → ℝ))
    (S_prev : Fin K → Fin D → ℝ) :
    saviTransition (0 : Matrix (Fin D) (Fin D) ℝ) (0 : Fin D → ℝ) h S_prev = S_prev := by
  ext k d
  simp [saviTransition]

end SAViTransition

end NoemaJEPA.SlotAttention
