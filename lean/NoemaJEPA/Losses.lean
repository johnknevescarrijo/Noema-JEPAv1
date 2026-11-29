import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Real.Sqrt
import Mathlib.LinearAlgebra.Matrix.PosDef

/-!
# Noema-JEPA v2 World Model Objectives (`NoemaWorldModelLoss` & `VICRegLoss`)

Formalization of Section 6 of the Noema-JEPA v2 specification and
`noema_jepa/losses/vicreg.py`:

1. **Smooth L1 (Huber, `β = 1`)** (`smoothL1`, `smoothL1Vec`):
   - `smoothL1_nonneg`, `smoothL1_symm`, `smoothL1_eq_zero_iff`,
     `smoothL1_le_half_sq`, `smoothL1_continuous`
2. **Cosine Similarity & Alignment Loss** (`cosineSim`, `cosineLoss`):
   - `cosineSim_bounds`, `cosineLoss_bounds`, `cosineLoss_self`, `cosineLoss_pos_smul`
3. **Hybrid Slot Prediction Loss** (`hybridPredLoss`):
   - `hybridPredLoss_nonneg`, `hybridPredLoss_self`
4. **Multi-Step Rollout Discounting** (`rolloutWeight`, `rolloutLoss`):
   - `rolloutWeight_pos`, `rolloutWeight_sum_one`, `rolloutWeight_antitone`, `rolloutLoss_nonneg`
5. **VICReg** (`vicregSimLoss`, `vicregVar`, `vicregStd`, `vicregVarLoss`,
   `empCovMatrix`, `vicregCovLoss`, `vicregTotal`):
   - `vicreg_sim_nonneg`, `vicreg_std_pos`, `vicreg_std_ge_sqrt_eps`,
     `vicreg_var_nonneg`, `vicreg_var_zero_iff`, `vicreg_cov_nonneg`,
     `vicreg_total_nonneg`, `empCov_isHermitian`, `empCov_posSemidef`
6. **Intra-Scene Diversity & ThinkJEPA Alignment**:
   - `intraSceneLoss_nonneg`, `intraSceneLoss_zero_of_healthy`, `thinkAlignLoss_nonneg`
7. **Unified World Model Objective** (`noemaTotalLoss`):
   - `noemaTotalLoss_nonneg`
-/

namespace NoemaJEPA.Losses

open scoped BigOperators RealInnerProductSpace Matrix

section SmoothL1

/-- Element-wise Smooth L1 (Huber loss with `β = 1`). -/
noncomputable def smoothL1 (u v : ℝ) : ℝ :=
  if |u - v| < 1 then (u - v) ^ 2 / 2 else |u - v| - 1 / 2

theorem smoothL1_nonneg (u v : ℝ) : 0 ≤ smoothL1 u v := by
  unfold smoothL1
  split_ifs with h
  · positivity
  · linarith [not_lt.mp h]

theorem smoothL1_symm (u v : ℝ) : smoothL1 u v = smoothL1 v u := by
  unfold smoothL1
  rw [abs_sub_comm u v]
  have hsq : (u - v) ^ 2 = (v - u) ^ 2 := by ring
  rw [hsq]

theorem smoothL1_eq_zero_iff (u v : ℝ) : smoothL1 u v = 0 ↔ u = v := by
  unfold smoothL1
  split_ifs with h
  · constructor
    · intro h0
      have hsq : (u - v) ^ 2 = 0 := by linarith
      have : u - v = 0 := sq_eq_zero_iff.mp hsq
      linarith
    · intro huv
      subst huv
      norm_num
  · constructor
    · intro h0
      linarith [not_lt.mp h]
    · intro huv
      subst huv
      simp at h

theorem smoothL1_le_half_sq (u v : ℝ) : smoothL1 u v ≤ (u - v) ^ 2 / 2 := by
  unfold smoothL1
  split_ifs with h
  · exact le_rfl
  · have hge : 1 ≤ |u - v| := not_lt.mp h
    have hsq : (|u - v| - 1) ^ 2 ≥ 0 := sq_nonneg _
    have habs : |u - v| ^ 2 = (u - v) ^ 2 := sq_abs (u - v)
    linarith

theorem smoothL1_continuous (v : ℝ) : Continuous (fun u : ℝ => smoothL1 u v) := by
  unfold smoothL1
  refine Continuous.if ?_ (by continuity) (by continuity)
  intro u hu
  have h_abs_cont : Continuous (fun x : ℝ => |x - v|) :=
    continuous_abs.comp (continuous_id.sub continuous_const)
  have h_eq : |u - v| = 1 := by
    have h_open : IsOpen {x : ℝ | |x - v| < 1} := isOpen_lt h_abs_cont continuous_const
    have h_ge : 1 ≤ |u - v| := by
      by_contra hlt
      exact hu.2 (by rw [h_open.interior_eq]; exact not_le.mp hlt)
    have h_closed : IsClosed {x : ℝ | |x - v| ≤ 1} := isClosed_le h_abs_cont continuous_const
    have h_le : |u - v| ≤ 1 := by
      have h_sub : closure {x : ℝ | |x - v| < 1} ⊆ {x : ℝ | |x - v| ≤ 1} :=
        (closure_mono (fun x (hx : |x - v| < 1) => le_of_lt hx)).trans h_closed.closure_eq.subset
      exact h_sub hu.1
    linarith
  have hsq : (u - v) ^ 2 = |u - v| ^ 2 := (sq_abs (u - v)).symm
  rw [hsq, h_eq]
  norm_num

/-- Vector Smooth L1 loss averaged over `D` coordinates. -/
noncomputable def smoothL1Vec {D : ℕ} (u v : EuclideanSpace ℝ (Fin D)) : ℝ :=
  (∑ d : Fin D, smoothL1 (u d) (v d)) / D

theorem smoothL1Vec_nonneg {D : ℕ} (u v : EuclideanSpace ℝ (Fin D)) :
    0 ≤ smoothL1Vec u v := by
  unfold smoothL1Vec
  exact div_nonneg (Finset.sum_nonneg fun d _ => smoothL1_nonneg (u d) (v d)) (Nat.cast_nonneg D)

theorem smoothL1Vec_self {D : ℕ} (u : EuclideanSpace ℝ (Fin D)) :
    smoothL1Vec u u = 0 := by
  unfold smoothL1Vec
  simp [(smoothL1_eq_zero_iff _ _).mpr rfl]

end SmoothL1

section CosineAlignment

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Cosine similarity `⟨u, v⟩ / (‖u‖ * ‖v‖)`. -/
noncomputable def cosineSim (u v : E) : ℝ :=
  ⟪u, v⟫ / (‖u‖ * ‖v‖)

/-- Cosine alignment loss `1 - cosineSim u v`. -/
noncomputable def cosineLoss (u v : E) : ℝ :=
  1 - cosineSim u v

theorem cosineSim_bounds {u v : E} (hu : u ≠ 0) (hv : v ≠ 0) :
    -1 ≤ cosineSim u v ∧ cosineSim u v ≤ 1 := by
  have hnorm : 0 < ‖u‖ * ‖v‖ := mul_pos (norm_pos_iff.mpr hu) (norm_pos_iff.mpr hv)
  have hcs : |⟪u, v⟫| ≤ ‖u‖ * ‖v‖ := abs_real_inner_le_norm u v
  unfold cosineSim
  rw [← abs_le, abs_div, abs_of_pos hnorm, div_le_one hnorm]
  exact hcs

theorem cosineLoss_bounds {u v : E} (hu : u ≠ 0) (hv : v ≠ 0) :
    0 ≤ cosineLoss u v ∧ cosineLoss u v ≤ 2 := by
  have h := cosineSim_bounds hu hv
  unfold cosineLoss
  constructor <;> linarith

theorem cosineLoss_self {u : E} (hu : u ≠ 0) :
    cosineLoss u u = 0 := by
  have hnorm : ‖u‖ ≠ 0 := norm_ne_zero_iff.mpr hu
  unfold cosineLoss cosineSim
  rw [real_inner_self_eq_norm_sq u, sq, div_self (mul_ne_zero hnorm hnorm), sub_self]

theorem cosineLoss_pos_smul {u : E} {c : ℝ} (hc : 0 < c) (hu : u ≠ 0) :
    cosineLoss u (c • u) = 0 := by
  have hnorm : ‖u‖ ≠ 0 := norm_ne_zero_iff.mpr hu
  unfold cosineLoss cosineSim
  rw [inner_smul_right, real_inner_self_eq_norm_sq u, norm_smul, Real.norm_of_nonneg hc.le]
  have hdenom : ‖u‖ * (c * ‖u‖) ≠ 0 := mul_ne_zero hnorm (mul_ne_zero hc.ne' hnorm)
  have hnum : c * ‖u‖ ^ 2 = ‖u‖ * (c * ‖u‖) := by ring
  rw [hnum, div_self hdenom, sub_self]

end CosineAlignment

section HybridAndRollout

/-- Hybrid slot prediction loss: `mean SmoothL1 + (1 - mean CosineSim)`. -/
noncomputable def hybridPredLoss {M D : ℕ}
    (pred target : Fin M → EuclideanSpace ℝ (Fin D)) : ℝ :=
  (∑ k : Fin M, smoothL1Vec (pred k) (target k)) / M +
    (1 - (∑ k : Fin M, cosineSim (pred k) (target k)) / M)

theorem hybridPredLoss_nonneg {M D : ℕ} [NeZero M]
    (pred target : Fin M → EuclideanSpace ℝ (Fin D))
    (h_nz : ∀ k : Fin M, pred k ≠ 0 ∧ target k ≠ 0) :
    0 ≤ hybridPredLoss pred target := by
  unfold hybridPredLoss
  have hM : (0 : ℝ) < M := Nat.cast_pos.mpr (NeZero.pos M)
  have h1 : 0 ≤ (∑ k : Fin M, smoothL1Vec (pred k) (target k)) / M :=
    div_nonneg (Finset.sum_nonneg fun k _ => smoothL1Vec_nonneg _ _) hM.le
  have hcos : ∑ k : Fin M, cosineSim (pred k) (target k) ≤ M := by
    calc
      ∑ k : Fin M, cosineSim (pred k) (target k)
        ≤ ∑ _k : Fin M, (1 : ℝ) :=
            Finset.sum_le_sum fun k _ => (cosineSim_bounds (h_nz k).1 (h_nz k).2).2
      _ = M := by simp
  have h2 : 0 ≤ 1 - (∑ k : Fin M, cosineSim (pred k) (target k)) / M := by
    rw [sub_nonneg, div_le_one hM]
    exact hcos
  linarith

theorem hybridPredLoss_self {M D : ℕ} [NeZero M]
    (target : Fin M → EuclideanSpace ℝ (Fin D))
    (h_nz : ∀ k : Fin M, target k ≠ 0) :
    hybridPredLoss target target = 0 := by
  have hM : (M : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne M)
  unfold hybridPredLoss
  have h1 : (∑ k : Fin M, smoothL1Vec (target k) (target k)) / M = 0 := by
    simp [smoothL1Vec_self]
  have h2 : ∑ k : Fin M, cosineSim (target k) (target k) = M := by
    have h_each : ∀ k : Fin M, cosineSim (target k) (target k) = 1 := fun k => by
      have hc := cosineLoss_self (h_nz k)
      unfold cosineLoss at hc
      linarith
    simp [h_each]
  rw [h1, h2, div_self hM]
  ring

/-- Normalized exponential discount weight for multi-step rollout `h : Fin H`. -/
noncomputable def rolloutWeight (γ : ℝ) (H : ℕ) (h : Fin H) : ℝ :=
  γ ^ h.val / ∑ k : Fin H, γ ^ k.val

theorem rolloutWeight_pos {γ : ℝ} (hγ : 0 < γ) {H : ℕ} [NeZero H] (h : Fin H) :
    0 < rolloutWeight γ H h := by
  unfold rolloutWeight
  refine div_pos (pow_pos hγ h.val) ?_
  exact Finset.sum_pos (fun k _ => pow_pos hγ k.val) Finset.univ_nonempty

theorem rolloutWeight_sum_one {γ : ℝ} (hγ : 0 < γ) {H : ℕ} [NeZero H] :
    ∑ h : Fin H, rolloutWeight γ H h = 1 := by
  unfold rolloutWeight
  rw [← Finset.sum_div]
  have hdenom : 0 < ∑ k : Fin H, γ ^ k.val :=
    Finset.sum_pos (fun k _ => pow_pos hγ k.val) Finset.univ_nonempty
  exact div_self hdenom.ne'

theorem rolloutWeight_antitone {γ : ℝ} (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) {H : ℕ} [NeZero H]
    {h₁ h₂ : Fin H} (h12 : h₁ ≤ h₂) :
    rolloutWeight γ H h₂ ≤ rolloutWeight γ H h₁ := by
  unfold rolloutWeight
  have hdenom : 0 < ∑ k : Fin H, γ ^ k.val :=
    Finset.sum_pos (fun k _ => pow_pos hγ0 k.val) Finset.univ_nonempty
  exact div_le_div_of_nonneg_right (pow_le_pow_of_le_one hγ0.le hγ1 h12) hdenom.le

/-- Discounted multi-step temporal rollout loss. -/
noncomputable def rolloutLoss (γ : ℝ) {H : ℕ} (stepLoss : Fin H → ℝ) : ℝ :=
  ∑ h : Fin H, rolloutWeight γ H h * stepLoss h

theorem rolloutLoss_nonneg {γ : ℝ} (hγ : 0 < γ) {H : ℕ} [NeZero H]
    (stepLoss : Fin H → ℝ) (h_nonneg : ∀ h : Fin H, 0 ≤ stepLoss h) :
    0 ≤ rolloutLoss γ stepLoss := by
  unfold rolloutLoss
  exact Finset.sum_nonneg fun h _ =>
    mul_nonneg (rolloutWeight_pos hγ h).le (h_nonneg h)

end HybridAndRollout

section VICReg

/-- VICReg invariance loss (MSE). -/
noncomputable def vicregSimLoss {N D : ℕ} (Z_pred Z_tgt : Fin N → Fin D → ℝ) : ℝ :=
  (∑ i : Fin N, ∑ d : Fin D, (Z_pred i d - Z_tgt i d) ^ 2) / ((N : ℝ) * (D : ℝ))

theorem vicreg_sim_nonneg {N D : ℕ} (Z_pred Z_tgt : Fin N → Fin D → ℝ) :
    0 ≤ vicregSimLoss Z_pred Z_tgt := by
  unfold vicregSimLoss
  refine div_nonneg ?_ (by positivity)
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun d _ => sq_nonneg _

/-- Feature-wise empirical mean. -/
noncomputable def vicregMean {N D : ℕ} (Z : Fin N → Fin D → ℝ) (d : Fin D) : ℝ :=
  (∑ i : Fin N, Z i d) / N

/-- Centered latent matrix `Z_c[i, d] = Z[i, d] - mean_d(Z)`. -/
noncomputable def vicregCenter {N D : ℕ} (Z : Fin N → Fin D → ℝ) : Matrix (Fin N) (Fin D) ℝ :=
  fun i d => Z i d - vicregMean Z d

/-- Feature-wise empirical variance. -/
noncomputable def vicregVar {N D : ℕ} (Z : Fin N → Fin D → ℝ) (d : Fin D) : ℝ :=
  (∑ i : Fin N, (Z i d - vicregMean Z d) ^ 2) / N

/-- Stabilized feature-wise standard deviation `√(var + ε)`. -/
noncomputable def vicregStd {N D : ℕ} (Z : Fin N → Fin D → ℝ) (ε : ℝ) (d : Fin D) : ℝ :=
  Real.sqrt (vicregVar Z d + ε)

theorem vicreg_std_pos {N D : ℕ} (Z : Fin N → Fin D → ℝ) {ε : ℝ} (hε : 0 < ε) (d : Fin D) :
    0 < vicregStd Z ε d := by
  unfold vicregStd
  have hvar : 0 ≤ vicregVar Z d := by
    unfold vicregVar
    exact div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) (Nat.cast_nonneg N)
  exact Real.sqrt_pos.mpr (by linarith)

theorem vicreg_std_ge_sqrt_eps {N D : ℕ} (Z : Fin N → Fin D → ℝ) {ε : ℝ} (_hε : 0 ≤ ε)
    (d : Fin D) :
    Real.sqrt ε ≤ vicregStd Z ε d := by
  unfold vicregStd
  have hvar : 0 ≤ vicregVar Z d := by
    unfold vicregVar
    exact div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) (Nat.cast_nonneg N)
  exact Real.sqrt_le_sqrt (by linarith)

/-- VICReg variance hinge loss across predicted and target projections. -/
noncomputable def vicregVarLoss {N D : ℕ} (Z_pred Z_tgt : Fin N → Fin D → ℝ) (γ ε : ℝ) : ℝ :=
  ((∑ d : Fin D, max 0 (γ - vicregStd Z_pred ε d)) / D +
    (∑ d : Fin D, max 0 (γ - vicregStd Z_tgt ε d)) / D) / 2

theorem vicreg_var_nonneg {N D : ℕ} (Z_pred Z_tgt : Fin N → Fin D → ℝ) (γ ε : ℝ) :
    0 ≤ vicregVarLoss Z_pred Z_tgt γ ε := by
  unfold vicregVarLoss
  have h1 : 0 ≤ (∑ d : Fin D, max 0 (γ - vicregStd Z_pred ε d)) / D :=
    div_nonneg (Finset.sum_nonneg fun d _ => le_max_left 0 _) (Nat.cast_nonneg D)
  have h2 : 0 ≤ (∑ d : Fin D, max 0 (γ - vicregStd Z_tgt ε d)) / D :=
    div_nonneg (Finset.sum_nonneg fun d _ => le_max_left 0 _) (Nat.cast_nonneg D)
  linarith

theorem vicreg_var_zero_iff {N D : ℕ} [NeZero D] (Z_pred Z_tgt : Fin N → Fin D → ℝ)
    (γ ε : ℝ) :
    vicregVarLoss Z_pred Z_tgt γ ε = 0 ↔
      ∀ d : Fin D, γ ≤ vicregStd Z_pred ε d ∧ γ ≤ vicregStd Z_tgt ε d := by
  have hD : (0 : ℝ) < D := Nat.cast_pos.mpr (NeZero.pos D)
  unfold vicregVarLoss
  have h1 : 0 ≤ (∑ d : Fin D, max 0 (γ - vicregStd Z_pred ε d)) / D :=
    div_nonneg (Finset.sum_nonneg fun d _ => le_max_left 0 _) hD.le
  have h2 : 0 ≤ (∑ d : Fin D, max 0 (γ - vicregStd Z_tgt ε d)) / D :=
    div_nonneg (Finset.sum_nonneg fun d _ => le_max_left 0 _) hD.le
  constructor
  · intro hzero d
    have hsum_zero : (∑ j : Fin D, max 0 (γ - vicregStd Z_pred ε j)) / D +
        (∑ j : Fin D, max 0 (γ - vicregStd Z_tgt ε j)) / D = 0 := by linarith
    have hp_zero : ∑ j : Fin D, max 0 (γ - vicregStd Z_pred ε j) = 0 := by
      have : (∑ j : Fin D, max 0 (γ - vicregStd Z_pred ε j)) / D = 0 := by linarith
      exact (div_eq_zero_iff.mp this).resolve_right hD.ne'
    have ht_zero : ∑ j : Fin D, max 0 (γ - vicregStd Z_tgt ε j) = 0 := by
      have : (∑ j : Fin D, max 0 (γ - vicregStd Z_tgt ε j)) / D = 0 := by linarith
      exact (div_eq_zero_iff.mp this).resolve_right hD.ne'
    have hp_d : max 0 (γ - vicregStd Z_pred ε d) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => le_max_left 0 _)).mp hp_zero d (Finset.mem_univ d)
    have ht_d : max 0 (γ - vicregStd Z_tgt ε d) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => le_max_left 0 _)).mp ht_zero d (Finset.mem_univ d)
    exact ⟨by linarith [le_max_right 0 (γ - vicregStd Z_pred ε d)],
           by linarith [le_max_right 0 (γ - vicregStd Z_tgt ε d)]⟩
  · intro h_all
    have hp_zero : ∑ d : Fin D, max 0 (γ - vicregStd Z_pred ε d) = 0 :=
      Finset.sum_eq_zero fun d _ => max_eq_left (sub_nonpos.mpr (h_all d).1)
    have ht_zero : ∑ d : Fin D, max 0 (γ - vicregStd Z_tgt ε d) = 0 :=
      Finset.sum_eq_zero fun d _ => max_eq_left (sub_nonpos.mpr (h_all d).2)
    rw [hp_zero, ht_zero]
    norm_num

/-- Empirical covariance matrix `(1 / max (N - 1) 1) • (Zcᵀ * Zc)`. -/
noncomputable def empCovMatrix {N D : ℕ} (Zc : Matrix (Fin N) (Fin D) ℝ) :
    Matrix (Fin D) (Fin D) ℝ :=
  ((1 : ℝ) / max ((N : ℝ) - 1) 1) • (Zcᵀ * Zc)

theorem empCov_isHermitian {N D : ℕ} (Zc : Matrix (Fin N) (Fin D) ℝ) :
    (empCovMatrix Zc).IsHermitian := by
  unfold empCovMatrix
  rw [Matrix.IsHermitian, Matrix.conjTranspose_smul, star_trivial, Matrix.conjTranspose_mul]
  simp [Matrix.conjTranspose_eq_transpose_of_trivial]

theorem empCov_posSemidef {N D : ℕ} (Zc : Matrix (Fin N) (Fin D) ℝ) :
    (empCovMatrix Zc).PosSemidef := by
  have h_symm : (Zcᵀ * Zc).IsHermitian := by
    rw [Matrix.IsHermitian, Matrix.conjTranspose_mul]
    simp [Matrix.conjTranspose_eq_transpose_of_trivial]
  have h_psd : (Zcᵀ * Zc).PosSemidef := by
    refine ⟨h_symm, fun x => ?_⟩
    have h_eq : star x ⬝ᵥ (Zcᵀ * Zc) *ᵥ x = ∑ i : Fin N, (Zc *ᵥ x) i ^ 2 := by
      rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose, star_trivial]
      simp [dotProduct, sq]
    rw [h_eq]
    exact Finset.sum_nonneg fun i _ => sq_nonneg _
  unfold empCovMatrix
  have h_nonneg : 0 ≤ (1 : ℝ) / max ((N : ℝ) - 1) 1 := by positivity
  refine ⟨empCov_isHermitian Zc, fun x => ?_⟩
  rw [Matrix.smul_mulVec_assoc, dotProduct_smul, smul_eq_mul]
  exact mul_nonneg h_nonneg (h_psd.2 x)

/-- Sum of squared off-diagonal entries of a square matrix. -/
def offDiagSqSum {D : ℕ} (C : Matrix (Fin D) (Fin D) ℝ) : ℝ :=
  ∑ i : Fin D, ∑ j : Fin D, if i ≠ j then (C i j) ^ 2 else 0

theorem offDiagSqSum_nonneg {D : ℕ} (C : Matrix (Fin D) (Fin D) ℝ) :
    0 ≤ offDiagSqSum C := by
  unfold offDiagSqSum
  refine Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => ?_
  split_ifs <;> positivity

/-- VICReg off-diagonal covariance decorrelation loss. -/
noncomputable def vicregCovLoss {N D : ℕ} (Zc_pred Zc_tgt : Matrix (Fin N) (Fin D) ℝ) : ℝ :=
  offDiagSqSum (empCovMatrix Zc_pred) / D + offDiagSqSum (empCovMatrix Zc_tgt) / D

theorem vicreg_cov_nonneg {N D : ℕ} (Zc_pred Zc_tgt : Matrix (Fin N) (Fin D) ℝ) :
    0 ≤ vicregCovLoss Zc_pred Zc_tgt := by
  unfold vicregCovLoss
  exact add_nonneg
    (div_nonneg (offDiagSqSum_nonneg _) (Nat.cast_nonneg D))
    (div_nonneg (offDiagSqSum_nonneg _) (Nat.cast_nonneg D))

/-- Total VICReg regularization loss. -/
noncomputable def vicregTotal {N D : ℕ} (Z_pred Z_tgt : Fin N → Fin D → ℝ)
    (w_sim w_var w_cov γ ε : ℝ) : ℝ :=
  w_sim * vicregSimLoss Z_pred Z_tgt +
    w_var * vicregVarLoss Z_pred Z_tgt γ ε +
    w_cov * vicregCovLoss (vicregCenter Z_pred) (vicregCenter Z_tgt)

theorem vicreg_total_nonneg {N D : ℕ} (Z_pred Z_tgt : Fin N → Fin D → ℝ)
    {w_sim w_var w_cov : ℝ} (h1 : 0 ≤ w_sim) (h2 : 0 ≤ w_var) (h3 : 0 ≤ w_cov)
    (γ ε : ℝ) :
    0 ≤ vicregTotal Z_pred Z_tgt w_sim w_var w_cov γ ε := by
  unfold vicregTotal
  exact add_nonneg
    (add_nonneg
      (mul_nonneg h1 (vicreg_sim_nonneg Z_pred Z_tgt))
      (mul_nonneg h2 (vicreg_var_nonneg Z_pred Z_tgt γ ε)))
    (mul_nonneg h3 (vicreg_cov_nonneg _ _))

end VICReg

section IntraAndThink

/-- Intra-scene inter-slot diversity hinge loss. -/
noncomputable def intraSceneLoss {B : ℕ} (intra_std : Fin B → ℝ) (τ_intra : ℝ) : ℝ :=
  (∑ b : Fin B, max 0 (τ_intra - intra_std b)) / B

theorem intraSceneLoss_nonneg {B : ℕ} (intra_std : Fin B → ℝ) (τ_intra : ℝ) :
    0 ≤ intraSceneLoss intra_std τ_intra := by
  unfold intraSceneLoss
  exact div_nonneg (Finset.sum_nonneg fun b _ => le_max_left 0 _) (Nat.cast_nonneg B)

theorem intraSceneLoss_zero_of_healthy {B : ℕ} (intra_std : Fin B → ℝ) (τ_intra : ℝ)
    (h_healthy : ∀ b : Fin B, τ_intra ≤ intra_std b) :
    intraSceneLoss intra_std τ_intra = 0 := by
  unfold intraSceneLoss
  have hsum : ∑ b : Fin B, max 0 (τ_intra - intra_std b) = 0 :=
    Finset.sum_eq_zero fun b _ => max_eq_left (sub_nonpos.mpr (h_healthy b))
  rw [hsum, zero_div]

/-- ThinkJEPA semantic alignment loss over batch `B`. -/
noncomputable def thinkAlignLoss {B : ℕ} {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (pred_think c_scene : Fin B → E) : ℝ :=
  (∑ b : Fin B, cosineLoss (pred_think b) (c_scene b)) / B

theorem thinkAlignLoss_nonneg {B : ℕ} {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (pred_think c_scene : Fin B → E)
    (h_nz : ∀ b : Fin B, pred_think b ≠ 0 ∧ c_scene b ≠ 0) :
    0 ≤ thinkAlignLoss pred_think c_scene := by
  unfold thinkAlignLoss
  refine div_nonneg (Finset.sum_nonneg fun b _ => ?_) (Nat.cast_nonneg B)
  exact (cosineLoss_bounds (h_nz b).1 (h_nz b).2).1

end IntraAndThink

section UnifiedLoss

/-- Unified 6-component Noema-JEPA v2 World Model Objective. -/
def noemaTotalLoss (w_pred w_sigreg w_temp w_intra w_think : ℝ)
    (L_pred L_vicreg L_sigreg L_temp L_intra L_think : ℝ) : ℝ :=
  w_pred * L_pred + L_vicreg + w_sigreg * L_sigreg +
    w_temp * L_temp + w_intra * L_intra + w_think * L_think

theorem noemaTotalLoss_nonneg {w_pred w_sigreg w_temp w_intra w_think : ℝ}
    (hw1 : 0 ≤ w_pred) (hw2 : 0 ≤ w_sigreg) (hw3 : 0 ≤ w_temp)
    (hw4 : 0 ≤ w_intra) (hw5 : 0 ≤ w_think)
    {L_pred L_vicreg L_sigreg L_temp L_intra L_think : ℝ}
    (hl1 : 0 ≤ L_pred) (hl2 : 0 ≤ L_vicreg) (hl3 : 0 ≤ L_sigreg)
    (hl4 : 0 ≤ L_temp) (hl5 : 0 ≤ L_intra) (hl6 : 0 ≤ L_think) :
    0 ≤ noemaTotalLoss w_pred w_sigreg w_temp w_intra w_think
      L_pred L_vicreg L_sigreg L_temp L_intra L_think := by
  unfold noemaTotalLoss
  positivity

end UnifiedLoss

end NoemaJEPA.Losses
