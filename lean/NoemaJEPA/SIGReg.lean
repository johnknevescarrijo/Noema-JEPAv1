import Mathlib.Analysis.MeanInequalitiesPow
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Spectrum

/-!
# Spectral Invariance & Log-Determinant Regularization (`SIGRegLoss`)

Formalization of Section 6.D of the Noema-JEPA v2 specification and
`noema_jepa/losses/vicreg.py` (`SIGRegLoss`):

1. **Classical Regularized Covariance (`C + ε • 1`)**:
   - `cov_reg_posDef`: `C.PosSemidef → 0 < ε → (C + ε • 1).PosDef`
   - `cov_reg_det_pos`: `0 < (C + ε • 1).det`
2. **Dual Gram Formulation & Spectral AM-GM / Jensen Inequality**:
   - `gramLeft`, `gramRight`: PSD (`normalized_gramLeft_posSemidef`,
     `normalized_gramRight_posSemidef`) and unit trace bound
     (`normalized_gramLeft_trace_le_one`, `normalized_gramRight_trace_le_one`)
   - `gram_reg_posDef`: `(1 + α • M).PosDef`
   - `gram_reg_det_ge_one`: `1 ≤ (1 + α • M).det`
   - `gram_reg_det_le_am_gm`: `(1 + α • M).det ≤ (1 + α / m) ^ m`
   - `sigreg_logdet_le_max`: `Real.log (1 + α • M).det ≤ m * Real.log (1 + α / m)`
   - `sigreg_spectral_penalty_nonneg`: `0 ≤ sigregSpectralPenalty M α`
   - `sigreg_spectral_penalty_zero_of_isotropic`: `sigregSpectralPenalty ((1/m) • 1) α = 0`
   - `sigreg_spectral_penalty_eq_zero_iff`: for `M.trace = 1`, `sigregSpectralPenalty M α = 0 ↔ M = ((1/m) • 1)`
3. **Pearson Off-Diagonal Decorrelation**:
   - `sigreg_decorr_nonneg`, `sigreg_decorr_zero_of_diag`
-/

namespace NoemaJEPA.SIGReg

open scoped BigOperators Matrix

private lemma isHermitian_smul_real {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.IsHermitian) (c : ℝ) : (c • A).IsHermitian := by
  rw [Matrix.IsHermitian, Matrix.conjTranspose_smul, star_trivial, hA.eq]

private lemma posSemidef_smul_real {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.PosSemidef) {c : ℝ} (hc : 0 ≤ c) : (c • A).PosSemidef := by
  refine ⟨isHermitian_smul_real hA.1 c, fun x => ?_⟩
  rw [Matrix.smul_mulVec_assoc, dotProduct_smul, smul_eq_mul]
  exact mul_nonneg hc (hA.2 x)

section ClassicalCovariance

/-- Classical regularized covariance `C + ε • 1` is strictly positive definite
whenever `C` is positive semidefinite and `ε > 0`. -/
theorem cov_reg_posDef {D : ℕ} (C : Matrix (Fin D) (Fin D) ℝ)
    (hC : C.PosSemidef) {ε : ℝ} (hε : 0 < ε) :
    (C + ε • (1 : Matrix (Fin D) (Fin D) ℝ)).PosDef := by
  have hH : (C + ε • (1 : Matrix (Fin D) (Fin D) ℝ)).IsHermitian :=
    hC.1.add (isHermitian_smul_real Matrix.isHermitian_one ε)
  refine ⟨hH, fun x hx => ?_⟩
  have h1 : 0 ≤ star x ⬝ᵥ C *ᵥ x := hC.2 x
  have h2 : 0 < star x ⬝ᵥ (ε • (1 : Matrix (Fin D) (Fin D) ℝ)) *ᵥ x := by
    rw [Matrix.smul_mulVec_assoc, Matrix.one_mulVec, dotProduct_smul, smul_eq_mul]
    have hxx : 0 < star x ⬝ᵥ x := by
      have h_eq : star x ⬝ᵥ x = ∑ i : Fin D, x i ^ 2 := by
        simp [dotProduct, sq]
      rw [h_eq]
      obtain ⟨i, hi⟩ := Function.ne_iff.mp hx
      exact Finset.sum_pos' (fun j _ => sq_nonneg (x j))
        ⟨i, Finset.mem_univ i, sq_pos_of_ne_zero hi⟩
    exact mul_pos hε hxx
  rw [Matrix.add_mulVec, dotProduct_add]
  linarith

/-- Determinant of `C + ε • 1` is strictly positive, ensuring `log det` is finite. -/
theorem cov_reg_det_pos {D : ℕ} (C : Matrix (Fin D) (Fin D) ℝ)
    (hC : C.PosSemidef) {ε : ℝ} (hε : 0 < ε) :
    0 < (C + ε • (1 : Matrix (Fin D) (Fin D) ℝ)).det :=
  (cov_reg_posDef C hC hε).det_pos

end ClassicalCovariance

section DualGramAndSpectral

/-- Left dual Gram matrix `(1 / N) • (Z_u * Z_uᵀ)`. -/
noncomputable def gramLeft {N D : ℕ} (Z_u : Matrix (Fin N) (Fin D) ℝ) :
    Matrix (Fin N) (Fin N) ℝ :=
  ((1 : ℝ) / N) • (Z_u * Z_uᵀ)

/-- Right dual Gram matrix `(1 / N) • (Z_uᵀ * Z_u)`. -/
noncomputable def gramRight {N D : ℕ} (Z_u : Matrix (Fin N) (Fin D) ℝ) :
    Matrix (Fin D) (Fin D) ℝ :=
  ((1 : ℝ) / N) • (Z_uᵀ * Z_u)

theorem normalized_gramLeft_posSemidef {N D : ℕ} (Z_u : Matrix (Fin N) (Fin D) ℝ) :
    (gramLeft Z_u).PosSemidef := by
  unfold gramLeft
  have h_herm : (Z_u * Z_uᵀ).IsHermitian := by
    rw [Matrix.IsHermitian, Matrix.conjTranspose_mul]
    simp [Matrix.conjTranspose_eq_transpose_of_trivial]
  have h_psd : (Z_u * Z_uᵀ).PosSemidef := by
    refine ⟨h_herm, fun x => ?_⟩
    have h_eq : star x ⬝ᵥ (Z_u * Z_uᵀ) *ᵥ x = ∑ d : Fin D, (Z_uᵀ *ᵥ x) d ^ 2 := by
      rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, star_trivial,
        ← Matrix.vecMul_transpose, Matrix.transpose_transpose]
      simp [dotProduct, sq]
    rw [h_eq]
    exact Finset.sum_nonneg fun d _ => sq_nonneg _
  exact posSemidef_smul_real h_psd (by positivity)

theorem normalized_gramRight_posSemidef {N D : ℕ} (Z_u : Matrix (Fin N) (Fin D) ℝ) :
    (gramRight Z_u).PosSemidef := by
  unfold gramRight
  have h_herm : (Z_uᵀ * Z_u).IsHermitian := by
    rw [Matrix.IsHermitian, Matrix.conjTranspose_mul]
    simp [Matrix.conjTranspose_eq_transpose_of_trivial]
  have h_psd : (Z_uᵀ * Z_u).PosSemidef := by
    refine ⟨h_herm, fun x => ?_⟩
    have h_eq : star x ⬝ᵥ (Z_uᵀ * Z_u) *ᵥ x = ∑ i : Fin N, (Z_u *ᵥ x) i ^ 2 := by
      rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose, star_trivial]
      simp [dotProduct, sq]
    rw [h_eq]
    exact Finset.sum_nonneg fun i _ => sq_nonneg _
  exact posSemidef_smul_real h_psd (by positivity)

theorem normalized_gramLeft_trace_le_one {N D : ℕ} [NeZero N]
    (Z_u : Matrix (Fin N) (Fin D) ℝ)
    (h_unit : ∀ i : Fin N, ∑ d : Fin D, (Z_u i d) ^ 2 ≤ 1) :
    (gramLeft Z_u).trace ≤ 1 := by
  have hN : (0 : ℝ) < N := Nat.cast_pos.mpr (NeZero.pos N)
  unfold gramLeft
  rw [Matrix.trace_smul, smul_eq_mul]
  have h_sum_sq : (Z_u * Z_uᵀ).trace ≤ N := by
    calc
      (Z_u * Z_uᵀ).trace
        = ∑ i : Fin N, ∑ d : Fin D, (Z_u i d) ^ 2 := by
            simp [Matrix.trace, Matrix.mul_apply, sq]
      _ ≤ ∑ _i : Fin N, (1 : ℝ) := Finset.sum_le_sum fun i _ => h_unit i
      _ = N := by simp
  calc
    (1 : ℝ) / N * (Z_u * Z_uᵀ).trace
      ≤ (1 : ℝ) / N * N := mul_le_mul_of_nonneg_left h_sum_sq (by positivity)
    _ = 1 := one_div_mul_cancel hN.ne'

theorem normalized_gramRight_trace_le_one {N D : ℕ} [NeZero N]
    (Z_u : Matrix (Fin N) (Fin D) ℝ)
    (h_unit : ∀ i : Fin N, ∑ d : Fin D, (Z_u i d) ^ 2 ≤ 1) :
    (gramRight Z_u).trace ≤ 1 := by
  have h_eq : (gramRight Z_u).trace = (gramLeft Z_u).trace := by
    unfold gramRight gramLeft
    rw [Matrix.trace_smul, Matrix.trace_smul, Matrix.trace_mul_comm]
  rw [h_eq]
  exact normalized_gramLeft_trace_le_one Z_u h_unit

/-- `1 + α • M` is strictly positive definite for `M.PosSemidef` and `α > 0`. -/
theorem gram_reg_posDef {m : ℕ} (M : Matrix (Fin m) (Fin m) ℝ)
    (hM : M.PosSemidef) {α : ℝ} (hα : 0 < α) :
    (1 + α • M).PosDef := by
  have h := cov_reg_posDef (α • M) (posSemidef_smul_real hM hα.le) (ε := 1) one_pos
  simpa [add_comm, one_smul] using h

private lemma unitary_conj_det {m : ℕ} (U : Matrix.unitaryGroup (Fin m) ℝ)
    (D : Matrix (Fin m) (Fin m) ℝ) :
    ((U : Matrix (Fin m) (Fin m) ℝ) * D * star (U : Matrix (Fin m) (Fin m) ℝ)).det = D.det := by
  have hUU : (U : Matrix (Fin m) (Fin m) ℝ) * star (U : Matrix (Fin m) (Fin m) ℝ) = 1 :=
    (Matrix.mem_unitaryGroup_iff).mp U.2
  rw [Matrix.det_mul, Matrix.det_mul]
  calc
    (U : Matrix (Fin m) (Fin m) ℝ).det * D.det * (star (U : Matrix (Fin m) (Fin m) ℝ)).det
      = ((U : Matrix (Fin m) (Fin m) ℝ).det * (star (U : Matrix (Fin m) (Fin m) ℝ)).det) * D.det := by
          ring
    _ = ((U : Matrix (Fin m) (Fin m) ℝ) * star (U : Matrix (Fin m) (Fin m) ℝ)).det * D.det := by
          rw [← Matrix.det_mul]
    _ = D.det := by rw [hUU, Matrix.det_one, one_mul]

private lemma gram_reg_det_eq_prod_eigenvalues {m : ℕ} (M : Matrix (Fin m) (Fin m) ℝ)
    (hM : M.PosSemidef) (α : ℝ) :
    (1 + α • M).det = ∏ i : Fin m, (1 + α * hM.1.eigenvalues i) := by
  let U := hM.1.eigenvectorUnitary
  have hspec : M = (U : Matrix (Fin m) (Fin m) ℝ) * Matrix.diagonal hM.1.eigenvalues *
      star (U : Matrix (Fin m) (Fin m) ℝ) := by
    simpa [RCLike.ofReal_real_eq_id, Function.comp_id] using hM.1.spectral_theorem
  have hUU : (U : Matrix (Fin m) (Fin m) ℝ) * star (U : Matrix (Fin m) (Fin m) ℝ) = 1 :=
    (Matrix.mem_unitaryGroup_iff).mp U.2
  have h_conj : 1 + α • M = (U : Matrix (Fin m) (Fin m) ℝ) *
      Matrix.diagonal (fun i => 1 + α * hM.1.eigenvalues i) *
      star (U : Matrix (Fin m) (Fin m) ℝ) := by
    have hdiag : (1 : Matrix (Fin m) (Fin m) ℝ) + α • Matrix.diagonal hM.1.eigenvalues =
        Matrix.diagonal (fun i => 1 + α * hM.1.eigenvalues i) := by
      ext i j
      by_cases hij : i = j <;> simp [hij]
    calc
      1 + α • M = (U : Matrix (Fin m) (Fin m) ℝ) * 1 * star (U : Matrix (Fin m) (Fin m) ℝ) +
          α • ((U : Matrix (Fin m) (Fin m) ℝ) * Matrix.diagonal hM.1.eigenvalues *
            star (U : Matrix (Fin m) (Fin m) ℝ)) := by
            conv_lhs => rw [hspec]
            rw [Matrix.mul_one, hUU]
      _ = (U : Matrix (Fin m) (Fin m) ℝ) *
            (1 + α • Matrix.diagonal hM.1.eigenvalues) *
            star (U : Matrix (Fin m) (Fin m) ℝ) := by
            simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_add, Matrix.add_mul]
      _ = (U : Matrix (Fin m) (Fin m) ℝ) *
            Matrix.diagonal (fun i => 1 + α * hM.1.eigenvalues i) *
            star (U : Matrix (Fin m) (Fin m) ℝ) := by rw [hdiag]
  rw [h_conj, unitary_conj_det, Matrix.det_diagonal]

private lemma trace_eq_sum_eigenvalues {m : ℕ} (M : Matrix (Fin m) (Fin m) ℝ)
    (hM : M.PosSemidef) :
    ∑ i : Fin m, hM.1.eigenvalues i = M.trace := by
  let U := hM.1.eigenvectorUnitary
  have hspec : M = (U : Matrix (Fin m) (Fin m) ℝ) * Matrix.diagonal hM.1.eigenvalues *
      star (U : Matrix (Fin m) (Fin m) ℝ) := by
    simpa [RCLike.ofReal_real_eq_id, Function.comp_id] using hM.1.spectral_theorem
  have hUU : star (U : Matrix (Fin m) (Fin m) ℝ) * (U : Matrix (Fin m) (Fin m) ℝ) = 1 :=
    (Matrix.mem_unitaryGroup_iff').mp U.2
  conv_rhs => rw [hspec]
  rw [Matrix.trace_mul_cycle, hUU, Matrix.one_mul, Matrix.trace_diagonal]

/-- Determinant of `1 + α • M` is at least `1`. -/
theorem gram_reg_det_ge_one {m : ℕ} (M : Matrix (Fin m) (Fin m) ℝ)
    (hM : M.PosSemidef) {α : ℝ} (hα : 0 < α) :
    1 ≤ (1 + α • M).det := by
  rw [gram_reg_det_eq_prod_eigenvalues M hM α]
  have h1 : (1 : ℝ) = ∏ _i : Fin m, (1 : ℝ) := by simp
  rw [h1]
  refine Finset.prod_le_prod (fun _ _ => zero_le_one) fun i _ => ?_
  have hμ : 0 ≤ hM.1.eigenvalues i := hM.eigenvalues_nonneg i
  nlinarith

/-- Spectral AM-GM bound: `det(1 + α • M) ≤ (1 + α / m) ^ m`
whenever `M.PosSemidef`, `M.trace ≤ 1`, and `α > 0`. -/
theorem gram_reg_det_le_am_gm {m : ℕ} [NeZero m] (M : Matrix (Fin m) (Fin m) ℝ)
    (hM : M.PosSemidef) (h_tr : M.trace ≤ 1) {α : ℝ} (hα : 0 < α) :
    (1 + α • M).det ≤ (1 + α / m) ^ m := by
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr (NeZero.pos m)
  rw [gram_reg_det_eq_prod_eigenvalues M hM α]
  have hw_sum : ∑ _i : Fin m, ((1 : ℝ) / m) = 1 := by
    simp [hm_pos.ne']
  have h_eig_nonneg : ∀ i : Fin m, 0 ≤ 1 + α * hM.1.eigenvalues i := fun i =>
    by linarith [mul_nonneg hα.le (hM.eigenvalues_nonneg i)]
  have h_amgm := Real.geom_mean_le_arith_mean_weighted Finset.univ
    (fun _ => (1 : ℝ) / m) (fun i => 1 + α * hM.1.eigenvalues i)
    (fun _ _ => by positivity) hw_sum (fun i _ => h_eig_nonneg i)
  have h_lhs : ∏ i : Fin m, (1 + α * hM.1.eigenvalues i) ^ ((1 : ℝ) / m) =
      (∏ i : Fin m, (1 + α * hM.1.eigenvalues i)) ^ ((1 : ℝ) / m) := by
    rw [Real.finset_prod_rpow _ _ (fun i _ => h_eig_nonneg i)]
  have h_sum_eig : ∑ i : Fin m, hM.1.eigenvalues i = M.trace :=
    trace_eq_sum_eigenvalues M hM
  have h_rhs : ∑ i : Fin m, ((1 : ℝ) / m) * (1 + α * hM.1.eigenvalues i) ≤ 1 + α / m := by
    calc
      ∑ i : Fin m, ((1 : ℝ) / m) * (1 + α * hM.1.eigenvalues i)
        = (∑ _i : Fin m, (1 : ℝ) / m) + (α / m) * ∑ i : Fin m, hM.1.eigenvalues i := by
            simp only [mul_add, Finset.sum_add_distrib, ← Finset.mul_sum,
              Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
            ring
      _ = 1 + (α / m) * M.trace := by rw [hw_sum, h_sum_eig]
      _ ≤ 1 + (α / m) * 1 := by gcongr
      _ = 1 + α / m := by rw [mul_one]
  have h_rpow : (∏ i : Fin m, (1 + α * hM.1.eigenvalues i)) ^ ((1 : ℝ) / m) ≤ 1 + α / m := by
    linarith [h_lhs, h_amgm, h_rhs]
  have h_prod_nonneg : 0 ≤ ∏ i : Fin m, (1 + α * hM.1.eigenvalues i) :=
    Finset.prod_nonneg fun i _ => h_eig_nonneg i
  have h_pow_le := Real.rpow_le_rpow (Real.rpow_nonneg h_prod_nonneg _) h_rpow hm_pos.le
  rw [← Real.rpow_mul h_prod_nonneg, one_div_mul_cancel hm_pos.ne', Real.rpow_one] at h_pow_le
  simpa [Real.rpow_natCast] using h_pow_le

/-- Log-determinant upper bound: `log det(1 + α • M) ≤ m * log(1 + α / m)`. -/
theorem sigreg_logdet_le_max {m : ℕ} [NeZero m] (M : Matrix (Fin m) (Fin m) ℝ)
    (hM : M.PosSemidef) (h_tr : M.trace ≤ 1) {α : ℝ} (hα : 0 < α) :
    Real.log (1 + α • M).det ≤ m * Real.log (1 + α / m) := by
  have hdet_pos : 0 < (1 + α • M).det := (gram_reg_posDef M hM hα).det_pos
  have hle := gram_reg_det_le_am_gm M hM h_tr hα
  have hlog := Real.log_le_log hdet_pos hle
  rwa [Real.log_pow] at hlog

/-- SIGReg spectral penalty: `(m * log(1 + α / m) - log det(1 + α • M)) / m`. -/
noncomputable def sigregSpectralPenalty {m : ℕ} (M : Matrix (Fin m) (Fin m) ℝ) (α : ℝ) : ℝ :=
  ((m : ℝ) * Real.log (1 + α / m) - Real.log (1 + α • M).det) / m

/-- SIGReg spectral penalty is always non-negative. -/
theorem sigreg_spectral_penalty_nonneg {m : ℕ} [NeZero m] (M : Matrix (Fin m) (Fin m) ℝ)
    (hM : M.PosSemidef) (h_tr : M.trace ≤ 1) {α : ℝ} (hα : 0 < α) :
    0 ≤ sigregSpectralPenalty M α := by
  unfold sigregSpectralPenalty
  exact div_nonneg (sub_nonneg.mpr (sigreg_logdet_le_max M hM h_tr hα)) (Nat.cast_nonneg m)

/-- Isotropic matrix `((1 : ℝ) / m) • 1` achieves exact zero spectral penalty. -/
theorem sigreg_spectral_penalty_zero_of_isotropic {m : ℕ} [NeZero m] (α : ℝ) :
    sigregSpectralPenalty (((1 : ℝ) / m) • (1 : Matrix (Fin m) (Fin m) ℝ)) α = 0 := by
  unfold sigregSpectralPenalty
  have hmat : (1 : Matrix (Fin m) (Fin m) ℝ) + α • (((1 : ℝ) / m) • (1 : Matrix (Fin m) (Fin m) ℝ)) =
      (1 + α / m) • (1 : Matrix (Fin m) (Fin m) ℝ) := by
    ext i j
    by_cases hij : i = j <;> simp [hij, mul_div_assoc, div_eq_mul_inv]
  rw [hmat, Matrix.det_smul, Matrix.det_one, mul_one, Fintype.card_fin, Real.log_pow, sub_self,
    zero_div]

/-- Converse characterization: when `M.trace = 1`, the spectral penalty is zero
if and only if `M = ((1 : ℝ) / m) • 1` (isotropic spectrum). -/
theorem sigreg_spectral_penalty_eq_zero_iff {m : ℕ} [NeZero m] (M : Matrix (Fin m) (Fin m) ℝ)
    (hM : M.PosSemidef) (h_tr : M.trace = 1) {α : ℝ} (hα : 0 < α) :
    sigregSpectralPenalty M α = 0 ↔ M = ((1 : ℝ) / m) • (1 : Matrix (Fin m) (Fin m) ℝ) := by
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr (NeZero.pos m)
  constructor
  · intro hzero
    unfold sigregSpectralPenalty at hzero
    have hlog_eq : Real.log (1 + α • M).det = (m : ℝ) * Real.log (1 + α / m) := by
      have hnum : (m : ℝ) * Real.log (1 + α / m) - Real.log (1 + α • M).det = 0 :=
        (div_eq_zero_iff.mp hzero).resolve_right hm_pos.ne'
      linarith
    have hdet_pos : 0 < (1 + α • M).det := (gram_reg_posDef M hM hα).det_pos
    have h1am_pos : 0 < (1 + α / m) ^ m := pow_pos (by positivity) m
    have hdet_eq : (1 + α • M).det = (1 + α / m) ^ m := by
      apply Real.log_injOn_pos hdet_pos h1am_pos
      rw [hlog_eq, Real.log_pow]
    rw [gram_reg_det_eq_prod_eigenvalues M hM α] at hdet_eq
    have h_sum_eig : ∑ i : Fin m, hM.1.eigenvalues i = 1 := by
      rw [trace_eq_sum_eigenvalues M hM, h_tr]
    have hw_sum : ∑ _i : Fin m, ((1 : ℝ) / m) = 1 := by simp [hm_pos.ne']
    have h_eig_nonneg : ∀ i : Fin m, 0 ≤ 1 + α * hM.1.eigenvalues i := fun i =>
      by linarith [mul_nonneg hα.le (hM.eigenvalues_nonneg i)]
    have h_lhs : ∏ i : Fin m, (1 + α * hM.1.eigenvalues i) ^ ((1 : ℝ) / m) =
        (1 + α / m) := by
      rw [Real.finset_prod_rpow _ _ (fun i _ => h_eig_nonneg i), hdet_eq,
        ← Real.rpow_natCast, ← Real.rpow_mul (by positivity), mul_one_div_cancel hm_pos.ne',
        Real.rpow_one]
    have h_rhs : ∑ i : Fin m, ((1 : ℝ) / m) * (1 + α * hM.1.eigenvalues i) = 1 + α / m := by
      calc
        ∑ i : Fin m, ((1 : ℝ) / m) * (1 + α * hM.1.eigenvalues i)
          = (∑ _i : Fin m, (1 : ℝ) / m) + (α / m) * ∑ i : Fin m, hM.1.eigenvalues i := by
              simp only [mul_add, Finset.sum_add_distrib, ← Finset.mul_sum,
                Finset.sum_const, Finset.card_fin, nsmul_eq_mul, one_div]
              ring
        _ = 1 + α / m := by rw [hw_sum, h_sum_eig, mul_one]
    have h_eq_mean : ∏ i : Fin m, (1 + α * hM.1.eigenvalues i) ^ ((1 : ℝ) / m) =
        ∑ i : Fin m, ((1 : ℝ) / m) * (1 + α * hM.1.eigenvalues i) := by
      rw [h_lhs, h_rhs]
    have h_all_eq := (Real.geom_mean_eq_arith_mean_weighted_iff' Finset.univ
      (fun _ => (1 : ℝ) / m) (fun i => 1 + α * hM.1.eigenvalues i)
      (fun _ _ => by positivity) hw_sum (fun i _ => h_eig_nonneg i)).mp h_eq_mean
    have h_eig_const : ∀ i : Fin m, hM.1.eigenvalues i = (1 : ℝ) / m := by
      intro i
      have h_j : ∀ j : Fin m, hM.1.eigenvalues j = hM.1.eigenvalues i := by
        intro j
        have hj := h_all_eq j (Finset.mem_univ j)
        have hi := h_all_eq i (Finset.mem_univ i)
        have : 1 + α * hM.1.eigenvalues j = 1 + α * hM.1.eigenvalues i := by linarith
        exact mul_left_cancel₀ hα.ne' (by linarith)
      have hsum_const : ∑ j : Fin m, hM.1.eigenvalues j = (m : ℝ) * hM.1.eigenvalues i := by
        simp [h_j]
      rw [h_sum_eig] at hsum_const
      exact eq_one_div_of_mul_eq_one_right hsum_const.symm
    let U := hM.1.eigenvectorUnitary
    have hspec : M = (U : Matrix (Fin m) (Fin m) ℝ) * Matrix.diagonal hM.1.eigenvalues *
        star (U : Matrix (Fin m) (Fin m) ℝ) := by
      simpa [RCLike.ofReal_real_eq_id, Function.comp_id] using hM.1.spectral_theorem
    have hdiag : Matrix.diagonal hM.1.eigenvalues = ((1 : ℝ) / m) • (1 : Matrix (Fin m) (Fin m) ℝ) := by
      ext i j
      by_cases hij : i = j <;> simp [hij, h_eig_const]
    have hUU : (U : Matrix (Fin m) (Fin m) ℝ) * star (U : Matrix (Fin m) (Fin m) ℝ) = 1 :=
      (Matrix.mem_unitaryGroup_iff).mp U.2
    rw [hspec, hdiag, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, hUU]
  · intro h_iso
    rw [h_iso]
    exact sigreg_spectral_penalty_zero_of_isotropic α

end DualGramAndSpectral

section PearsonDecorr

/-- Off-diagonal Pearson correlation penalty for regularized covariance `C_reg`. -/
noncomputable def sigregDecorr {D : ℕ} (C_reg : Matrix (Fin D) (Fin D) ℝ) (δ : ℝ) : ℝ :=
  ∑ i : Fin D, ∑ j : Fin D,
    if i ≠ j then (C_reg i j / Real.sqrt (C_reg i i * C_reg j j + δ)) ^ 2 else 0

theorem sigreg_decorr_nonneg {D : ℕ} (C_reg : Matrix (Fin D) (Fin D) ℝ) (δ : ℝ) :
    0 ≤ sigregDecorr C_reg δ := by
  unfold sigregDecorr
  refine Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => ?_
  split_ifs <;> positivity

theorem sigreg_decorr_zero_of_diag {D : ℕ} (d : Fin D → ℝ) (δ : ℝ) :
    sigregDecorr (Matrix.diagonal d) δ = 0 := by
  unfold sigregDecorr
  refine Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => ?_
  split_ifs with h
  · simp [Matrix.diagonal_apply_ne _ h]
  · rfl

end PearsonDecorr

end NoemaJEPA.SIGReg
