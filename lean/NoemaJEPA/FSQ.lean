import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Real.Basic

/-!
# Finite Scalar Quantization (FSQ) & Codebook Perplexity

Formalization of Section 2 of the Noema-JEPA v2 specification and
`noema_jepa/models/quantizer.py` (`FSQSlotQuantizer`):

1. **Codebook Size & Mixed-Radix Bijection** (`totalCodes`, `fsqEncode`, `fsqDecode`):
   - Default `(8, 5, 5, 5)` yields `1000` codes (`noema_default_total_codes`)
   - Bounds (`fsqEncode_lt_total`, `fsqDecode_lt`) and mutual inverses
     (`fsqDecode_encode`, `fsqEncode_decode`), establishing `fsqEquiv`
2. **Continuous Bounding via Scaled `tanh`** (`fsqHalfL`, `fsqOffset`, `fsqBound`):
   - `tanh_abs_lt_one`: strict `|Real.tanh x| < 1`
   - `fsqBound_bounds`: open bounds for `L ≥ 2`, `0 < ε < 1`
   - Concrete corollaries for `L = 8` (`(-4, 3)`) and `L = 5` (`(-2, 2)`)
3. **Residual Cold-Start Identity** (`fsqResidual`):
   - `fsq_zero_init_identity`
4. **Shannon Entropy & Codebook Perplexity** (`shannonEntropy`, `perplexity`):
   - `entropy_nonneg`, `entropy_le_log_card`, `perplexity_bounds`, `perplexity_uniform`
-/

namespace NoemaJEPA.FSQ

open scoped BigOperators

section CodebookBijection

/-- Total number of discrete FSQ codes `∏ L_i`. -/
def totalCodes (L : List ℕ) : ℕ :=
  L.prod

/-- Default Noema-JEPA v2 FSQ levels `(8, 5, 5, 5)` yield `1000` discrete codes. -/
theorem noema_default_total_codes : totalCodes [8, 5, 5, 5] = 1000 := by
  norm_num [totalCodes]

/-- Mixed-radix encoding of discrete per-channel digits `c` with respect to levels `L`. -/
def fsqEncode : List ℕ → List ℕ → ℕ
  | [], [] => 0
  | l :: ls, d :: ds => d + l * fsqEncode ls ds
  | _, _ => 0

/-- Mixed-radix decoding of a flat codebook index `idx` into per-channel digits. -/
def fsqDecode : List ℕ → ℕ → List ℕ
  | [], _ => []
  | l :: ls, idx => (idx % l) :: fsqDecode ls (idx / l)

/-- Any valid digit tuple `c` (`c_i < L_i`) encodes to an index strictly below `totalCodes L`. -/
theorem fsqEncode_lt_total {L c : List ℕ} (h : List.Forall₂ (· < ·) c L) :
    fsqEncode L c < totalCodes L := by
  induction h with
  | nil =>
      simp [fsqEncode, totalCodes]
  | @cons d l ds ls hd _ ih =>
      simp only [fsqEncode, totalCodes, List.prod_cons]
      have h_mul : l * fsqEncode ls ds + l ≤ l * ls.prod := by
        calc
          l * fsqEncode ls ds + l = l * (fsqEncode ls ds + 1) := by ring
          _ ≤ l * ls.prod := Nat.mul_le_mul_left l ih
      omega

/-- Every digit produced by `fsqDecode L idx` is strictly less than `L_i` when all `L_i > 0`. -/
theorem fsqDecode_lt (L : List ℕ) (hL : ∀ l ∈ L, 0 < l) (idx : ℕ) :
    List.Forall₂ (· < ·) (fsqDecode L idx) L := by
  induction L generalizing idx with
  | nil =>
      simp [fsqDecode]
  | cons l ls ih =>
      simp only [fsqDecode, List.forall₂_cons]
      have hl : 0 < l := hL l (by simp)
      have hls : ∀ m ∈ ls, 0 < m := fun m hm => hL m (by simp [hm])
      exact ⟨Nat.mod_lt idx hl, ih hls (idx / l)⟩

/-- Decoding after encoding recovers the original digit tuple. -/
theorem fsqDecode_encode {L c : List ℕ} (h : List.Forall₂ (· < ·) c L) :
    fsqDecode L (fsqEncode L c) = c := by
  induction h with
  | nil =>
      rfl
  | @cons d l ds ls hd _ ih =>
      have hl : 0 < l := Nat.zero_lt_of_lt hd
      simp only [fsqEncode, fsqDecode]
      have hmod : (d + l * fsqEncode ls ds) % l = d := by
        rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd]
      have hdiv : (d + l * fsqEncode ls ds) / l = fsqEncode ls ds := by
        rw [Nat.add_mul_div_left _ _ hl, Nat.div_eq_of_lt hd, Nat.zero_add]
      rw [hmod, hdiv, ih]

/-- Encoding after decoding recovers the original index `idx < totalCodes L`. -/
theorem fsqEncode_decode (L : List ℕ) (hL : ∀ l ∈ L, 0 < l) (idx : ℕ)
    (hidx : idx < totalCodes L) :
    fsqEncode L (fsqDecode L idx) = idx := by
  induction L generalizing idx with
  | nil =>
      simp only [totalCodes, List.prod_nil] at hidx
      have : idx = 0 := by omega
      subst this
      rfl
  | cons l ls ih =>
      have hl : 0 < l := hL l (by simp)
      have hls : ∀ m ∈ ls, 0 < m := fun m hm => hL m (by simp [hm])
      simp only [totalCodes, List.prod_cons] at hidx
      have hdiv_lt : idx / l < totalCodes ls := by
        rw [totalCodes]
        exact Nat.div_lt_of_lt_mul hidx
      simp only [fsqDecode, fsqEncode]
      rw [ih hls (idx / l) hdiv_lt]
      exact Nat.mod_add_div idx l

/-- Exact bijection between valid FSQ digit tuples and `Fin (totalCodes L)`. -/
def fsqEquiv (L : List ℕ) (hL : ∀ l ∈ L, 0 < l) :
    { c : List ℕ // List.Forall₂ (· < ·) c L } ≃ Fin (totalCodes L) where
  toFun c := ⟨fsqEncode L c.1, fsqEncode_lt_total c.2⟩
  invFun idx := ⟨fsqDecode L idx.1, fsqDecode_lt L hL idx.1⟩
  left_inv c := Subtype.ext (fsqDecode_encode c.2)
  right_inv idx := Fin.ext (fsqEncode_decode L hL idx.1 idx.2)

end CodebookBijection

section ContinuousBounding

/-- Mentzer et al. (2023) half-width `half_l = (L - 1) * (1 - ε) / 2`. -/
noncomputable def fsqHalfL (L : ℕ) (ε : ℝ) : ℝ :=
  ((L : ℝ) - 1) * (1 - ε) / 2

/-- Parity offset: `0` for odd `L`, `1 / 2` for even `L`. -/
noncomputable def fsqOffset (L : ℕ) : ℝ :=
  if L % 2 = 1 then 0 else 1 / 2

/-- Bounded continuous FSQ pre-rounding projection:
`tanh(z + shift) * half_l - offset`. -/
noncomputable def fsqBound (L : ℕ) (ε z shift : ℝ) : ℝ :=
  Real.tanh (z + shift) * fsqHalfL L ε - fsqOffset L

/-- Strict unit bound for `Real.tanh`: `|Real.tanh x| < 1` for all `x : ℝ`. -/
theorem tanh_abs_lt_one (x : ℝ) : |Real.tanh x| < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, abs_div]
  have hcosh_pos : 0 < Real.cosh x := Real.cosh_pos x
  rw [abs_of_pos hcosh_pos, div_lt_one hcosh_pos]
  have h_add : Real.cosh x + Real.sinh x = Real.exp x := Real.cosh_add_sinh x
  have h_sub : Real.cosh x - Real.sinh x = Real.exp (-x) := Real.cosh_sub_sinh x
  have h1 : 0 < Real.cosh x + Real.sinh x := by rw [h_add]; exact Real.exp_pos x
  have h2 : 0 < Real.cosh x - Real.sinh x := by rw [h_sub]; exact Real.exp_pos (-x)
  exact abs_lt.mpr ⟨by linarith, by linarith⟩

/-- Open interval bounds for `fsqBound` when `L ≥ 2` and `0 < ε < 1`. -/
theorem fsqBound_bounds (L : ℕ) (hL : 2 ≤ L) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < 1)
    (z shift : ℝ) :
    -((L : ℝ) - 1) / 2 - fsqOffset L < fsqBound L ε z shift ∧
      fsqBound L ε z shift < ((L : ℝ) - 1) / 2 - fsqOffset L := by
  have hL_ge : (2 : ℝ) ≤ (L : ℝ) := by exact_mod_cast hL
  have hL1_pos : 0 < (L : ℝ) - 1 := by linarith
  have h1mε_pos : 0 < 1 - ε := by linarith
  have h_half_pos : 0 < fsqHalfL L ε := by
    unfold fsqHalfL
    positivity
  have h_half_lt : fsqHalfL L ε < ((L : ℝ) - 1) / 2 := by
    unfold fsqHalfL
    have : ((L : ℝ) - 1) * (1 - ε) < (L : ℝ) - 1 := by
      nlinarith
    linarith
  have htanh : -1 < Real.tanh (z + shift) ∧ Real.tanh (z + shift) < 1 :=
    abs_lt.mp (tanh_abs_lt_one (z + shift))
  unfold fsqBound
  constructor <;> nlinarith

/-- Concrete Noema-JEPA v2 corollary for `L = 8` (even, `offset = 1/2`):
`fsqBound 8 ε z shift ∈ (-4, 3)`. -/
theorem fsqBound_eight_bounds {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < 1) (z shift : ℝ) :
    -4 < fsqBound 8 ε z shift ∧ fsqBound 8 ε z shift < 3 := by
  have h := fsqBound_bounds 8 (by decide) hε0 hε1 z shift
  have hoff : fsqOffset 8 = 1 / 2 := by norm_num [fsqOffset]
  rw [hoff] at h
  norm_num at h
  exact h

/-- Concrete Noema-JEPA v2 corollary for `L = 5` (odd, `offset = 0`):
`fsqBound 5 ε z shift ∈ (-2, 2)`. -/
theorem fsqBound_five_bounds {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < 1) (z shift : ℝ) :
    -2 < fsqBound 5 ε z shift ∧ fsqBound 5 ε z shift < 2 := by
  have h := fsqBound_bounds 5 (by decide) hε0 hε1 z shift
  have hoff : fsqOffset 5 = 0 := by norm_num [fsqOffset]
  rw [hoff] at h
  norm_num at h
  exact h

end ContinuousBounding

section Residual

variable {K D d_q : ℕ}

/-- Residual FSQ blend: `S + λ * (W_out z_q + b_out)`.
Corresponds to `slots_out = slots + self.residual_weight * z_proj`. -/
def fsqResidual (S : Fin K → Fin D → ℝ) (z_q : Fin K → Fin d_q → ℝ)
    (W_out : Matrix (Fin D) (Fin d_q) ℝ) (b_out : Fin D → ℝ) (lam : ℝ) :
    Fin K → Fin D → ℝ :=
  fun k d => S k d + lam * (Matrix.mulVec W_out (z_q k) d + b_out d)

/-- Exact cold-start identity when `(W_out = 0 ∧ b_out = 0)` or `lam = 0`. -/
theorem fsq_zero_init_identity (S : Fin K → Fin D → ℝ) (z_q : Fin K → Fin d_q → ℝ)
    (W_out : Matrix (Fin D) (Fin d_q) ℝ) (b_out : Fin D → ℝ) (lam : ℝ)
    (h : (W_out = 0 ∧ b_out = 0) ∨ lam = 0) :
    fsqResidual S z_q W_out b_out lam = S := by
  ext k d
  rcases h with ⟨rfl, rfl⟩ | rfl
  · simp [fsqResidual]
  · simp [fsqResidual]

end Residual

section EntropyAndPerplexity

/-- Shannon entropy `H(p) = - ∑ i, p_i * log(p_i)`. -/
noncomputable def shannonEntropy {M : ℕ} (p : Fin M → ℝ) : ℝ :=
  -∑ i : Fin M, p i * Real.log (p i)

/-- Codebook perplexity `exp(H(p))`. -/
noncomputable def perplexity {M : ℕ} (p : Fin M → ℝ) : ℝ :=
  Real.exp (shannonEntropy p)

/-- Shannon entropy is non-negative for any probability distribution `p`. -/
theorem entropy_nonneg {M : ℕ} (p : Fin M → ℝ)
    (h_nonneg : ∀ i : Fin M, 0 ≤ p i) (h_sum : ∑ i : Fin M, p i = 1) :
    0 ≤ shannonEntropy p := by
  unfold shannonEntropy
  rw [neg_nonneg]
  refine Finset.sum_nonpos fun i _ => ?_
  have hp_le : p i ≤ 1 := by
    calc
      p i ≤ ∑ j : Fin M, p j := Finset.single_le_sum (fun j _ => h_nonneg j) (Finset.mem_univ i)
      _ = 1 := h_sum
  rcases eq_or_lt_of_le (h_nonneg i) with hp0 | hp_pos
  · simp [← hp0]
  · exact mul_nonpos_of_nonneg_of_nonpos hp_pos.le (Real.log_nonpos hp_pos.le hp_le)

/-- Shannon entropy is bounded above by `log M`. -/
theorem entropy_le_log_card {M : ℕ} [NeZero M] (p : Fin M → ℝ)
    (h_nonneg : ∀ i : Fin M, 0 ≤ p i) (h_sum : ∑ i : Fin M, p i = 1) :
    shannonEntropy p ≤ Real.log (M : ℝ) := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (NeZero.pos M)
  have h_term : ∀ i : Fin M, -(p i * Real.log (p i)) - p i * Real.log (M : ℝ) ≤
      (1 : ℝ) / (M : ℝ) - p i := by
    intro i
    rcases eq_or_lt_of_le (h_nonneg i) with hp0 | hp_pos
    · simp only [← hp0, zero_mul, neg_zero, sub_zero]
      positivity
    · have hMp_pos : 0 < (M : ℝ) * p i := mul_pos hM_pos hp_pos
      have hlog : Real.log (1 / ((M : ℝ) * p i)) ≤ 1 / ((M : ℝ) * p i) - 1 :=
        Real.log_le_sub_one_of_pos (one_div_pos.mpr hMp_pos)
      have hmul : p i * Real.log (1 / ((M : ℝ) * p i)) ≤ p i * (1 / ((M : ℝ) * p i) - 1) :=
        mul_le_mul_of_nonneg_left hlog hp_pos.le
      have hlhs : p i * Real.log (1 / ((M : ℝ) * p i)) =
          -(p i * Real.log (p i)) - p i * Real.log (M : ℝ) := by
        rw [one_div, Real.log_inv, Real.log_mul hM_pos.ne' hp_pos.ne']
        ring
      have hrhs : p i * (1 / ((M : ℝ) * p i) - 1) = (1 : ℝ) / (M : ℝ) - p i := by
        field_simp [hp_pos.ne', hM_pos.ne']
        ring
      linarith
  have h_sum_le : ∑ i : Fin M, (-(p i * Real.log (p i)) - p i * Real.log (M : ℝ)) ≤
      ∑ i : Fin M, ((1 : ℝ) / (M : ℝ) - p i) :=
    Finset.sum_le_sum fun i _ => h_term i
  have hrhs_zero : ∑ i : Fin M, ((1 : ℝ) / (M : ℝ) - p i) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_fin, nsmul_eq_mul,
      mul_one_div_cancel hM_pos.ne', h_sum, sub_self]
  have hlhs_eq : ∑ i : Fin M, (-(p i * Real.log (p i)) - p i * Real.log (M : ℝ)) =
      shannonEntropy p - Real.log (M : ℝ) := by
    rw [Finset.sum_sub_distrib, Finset.sum_neg_distrib, ← Finset.sum_mul, h_sum, one_mul]
    rfl
  linarith

/-- Codebook perplexity is bounded in `[1, M]`. -/
theorem perplexity_bounds {M : ℕ} [NeZero M] (p : Fin M → ℝ)
    (h_nonneg : ∀ i : Fin M, 0 ≤ p i) (h_sum : ∑ i : Fin M, p i = 1) :
    1 ≤ perplexity p ∧ perplexity p ≤ (M : ℝ) := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (NeZero.pos M)
  unfold perplexity
  constructor
  · calc
      (1 : ℝ) = Real.exp 0 := Real.exp_zero.symm
      _ ≤ Real.exp (shannonEntropy p) := Real.exp_le_exp.mpr (entropy_nonneg p h_nonneg h_sum)
  · calc
      Real.exp (shannonEntropy p) ≤ Real.exp (Real.log (M : ℝ)) :=
        Real.exp_le_exp.mpr (entropy_le_log_card p h_nonneg h_sum)
      _ = (M : ℝ) := Real.exp_log hM_pos

/-- Uniform distribution achieves maximum perplexity `M`. -/
theorem perplexity_uniform {M : ℕ} [NeZero M] :
    perplexity (fun _ : Fin M => (1 : ℝ) / (M : ℝ)) = (M : ℝ) := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (NeZero.pos M)
  unfold perplexity shannonEntropy
  have h_ent : -∑ _i : Fin M, ((1 : ℝ) / (M : ℝ)) * Real.log ((1 : ℝ) / (M : ℝ)) =
      Real.log (M : ℝ) := by
    rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul, one_div, Real.log_inv]
    field_simp [hM_pos.ne']
  rw [h_ent, Real.exp_log hM_pos]

end EntropyAndPerplexity

end NoemaJEPA.FSQ
