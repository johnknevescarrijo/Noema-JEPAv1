import Mathlib.Data.Real.Basic

/-!
# Relational Predictor, Action-Conditioned Rollout & Causal Independence

Formalization of Section 5 of the Noema-JEPA v2 specification,
`noema_jepa/models/predictor.py` (`CJEPAObjectPredictor`), and
`noema_jepa/models/noema_jepa.py` (`ThinkJEPABridge` / `NoemaJEPA.forward`):

1. **Spatial Inpainting Masking** (`maskSlots`):
   - Preserves visible slots (`mask_preserves_visible`)
   - Zero information leakage for occluded slots (`mask_occluded_indep`)
2. **Action-Conditioned Autoregressive Rollout** (`rolloutState`, `rolloutAutoregressive`):
   - Multi-step recurrence relation (`rollout_step_succ`)
3. **Vectorized Temporal Prediction Equivalence** (`forwardTemporal`):
   - Equivalence between vectorized batch evaluation over `t = 0 .. T-2` and
     step-by-step `predictNextStep` (`vectorized_temporal_equiv`)
4. **Causal Independence / Zero Future Leakage**:
   - SAVi video slot trajectory (`saviVideoTraj`) and per-frame ThinkJEPA projection
     at time `t` depend only on frames `s ≤ t` (`causal_no_future_leakage`,
     `think_per_frame_no_future_leakage`)
-/

namespace NoemaJEPA.Predictor

section Masking

variable {K D : ℕ}

/-- Masked slot inpainting input:
`if mask k then M_tok + P k else S k + P k`.
Corresponds to `torch.where(mask_expanded, mask_token, slots) + pos` in
`CJEPAObjectPredictor.forward`. -/
def maskSlots (S P : Fin K → Fin D → ℝ) (M_tok : Fin D → ℝ) (mask : Fin K → Bool) :
    Fin K → Fin D → ℝ :=
  fun k => if mask k then M_tok + P k else S k + P k

/-- Visible slots (`mask k = false`) preserve `S k + P k`. -/
theorem mask_preserves_visible (S P : Fin K → Fin D → ℝ) (M_tok : Fin D → ℝ)
    (mask : Fin K → Bool) {k : Fin K} (hk : mask k = false) :
    maskSlots S P M_tok mask k = S k + P k := by
  simp [maskSlots, hk]

/-- Occluded slots (`mask k = true`) are replaced by `M_tok + P k`. -/
theorem mask_occluded_eq_token (S P : Fin K → Fin D → ℝ) (M_tok : Fin D → ℝ)
    (mask : Fin K → Bool) {k : Fin K} (hk : mask k = true) :
    maskSlots S P M_tok mask k = M_tok + P k := by
  simp [maskSlots, hk]

/-- Zero information leakage: for any occluded slot (`mask k = true`),
changing `S` to any `S'` leaves the masked representation at index `k` unchanged. -/
theorem mask_occluded_indep (S S' P : Fin K → Fin D → ℝ) (M_tok : Fin D → ℝ)
    (mask : Fin K → Bool) {k : Fin K} (hk : mask k = true) :
    maskSlots S P M_tok mask k = maskSlots S' P M_tok mask k := by
  simp [maskSlots, hk]

end Masking

section TemporalRollout

variable {State Action Context : Type*}

/-- Action-conditioned single-step predictor `S_{t+1} = predictStep S_t a_t c_t`. -/
def predictNextStep (predictStep : State → Action → Context → State)
    (S : State) (a : Action) (c : Context) : State :=
  predictStep S a c

/-- Autoregressive rollout state after `h` steps starting from `S₀`. -/
def rolloutState (predictStep : State → Action → Context → State)
    (S₀ : State) (actions : ℕ → Action) (contexts : ℕ → Context) : ℕ → State
  | 0 => S₀
  | h + 1 => predictNextStep predictStep
      (rolloutState predictStep S₀ actions contexts h) (actions h) (contexts h)

/-- `H`-step autoregressive rollout trajectory `[S_hat_1, ..., S_hat_H]`.
Corresponds to `CJEPAObjectPredictor.rollout_autoregressive`. -/
def rolloutAutoregressive (predictStep : State → Action → Context → State)
    (S₀ : State) (actions : ℕ → Action) (contexts : ℕ → Context) (H : ℕ) :
    Fin H → State :=
  fun h => rolloutState predictStep S₀ actions contexts (h.val + 1)

/-- Recurrence property for each autoregressive step. -/
theorem rollout_step_succ (predictStep : State → Action → Context → State)
    (S₀ : State) (actions : ℕ → Action) (contexts : ℕ → Context) (h : ℕ) :
    rolloutState predictStep S₀ actions contexts (h + 1) =
      predictNextStep predictStep
        (rolloutState predictStep S₀ actions contexts h) (actions h) (contexts h) :=
  rfl

/-- Vectorized temporal prediction across `t = 0 .. T - 2`.
Corresponds to `CJEPAObjectPredictor.forward_temporal`. -/
def forwardTemporal (predictStep : State → Action → Context → State)
    (T : ℕ) (slotsSeq : Fin T → State) (actions : Fin T → Action)
    (contexts : Fin T → Context) : Fin (T - 1) → State :=
  fun t =>
    let idx : Fin T := ⟨t.val, Nat.lt_of_lt_of_le t.isLt (Nat.sub_le T 1)⟩
    predictNextStep predictStep (slotsSeq idx) (actions idx) (contexts idx)

/-- Equivalence between vectorized temporal prediction (`forwardTemporal`) and
step-by-step `predictNextStep` for every `t : Fin (T - 1)`. -/
theorem vectorized_temporal_equiv (predictStep : State → Action → Context → State)
    (T : ℕ) (slotsSeq : Fin T → State) (actions : Fin T → Action)
    (contexts : Fin T → Context) (t : Fin (T - 1)) :
    forwardTemporal predictStep T slotsSeq actions contexts t =
      predictNextStep predictStep
        (slotsSeq ⟨t.val, Nat.lt_of_lt_of_le t.isLt (Nat.sub_le T 1)⟩)
        (actions ⟨t.val, Nat.lt_of_lt_of_le t.isLt (Nat.sub_le T 1)⟩)
        (contexts ⟨t.val, Nat.lt_of_lt_of_le t.isLt (Nat.sub_le T 1)⟩) :=
  rfl

end TemporalRollout

section CausalIndependence

variable {Frame Feat Slots Think Emb : Type*}

/-- Causal SAVi video slot trajectory:
at `t = 0`, `slotStep (frameEnc (images 0)) initSlots`;
at `t + 1`, `slotStep (frameEnc (images (t + 1))) (trans (traj t))`.
Corresponds to `SpatialPatchEncoder(..., return_per_frame=True)` followed by
`SlotAttention.forward_video`. -/
def saviVideoTraj (frameEnc : Frame → Feat) (slotStep : Feat → Slots → Slots)
    (trans : Slots → Slots) (initSlots : Slots) (images : ℕ → Frame) : ℕ → Slots
  | 0 => slotStep (frameEnc (images 0)) initSlots
  | t + 1 => slotStep (frameEnc (images (t + 1)))
      (trans (saviVideoTraj frameEnc slotStep trans initSlots images t))

/-- Causal independence (zero future leakage) for SAVi video slot trajectories:
if two video sequences agree on all frames `s ≤ t`, then their slot states at
time `t` are identical, regardless of any future frames `t' > t`. -/
theorem causal_no_future_leakage (frameEnc : Frame → Feat)
    (slotStep : Feat → Slots → Slots) (trans : Slots → Slots) (initSlots : Slots)
    (images₁ images₂ : ℕ → Frame) (t : ℕ)
    (h_past : ∀ s : ℕ, s ≤ t → images₁ s = images₂ s) :
    saviVideoTraj frameEnc slotStep trans initSlots images₁ t =
      saviVideoTraj frameEnc slotStep trans initSlots images₂ t := by
  induction t with
  | zero =>
      simp [saviVideoTraj, h_past 0 (Nat.le_refl 0)]
  | succ t ih =>
      simp only [saviVideoTraj]
      rw [h_past (t + 1) (Nat.le_refl (t + 1))]
      rw [ih (fun s hs => h_past s (Nat.le_succ_of_le hs))]

/-- Per-frame ThinkJEPA semantic context projection has zero future leakage:
the projected context at time `t` depends only on `think t` (and at `t = 0`,
only on `think 0`). -/
theorem think_per_frame_no_future_leakage (thinkProj : Think → Emb)
    (think₁ think₂ : ℕ → Think) (t : ℕ)
    (h_past : ∀ s : ℕ, s ≤ t → think₁ s = think₂ s) :
    thinkProj (think₁ t) = thinkProj (think₂ t) := by
  rw [h_past t (Nat.le_refl t)]

end CausalIndependence

end NoemaJEPA.Predictor
