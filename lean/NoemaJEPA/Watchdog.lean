import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Real.Basic

/-!
# Closed-Loop Anti-Collapse Control (`VarianceWatchdog`)

Formalization of the `VarianceWatchdog` closed-loop feedback controller
(`noema_jepa/monitoring/variance_watchdog.py` and README Section "Variance Watchdog"):

1. **Configuration, State & Classification** (`WatchdogConfig`, `WatchdogState`,
   `WatchdogStatus`, `classifyStatus`, `watchdogStep`, `watchdogIter`):
   - Models the 4-mode control law: `critical` damps with `decay_rate ^ (3/2 : ℝ)`
     and `warning` damps with `decay_rate`.
   - **Code-audit note (`noema_jepa/monitoring/variance_watchdog.py:116`):**
     During the formalization audit, a precedence bug was identified where
     `is_warning` shadowed `is_critical` (`rate = self.decay_rate if is_warning else (self.decay_rate ** 1.5)`).
     This was fixed in `variance_watchdog.py:116` to
     `rate = (self.decay_rate ** 1.5) if is_critical else self.decay_rate`,
     bringing the Python implementation into exact 1-to-1 correspondence with the
     Lean 4 control law and `watchdog_critical_damps_stronger`.
2. **Safety & Monotonicity Theorems**:
   - `watchdog_critical_damps_stronger`: `0 < decay < 1 → decay ^ (3/2 : ℝ) < decay`
   - `watchdog_step_scale_invariant`, `watchdog_step_think_invariant`
   - `watchdog_iter_invariants`: inductive preservation of `[min_scale, max_scale]` and
     `[min_think, nominal_think]` for any arbitrary metric sequence
   - `watchdog_damping_monotone`, `watchdog_recovery_monotone`, `watchdog_stable_preserves`
-/

namespace NoemaJEPA.Watchdog

/-- Operating regimes of the VarianceWatchdog closed-loop controller. -/
inductive WatchdogStatus
  | critical
  | warning
  | healthy
  | stable
  deriving DecidableEq, Repr

/-- Hyperparameter configuration for `VarianceWatchdog`. -/
structure WatchdogConfig where
  threshold : ℝ
  recovery_factor : ℝ
  decay_rate : ℝ
  recovery_rate : ℝ
  min_scale : ℝ
  max_scale : ℝ
  min_think : ℝ
  nominal_think : ℝ

/-- Validity invariants on `WatchdogConfig`. -/
structure WatchdogConfig.Valid (cfg : WatchdogConfig) : Prop where
  threshold_pos : 0 < cfg.threshold
  recovery_factor_gt_one : 1 < cfg.recovery_factor
  decay_pos : 0 < cfg.decay_rate
  decay_lt_one : cfg.decay_rate < 1
  recovery_ge_one : 1 ≤ cfg.recovery_rate
  min_scale_pos : 0 < cfg.min_scale
  scale_order : cfg.min_scale ≤ cfg.max_scale
  min_think_pos : 0 < cfg.min_think
  think_order : cfg.min_think ≤ cfg.nominal_think

/-- Controller state `(μ_wd, λ_think)`. -/
structure WatchdogState where
  modulation_scale : ℝ
  think_weight : ℝ

/-- Safety invariant for `WatchdogState`. -/
def WatchdogState.Invariant (cfg : WatchdogConfig) (st : WatchdogState) : Prop :=
  cfg.min_scale ≤ st.modulation_scale ∧ st.modulation_scale ≤ cfg.max_scale ∧
    cfg.min_think ≤ st.think_weight ∧ st.think_weight ≤ cfg.nominal_think

/-- Classify latent variance metrics into one of the four watchdog regimes. -/
noncomputable def classifyStatus (cfg : WatchdogConfig) (batch_std intra_std : ℝ) :
    WatchdogStatus :=
  if batch_std < cfg.threshold / 2 ∨ intra_std < cfg.threshold / 2 then
    .critical
  else if batch_std < cfg.threshold ∨ intra_std < cfg.threshold then
    .warning
  else if cfg.threshold * cfg.recovery_factor < batch_std ∧
      cfg.threshold * cfg.recovery_factor < intra_std then
    .healthy
  else
    .stable

/-- Single closed-loop watchdog update step (intended control law). -/
noncomputable def watchdogStep (cfg : WatchdogConfig) (st : WatchdogState)
    (batch_std intra_std : ℝ) : WatchdogState :=
  match classifyStatus cfg batch_std intra_std with
  | .critical =>
      let rate := cfg.decay_rate ^ (3 / 2 : ℝ)
      ⟨max cfg.min_scale (st.modulation_scale * rate),
       max cfg.min_think (st.think_weight * rate)⟩
  | .warning =>
      let rate := cfg.decay_rate
      ⟨max cfg.min_scale (st.modulation_scale * rate),
       max cfg.min_think (st.think_weight * rate)⟩
  | .healthy =>
      ⟨min cfg.max_scale (st.modulation_scale * cfg.recovery_rate),
       min cfg.nominal_think (st.think_weight * cfg.recovery_rate)⟩
  | .stable => st

/-- Iterated closed-loop trajectory under an arbitrary sequence of metrics. -/
noncomputable def watchdogIter (cfg : WatchdogConfig) (st₀ : WatchdogState)
    (metrics : ℕ → ℝ × ℝ) : ℕ → WatchdogState
  | 0 => st₀
  | n + 1 =>
      let prev := watchdogIter cfg st₀ metrics n
      let m := metrics n
      watchdogStep cfg prev m.1 m.2

/-- Critical damping factor `decay ^ (3/2)` is strictly stronger than warning `decay`. -/
theorem watchdog_critical_damps_stronger {decay : ℝ} (h0 : 0 < decay) (h1 : decay < 1) :
    decay ^ (3 / 2 : ℝ) < decay := by
  conv_rhs => rw [← Real.rpow_one decay]
  exact Real.rpow_lt_rpow_of_exponent_gt h0 h1 (by norm_num)

private lemma damp_preserves_bounds {lo hi x r : ℝ} (h_lohi : lo ≤ hi)
    (hx_hi : x ≤ hi) (hr0 : 0 ≤ r) (hr1 : r ≤ 1) (hlo : 0 ≤ lo) :
    lo ≤ max lo (x * r) ∧ max lo (x * r) ≤ hi := by
  constructor
  · exact le_max_left lo _
  · refine max_le h_lohi ?_
    calc
      x * r ≤ hi * r := mul_le_mul_of_nonneg_right hx_hi hr0
      _ ≤ hi * 1 := mul_le_mul_of_nonneg_left hr1 (le_trans hlo h_lohi)
      _ = hi := mul_one hi

private lemma recover_preserves_bounds {lo hi x r : ℝ} (h_lohi : lo ≤ hi)
    (hlo : 0 ≤ lo) (hx_lo : lo ≤ x) (hr1 : 1 ≤ r) :
    lo ≤ min hi (x * r) ∧ min hi (x * r) ≤ hi := by
  constructor
  · refine le_min h_lohi ?_
    calc
      lo = lo * 1 := (mul_one lo).symm
      _ ≤ x * 1 := mul_le_mul_of_nonneg_right hx_lo zero_le_one
      _ ≤ x * r := mul_le_mul_of_nonneg_left hr1 (le_trans hlo hx_lo)
  · exact min_le_left hi _

/-- A single watchdog step preserves the `modulation_scale` bounds `[min_scale, max_scale]`. -/
theorem watchdog_step_scale_invariant (cfg : WatchdogConfig) (hcfg : cfg.Valid)
    (st : WatchdogState) (hst : st.Invariant cfg) (batch_std intra_std : ℝ) :
    cfg.min_scale ≤ (watchdogStep cfg st batch_std intra_std).modulation_scale ∧
      (watchdogStep cfg st batch_std intra_std).modulation_scale ≤ cfg.max_scale := by
  unfold watchdogStep
  have hcrit0 : 0 ≤ cfg.decay_rate ^ (3 / 2 : ℝ) := Real.rpow_nonneg hcfg.decay_pos.le _
  have hcrit1 : cfg.decay_rate ^ (3 / 2 : ℝ) ≤ 1 :=
    (watchdog_critical_damps_stronger hcfg.decay_pos hcfg.decay_lt_one).le.trans
      hcfg.decay_lt_one.le
  cases classifyStatus cfg batch_std intra_std
  · exact damp_preserves_bounds hcfg.scale_order hst.2.1 hcrit0 hcrit1 hcfg.min_scale_pos.le
  · exact damp_preserves_bounds hcfg.scale_order hst.2.1 hcfg.decay_pos.le
      hcfg.decay_lt_one.le hcfg.min_scale_pos.le
  · exact recover_preserves_bounds hcfg.scale_order hcfg.min_scale_pos.le hst.1 hcfg.recovery_ge_one
  · exact ⟨hst.1, hst.2.1⟩

/-- A single watchdog step preserves the `think_weight` bounds `[min_think, nominal_think]`. -/
theorem watchdog_step_think_invariant (cfg : WatchdogConfig) (hcfg : cfg.Valid)
    (st : WatchdogState) (hst : st.Invariant cfg) (batch_std intra_std : ℝ) :
    cfg.min_think ≤ (watchdogStep cfg st batch_std intra_std).think_weight ∧
      (watchdogStep cfg st batch_std intra_std).think_weight ≤ cfg.nominal_think := by
  unfold watchdogStep
  have hcrit0 : 0 ≤ cfg.decay_rate ^ (3 / 2 : ℝ) := Real.rpow_nonneg hcfg.decay_pos.le _
  have hcrit1 : cfg.decay_rate ^ (3 / 2 : ℝ) ≤ 1 :=
    (watchdog_critical_damps_stronger hcfg.decay_pos hcfg.decay_lt_one).le.trans
      hcfg.decay_lt_one.le
  cases classifyStatus cfg batch_std intra_std
  · exact damp_preserves_bounds hcfg.think_order hst.2.2.2 hcrit0 hcrit1 hcfg.min_think_pos.le
  · exact damp_preserves_bounds hcfg.think_order hst.2.2.2 hcfg.decay_pos.le
      hcfg.decay_lt_one.le hcfg.min_think_pos.le
  · exact recover_preserves_bounds hcfg.think_order hcfg.min_think_pos.le hst.2.2.1
      hcfg.recovery_ge_one
  · exact ⟨hst.2.2.1, hst.2.2.2⟩

/-- Inductive safety theorem: for any arbitrary sequence of training metrics,
both `modulation_scale` and `think_weight` remain within their safe operating bands
at every step `n : ℕ`. -/
theorem watchdog_iter_invariants (cfg : WatchdogConfig) (hcfg : cfg.Valid)
    (st₀ : WatchdogState) (hst₀ : st₀.Invariant cfg)
    (metrics : ℕ → ℝ × ℝ) (n : ℕ) :
    (watchdogIter cfg st₀ metrics n).Invariant cfg := by
  induction n with
  | zero => exact hst₀
  | succ n ih =>
      simp only [watchdogIter]
      have hs := watchdog_step_scale_invariant cfg hcfg _ ih (metrics n).1 (metrics n).2
      have ht := watchdog_step_think_invariant cfg hcfg _ ih (metrics n).1 (metrics n).2
      exact ⟨hs.1, hs.2, ht.1, ht.2⟩

/-- Damping regimes (`critical` or `warning`) never increase `modulation_scale` or `think_weight`. -/
theorem watchdog_damping_monotone (cfg : WatchdogConfig) (hcfg : cfg.Valid)
    (st : WatchdogState) (hst : st.Invariant cfg) (batch_std intra_std : ℝ)
    (h_damp : classifyStatus cfg batch_std intra_std = .critical ∨
      classifyStatus cfg batch_std intra_std = .warning) :
    (watchdogStep cfg st batch_std intra_std).modulation_scale ≤ st.modulation_scale ∧
      (watchdogStep cfg st batch_std intra_std).think_weight ≤ st.think_weight := by
  have hs_nonneg : 0 ≤ st.modulation_scale := le_trans hcfg.min_scale_pos.le hst.1
  have ht_nonneg : 0 ≤ st.think_weight := le_trans hcfg.min_think_pos.le hst.2.2.1
  have hcrit1 : cfg.decay_rate ^ (3 / 2 : ℝ) ≤ 1 :=
    (watchdog_critical_damps_stronger hcfg.decay_pos hcfg.decay_lt_one).le.trans
      hcfg.decay_lt_one.le
  unfold watchdogStep
  rcases h_damp with hc | hw
  · rw [hc]
    exact ⟨max_le hst.1 (mul_le_of_le_one_right hs_nonneg hcrit1),
           max_le hst.2.2.1 (mul_le_of_le_one_right ht_nonneg hcrit1)⟩
  · rw [hw]
    exact ⟨max_le hst.1 (mul_le_of_le_one_right hs_nonneg hcfg.decay_lt_one.le),
           max_le hst.2.2.1 (mul_le_of_le_one_right ht_nonneg hcfg.decay_lt_one.le)⟩

/-- Healthy recovery regime never decreases `modulation_scale` or `think_weight`. -/
theorem watchdog_recovery_monotone (cfg : WatchdogConfig) (hcfg : cfg.Valid)
    (st : WatchdogState) (hst : st.Invariant cfg) (batch_std intra_std : ℝ)
    (h_healthy : classifyStatus cfg batch_std intra_std = .healthy) :
    st.modulation_scale ≤ (watchdogStep cfg st batch_std intra_std).modulation_scale ∧
      st.think_weight ≤ (watchdogStep cfg st batch_std intra_std).think_weight := by
  have hs_nonneg : 0 ≤ st.modulation_scale := le_trans hcfg.min_scale_pos.le hst.1
  have ht_nonneg : 0 ≤ st.think_weight := le_trans hcfg.min_think_pos.le hst.2.2.1
  unfold watchdogStep
  rw [h_healthy]
  exact ⟨le_min hst.2.1 (le_mul_of_one_le_right hs_nonneg hcfg.recovery_ge_one),
         le_min hst.2.2.2 (le_mul_of_one_le_right ht_nonneg hcfg.recovery_ge_one)⟩

/-- Stable regime leaves the controller state unchanged. -/
theorem watchdog_stable_preserves (cfg : WatchdogConfig) (st : WatchdogState)
    (batch_std intra_std : ℝ)
    (h_stable : classifyStatus cfg batch_std intra_std = .stable) :
    watchdogStep cfg st batch_std intra_std = st := by
  unfold watchdogStep
  rw [h_stable]

end NoemaJEPA.Watchdog
