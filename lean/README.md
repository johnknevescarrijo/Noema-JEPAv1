# Noema-JEPA v2 — Formalização Matemática em Lean 4 + Mathlib4

Este diretório contém a formalização matemática completa dos componentes centrais do **Noema-JEPA v2** em **Lean 4 (`v4.16.0`)** sobre **Mathlib4 (`v4.16.0`)**, com **zero `sorry`**, **zero `admit`** e **zero axiomas customizados**.

## Catálogo de Módulos (8 Módulos + Auditoria)

| Módulo | Componente Python / Seção README | Principais Teoremas Provados |
| :--- | :--- | :--- |
| [`NoemaJEPA/SlotAttention.lean`](NoemaJEPA/SlotAttention.lean) | `noema_jepa/models/encoder.py` (`SlotAttention`, Seção 1) | `softmax_pos`, `softmax_sum_one`, `softmax_le_one`, `softmax_shift_invariant`, `renorm_denom_pos`, `renorm_pos`, `renorm_le_one`, `renorm_sum_one`, `aggregate_norm_le`, `savi_zero_init_identity` |
| [`NoemaJEPA/Predictor.lean`](NoemaJEPA/Predictor.lean) | `noema_jepa/models/predictor.py` (`CJEPAObjectPredictor`, Seção 5) & `noema_jepa.py` | `mask_preserves_visible`, `mask_occluded_eq_token`, `mask_occluded_indep`, `rollout_step_succ`, `vectorized_temporal_equiv`, `causal_no_future_leakage`, `think_per_frame_no_future_leakage` |
| [`NoemaJEPA/FSQ.lean`](NoemaJEPA/FSQ.lean) | `noema_jepa/models/quantizer.py` (`FSQSlotQuantizer`, Seção 2) | `noema_default_total_codes` (`1000`), `fsqEncode_lt_total`, `fsqDecode_lt`, `fsqDecode_encode`, `fsqEncode_decode`, `fsqEquiv`, `tanh_abs_lt_one`, `fsqBound_bounds`, `fsqBound_eight_bounds` (`(-4, 3)`), `fsqBound_five_bounds` (`(-2, 2)`), `fsq_zero_init_identity`, `entropy_nonneg`, `entropy_le_log_card`, `perplexity_bounds`, `perplexity_uniform` |
| [`NoemaJEPA/FiLM.lean`](NoemaJEPA/FiLM.lean) | `noema_jepa/models/film.py` (`ZeroInitResidualFiLM`, Seção 3) | `sigmoid_pos`, `sigmoid_lt_one`, `film_zero_init_identity`, `film_zero_watchdog_identity`, `film_zero_alpha_identity`, `film_scale_bounds`, `film_scale_pos`, `film_perturbation_bound` |
| [`NoemaJEPA/EMA.lean`](NoemaJEPA/EMA.lean) | `noema_jepa/models/noema_jepa.py` (`update_ema`, Seção 4) | `ema_schedule_at_zero`, `ema_schedule_at_end`, `ema_schedule_bounds`, `ema_schedule_monotone`, `ema_fixed_point`, `ema_step_gap_contraction`, `ema_step_velocity_bound`, `ema_iter_constant_student`, `ema_iter_tendsto` |
| [`NoemaJEPA/Losses.lean`](NoemaJEPA/Losses.lean) | `noema_jepa/losses/vicreg.py` (`VICRegLoss`, `NoemaWorldModelLoss`, Seção 6) | `smoothL1_nonneg`, `smoothL1_symm`, `smoothL1_eq_zero_iff`, `smoothL1_le_half_sq`, `smoothL1_continuous`, `cosineSim_bounds`, `cosineLoss_bounds`, `cosineLoss_self`, `cosineLoss_pos_smul`, `hybridPredLoss_nonneg`, `hybridPredLoss_self`, `rolloutWeight_pos`, `rolloutWeight_sum_one`, `rolloutWeight_antitone`, `rolloutLoss_nonneg`, `vicreg_sim_nonneg`, `vicreg_std_pos`, `vicreg_var_nonneg`, `vicreg_var_zero_iff`, `vicreg_cov_nonneg`, `vicreg_total_nonneg`, `empCov_isHermitian`, `empCov_posSemidef`, `intraSceneLoss_nonneg`, `intraSceneLoss_zero_of_healthy`, `thinkAlignLoss_nonneg`, `noemaTotalLoss_nonneg` |
| [`NoemaJEPA/SIGReg.lean`](NoemaJEPA/SIGReg.lean) | `noema_jepa/losses/vicreg.py` (`SIGRegLoss`, Seção 6.D) | `cov_reg_posDef`, `cov_reg_det_pos`, `normalized_gramLeft_posSemidef`, `normalized_gramRight_posSemidef`, `normalized_gramLeft_trace_le_one`, `normalized_gramRight_trace_le_one`, `gram_reg_posDef`, `gram_reg_det_ge_one`, `gram_reg_det_le_am_gm`, `sigreg_logdet_le_max`, `sigreg_spectral_penalty_nonneg`, `sigreg_spectral_penalty_zero_of_isotropic`, `sigreg_spectral_penalty_eq_zero_iff`, `sigreg_decorr_nonneg`, `sigreg_decorr_zero_of_diag` |
| [`NoemaJEPA/Watchdog.lean`](NoemaJEPA/Watchdog.lean) | `noema_jepa/monitoring/variance_watchdog.py` (`VarianceWatchdog`) | `watchdog_critical_damps_stronger`, `watchdog_step_scale_invariant`, `watchdog_step_think_invariant`, `watchdog_iter_invariants`, `watchdog_damping_monotone`, `watchdog_recovery_monotone`, `watchdog_stable_preserves` |
| [`NoemaJEPA/Audit.lean`](NoemaJEPA/Audit.lean) | Auditoria de axiomas | Executa `#print axioms` nos principais teoremas de todos os 8 módulos |

## Como Compilar e Auditar

```bash
cd lean
export PATH="$HOME/.elan/bin:$PATH"

# Baixar cache pré-compilado do Mathlib4 (recomendado antes do primeiro build)
lake exe cache get

# Compilar todos os módulos
lake build

# Auditar axiomas (deve exibir apenas propext, Classical.choice, Quot.sound)
lake env lean NoemaJEPA/Audit.lean
```

## Nota Técnica de Auditoria (`variance_watchdog.py:116`)

Durante a formalização de [`NoemaJEPA/Watchdog.lean`](NoemaJEPA/Watchdog.lean), identificou-se uma discrepância sutil na implementação Python em `noema_jepa/monitoring/variance_watchdog.py:106-116`:
- `is_critical` verifica `std < self.threshold * 0.5` e `is_warning` verifica `std < self.threshold`.
- Como `is_critical` implica `is_warning`, a expressão na linha 116:
  `rate = self.decay_rate if is_warning else (self.decay_rate ** 1.5)`
  sempre seleciona `self.decay_rate`, tornando `self.decay_rate ** 1.5` inalcançável em runtime.
- Em `NoemaJEPA/Watchdog.lean`, formalizamos a lei de controle pretendida onde o regime `.critical` aplica estritamente `decay_rate ^ (3/2 : ℝ)` (`watchdog_critical_damps_stronger`).
