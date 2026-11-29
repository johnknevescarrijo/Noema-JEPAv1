# Noema-JEPA v2 — Formalização Matemática em Lean 4 + Mathlib4

Este diretório contém a formalização matemática completa dos componentes centrais do **Noema-JEPA v2** em **Lean 4 (`v4.16.0`)** sobre **Mathlib4 (`v4.16.0`)**, com **zero `sorry`**, **zero `admit`** e **zero axiomas customizados**.

## Catálogo de Módulos (11 Módulos + Auditoria)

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
| [`NoemaJEPA/LayerNorm.lean`](NoemaJEPA/LayerNorm.lean) | `nn.LayerNorm` em `SlotAttention`, `FiLM` e `VICRegProjector` | `layerVar_nonneg`, `layerMean_shift`, `layerVar_shift`, `layerNorm_shift_invariant`, `layerNorm_mean_zero`, `layerNorm_var_eq`, `layerNorm_var_lt_one`, `layerNorm_var_one_of_eps_zero`, `layerNorm_scale_invariant_eps_zero`, `layerNorm_batch_independent_energy` |
| [`NoemaJEPA/STE.lean`](NoemaJEPA/STE.lean) | `noema_jepa/models/quantizer.py` (STE `round()` / `fsqBound`) | `hasDerivAt_tanh`, `hasDerivAt_fsqBound`, `fsqSTEDeriv_pos`, `fsqSTEDeriv_le_halfL`, `fsqSTEDeriv_max_at_neg_shift`, `fsq_round_error_le_half`, `fsq_normalized_quant_error_le` |
| [`NoemaJEPA/GRU.lean`](NoemaJEPA/GRU.lean) | `noema_jepa/models/encoder.py` (`nn.GRUCell` em `SlotAttention`) | `gru_bound_preservation`, `gruCell_bound_preservation`, `gruCell_unit_hypercube_invariant`, `gruIter_bounded`, `gruCell_contraction_in_prev`, `gruCell_strict_contraction_in_prev` |
| [`NoemaJEPA/Audit.lean`](NoemaJEPA/Audit.lean) | Auditoria de axiomas | Executa `#print axioms` nos principais teoremas de todos os 11 módulos |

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

Durante a formalização de [`NoemaJEPA/Watchdog.lean`](NoemaJEPA/Watchdog.lean), identificou-se que na implementação Python original de `noema_jepa/monitoring/variance_watchdog.py:106-116`, `is_warning` (`std < self.threshold`) sombreava `is_critical` (`std < self.threshold * 0.5`), tornando `self.decay_rate ** 1.5` inalcançável em runtime.
- A precedência em `noema_jepa/monitoring/variance_watchdog.py:116` foi corrigida para `rate = (self.decay_rate ** 1.5) if is_critical else self.decay_rate`, alinhando integralmente o código Python com a lei de controle formalizada em `NoemaJEPA/Watchdog.lean` e com o teorema `watchdog_critical_damps_stronger`.
