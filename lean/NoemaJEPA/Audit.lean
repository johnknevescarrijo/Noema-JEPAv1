import NoemaJEPA

/-!
# Axiom Audit for Noema-JEPA v2 Lean 4 Formalization

Run `lake env lean NoemaJEPA/Audit.lean` inside `lean/` to verify that every
theorem across all 8 modules depends solely on standard Lean/Mathlib axioms
(`propext`, `Classical.choice`, `Quot.sound`) — with zero `sorryAx` and zero
custom axioms.
-/

-- 1. SlotAttention
#print axioms NoemaJEPA.SlotAttention.softmax_sum_one
#print axioms NoemaJEPA.SlotAttention.softmax_shift_invariant
#print axioms NoemaJEPA.SlotAttention.renorm_sum_one
#print axioms NoemaJEPA.SlotAttention.aggregate_norm_le
#print axioms NoemaJEPA.SlotAttention.savi_zero_init_identity

-- 2. Predictor
#print axioms NoemaJEPA.Predictor.mask_occluded_indep
#print axioms NoemaJEPA.Predictor.vectorized_temporal_equiv
#print axioms NoemaJEPA.Predictor.causal_no_future_leakage

-- 3. FSQ
#print axioms NoemaJEPA.FSQ.noema_default_total_codes
#print axioms NoemaJEPA.FSQ.fsqDecode_encode
#print axioms NoemaJEPA.FSQ.fsqEncode_decode
#print axioms NoemaJEPA.FSQ.fsqBound_eight_bounds
#print axioms NoemaJEPA.FSQ.perplexity_bounds
#print axioms NoemaJEPA.FSQ.perplexity_uniform

-- 4. FiLM
#print axioms NoemaJEPA.FiLM.film_zero_init_identity
#print axioms NoemaJEPA.FiLM.film_scale_pos
#print axioms NoemaJEPA.FiLM.film_perturbation_bound

-- 5. EMA
#print axioms NoemaJEPA.EMA.ema_schedule_bounds
#print axioms NoemaJEPA.EMA.ema_schedule_monotone
#print axioms NoemaJEPA.EMA.ema_iter_tendsto

-- 6. Losses
#print axioms NoemaJEPA.Losses.smoothL1_continuous
#print axioms NoemaJEPA.Losses.cosineLoss_bounds
#print axioms NoemaJEPA.Losses.vicreg_total_nonneg
#print axioms NoemaJEPA.Losses.empCov_posSemidef
#print axioms NoemaJEPA.Losses.noemaTotalLoss_nonneg

-- 7. SIGReg
#print axioms NoemaJEPA.SIGReg.cov_reg_det_pos
#print axioms NoemaJEPA.SIGReg.gram_reg_det_le_am_gm
#print axioms NoemaJEPA.SIGReg.sigreg_spectral_penalty_nonneg
#print axioms NoemaJEPA.SIGReg.sigreg_spectral_penalty_eq_zero_iff
#print axioms NoemaJEPA.SIGReg.sigreg_decorr_nonneg

-- 8. Watchdog
#print axioms NoemaJEPA.Watchdog.watchdog_critical_damps_stronger
#print axioms NoemaJEPA.Watchdog.watchdog_iter_invariants
#print axioms NoemaJEPA.Watchdog.watchdog_damping_monotone

-- 9. LayerNorm
#print axioms NoemaJEPA.LayerNorm.layerNorm_shift_invariant
#print axioms NoemaJEPA.LayerNorm.layerNorm_mean_zero
#print axioms NoemaJEPA.LayerNorm.layerNorm_var_lt_one
#print axioms NoemaJEPA.LayerNorm.layerNorm_batch_independent_energy

-- 10. STE
#print axioms NoemaJEPA.STE.hasDerivAt_fsqBound
#print axioms NoemaJEPA.STE.fsqSTEDeriv_pos
#print axioms NoemaJEPA.STE.fsqSTEDeriv_le_halfL
#print axioms NoemaJEPA.STE.fsq_normalized_quant_error_le

-- 11. GRU
#print axioms NoemaJEPA.GRU.gruCell_bound_preservation
#print axioms NoemaJEPA.GRU.gruIter_bounded
#print axioms NoemaJEPA.GRU.gruCell_strict_contraction_in_prev
