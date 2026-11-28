"""
Contextual JEPA Object Predictor (C-JEPA Relational Transformer).

Processes visible object slots alongside learnable [MASK] tokens for occluded objects,
modulated at every relational layer by ThinkJEPA semantic vectors via ZeroInitResidualFiLM.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from noema_jepa.models.film import ZeroInitResidualFiLM


class CJEPABlock(nn.Module):
    """
    Relational Transformer Block with ZeroInitResidualFiLM modulation.
    
    Order of operations:
    1. Pre-LN Self-Attention (FlashAttention / scaled_dot_product_attention)
    2. ZeroInitResidualFiLM modulation conditioned on c_scene
    3. Pre-LN FeedForward (MLP)
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        cond_dim: Optional[int] = None,
        film_alpha_init: float = 0.05,
        cond_dropout: float = 0.15,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        cond_dim = cond_dim or embed_dim

        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = dropout

        # FiLM semantic modulation layer
        self.film = ZeroInitResidualFiLM(
            embed_dim=embed_dim,
            cond_dim=cond_dim,
            alpha_init=film_alpha_init,
            cond_dropout=cond_dropout,
        )

        # FeedForward block (norm is already applied inside self.film)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        c_scene: Optional[torch.Tensor] = None,
        modulation_scale: float = 1.0,
        apply_cond_dropout: bool = False,
    ) -> torch.Tensor:
        B, S, D = x.shape

        # 1. Self-Attention
        x_norm = self.norm1(x)
        qkv = self.qkv(x_norm).reshape(B, S, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(B, S, D)
        x = x + self.proj(attn_out)

        # 2. FiLM Modulation (includes LayerNorm) + 3. FeedForward with residual
        modulated = self.film(
            x,
            c_scene=c_scene,
            modulation_scale=modulation_scale,
            apply_cond_dropout=apply_cond_dropout,
        )
        x = x + self.mlp(modulated)
        return x


class CJEPAObjectPredictor(nn.Module):
    """
    Predicts representations of masked object slots from visible object slots
    conditioned on ThinkJEPA semantic scene context.
    """

    def __init__(
        self,
        embed_dim: int = 288,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        max_slots: int = 16,
        action_dim: int = 16,
        film_alpha_init: float = 0.05,
        cond_dropout: float = 0.15,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.max_slots = max_slots
        self.action_dim = action_dim
        self.cond_dropout = cond_dropout

        # Learnable MASK token for masked object slots
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # Learnable slot positional identity embeddings
        self.slot_pos_embed = nn.Parameter(torch.randn(1, max_slots, embed_dim) * 0.02)

        # Action conditioning projection for interactive World Model dynamics
        self.action_proj = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        nn.init.zeros_(self.action_proj[-1].weight)
        nn.init.zeros_(self.action_proj[-1].bias)

        # Stack of relational transformer blocks
        self.blocks = nn.ModuleList([
            CJEPABlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                cond_dim=embed_dim,
                film_alpha_init=film_alpha_init,
                cond_dropout=cond_dropout,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        # Prediction head mapping transformer hidden state to slot representation
        self.pred_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def _apply_cond_dropout(self, c_scene: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Sample CFG conditioning dropout once per batch across all predictor blocks."""
        if c_scene is None or not self.training or self.cond_dropout <= 0.0:
            return c_scene
        mask_shape = (c_scene.size(0),) + (1,) * (c_scene.ndim - 1)
        drop_mask = torch.bernoulli(
            torch.full(
                mask_shape,
                1.0 - self.cond_dropout,
                device=c_scene.device,
                dtype=c_scene.dtype,
            )
        )
        return c_scene * drop_mask

    def forward(
        self,
        slots: torch.Tensor,
        mask: torch.Tensor,
        c_scene: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        modulation_scale: float = 1.0,
        num_masked: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            slots: Clean target object slots [B, num_slots, embed_dim].
            mask: Boolean mask [B, num_slots] where True indicates slots to be MASKED and predicted.
            c_scene: ThinkJEPA global semantic context vector [B, embed_dim].
            action: Optional action vector [B, action_dim].
            modulation_scale: Dynamic FiLM scale multiplier from VarianceWatchdog.
            num_masked: Optional known count of masked slots per sample to avoid CPU-GPU sync.

        Returns:
            Tuple of:
            - pred_masked: Predicted representations for the masked slots [B, num_masked, embed_dim].
            - full_predicted_slots: All slots after predictor refinement [B, num_slots, embed_dim].
        """
        B, S, D = slots.shape
        pos = self.slot_pos_embed[:, :S, :]
        c_scene = self._apply_cond_dropout(c_scene)

        # Replace masked slots with learnable mask token
        mask_expanded = mask.unsqueeze(-1)  # [B, S, 1]
        mask_token = self.mask_token.expand(B, S, -1)
        x = torch.where(mask_expanded, mask_token, slots)
        x = x + pos

        # Inject action conditioning if provided
        if action is not None:
            x = x + self.action_proj(action).unsqueeze(1)

        # Process through modulated relational blocks (CFG dropout already applied above)
        for blk in self.blocks:
            x = blk(
                x,
                c_scene=c_scene,
                modulation_scale=modulation_scale,
                apply_cond_dropout=False,
            )

        x = self.norm(x)
        predicted_slots = self.pred_head(x)

        # Extract predictions specifically at masked positions from predicted_slots
        # (Fixes v1 bug where pred_head was erroneously executed twice)
        if num_masked is None:
            num_masked = int(mask[0].sum().item())
        pred_masked = predicted_slots[mask].reshape(B, num_masked, D)

        return pred_masked, predicted_slots

    def predict_next_step(
        self,
        slots: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        c_scene: Optional[torch.Tensor] = None,
        modulation_scale: float = 1.0,
        _apply_cfg_dropout: bool = True,
    ) -> torch.Tensor:
        """
        Predicts next-step object slots S_{t+1} from current slots S_t and optional action a_t.

        Args:
            slots: Object slots at time t of shape [B, num_slots, embed_dim].
            action: Action vector [B, action_dim] or None.
            c_scene: Semantic context [B, embed_dim] or None.
            modulation_scale: FiLM scale multiplier.

        Returns:
            predicted_next_slots: [B, num_slots, embed_dim].
        """
        B, S, D = slots.shape
        pos = self.slot_pos_embed[:, :S, :]
        if _apply_cfg_dropout:
            c_scene = self._apply_cond_dropout(c_scene)
        x = slots + pos

        if action is not None:
            x = x + self.action_proj(action).unsqueeze(1)

        for blk in self.blocks:
            x = blk(
                x,
                c_scene=c_scene,
                modulation_scale=modulation_scale,
                apply_cond_dropout=False,
            )

        x = self.norm(x)
        return self.pred_head(x)

    def forward_temporal(
        self,
        slots_seq: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        c_scene: Optional[torch.Tensor] = None,
        modulation_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        Vectorized temporal slot transitions across frames S_{0:T-1} -> S_hat_{1:T}.

        Args:
            slots_seq: Sequence of slot states [B, T, num_slots, embed_dim].
            actions: Optional action tensor [B, T, action_dim] or [B, action_dim].
            c_scene: Semantic context [B, embed_dim] or per-step [B, T, embed_dim] / [B, T-1, embed_dim].
            modulation_scale: FiLM scale multiplier.

        Returns:
            pred_future_slots: Predicted next-step slots [B, T-1, num_slots, embed_dim].
        """
        B, T, S, D = slots_seq.shape
        Tm1 = T - 1
        c_scene = self._apply_cond_dropout(c_scene)

        flat_slots = slots_seq[:, :-1].reshape(B * Tm1, S, D)

        flat_actions: Optional[torch.Tensor] = None
        if actions is not None:
            if actions.ndim == 3:
                flat_actions = actions[:, :-1].reshape(B * Tm1, -1)
            else:
                flat_actions = actions.unsqueeze(1).expand(B, Tm1, -1).reshape(B * Tm1, -1)

        flat_c_scene: Optional[torch.Tensor] = None
        if c_scene is not None:
            if c_scene.ndim == 3:
                flat_c_scene = c_scene[:, :Tm1].reshape(B * Tm1, -1)
            else:
                flat_c_scene = c_scene.unsqueeze(1).expand(B, Tm1, -1).reshape(B * Tm1, -1)

        pred_flat = self.predict_next_step(
            slots=flat_slots,
            action=flat_actions,
            c_scene=flat_c_scene,
            modulation_scale=modulation_scale,
            _apply_cfg_dropout=False,
        )
        return pred_flat.reshape(B, Tm1, S, D)

    def rollout_autoregressive(
        self,
        init_slots: torch.Tensor,
        num_steps: int,
        actions: Optional[torch.Tensor] = None,
        c_scene: Optional[torch.Tensor] = None,
        modulation_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        Autoregressively rolls out predicted slots S_hat_{t+1} for `num_steps` steps.

        Args:
            init_slots: Initial object slots [B, num_slots, embed_dim].
            num_steps: Number of future steps H to roll out.
            actions: Optional action tensor [B, H, action_dim] or [B, action_dim].
            c_scene: Optional semantic context [B, embed_dim] or [B, H, embed_dim].
            modulation_scale: FiLM scale multiplier.

        Returns:
            rollout_slots: [B, num_steps, num_slots, embed_dim].
        """
        B, S, D = init_slots.shape
        if num_steps <= 0:
            return init_slots.new_empty(B, 0, S, D)

        c_scene = self._apply_cond_dropout(c_scene)
        curr = init_slots
        preds = []
        for step in range(num_steps):
            act_t = None
            if actions is not None:
                act_t = actions[:, step] if actions.ndim == 3 else actions
            c_t = c_scene[:, step] if (c_scene is not None and c_scene.ndim == 3) else c_scene
            curr = self.predict_next_step(
                slots=curr,
                action=act_t,
                c_scene=c_t,
                modulation_scale=modulation_scale,
                _apply_cfg_dropout=False,
            )
            preds.append(curr)
        return torch.stack(preds, dim=1)
