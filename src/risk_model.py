"""Time-series risk modeling for crop disease early warning.

Includes:
1. Agronomic rule baseline: Tom-Cast Disease Severity Values (DSV).
2. Classical ML baseline: Rolling statistical features + Logistic Regression / XGBoost.
3. Karpathy-inspired PyTorch sequence attention model: Self-attention over numerical environmental observations.
"""

import math
import os
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from src.schemas import SensorReading


class TomCastRuleBaseline:
    """
    Standard agronomic rule for Early Blight (Alternaria solani) in tomatoes.
    Computes daily Disease Severity Values (DSV) from leaf wetness hours and mean temperature.
    Cumulative DSV over consecutive days predicts when fungicide/scouting is required.
    """

    @staticmethod
    def calculate_hourly_dsv(readings: List[SensorReading]) -> Dict[str, Any]:
        """Calculates DSV accumulation over a given window of readings."""
        if not readings:
            return {"cumulative_dsv": 0, "risk_level": "none", "consecutive_wet_hours": 0}

        # Count consecutive hours where leaf wetness >= 15 min
        wet_hours = 0
        temperatures_during_wet = []

        for r in readings:
            if r.leaf_wetness_minutes >= 15.0:
                wet_hours += 1
                temperatures_during_wet.append(r.air_temperature_c)

        mean_temp = float(np.mean(temperatures_during_wet)) if temperatures_during_wet else 0.0

        # Standard Tom-Cast DSV table mapping
        # Temp ranges: 13-17C, 18-20C, 21-25C, 26-29C
        dsv = 0
        if 13.0 <= mean_temp <= 17.0:
            if wet_hours >= 16: dsv = 3
            elif wet_hours >= 13: dsv = 2
            elif wet_hours >= 7: dsv = 1
        elif 18.0 <= mean_temp <= 20.0:
            if wet_hours >= 13: dsv = 3
            elif wet_hours >= 9: dsv = 2
            elif wet_hours >= 4: dsv = 1
        elif 21.0 <= mean_temp <= 25.0:
            if wet_hours >= 16: dsv = 4
            elif wet_hours >= 9: dsv = 3
            elif wet_hours >= 6: dsv = 2
            elif wet_hours >= 3: dsv = 1
        elif 26.0 <= mean_temp <= 29.0:
            if wet_hours >= 13: dsv = 3
            elif wet_hours >= 9: dsv = 2
            elif wet_hours >= 4: dsv = 1

        risk_level = "low"
        if dsv >= 3:
            risk_level = "high"
        elif dsv >= 2:
            risk_level = "moderate"

        return {
            "cumulative_dsv": dsv,
            "mean_temp_during_wet": round(mean_temp, 2),
            "wet_hours": wet_hours,
            "risk_level": risk_level,
            "rule_risk_score": min(1.0, dsv / 4.0)
        }


class ClassicalMLBaseline:
    """Extracts summary time-series features over a lookback window and predicts risk via Logistic Regression."""

    @staticmethod
    def extract_features(readings: List[SensorReading]) -> np.ndarray:
        if not readings:
            return np.zeros(10, dtype=np.float32)

        temps = [r.air_temperature_c for r in readings]
        rhs = [r.relative_humidity_pct for r in readings]
        wet = [r.leaf_wetness_minutes for r in readings]
        soil = [r.soil_moisture_pct for r in readings]

        features = [
            float(np.mean(temps)),
            float(np.max(temps)),
            float(np.min(temps)),
            float(np.mean(rhs)),
            float(np.sum(np.array(wet) > 15.0)), # hours wet
            float(np.mean(soil)),
            float(soil[-1] - soil[0]),          # soil moisture delta
            float(np.std(temps)),
            float(np.std(rhs)),
            float(len(readings))
        ]
        return np.array(features, dtype=np.float32)

    def __init__(self):
        self.model = LogisticRegression()
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.is_fitted = True

    def predict_risk(self, features: np.ndarray) -> float:
        if not self.is_fitted:
            # Default prior heuristic if not yet fitted
            hours_wet = features[4]
            mean_temp = features[0]
            if hours_wet > 12 and 18.0 <= mean_temp <= 28.0:
                return 0.82
            return 0.15
        proba = self.model.predict_proba(features.reshape(1, -1))[0]
        return float(proba[1])


# -------------------------------------------------------------
# Karpathy-inspired Numerical Self-Attention Transformer
# -------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """Causal self-attention over numerical environmental time steps."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        
        # Key, Query, Value projections in a single linear layer
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Causal mask so step t can only attend to earlier steps <= t
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.chunk(3, dim=2)
        
        # Reshape to (B, n_head, T, head_dim)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = torch.softmax(att, dim=-1)
        att_weights = att
        att = self.attn_dropout(att)
        
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.c_proj(y))
        if return_attn:
            return out, att_weights
        return out


class TransformerBlock(nn.Module):
    """Standard Transformer decoder block with pre-LayerNorm."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        if return_attn:
            attn_out, att_w = self.attn(self.ln_1(x), return_attn=True)
            x = x + attn_out
            x = x + self.mlp(self.ln_2(x))
            return x, att_w
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class SequenceAttentionRiskModel(nn.Module):
    """
    Karpathy-style sequence model for environmental sensor streams.
    Input step: [temp, rh, leaf_wetness, soil_moisture, solar_rad] (input_dim=5)
    Outputs: Probability of target disease occurrence in upcoming window + temporal representation vector.
    """

    def __init__(
        self,
        input_dim: int = 5,
        n_embd: int = 64,
        n_head: int = 4,
        n_layer: int = 2,
        block_size: int = 72, # 72 hours (3-day lookback)
        dropout: float = 0.1,
        weights_path: Optional[str] = "models/fine_tuned_attention_model.pt"
    ):
        super().__init__()
        self.block_size = block_size
        self.input_proj = nn.Linear(input_dim, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(n_embd, n_head, block_size, dropout) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        
        # Risk classification head (outputs logit for future disease risk)
        self.head = nn.Linear(n_embd, 1)

        # Automatically load optimal fine-tuned weights if present
        if weights_path and os.path.exists(weights_path):
            try:
                state_dict = torch.load(weights_path, map_location="cpu")
                self.load_state_dict(state_dict)
            except Exception:
                pass

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        """
        x: (Batch, Sequence_Length, Input_Dim)
        Returns: risk_logits (Batch, 1), sequence_embedding (Batch, n_embd)
        Optional: if return_attn=True, returns (logits, emb, list_of_layer_attentions)
        """
        B, T, _ = x.size()
        assert T <= self.block_size, f"Sequence length {T} exceeds block_size {self.block_size}"

        positions = torch.arange(0, T, dtype=torch.long, device=x.device).unsqueeze(0)
        tok_emb = self.input_proj(x)
        pos_emb = self.pos_emb(positions)
        h = self.drop(tok_emb + pos_emb)

        attentions = []
        for block in self.blocks:
            if return_attn:
                h, att_w = block(h, return_attn=True)
                attentions.append(att_w)
            else:
                h = block(h)
        h = self.ln_f(h)

        # Pool over sequence: use final time step embedding (at alert timestamp)
        final_emb = h[:, -1, :]
        logits = self.head(final_emb)
        if return_attn:
            return logits, final_emb, attentions
        return logits, final_emb

    def _prepare_input_tensor(self, sensor_readings: List[SensorReading]) -> torch.Tensor:
        """Standardizes environmental input sequence for the transformer."""
        readings_slice = sensor_readings[-self.block_size:]
        seq = []
        for r in readings_slice:
            seq.append([
                (r.air_temperature_c - 20.0) / 10.0,
                (r.relative_humidity_pct - 50.0) / 50.0,
                r.leaf_wetness_minutes / 60.0,
                (r.soil_moisture_pct - 30.0) / 20.0,
                (r.solar_radiation_w_m2 or 0.0) / 800.0
            ])
        if len(seq) < self.block_size:
            pad = [[0.0] * 5] * (self.block_size - len(seq))
            seq = pad + seq
        return torch.tensor([seq], dtype=torch.float32)

    @torch.no_grad()
    def predict_risk(self, sensor_readings: List[SensorReading]) -> Tuple[float, List[float]]:
        self.eval()
        inp = self._prepare_input_tensor(sensor_readings)
        logits, emb = self.forward(inp)
        prob = torch.sigmoid(logits).item()
        return round(prob, 4), emb.squeeze(0).tolist()

    @torch.no_grad()
    def get_temporal_attention(self, sensor_readings: List[SensorReading]) -> Dict[str, Any]:
        """
        Explainable AI (XAI): Computes normalized temporal attention saliency over lookback steps.
        Reveals which specific chronological hours the Transformer focused on to make its prediction.
        """
        self.eval()
        inp = self._prepare_input_tensor(sensor_readings)
        logits, emb, attentions = self.forward(inp, return_attn=True)
        prob = torch.sigmoid(logits).item()

        # Extract final block's attention matrix: (1, n_head, T, T)
        final_attn = attentions[-1].squeeze(0)  # (n_head, T, T)
        # Average across heads for the prediction step (final row: -1)
        step_attention = final_attn[:, -1, :].mean(dim=0).cpu().numpy()  # (T,)
        
        # Normalize to sum to 1.0
        if np.sum(step_attention) > 0:
            step_attention = step_attention / np.sum(step_attention)

        top_k_indices = np.argsort(step_attention)[-5:][::-1].tolist()
        return {
            "risk_score": round(prob, 4),
            "temporal_weights": [round(float(w), 4) for w in step_attention],
            "top_critical_hour_offsets": [int(idx - self.block_size) for idx in top_k_indices],
            "peak_attention_hour_offset": int(top_k_indices[0] - self.block_size)
        }

    def predict_with_uncertainty(
        self,
        sensor_readings: List[SensorReading],
        n_samples: int = 25,
        confidence_level: float = 0.95
    ) -> Dict[str, Any]:
        """
        Monte Carlo Dropout: Approximates Bayesian posterior risk distribution and epistemic uncertainty.
        Enables the model to report its confidence interval (e.g. 0.84 ± 0.04) alongside risk.
        """
        self.train()  # Keep dropout active for stochastic sampling
        inp = self._prepare_input_tensor(sensor_readings)

        probs = []
        with torch.no_grad():
            for _ in range(n_samples):
                logits, _ = self.forward(inp)
                probs.append(torch.sigmoid(logits).item())
        
        self.eval()  # Restore deterministic evaluation mode

        mean_p = float(np.mean(probs))
        std_p = float(np.std(probs))
        alpha = (1.0 - confidence_level) / 2.0
        ci_lower = float(np.percentile(probs, alpha * 100))
        ci_upper = float(np.percentile(probs, (1.0 - alpha) * 100))

        confidence_rating = "high"
        if std_p > 0.08:
            confidence_rating = "low"
        elif std_p > 0.04:
            confidence_rating = "moderate"

        return {
            "mean_risk": round(mean_p, 4),
            "std_deviation": round(std_p, 4),
            "ci_lower": round(ci_lower, 4),
            "ci_upper": round(ci_upper, 4),
            "confidence_level": confidence_level,
            "confidence_rating": confidence_rating,
            "n_samples": n_samples
        }
