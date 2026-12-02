"""Stage 2 · Interpretable Feature Engineering (`pipeline/features.py`).

Synthesized by sovLoop (Model: qwen3.5:9b)
Active Operations: row_summary_stats, log1p_skewed
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ACTIVE_FEATURE_OPS: tuple[str, ...] = ('row_summary_stats', 'log1p_skewed')
PRIORITY_SIGNAL_COLUMNS: list[str] = ['season', 'rusher_ax', 'rusher_x_proj_10', 'def_d10_1', 'def_d05_1', 'rusher_a']


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Add explicit, human-readable engineered features one transformation per block."""
    out = df.copy()
    if not ACTIVE_FEATURE_OPS:
        return out

    fallback_cols = [c for c in PRIORITY_SIGNAL_COLUMNS if c in out.columns]
    if len(fallback_cols) < 2:
        for col in out.columns:
            if col not in fallback_cols and not str(col).endswith(("_isna", "_target_enc")):
                fallback_cols.append(str(col))
            if len(fallback_cols) >= 4:
                break

    # Signed log1p compression for skewed continuous predictors
    if 'season' in out.columns: out['season_log1p'] = np.sign(out['season']) * np.log1p(np.abs(out['season']))
    if 'rusher_ax' in out.columns: out['rusher_ax_log1p'] = np.sign(out['rusher_ax']) * np.log1p(np.abs(out['rusher_ax']))
    if 'rusher_x_proj_10' in out.columns: out['rusher_x_proj_10_log1p'] = np.sign(out['rusher_x_proj_10']) * np.log1p(np.abs(out['rusher_x_proj_10']))
    for _c in fallback_cols[:3]:
        if f'{_c}_log1p' not in out.columns:
            out[f'{_c}_log1p'] = np.sign(out[_c]) * np.log1p(np.abs(out[_c]))
    # Row-wise summary moments across predictors
    if fallback_cols:
        out['row_numeric_mean'] = out[fallback_cols].mean(axis=1)
        out['row_numeric_std'] = out[fallback_cols].std(axis=1).fillna(0.0)

    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def run_features_stage(df: pd.DataFrame) -> pd.DataFrame:
    """Alias preserving modular orchestrator compatibility."""
    return feature_engineering(df)
