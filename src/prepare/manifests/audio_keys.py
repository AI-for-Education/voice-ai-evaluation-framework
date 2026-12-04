"""Audio-key construction for reusable dataset rows."""

from pathlib import Path

import pandas as pd


def add_audio_keys(df: pd.DataFrame, audio_col: str = "audio_file") -> pd.DataFrame:
    """Create join keys (name/stem) from the EGRA CSV audio file column."""
    if audio_col not in df.columns:
        raise KeyError(f"Expected column '{audio_col}' not found in EGRA CSV.")
    out = df.copy()
    out["audio_path_csv"] = out[audio_col].astype(str)
    out["audio_name"] = out["audio_path_csv"].apply(lambda p: Path(p).name)
    out["audio_stem"] = out["audio_name"].apply(lambda n: Path(n).stem)
    return out

