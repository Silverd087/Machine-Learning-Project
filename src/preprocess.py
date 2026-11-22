"""Feature selection and scaling shared by every model (fit on the training split only).

- Identifiers (timestamps, IPs, ports) are kept in the data for graph construction but are never model
  features: IPs and ports almost uniquely identify the attack in this dataset (see EDA 6.8).
- No imputation: zeros are structural ("not applicable"), and missing/inf rows are removed in cleaning.
- Numeric features: log1p, then standardisation with mean/std from the training split.
  PROTOCOL and L7_PROTO are categorical codes and are left unscaled (to be embedded / one-hot encoded).
"""
import json

import numpy as np
import pandas as pd

from cleaning import META_COLS

CATEGORICAL = ["PROTOCOL", "L7_PROTO"]


def model_features(df):
    feats = [c for c in df.columns if c not in META_COLS + ["Family", "split"]]
    return [c for c in feats if c not in CATEGORICAL], [c for c in CATEGORICAL if c in df.columns]


class LogStandardScaler:
    """log1p followed by z-scoring; statistics computed column by column to bound memory."""

    def fit(self, df, cols):
        self.cols = list(cols)
        self.mean_, self.std_ = {}, {}
        for c in self.cols:
            v = np.log1p(df[c].to_numpy(dtype="float64"))
            self.mean_[c] = float(v.mean())
            sd = float(v.std())
            self.std_[c] = sd if sd > 0 else 1.0
        return self

    def transform(self, df):
        out = np.empty((len(df), len(self.cols)), dtype="float32")
        for j, c in enumerate(self.cols):
            out[:, j] = (np.log1p(df[c].to_numpy(dtype="float64")) - self.mean_[c]) / self.std_[c]
        return out

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"cols": self.cols, "mean": self.mean_, "std": self.std_}, f, indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        s = cls()
        s.cols, s.mean_, s.std_ = d["cols"], d["mean"], d["std"]
        return s
