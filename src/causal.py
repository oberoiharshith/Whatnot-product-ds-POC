from __future__ import annotations
import statsmodels.api as sm

def diff_in_diff(df, outcome_col: str, group_col: str, post_col: str):
    d = df.copy()
    d["treated"] = (d[group_col] == "treatment").astype(int)
    d["post"] = d[post_col].astype(int)
    d["interaction"] = d["treated"] * d["post"]
    X = sm.add_constant(d[["treated","post","interaction"]])
    y = d[outcome_col].astype(float)
    return sm.OLS(y, X).fit(cov_type="HC3")
