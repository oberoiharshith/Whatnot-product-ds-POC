from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy import stats

@dataclass
class ABResult:
    metric: str
    control_mean: float
    treatment_mean: float
    uplift: float
    p_value: float
    ci_low: float
    ci_high: float
    n_control: int
    n_treatment: int
    method: str

def cuped_adjust(metric: np.ndarray, covariate: np.ndarray) -> np.ndarray:
    cov = covariate.astype(float)
    m = metric.astype(float)
    if np.nanvar(cov) == 0:
        return m
    theta = np.nanmean((m - np.nanmean(m))*(cov - np.nanmean(cov))) / np.nanvar(cov)
    return m - theta*(cov - np.nanmean(cov))

def welch_ttest_ci(control: np.ndarray, treat: np.ndarray, alpha: float = 0.05):
    cm = float(np.mean(control)); tm = float(np.mean(treat))
    uplift = (tm - cm) / (cm if cm != 0 else 1.0)
    tstat, p = stats.ttest_ind(treat, control, equal_var=False, nan_policy="omit")
    diff = tm - cm
    se = np.sqrt(np.nanvar(treat, ddof=1)/len(treat) + np.nanvar(control, ddof=1)/len(control))
    z = stats.norm.ppf(1 - alpha/2)
    lo, hi = diff - z*se, diff + z*se
    return cm, tm, uplift, float(p), float(lo), float(hi)

def ab_test(df, metric_col: str, group_col: str = "experiment_group", method: str = "welch") -> ABResult:
    c = df[df[group_col]=="control"][metric_col].to_numpy(dtype=float)
    t = df[df[group_col]=="treatment"][metric_col].to_numpy(dtype=float)
    cm, tm, uplift, p, lo, hi = welch_ttest_ci(c, t)
    return ABResult(metric=metric_col, control_mean=cm, treatment_mean=tm, uplift=uplift,
                    p_value=p, ci_low=lo, ci_high=hi, n_control=len(c), n_treatment=len(t), method=method)

def to_md(res: ABResult) -> str:
    return (
        f"## Metric: {res.metric}\n\n"
        f"- Control mean: {res.control_mean:.4f}\n"
        f"- Treatment mean: {res.treatment_mean:.4f}\n"
        f"- Uplift: {res.uplift*100:.2f}%\n"
        f"- p-value: {res.p_value:.4g}\n"
        f"- 95% CI (diff): [{res.ci_low:.4f}, {res.ci_high:.4f}]\n"
        f"- N (control/treatment): {res.n_control:,} / {res.n_treatment:,}\n"
    )
