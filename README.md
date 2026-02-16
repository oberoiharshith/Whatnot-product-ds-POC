# Whatnot Product Data Science POC: Marketplace KPIs + Experimentation + Causal Measurement

Recruiter-ready POC mapped to Whatnot’s Product Data Scientist role:
- **KPI ownership**: governed KPI registry + daily product/marketplace health table
- **Insights**: funnels, retention, segmentation, marketplace dynamics
- **Experimentation**: A/B design + analysis (CUPED + robust SEs)
- **Causal inference**: Diff-in-diff example for longer-term evaluation
- **Data products**: dbt-style SQL models + reproducible Python reports

Everything runs on **synthetic marketplace data** generated locally.

## Run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python tools/generate_data.py --days 56 --seed 7
python run_kpis.py
python run_experiment.py --metric buyer_7d_retention --seed 7
python run_causal_did.py --metric gmv_per_buyer --seed 7
```

## Outputs (written to `outputs/`)
- `outputs/kpis/daily_marketplace_kpis.csv`
- `outputs/kpis/funnel_kpis.csv`
- `outputs/kpis/buyer_7d_retention.csv`
- `outputs/experiments/ab_report.md`
- `outputs/experiments/ab_results.json`
- `outputs/causal/did_report.md`
- `outputs/plots/retention_by_group.png`
