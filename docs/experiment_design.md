# Experiment design (Whatnot)

Hypothesis: a new buyer experience increases watch -> bid -> purchase conversion and improves 7-day retention.

Primary metric: buyer_7d_retention  
Secondary: conversion_rate, GMV, take_rate  
Guardrails: seller_live volume, category mix, latency/error rates (if applicable)

Methods:
- buyer-level randomization
- SRM checks
- CUPED variance reduction when a stable pre-period covariate exists
- DiD / long-term eval frameworks for delayed effects
