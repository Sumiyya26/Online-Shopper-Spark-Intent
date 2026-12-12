# Predicting Online Purchase Intention from Session Behaviour

A Spark pipeline with bootstrap-validated model comparison.
Course project for Tools and Techniques of Data Science (NUST, MS Statistics and Data Science).

## Problem
Binary classification: does an online shopping session end in a purchase?
Primary metric: f1_macro, with a 95% bootstrap interval for every model.

## Data
UCI Online Shoppers Purchasing Intention Dataset (Sakar and Kastro, 2018),
12,330 sessions, 17 features. After removing 125 duplicate rows: 12,205 rows.

## Status
- [x] Environment (Python 3.11, Java 17, PySpark line fitted on train (`src/stage3.py`)
- [x] Leakage check (`src/leakage.py`, `docs/leakage.md`)
- [x] One-command run (`run_all.py`)
- [ ] EDA, models, evaluation
- [ ] Report and slides

## How to run
    pip install -r requirements.txt
    python run_all.py