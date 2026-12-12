"""
Stage 1 and 2: audit the raw Online Shoppers file and build the project dataset.

    python prepare_data.py

Reads   data/raw_online_shoppers_intention.csv
Writes  data/online_shoppers.csv      (the file named in project.json)
        docs/data_audit.txt           (what we found, for the report)
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

RAW = "data/raw_online_shoppers_intention.csv"
CFG = json.load(open("project.json", encoding="utf-8"))
OUT = CFG["dataset"]["file"]
TARGET = CFG["target"]
ID = CFG.get("id_column", "row_id")

if not os.path.exists(RAW):
    raise SystemExit(f"{RAW} not found. Put the raw CSV there first.")

raw = pd.read_csv(RAW)
lines = []


def say(text=""):
    print(text)
    lines.append(text)


# 1. Audit: what is in the raw file?
say("RAW DATA AUDIT")
say(f"rows, columns: {raw.shape}")
say(f"missing values in total: {int(raw.isna().sum().sum())}")
say(f"exact duplicate rows: {int(raw.duplicated().sum())}")
say("column types:")
for c, t in raw.dtypes.items():
    say(f"  {c}: {t}")
say("purchase rate in raw data: " + f"{raw['Revenue'].mean():.4f}")
say("months present: " + ", ".join(sorted(raw["Month"].unique())))
say("visitor types: " + ", ".join(sorted(raw["VisitorType"].unique())))

# 2. Remove exact duplicate rows
d = raw.drop_duplicates().reset_index(drop=True)
say("")
say(f"after removing duplicates: {len(d)} rows ({len(raw) - len(d)} removed)")

# 3. Target and flag as 0/1
d = d.rename(columns={"Revenue": TARGET})
d[TARGET] = d[TARGET].astype(int)
d["Weekend"] = d["Weekend"].astype(int)

# 4. Add row_id in the first column
d.insert(0, ID, range(1, len(d) + 1))

# 5. Check against project.json, then save
features = [c for c in d.columns if c not in {TARGET, ID, "id"}]
say(f"features: {len(features)}")
say(f"purchase rate after cleaning: {d[TARGET].mean():.4f}")
ok = len(d) == CFG["dataset"]["rows"] and len(features) == CFG["dataset"]["features"]
say("matches project.json: " + ("yes" if ok else
    f"NO, project.json says {CFG['dataset']['rows']} rows and {CFG['dataset']['features']} features; update it"))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
d.to_csv(OUT, index=False)
os.makedirs("docs", exist_ok=True)
open("docs/data_audit.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
say(f"saved {OUT} and docs/data_audit.txt")