"""
Stage 3: the train/test split and the Spark preprocessing pipeline.

    python src/stage3.py

Writes  results/train_ids.csv, results/test_ids.csv   (the split, made once, by row id)
        results/spark_plan.txt                         (Spark's plan for the prepared test rows)

Rule of this file: anything that LEARNS from the data (imputer, scaler, indexer,
encoder) sits inside the Spark Pipeline, and the Pipeline is fitted on the
TRAINING rows only. The test rows are only transformed.
"""
import json
import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
# Spark must start its Python workers with the same Python that runs this file.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.ml import Pipeline
from pyspark.ml.feature import (Imputer, OneHotEncoder, StandardScaler,
                                StringIndexer, VectorAssembler)
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

SEED = 808            # every random choice uses this
TEST_SHARE = 0.25     # between 10 and 40 percent, as the checker requires

CFG = json.load(open("project.json", encoding="utf-8"))
TARGET = CFG["target"]
ID = CFG.get("id_column", "row_id")
DATA = CFG["dataset"]["file"]

# The 17 features, by kind.
NUMERIC = ["Administrative", "Administrative_Duration", "Informational",
           "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
           "BounceRates", "ExitRates", "PageValues", "SpecialDay", "Weekend"]
CATEGORICAL = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
SKEWED = ["Administrative_Duration", "Informational_Duration",
          "ProductRelated_Duration", "PageValues"]     # long right tails: log(1 + x)
EXCLUDE = []          # Stage 7 (leakage test) can list a feature here, e.g. ["PageValues"]


def make_split():
    """Stratified split by row id: train and test keep the same purchase rate."""
    d = pd.read_csv(DATA, usecols=[ID, TARGET])
    train_part, test_part = train_test_split(
        d, test_size=TEST_SHARE, stratify=d[TARGET], random_state=SEED)
    os.makedirs("results", exist_ok=True)
    pd.Series(sorted(train_part[ID]), name=ID).to_csv("results/train_ids.csv", index=False)
    pd.Series(sorted(test_part[ID]), name=ID).to_csv("results/test_ids.csv", index=False)
    print(f"split: {len(train_part)} train rows, {len(test_part)} test rows")
    print(f"purchase rate: train {train_part[TARGET].mean():.4f}, test {test_part[TARGET].mean():.4f}")
    print(f"ids in both parts: {len(set(train_part[ID]) & set(test_part[ID]))}")


def get_spark():
    spark = (SparkSession.builder.master("local[*]").appName("ttds-shoppers")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def load_split(spark):
    """Read the data, apply the fixed (no-fitting) steps, and cut it by the saved ids."""
    df = spark.read.csv(DATA, header=True, inferSchema=True)
    for c in NUMERIC:
        df = df.withColumn(c, F.col(c).cast("double"))
    for c in CATEGORICAL:                       # codes such as Browser=2 are labels, not amounts
        df = df.withColumn(c, F.col(c).cast("string"))
    for c in SKEWED:                            # a fixed formula learns nothing, so it is safe here
        df = df.withColumn(c, F.log1p(F.col(c)))
    df = df.withColumn("label", F.col(TARGET).cast("double"))
    tr = spark.read.csv("results/train_ids.csv", header=True, inferSchema=True)
    te = spark.read.csv("results/test_ids.csv", header=True, inferSchema=True)
    return df.join(tr, on=ID, how="left_semi"), df.join(te, on=ID, how="left_semi")


def build_pipeline():
    numeric = [c for c in NUMERIC if c not in EXCLUDE]
    categorical = [c for c in CATEGORICAL if c not in EXCLUDE]
    imputed = [c + "_imp" for c in numeric]
    stages = [Imputer(inputCols=numeric, outputCols=imputed, strategy="median"),
              VectorAssembler(inputCols=imputed, outputCol="num_vec"),
              StandardScaler(inputCol="num_vec", outputCol="num_scaled", withMean=True, withStd=True)]
    for c in categorical:
        stages += [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep"),
                   OneHotEncoder(inputCol=c + "_idx", outputCol=c + "_oh")]
    stages += [VectorAssembler(inputCols=["num_scaled"] + [c + "_oh" for c in categorical],
                               outputCol="features")]
    return Pipeline(stages=stages)


def run_stage3():
    make_split()
    spark = get_spark()
    train, test = load_split(spark)
    prep = build_pipeline().fit(train)          # FIT ON TRAINING ROWS ONLY
    train_p, test_p = prep.transform(train), prep.transform(test)
    with open("results/spark_plan.txt", "w", encoding="utf-8") as fh:
        fh.write(test_p._jdf.queryExecution().toString())
    return spark, prep, train_p, test_p


if __name__ == "__main__":
    spark, prep, train_p, test_p = run_stage3()
    print(f"Spark train rows: {train_p.count()}, test rows: {test_p.count()}")
    print(f"feature vector length: {len(train_p.select('features').first()[0])}")
    print("pipeline stages: " + ", ".join(type(s).__name__ for s in prep.stages[:3]) + ", ...")
    print("Physical Plan saved: " +
          str("Physical Plan" in open("results/spark_plan.txt", encoding="utf-8").read()))
    spark.stop()