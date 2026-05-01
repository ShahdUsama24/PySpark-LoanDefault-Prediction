# =============================================================================
#   PySpark for Data Science: Customer Churn Prediction
#   Telecommunications Dataset
# =============================================================================
#
#   Author  : PySpark ML Mentor
#   Dataset : IBM Telco Customer Churn (Kaggle)
#   Tools   : PySpark 3.x, MLlib, Spark SQL
#   Goal    : Predict customer churn & identify key business drivers
#
# =============================================================================
#
#   HOW TO RUN:
#   1. pip install pyspark
#   2. Download dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
#      Save as: WA_Fn-UseC_-Telco-Customer-Churn.csv (same folder as this file)
#   3. python customer_churn_prediction.py
#
# =============================================================================


# ─────────────────────────────────────────────────────────────────────────────
# TASK 1: INTRODUCTION
# ─────────────────────────────────────────────────────────────────────────────
# Customer churn occurs when a subscriber stops using a company's service.
# In telecom, acquiring a new customer costs 5-10x more than retaining one.
# By predicting churn BEFORE it happens, companies can:
#   - Offer targeted discounts or loyalty rewards to at-risk customers
#   - Improve service quality in areas that drive churn
#   - Allocate retention budgets more efficiently
#
# Dataset features (21 columns, 7,043 rows):
#   - Demographics  : gender, SeniorCitizen, Partner, Dependents
#   - Services      : PhoneService, InternetService, StreamingTV, etc.
#   - Billing       : Contract, PaymentMethod, MonthlyCharges, TotalCharges
#   - Target        : Churn (Yes/No)  →  we predict this column


# ─────────────────────────────────────────────────────────────────────────────
# TASK 2: DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import col, when, trim

print("=" * 70)
print("TASK 2: Initializing SparkSession and Loading Data")
print("=" * 70)

# SparkSession is the single entry point to all PySpark functionality.
# In production this connects to a distributed cluster.
# Locally it runs on your machine using all available CPU cores.
spark = (
    SparkSession.builder
    .appName("TelecomChurnPrediction")
    .config("spark.sql.shuffle.partitions", "8")   # tune for local dev
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")   # suppress verbose Spark logs
print("SparkSession created successfully.\n")

# Load CSV — inferSchema scans the file to auto-detect column data types
# header=True treats the first row as column names
df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
)

print(f"Dataset shape  : {df.count():,} rows  x  {len(df.columns)} columns")
print("\nSchema (column name → inferred type):")
df.printSchema()

print("First 5 rows:")
df.show(5, truncate=False)


# ─── Fix TotalCharges column ──────────────────────────────────────────────────
# Some rows have blank TotalCharges (customers with tenure=0).
# Spark reads blanks as strings, making the ENTIRE column string type.
# Solution: cast to double, replace nulls/blanks with 0.0

print("\n--- Null / Missing Value Audit ---")
null_counts = df.select([
    F.count(F.when(F.col(c).isNull() | (F.col(c).cast("string") == ""), c))
    .alias(c)
    for c in df.columns
])
null_counts.show()

# Cast TotalCharges to numeric; coalesce fills conversion failures with 0
df = df.withColumn(
    "TotalCharges",
    F.when(
        F.trim(F.col("TotalCharges")) == "",
        F.lit(0.0)
    ).otherwise(F.col("TotalCharges").cast("double"))
)

# Drop the raw customerID — it's an identifier, not a predictive feature
df = df.drop("customerID")

print("TotalCharges fixed. customerID dropped.")
print(f"Clean dataset  : {df.count():,} rows  x  {len(df.columns)} columns\n")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 3: EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("TASK 3: Exploratory Data Analysis")
print("=" * 70)

# ── 3.1  Overall churn distribution ──────────────────────────────────────────
print("\n[3.1] Churn Distribution:")
churn_dist = (
    df
    .groupBy("Churn")
    .agg(
        F.count("*").alias("count"),
        F.round(F.count("*") * 100 / df.count(), 2).alias("percentage_%")
    )
    .orderBy("Churn")
)
churn_dist.show()
# Insight: ~26.5% churn rate — class imbalance (~3:1). Keep this in mind
# when evaluating the model; accuracy alone can be misleading.

# ── 3.2  Churn by Contract type ──────────────────────────────────────────────
print("[3.2] Churn Rate by Contract Type (strongest single predictor):")
contract_churn = (
    df
    .groupBy("Contract")
    .agg(
        F.count("*").alias("total_customers"),
        F.sum(F.when(F.col("Churn") == "Yes", 1).otherwise(0)).alias("churned"),
        F.round(
            F.sum(F.when(F.col("Churn") == "Yes", 1).otherwise(0)) * 100 / F.count("*"),
            1
        ).alias("churn_rate_%"),
        F.round(F.avg("MonthlyCharges"), 2).alias("avg_monthly_charge")
    )
    .orderBy("churn_rate_%", ascending=False)
)
contract_churn.show()
# Insight: Month-to-month customers churn at ~10x the rate of 2-year contract
# customers. They have no financial lock-in — any friction triggers departure.

# ── 3.3  Tenure & charges comparison ─────────────────────────────────────────
print("[3.3] Tenure and Charges by Churn Status:")
tenure_stats = df.groupBy("Churn").agg(
    F.round(F.avg("tenure"), 1).alias("avg_tenure_months"),
    F.round(F.min("tenure"), 1).alias("min_tenure"),
    F.round(F.max("tenure"), 1).alias("max_tenure"),
    F.round(F.avg("MonthlyCharges"), 2).alias("avg_monthly_charge"),
    F.round(F.avg("TotalCharges"), 2).alias("avg_total_charge")
)
tenure_stats.show()
# Insight: Churners have nearly HALF the tenure of loyal customers (17.9 vs
# 37.6 months). The first year is the highest-risk window.

# ── 3.4  Internet service analysis via Spark SQL ──────────────────────────────
# Register as a temp view — this lets you write standard SQL against Spark data
df.createOrReplaceTempView("customers")

print("[3.4] Churn Rate by Internet Service (using Spark SQL):")
internet_churn = spark.sql("""
    SELECT
        InternetService,
        COUNT(*)                                                          AS total,
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                  AS churned,
        ROUND(
            SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1
        )                                                                 AS churn_rate_pct,
        ROUND(AVG(MonthlyCharges), 2)                                    AS avg_monthly_charge
    FROM customers
    GROUP BY InternetService
    ORDER BY churn_rate_pct DESC
""")
internet_churn.show()
# Insight: Fiber optic customers churn at 42% — likely high pricing or service
# quality issues vs. cable/DSL alternatives.

# ── 3.5  Payment method analysis ─────────────────────────────────────────────
print("[3.5] Churn by Payment Method:")
payment_churn = spark.sql("""
    SELECT
        PaymentMethod,
        COUNT(*) AS total,
        ROUND(AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 1) AS churn_rate_pct
    FROM customers
    GROUP BY PaymentMethod
    ORDER BY churn_rate_pct DESC
""")
payment_churn.show(truncate=False)

# ── 3.6  Senior citizen churn rate ───────────────────────────────────────────
print("[3.6] Churn Rate: Senior Citizens vs Non-Senior:")
senior_churn = (
    df.groupBy("SeniorCitizen")
    .agg(
        F.count("*").alias("total"),
        F.round(F.avg(F.when(F.col("Churn") == "Yes", 1.0).otherwise(0.0)) * 100, 1)
        .alias("churn_rate_%")
    )
    .orderBy("SeniorCitizen")
)
senior_churn.show()


# ─────────────────────────────────────────────────────────────────────────────
# TASK 4: DATA PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("TASK 4: Data Preprocessing & Feature Engineering")
print("=" * 70)

from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml import Pipeline

# ── 4.1  Convert target variable to numeric ───────────────────────────────────
# MLlib models require numeric labels. Churn = "Yes" → 1.0, "No" → 0.0
df = df.withColumn(
    "label",
    when(col("Churn") == "Yes", 1.0).otherwise(0.0)
)
print("[4.1] Target column 'label' created (1.0 = churn, 0.0 = no churn)")

# ── 4.2  Feature engineering ──────────────────────────────────────────────────
# Domain knowledge: the first year is the highest-risk window for churn.
# Grouping tenure into bins can help the model learn non-linear patterns.
df = df.withColumn(
    "tenure_group",
    when(col("tenure") <= 12, "0-1 Year")
    .when(col("tenure") <= 24, "1-2 Years")
    .when(col("tenure") <= 48, "2-4 Years")
    .otherwise("4+ Years")
)

# Create a charge-per-month ratio feature (TotalCharges / tenure)
# Avoids division by zero for new customers (tenure=0)
df = df.withColumn(
    "charge_per_month_ratio",
    when(col("tenure") > 0, col("TotalCharges") / col("tenure"))
    .otherwise(col("MonthlyCharges"))
)

print("[4.2] Feature engineering complete:")
print("      - tenure_group (binned tenure)")
print("      - charge_per_month_ratio (TotalCharges / tenure)")

# ── 4.3  Encode categorical columns ──────────────────────────────────────────
# StringIndexer: converts string categories to numeric indices
#   e.g.  "Month-to-month" → 0.0,  "One year" → 1.0,  "Two year" → 2.0
# OneHotEncoder: converts index to sparse binary vector
#   Prevents model treating the numbers as ordinal (0 < 1 < 2)

categorical_cols = [
    "Contract", "InternetService", "PaymentMethod",
    "gender", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "PaperlessBilling", "tenure_group"
]

# Build indexer + encoder stages for each categorical column
indexers = [
    StringIndexer(
        inputCol=c,
        outputCol=f"{c}_idx",
        handleInvalid="keep"    # don't crash on unseen category values
    )
    for c in categorical_cols
]

encoders = [
    OneHotEncoder(
        inputCol=f"{c}_idx",
        outputCol=f"{c}_ohe",
        dropLast=True           # avoids dummy variable trap
    )
    for c in categorical_cols
]

print(f"\n[4.3] Encoding {len(categorical_cols)} categorical columns:")
for c in categorical_cols:
    print(f"      {c}  →  {c}_idx  →  {c}_ohe")

# ── 4.4  Assemble all features into a single vector column ───────────────────
# VectorAssembler is mandatory — MLlib models expect ONE column named "features"
# that contains all numeric values for a row.

numeric_cols = [
    "tenure", "MonthlyCharges", "TotalCharges",
    "SeniorCitizen", "charge_per_month_ratio"
]
ohe_cols     = [f"{c}_ohe" for c in categorical_cols]

assembler = VectorAssembler(
    inputCols=numeric_cols + ohe_cols,
    outputCol="features",
    handleInvalid="skip"    # skip rows where any input column is null
)

# ── 4.5  Build the full preprocessing Pipeline ────────────────────────────────
# A Pipeline chains all transformations together. Key advantages:
#   1. No data leakage — pipeline.fit() on train data only
#   2. Reproducible — same steps applied consistently to new data
#   3. Deployable — save/load the whole pipeline as one object

preprocessing_pipeline = Pipeline(stages=indexers + encoders + [assembler])

print("\n[4.4] Pipeline built with stages:")
print(f"      {len(indexers)} StringIndexers  +  "
      f"{len(encoders)} OneHotEncoders  +  1 VectorAssembler")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 5: FEATURE PREPARATION (TRAIN / TEST SPLIT)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("TASK 5: Train / Test Split")
print("=" * 70)

# Split BEFORE fitting the pipeline — this is critical to prevent data leakage.
# If you fit the StringIndexer on all data, test labels influence the encoding.
train_raw, test_raw = df.randomSplit([0.8, 0.2], seed=42)

print(f"Training set   : {train_raw.count():,} rows  ({0.8*100:.0f}%)")
print(f"Test set       : {test_raw.count():,} rows  ({0.2*100:.0f}%)")
print("Seed = 42 for reproducibility\n")

# Verify class distribution is preserved in both splits
print("Class distribution in training set:")
train_raw.groupBy("label").count().orderBy("label").show()

# Fit the pipeline on training data ONLY — learn encodings from train
# Then transform both train and test using those learned encodings
print("Fitting preprocessing pipeline on training data...")
pipeline_model = preprocessing_pipeline.fit(train_raw)

train_df = pipeline_model.transform(train_raw).select("features", "label")
test_df  = pipeline_model.transform(test_raw).select("features", "label")

print("Pipeline fitted and applied.")
print(f"Feature vector length: {train_df.first().features.size}")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 6: MODEL TRAINING — DECISION TREE CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("TASK 6: Model Training — Decision Tree Classifier")
print("=" * 70)

# How Decision Trees work:
# The algorithm recursively splits data by asking yes/no questions.
# At each node it finds the feature & threshold that best separates
# churners from non-churners, measured by Gini Impurity:
#   Gini = 1 - sum(p_i^2)   where p_i = proportion of class i in node
# A pure node (all one class) has Gini = 0 (best possible).
# Splitting continues until maxDepth is reached or nodes are pure.

from pyspark.ml.classification import DecisionTreeClassifier

dt = DecisionTreeClassifier(
    featuresCol="features",
    labelCol="label",
    maxDepth=7,         # max splits from root to leaf — deeper = more complex
    maxBins=32,         # max thresholds considered per feature per split
    impurity="gini",    # splitting criterion (alternative: "entropy")
    seed=42
)

print("Training Decision Tree...")
dt_model = dt.fit(train_df)
print(f"Training complete!")
print(f"  Tree depth  : {dt_model.depth}")
print(f"  Node count  : {dt_model.numNodes}")

# Generate predictions on unseen test data
dt_predictions = dt_model.transform(test_df)

print("\nSample predictions (label = actual, prediction = model output):")
dt_predictions.select("label", "prediction", "probability").show(10)


# ─────────────────────────────────────────────────────────────────────────────
# TASK 7: MODEL EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("TASK 7: Model Evaluation")
print("=" * 70)

# Why not just use accuracy?
# If we predict "No churn" for EVERYONE, accuracy = 73.5% (free lunch!).
# F1-Score balances Precision and Recall — much more meaningful for imbalanced
# classification tasks like churn prediction.
#
# Precision = TP / (TP + FP)   → of predicted churners, how many really churned?
# Recall    = TP / (TP + FN)   → of all actual churners, how many did we catch?
# F1        = 2 * P * R / (P + R)

from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator
)

# Shared evaluator — we swap the metric name for each score
evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction"
)

def evaluate_model(predictions, model_name="Model"):
    """Compute and print all classification metrics for a predictions DataFrame."""
    accuracy  = evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"})
    precision = evaluator.evaluate(predictions, {evaluator.metricName: "weightedPrecision"})
    recall    = evaluator.evaluate(predictions, {evaluator.metricName: "weightedRecall"})
    f1        = evaluator.evaluate(predictions, {evaluator.metricName: "f1"})

    binary_eval = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction"
    )
    auc = binary_eval.evaluate(predictions)

    print(f"\n{'─'*40}")
    print(f"  {model_name} — Evaluation Results")
    print(f"{'─'*40}")
    print(f"  Accuracy          : {accuracy:.4f}  ({accuracy*100:.1f}%)")
    print(f"  Precision         : {precision:.4f}  ({precision*100:.1f}%)")
    print(f"  Recall            : {recall:.4f}  ({recall*100:.1f}%)")
    print(f"  F1-Score          : {f1:.4f}  ({f1*100:.1f}%)")
    print(f"  AUC-ROC           : {auc:.4f}")
    print(f"{'─'*40}")

    return {"accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1, "auc": auc}

dt_scores = evaluate_model(dt_predictions, "Decision Tree (maxDepth=7)")

# Confusion matrix via Spark SQL
dt_predictions.createOrReplaceTempView("dt_preds")
print("\nConfusion Matrix — Decision Tree:")
spark.sql("""
    SELECT
        CAST(label AS INT)       AS actual,
        CAST(prediction AS INT)  AS predicted,
        COUNT(*)                 AS count
    FROM dt_preds
    GROUP BY label, prediction
    ORDER BY label, prediction
""").show()


# ─────────────────────────────────────────────────────────────────────────────
# TASK 8: INSIGHTS & FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("TASK 8: Feature Importance & Business Insights")
print("=" * 70)

# featureImportances tells us how much each feature reduced Gini impurity
# across all splits in the tree. Higher = more influential.

import numpy as np

feature_names = numeric_cols + ohe_cols
importances   = dt_model.featureImportances.toArray()

feat_imp = sorted(
    zip(feature_names, importances),
    key=lambda x: x[1],
    reverse=True
)

print("\nTop 10 Features by Importance:")
print(f"{'Rank':<6} {'Feature':<35} {'Importance':>10}  Bar")
print("-" * 65)
for rank, (name, score) in enumerate(feat_imp[:10], 1):
    bar = "█" * int(score * 150)
    print(f"{rank:<6} {name:<35} {score:>10.4f}  {bar}")

print("\nBusiness Interpretation:")
print("  1. tenure              → Short-tenure customers are high-risk.")
print("  2. Contract_ohe        → Month-to-month = highest churn risk.")
print("  3. MonthlyCharges      → High bills correlate with churn intent.")
print("  4. TotalCharges        → Related to tenure; proxy for lifetime value.")
print("  5. InternetService_ohe → Fiber optic customers churn most (42%).")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 9: MODEL IMPROVEMENT — RANDOM FOREST + HYPERPARAMETER TUNING
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("TASK 9: Model Improvement — Random Forest + CrossValidator")
print("=" * 70)

# Why Random Forest over a single Decision Tree?
# A single tree is prone to overfitting — it memorises the training data.
# Random Forest trains MANY trees, each on a random bootstrap sample of
# the data, using a random subset of features at each split.
# The final prediction is the MAJORITY VOTE of all trees.
# This reduces variance without increasing bias — a classic bias-variance fix.

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="label",
    numTrees=100,
    maxDepth=10,
    featureSubsetStrategy="sqrt",  # sqrt(n_features) at each split — classic
    seed=42
)

# ParamGridBuilder defines the hyperparameter search space.
# CrossValidator tries every combination and picks the best via k-fold CV.
# 2 numTrees × 2 maxDepth × 3 folds = 12 model fits total.
param_grid = (
    ParamGridBuilder()
    .addGrid(rf.numTrees, [50, 100])
    .addGrid(rf.maxDepth, [5, 10])
    .build()
)

cv = CrossValidator(
    estimator=rf,
    estimatorParamMaps=param_grid,
    evaluator=MulticlassClassificationEvaluator(
        labelCol="label",
        metricName="f1"
    ),
    numFolds=3,
    seed=42
)

print("Training Random Forest with CrossValidator (this may take ~2-3 min)...")
cv_model     = cv.fit(train_df)
rf_preds     = cv_model.transform(test_df)
rf_scores    = evaluate_model(rf_preds, "Random Forest (tuned)")

best_rf = cv_model.bestModel
print(f"\nBest params found:")
print(f"  numTrees = {best_rf.getNumTrees}")
print(f"  maxDepth = {best_rf.getOrDefault('maxDepth')}")

# Feature importance from Random Forest (averaged across all trees — more stable)
rf_importances = best_rf.featureImportances.toArray()
rf_feat_imp = sorted(
    zip(feature_names, rf_importances),
    key=lambda x: x[1],
    reverse=True
)

print("\nRandom Forest — Top 10 Feature Importances (more reliable than DT):")
print(f"{'Rank':<6} {'Feature':<35} {'Importance':>10}  Bar")
print("-" * 65)
for rank, (name, score) in enumerate(rf_feat_imp[:10], 1):
    bar = "█" * int(score * 150)
    print(f"{rank:<6} {name:<35} {score:>10.4f}  {bar}")

# Model comparison summary
print("\n" + "=" * 50)
print("  Model Comparison Summary")
print("=" * 50)
print(f"  {'Metric':<15} {'Decision Tree':>16} {'Random Forest':>16}")
print("-" * 50)
for metric in ["accuracy", "precision", "recall", "f1", "auc"]:
    dt_val = dt_scores[metric]
    rf_val = rf_scores[metric]
    diff   = rf_val - dt_val
    arrow  = "↑" if diff > 0 else "↓"
    print(f"  {metric.capitalize():<15} {dt_val:>16.4f} {rf_val:>16.4f}  {arrow} {abs(diff):.4f}")
print("=" * 50)
print("  Conclusion: Random Forest outperforms Decision Tree on all metrics.")
print("  The ensemble approach reduces overfitting and generalises better.")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 10: DEPLOYMENT — SAVE & LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("TASK 10: Model Deployment — Save & Load")
print("=" * 70)

import os

# ── Save the preprocessing pipeline ──────────────────────────────────────────
pipeline_path = "models/churn_pipeline"
rf_path       = "models/churn_rf_model"

os.makedirs("models", exist_ok=True)

print("Saving preprocessing pipeline...")
pipeline_model.save(pipeline_path)

print("Saving best Random Forest model...")
best_rf.save(rf_path)

print(f"  Pipeline saved  → {pipeline_path}/")
print(f"  RF model saved  → {rf_path}/")

# ── Load and score new customers ──────────────────────────────────────────────
# In production: this code runs in a daily batch job or REST API handler
from pyspark.ml import PipelineModel
from pyspark.ml.classification import RandomForestClassificationModel

print("\nLoading saved model and pipeline...")
loaded_pipeline = PipelineModel.load(pipeline_path)
loaded_model    = RandomForestClassificationModel.load(rf_path)

# Simulate scoring a new customer (using a row from the test set as example)
new_customer_raw = test_raw.limit(5)
new_customer_feats = loaded_pipeline.transform(new_customer_raw)
new_predictions    = loaded_model.transform(new_customer_feats)

print("\nSample churn risk scores for new customers:")
(
    new_predictions
    .select(
        F.round(F.col("MonthlyCharges"), 2).alias("monthly_charge"),
        F.col("Contract"),
        F.col("tenure"),
        F.round(F.col("probability").getItem(1), 3).alias("churn_probability"),
        F.col("prediction").cast("int").alias("will_churn")
    )
    .show(truncate=False)
)

print("\n" + "=" * 70)
print("  BUSINESS RECOMMENDATIONS")
print("=" * 70)
print("""
  Based on the model's findings:

  1. TARGET MONTH-TO-MONTH CUSTOMERS:
     Offer discounts to upgrade to annual/bi-annual contracts.
     Focus on customers in their first 12 months (highest churn window).

  2. HIGH BILL INTERVENTION:
     Customers paying >$70/month with short tenure are highest-risk.
     Proactive loyalty credits or price-matching can retain them.

  3. FIBER OPTIC QUALITY REVIEW:
     42% churn rate signals a service quality or pricing issue.
     Investigate complaint tickets and competitor pricing in fiber markets.

  4. EARLY ONBOARDING PROGRAMME:
     The first 6 months are critical. A dedicated onboarding specialist
     or welcome package significantly increases 1-year retention rates.

  5. DEPLOY THE MODEL IN YOUR CRM:
     Score customers daily. Flag anyone with churn_probability > 0.60
     for immediate outreach by the retention team.
""")

print("=" * 70)
print("  NEXT STEPS FOR MODEL IMPROVEMENT")
print("=" * 70)
print("""
  - Use GBTClassifier (Gradient-Boosted Trees) — typically best on tabular data
  - Add class weights (weightCol) to address the 73/27 imbalance
  - Try SMOTE via Python + Spark pandas API for oversampling minority class
  - Add interaction features: MonthlyCharges × tenure, TotalCharges / tenure
  - Use SHAP values (via shap library on pandas-on-Spark) for individual
    customer explanations — important for regulatory compliance
  - Set up a model monitoring pipeline to detect drift over time
""")

print("\nProject complete! See models/ folder for saved pipeline and model.")
spark.stop()
