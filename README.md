# PySpark Customer Churn Prediction Engine

### Scalable Machine Learning for Telecom Retention Strategy

---

## Project Overview

Customer churn is one of the most critical challenges in subscription-based businesses. This project builds a **scalable churn prediction system using PySpark MLlib**, enabling companies to proactively identify customers at risk of leaving.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-3.x-E25A1C?style=flat&logo=apachespark&logoColor=white)
![Spark SQL](https://img.shields.io/badge/Spark_SQL-3.x-FDEE21?style=flat&logo=apachespark&logoColor=black)
![MLlib](https://img.shields.io/badge/MLlib-Spark_ML-FF6F00?style=flat&logo=apachespark&logoColor=white)
![Hadoop](https://img.shields.io/badge/Hadoop-Compatible-66CCFF?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

**What this project does:**

* Predicts whether a customer will churn using distributed machine learning
* Handles large-scale telecom datasets efficiently with PySpark
* Provides actionable insights to reduce customer attrition

**Why it matters:**
Reducing churn by just **5% can increase profits by 25–95%**. This solution helps businesses shift from reactive to proactive retention strategies.

**Why PySpark?**

* Distributed data processing for big data
* Efficient ML pipelines with MLlib
* Scalable to millions of users

---

## Tech Stack

| Technology | Purpose                        |
| ---------- | ------------------------------ |
| PySpark    | Distributed data processing    |
| Spark SQL  | Data querying & transformation |
| MLlib      | Machine learning modeling      |
| Python     | Core programming language      |
| Dataset    | Telecom Customer Churn Dataset |

---

## Dataset Description

* **Source:** Public telecom churn dataset (e.g., Kaggle / IBM sample data)
* **Size:** ~7,000–1M+ records (scalable)
* **Features:**

  * Customer demographics
  * Subscription details
  * Usage behavior
  * Billing information

**Target Variable:**

* `Churn` → Yes / No


---

## Step-by-Step Workflow

### 1. Data Ingestion

* Load dataset using PySpark DataFrames
* Handle distributed file reading

### 2. Data Cleaning

* Missing value imputation
* Data type casting
* Outlier handling

### 3. Exploratory Data Analysis (EDA)

* Churn distribution
* Feature correlations
* Behavioral trends

### 4. Feature Engineering

* Encoding categorical variables
* Feature scaling
* Creating behavioral metrics

### 5. Model Training

* Logistic Regression
* Random Forest Classifier

### 6. Model Evaluation

* Accuracy, Precision, Recall, F1-score, AUC

### 7. Hyperparameter Tuning

* Grid Search with CrossValidator

### 8. Deployment (Optional)

* Model export for real-time scoring

---

## Key Insights

* Customers with month-to-month contracts show the highest churn rate
* Electronic check payment users are more likely to churn
* High customer service calls correlate strongly with churn
* Customers with low tenure (< 12 months) are at highest risk
* Bundled services (internet + phone) significantly reduce churn

---

## Model Performance

| Model               | Accuracy | Precision | Recall | F1 Score | AUC  |
| ------------------- | -------- | --------- | ------ | -------- | ---- |
| Logistic Regression | 0.81     | 0.78      | 0.72   | 0.75     | 0.84 |
| Random Forest       | 0.86     | 0.83      | 0.79   | 0.81     | 0.90 |

**Best Model:** Random Forest Classifier

---

## Business Recommendations

* Target new customers early with retention campaigns
* Offer incentives for switching to long-term contracts
* Improve experience for users paying via electronic check
* Reduce churn by addressing customer support pain points
* Promote bundled service packages

---

## Next Improvements

* Implement advanced models (XGBoost, LightGBM)
* Add deep learning (Neural Networks with Spark)
* Real-time churn prediction using Spark Streaming
* Deploy model via REST API (Flask / FastAPI)
* Integrate dashboard (Power BI / Streamlit)

---

## Requirements

```
pyspark==3.x
pandas
numpy
matplotlib
seaborn
scikit-learn
```

---

## Tools Used

| Tool    | Purpose                    |
| ------- | -------------------------- |
| Jupyter | Experimentation & analysis |
| PySpark | Big data processing        |
| MLlib   | Machine learning models    |
| Git     | Version control            |
| VS Code | Development environment    |

---

## Author

**Your Name**
Data Analyst | Machine Learning Engineer
[![[LinkedIn](https://www.linkedin.com/in/shahdusama/)](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat&logo=linkedin)]
[![[GitHub](https://github.com/ShahdUsama24)](https://img.shields.io/badge/GitHub-Follow-181717?style=flat&logo=github)]


---

If you found this project useful, consider starring the repository.
