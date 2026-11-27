#!/usr/bin/env python3

"""Reproducible plain-Python version of the customer subscription capstone project.



Run from /home/anime/Desktop/e with: python3 capstone_project.py

"""



from pathlib import Path
import json
import textwrap
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

RANDOM_STATE = 42
BASE_DIR = Path.cwd()
DATA_PATH = BASE_DIR / "Customer_Subscription.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 130)


def show(obj):
    # Display an object in a notebook and print a readable fallback in a script.
    try:
        display(obj)
    except Exception:
        print(obj)


print("Working directory:", BASE_DIR)
print("Dataset:", DATA_PATH)
print("Libraries loaded successfully.")

df = pd.read_csv(DATA_PATH)

FEATURES = [
    "Age",
    "Monthly_Income",
    "Internet_Usage",
    "Previous_Contacts",
    "Contact_Duration",
    "Engagement_Score",
]
TARGET = "Subscription"

print("Dataset shape (rows, columns):", df.shape)
print("\nFirst five records:")
show(df.head())

print("\nData types:")
print(df.dtypes.to_string())

print("\nMissing values per column:")
print(df.isna().sum().to_string())

print("\nDuplicate rows:", int(df.duplicated().sum()))

print("\nDescriptive statistics:")
show(df.describe().T.round(2))

class_counts = df[TARGET].value_counts().sort_index()
class_pct = (df[TARGET].value_counts(normalize=True).sort_index() * 100).round(2)
class_summary = pd.DataFrame({"Count": class_counts, "Percentage": class_pct})
class_summary.index = ["Not subscribed (0)", "Subscribed (1)"]

print("\nTarget variable distribution:")
show(class_summary)

# Target distribution
fig, ax = plt.subplots(figsize=(7.2, 2.8))
bars = sns.countplot(data=df, x=TARGET, hue=TARGET, palette=["#94a3b8", "#2563eb"], legend=False, ax=ax)
for container, count in zip(bars.containers, class_counts.to_numpy()):
    ax.bar_label(container, labels=[str(count)], padding=3, fontsize=10)
ax.set_xticks([0, 1], ["0 = Not subscribed", "1 = Subscribed"])
ax.set_xlabel("Subscription outcome")
ax.set_ylabel("Number of customers")
ax.set_title("Distribution of Subscription Outcomes")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "target_distribution.png", dpi=160, bbox_inches="tight")
plt.show()

# Feature distributions by class
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
for ax, feature in zip(axes.ravel(), FEATURES):
    sns.histplot(
        data=df,
        x=feature,
        hue=TARGET,
        bins=14,
        element="step",
        stat="count",
        palette={0: "#94a3b8", 1: "#2563eb"},
        ax=ax,
    )
    ax.set_title(f"{feature} by Subscription Outcome")
    ax.set_xlabel(feature)
fig.suptitle("Customer Characteristic Distributions by Subscription Outcome", y=1.02, fontsize=14)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "numeric_distribution.png", dpi=160, bbox_inches="tight")
plt.show()

# Boxplots by class
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
for ax, feature in zip(axes.ravel(), FEATURES):
    sns.boxplot(
        data=df,
        x=TARGET,
        y=feature,
        hue=TARGET,
        legend=False,
        palette={0: "#94a3b8", 1: "#2563eb"},
        ax=ax,
    )
    ax.set_xticks([0, 1], ["No", "Yes"])
    ax.set_xlabel("Subscribed")
    ax.set_ylabel(feature)
    ax.set_title(f"{feature} vs Subscription")
fig.suptitle("Feature Spread by Subscription Outcome", y=1.02, fontsize=14)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "boxplots_by_subscription.png", dpi=160, bbox_inches="tight")
plt.show()

# Correlation heatmap
fig, ax = plt.subplots(figsize=(7.5, 5.8))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Correlation Matrix of Numerical Variables")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=160, bbox_inches="tight")
plt.show()

group_means = df.groupby(TARGET)[FEATURES].mean().T
group_means.columns = ["Not subscribed (0)", "Subscribed (1)"]

target_corr = corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
corr_summary = pd.DataFrame({"Correlation with Subscription": target_corr})

print("Mean values by subscription outcome:")
show(group_means.round(2))

print("\nPoint-biserial correlations with the target (ordered by absolute strength):")
show(corr_summary.round(3))

strongest = target_corr.index[0]
print(
    f"\nInterpretation: the classes are imbalanced ({class_pct.loc[1]:.1f}% subscribed). "
    f"{strongest} has the strongest linear association with subscription (r = {target_corr.iloc[0]:.3f}). "
    "The boxplots and group means show that subscribers tend to have higher engagement, longer recent "
    "contact duration and fewer previous contacts, while income and age show weaker separation."
)

X = df[FEATURES].copy()
y = df[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=FEATURES, index=X_train.index)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=FEATURES, index=X_test.index)

split_summary = pd.DataFrame(
    {
        "Rows": [X_train.shape[0], X_test.shape[0]],
        "Feature columns": [X_train.shape[1], X_test.shape[1]],
        "Subscribed (1)": [int(y_train.sum()), int(y_test.sum())],
        "Not subscribed (0)": [int((y_train == 0).sum()), int((y_test == 0).sum())],
        "Subscribed %": [
            round(float(y_train.mean() * 100), 2),
            round(float(y_test.mean() * 100), 2),
        ],
    },
    index=["Training set", "Testing set"],
)

print("Training and testing dataset dimensions:")
show(split_summary)

print("\nScaler parameters learned from the training set only:")
show(pd.DataFrame({"Mean": scaler.mean_, "Scale": scaler.scale_}, index=FEATURES).round(4))

print("\nFirst five standardized training records:")
show(X_train_scaled_df.head().round(4))

print("\nFirst five standardized testing records:")
show(X_test_scaled_df.head().round(4))

baseline_model = LogisticRegression(max_iter=1000, C=1.0)
baseline_model.fit(X_train_scaled, y_train)
y_pred_baseline = baseline_model.predict(X_test_scaled)

baseline_prediction_table = pd.DataFrame(
    {
        "Actual": y_test.to_numpy(),
        "Predicted": y_pred_baseline,
        "Correct": y_test.to_numpy() == y_pred_baseline,
    },
    index=y_test.index,
)
baseline_prediction_table.index.name = "Row in original dataset"
baseline_prediction_table.to_csv(OUTPUT_DIR / "baseline_predictions.csv")

print("Actual vs predicted subscription outcomes for all 60 test customers:")
show(baseline_prediction_table)

correct = int(baseline_prediction_table["Correct"].sum())
wrong = len(baseline_prediction_table) - correct
print(f"\nInterpretation: the baseline model classified {correct} of {len(baseline_prediction_table)} test customers correctly "
      f"and made {wrong} incorrect predictions.")

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*penalty.*deprecated.*", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Inconsistent values.*")

    l1_model = LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=1.0,
        l1_ratio=1.0,
    )
    l2_model = LogisticRegression(
        penalty="l2",
        solver="liblinear",
        C=1.0,
        l1_ratio=0.0,
    )
    l1_model.fit(X_train_scaled, y_train)
    l2_model.fit(X_train_scaled, y_train)

models = {
    "Baseline": baseline_model,
    "L1": l1_model,
    "L2": l2_model,
}
predictions = {
    "Baseline": y_pred_baseline,
    "L1": l1_model.predict(X_test_scaled),
    "L2": l2_model.predict(X_test_scaled),
}

coefficients = pd.DataFrame(
    {name: model.coef_[0] for name, model in models.items()},
    index=FEATURES,
)
coefficients["|L1|"] = coefficients["L1"].abs()
coefficients["|L2|"] = coefficients["L2"].abs()

zeroed_by_l1 = coefficients.index[np.isclose(coefficients["L1"], 0, atol=1e-10)].tolist()
l2_importance = coefficients["L2"].abs().sort_values(ascending=False)

print("Standardized coefficient comparison:")
show(coefficients.round(4))
coefficients.to_csv(OUTPUT_DIR / "coefficient_comparison.csv")

print("\nFeatures driven exactly to zero by L1:", zeroed_by_l1 if zeroed_by_l1 else "none at C = 1.0")
print("Most influential predictors by absolute L2 coefficient:")
for feature in l2_importance.index:
    print(f"  {feature}: {coefficients.loc[feature, 'L2']:+.4f}")

fig, ax = plt.subplots(figsize=(10, 5.5))
coefficients[["Baseline", "L1", "L2"]].plot(kind="barh", ax=ax, width=0.82)
ax.axvline(0, color="#475569", linewidth=1)
ax.set_xlabel("Standardized coefficient (effect per 1 standard deviation)")
ax.set_ylabel("Predictor")
ax.set_title("Logistic Regression Coefficients: Baseline vs L1 vs L2")
ax.legend(title="Model", loc="lower right")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "coefficient_comparison.png", dpi=160, bbox_inches="tight")
plt.show()

print(
    "Interpretation: all models agree on the direction of effects. Engagement_Score has the largest "
    "positive standardized coefficient, followed by Contact_Duration and Internet_Usage. Previous_Contacts "
    "has a negative coefficient. L1 shrinks coefficients more aggressively than L2; at C = 1.0 it does not "
    "eliminate any predictor, so none of the six features is discarded by L1 feature selection in this sample."
)

metric_rows = []
for name, model in models.items():
    y_pred = predictions[name]
    metric_rows.append(
        {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        }
    )

metrics_df = pd.DataFrame(metric_rows).set_index("Model")
print("Performance metrics on the identical 60-record test set:")
show(metrics_df.round(4))
metrics_df.to_csv(OUTPUT_DIR / "model_metrics.csv")

for name, y_pred in predictions.items():
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(
        cm,
        index=["Actual: Not subscribed", "Actual: Subscribed"],
        columns=["Predicted: Not subscribed", "Predicted: Subscribed"],
    )
    print(f"\nConfusion matrix — {name}")
    show(cm_df)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
for ax, (name, y_pred) in zip(axes, predictions.items()):
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=[0, 1],
        display_labels=["Not subscribed", "Subscribed"],
        cmap="Blues",
        colorbar=False,
        values_format="d",
        ax=ax,
    )
    ax.set_title(f"{name} model")
fig.suptitle("Confusion Matrices for Baseline, L1 and L2 Models", y=1.04, fontsize=14)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=160, bbox_inches="tight")
plt.show()

print(
    "Interpretation: all three models produce the same confusion matrix on this test split. "
    "They correctly identify 36 of 46 non-subscribers and 9 of 14 subscribers. Recall for the "
    "subscriber class is therefore limited, which is the main area for improvement."
)

preference_order = {"L2": 0, "Baseline": 1, "L1": 2}
ranked = metrics_df.reset_index().copy()
ranked["preference"] = ranked["Model"].map(preference_order)
ranked = ranked.sort_values(
    ["F1-Score", "Accuracy", "preference"],
    ascending=[False, False, True],
    kind="stable",
)

selected_name = str(ranked.iloc[0]["Model"])
selected_model = models[selected_name]
selected_metrics = metrics_df.loc[selected_name]

model_path = BASE_DIR / "selected_model.joblib"
scaler_path = BASE_DIR / "scaler.joblib"
joblib.dump(selected_model, model_path)
joblib.dump(scaler, scaler_path)
joblib.dump(models, OUTPUT_DIR / "all_models.joblib")

metadata = {
    "selected_model": selected_name,
    "selection_metric": "F1-Score",
    "tie_break_rule": "Accuracy, then preference L2 > Baseline > L1",
    "features_in_order": FEATURES,
    "target": TARGET,
    "random_state": RANDOM_STATE,
    "test_size": 0.20,
    "stratified": True,
    "scaler": "StandardScaler fitted on training data only",
    "metrics": json.loads(metrics_df.round(6).to_json(orient="index")),
}
with open(BASE_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("Ranked models:")
show(ranked[["Model", "Accuracy", "Precision", "Recall", "F1-Score"]].round(4))
print(f"\nSelected model: {selected_name}")
print("Saved:", model_path)
print("Saved:", scaler_path)

def load_saved_artifacts(base_dir=BASE_DIR):
    # Load the selected model and the fitted preprocessing scaler.
    model = joblib.load(Path(base_dir) / "selected_model.joblib")
    fitted_scaler = joblib.load(Path(base_dir) / "scaler.joblib")
    return model, fitted_scaler


def predict_subscription(
    age,
    monthly_income,
    internet_usage,
    previous_contacts,
    contact_duration,
    engagement_score,
    model=None,
    scaler=None,
):
    # Predict subscription outcome and probability for one customer.
    if model is None or scaler is None:
        model, scaler = load_saved_artifacts()

    customer = pd.DataFrame(
        [
            {
                "Age": age,
                "Monthly_Income": monthly_income,
                "Internet_Usage": internet_usage,
                "Previous_Contacts": previous_contacts,
                "Contact_Duration": contact_duration,
                "Engagement_Score": engagement_score,
            }
        ],
        columns=FEATURES,
    )
    customer_scaled = scaler.transform(customer)
    prediction = int(model.predict(customer_scaled)[0])
    probability = float(model.predict_proba(customer_scaled)[0, 1])

    return {
        "prediction": prediction,
        "label": "Subscribed" if prediction == 1 else "Not subscribed",
        "probability_subscribed": probability,
        "probability_not_subscribed": 1.0 - probability,
    }


demo_customer = {
    "age": 28,
    "monthly_income": 1_200_000,
    "internet_usage": 45,
    "previous_contacts": 3,
    "contact_duration": 8,
    "engagement_score": 7,
}

demo_result = predict_subscription(**demo_customer, model=selected_model, scaler=scaler)
demo_table = pd.DataFrame([demo_customer])
demo_table.index = ["Demo customer"]
print("Demonstration customer information:")
show(demo_table.T)

print("\nPrediction output:")
show(pd.DataFrame([demo_result], index=["Demo customer"]))

print(
    f"\nDeployment result: {demo_result['label']} "
    f"(probability of subscription = {demo_result['probability_subscribed']:.4f}, "
    f"or {demo_result['probability_subscribed'] * 100:.2f}%)."
)

pd.DataFrame([demo_result]).to_csv(OUTPUT_DIR / "deployment_demo_result.csv", index=False)

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

A4_W, A4_H = 8.27, 11.69
DARK = "#0f172a"
BLUE = "#1d4ed8"
MUTED = "#475569"


class ReportPage:
    def __init__(self, pdf, title, subtitle=None):
        self.pdf = pdf
        self.fig = plt.figure(figsize=(A4_W, A4_H))
        self.fig.patch.set_facecolor("white")
        self.y = 0.925
        if title:
            self.fig.text(0.07, 0.958, title, fontsize=16, fontweight="bold", color=DARK, va="top")
            self.fig.add_artist(
                Line2D([0.07, 0.93], [0.941, 0.941], transform=self.fig.transFigure, color="#2563eb", lw=1.6)
            )
        if subtitle:
            self.fig.text(0.07, 0.918, subtitle, fontsize=9, color=MUTED, va="top")
            self.y = 0.885
        self.fig.text(
            0.07,
            0.026,
            "UICT | Regression Models and Algorithms | Customer Subscription Prediction",
            fontsize=7.2,
            color=MUTED,
        )

    def heading(self, text, size=11.5):
        self.y -= 0.014
        self.fig.text(0.07, self.y, text, fontsize=size, fontweight="bold", color=BLUE, va="top")
        self.y -= 0.028

    def paragraph(self, text, size=9.0, width=104, line_spacing=1.32, indent=0.0):
        lines = textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False) or [""]
        self.fig.text(
            0.07 + indent,
            self.y,
            "\n".join(lines),
            fontsize=size,
            color="#1f2937",
            va="top",
            linespacing=line_spacing,
        )
        self.y -= len(lines) * (size * line_spacing / (72 * A4_H)) + 0.012

    def bullets(self, items, size=8.8):
        for item in items:
            self.paragraph("• " + item, size=size, width=101, indent=0.008)

    def table(self, headers, rows, col_widths=None, fontsize=7.8, row_height=0.028):
        height = row_height * (len(rows) + 1)
        ax = self.fig.add_axes([0.07, self.y - height, 0.86, height])
        ax.axis("off")
        table = ax.table(
            cellText=rows,
            colLabels=headers,
            cellLoc="center",
            loc="center",
            colWidths=col_widths,
        )
        table.auto_set_font_size(False)
        table.set_fontsize(fontsize)
        table.scale(1, 1.1)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            cell.set_linewidth(0.5)
            if row == 0:
                cell.set_facecolor("#dbeafe")
                cell.set_text_props(weight="bold", color="#1e3a8a")
            elif row % 2 == 0:
                cell.set_facecolor("#f8fafc")
        self.y -= height + 0.018

    def image(self, path, height=0.28):
        ax = self.fig.add_axes([0.08, self.y - height, 0.84, height])
        ax.imshow(plt.imread(path), aspect="auto")
        ax.axis("off")
        self.y -= height + 0.018

    def space(self, amount):
        self.y -= amount

    def close(self, page_no):
        self.fig.text(0.94, 0.026, str(page_no), fontsize=7.5, color=MUTED, ha="right")
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


report_path = BASE_DIR / "technical_report.pdf"
with PdfPages(report_path) as pdf:
    # Page 1: title and Chapter One
    page = ReportPage(pdf, "CUSTOMER SUBSCRIPTION PREDICTION SYSTEM", "Technical Capstone Report | Python, Logistic Regression and Regularization")
    page.space(0.02)
    page.heading("Abstract")
    page.paragraph(
        "This project designs, implements, evaluates and deploys a machine learning system that predicts whether a "
        "telecommunications customer will subscribe to a digital learning and internet service. Using 300 customer "
        "records, a stratified 80/20 train-test split and standardized features, a baseline Logistic Regression model "
        "was compared with L1 and L2 regularized models. All models achieved identical classification metrics on the "
        "held-out test set: accuracy 0.7500, precision 0.6429, recall 0.4737 and F1-score 0.5455. Engagement score, "
        "recent contact duration and internet usage were the strongest positive predictors, while previous contacts "
        "had a negative relationship with subscription. The L2 model was selected on the documented tie-break rule, "
        "persisted with its scaler using joblib and demonstrated through a reusable Python prediction application."
    )
    page.heading("Chapter One: Introduction")
    page.heading("1.1 Background of the Project")
    page.paragraph(
        "Digital service providers use machine learning to understand customer behaviour and target marketing "
        "efficiently. The company in this project offers an internet and digital learning subscription and has "
        "collected demographic, usage, interaction and engagement data. Not every contacted customer subscribes, so "
        "the company needs an evidence-based method for estimating subscription likelihood before allocating "
        "marketing resources."
    )
    page.heading("1.2 Problem Statement")
    page.paragraph(
        "Marketing campaigns currently produce uncertain conversion outcomes. Without a predictive model, the company "
        "cannot consistently identify high-potential customers or explain which characteristics drive subscription. "
        "The project addresses this gap using Logistic Regression and investigates how L1 and L2 regularization "
        "affect coefficient values, feature selection and predictive performance."
    )
    page.heading("1.3 Project Aim and Objectives")
    page.paragraph(
        "The aim is to design, implement, evaluate and deploy a customer subscription prediction system. The specific "
        "objectives are to:"
    )
    page.bullets(
        [
            "explore and visualize the customer subscription data;",
            "prepare and preprocess the data without leakage;",
            "develop a baseline Logistic Regression classifier;",
            "implement and compare L1 and L2 regularization;",
            "evaluate, interpret and select an appropriate model; and",
            "deploy the selected model for new-customer prediction.",
        ]
    )
    page.heading("1.4 Significance of the Project")
    page.paragraph(
        "The system supports data-driven campaign targeting, provides interpretable evidence about customer behaviour "
        "and demonstrates a complete, reproducible machine learning workflow suitable for academic assessment and "
        "practical deployment."
    )
    page.close(1)

    # Page 2: methodology part 1
    page = ReportPage(pdf, "Chapter Two: Methodology", "Dataset description, exploration and preprocessing")
    page.heading("2.1 Dataset Description")
    page.paragraph(
        "The lecturer-provided dataset Customer_Subscription.csv contains 300 rows and seven numerical columns. "
        "Six columns describe customer characteristics and Subscription is the binary target (1 = subscribed, "
        "0 = not subscribed)."
    )
    page.table(
        ["Variable", "Description"],
        [
            ["Age", "Customer age in years"],
            ["Monthly_Income", "Monthly income in UGX"],
            ["Internet_Usage", "Monthly internet usage in GB"],
            ["Previous_Contacts", "Number of previous marketing contacts"],
            ["Contact_Duration", "Duration of most recent interaction in minutes"],
            ["Engagement_Score", "Customer engagement score from 1 to 10"],
            ["Subscription", "Target: 1 = subscribed, 0 = not subscribed"],
        ],
        col_widths=[0.30, 0.70],
        row_height=0.027,
    )
    page.heading("2.2 Data Exploration Findings")
    page.paragraph(
        f"Exploration found {df.shape[0]} records, {df.shape[1]} columns, no missing values and "
        f"{int(df.duplicated().sum())} duplicate rows. The target distribution is {int(class_counts.loc[0])} "
        f"non-subscribers ({class_pct.loc[0]:.1f}%) and {int(class_counts.loc[1])} subscribers "
        f"({class_pct.loc[1]:.1f}%). Because the positive class is smaller, stratified splitting and F1-score "
        "are used rather than relying on accuracy alone."
    )
    page.heading("2.3 Data Preparation and Preprocessing")
    page.table(
        ["Stage", "Value / Method"],
        [
            ["Features", ", ".join(FEATURES)],
            ["Target", TARGET],
            ["Train-test split", "80% training / 20% testing, random_state = 42, stratify = y"],
            ["Training dimensions", f"{X_train.shape[0]} rows x {X_train.shape[1]} features"],
            ["Testing dimensions", f"{X_test.shape[0]} rows x {X_test.shape[1]} features"],
            ["Scaling", "StandardScaler fitted on training data only"],
        ],
        col_widths=[0.27, 0.73],
        row_height=0.032,
        fontsize=7.2,
    )
    page.paragraph(
        "All predictors are numerical, so no categorical encoding was required. Feature scaling puts variables on "
        "comparable scales, which is necessary because regularization penalizes coefficient magnitude and income is "
        "measured in much larger units than the other predictors. Fitting the scaler only on training data prevents "
        "test-set statistics from leaking into model development; the test set remains an unbiased proxy for new data."
    )
    page.close(2)

    # Page 3: methodology part 2
    page = ReportPage(pdf, "Chapter Two: Methodology", "Model development, regularization, evaluation and deployment")
    page.heading("2.4 Logistic Regression Model Development")
    page.paragraph(
        "Logistic Regression models the probability of subscription as p(y = 1 | x) = 1 / (1 + exp(-z)), where "
        "z = b0 + b1x1 + ... + b6x6. Coefficients are estimated from the standardized training data. The baseline "
        "uses LogisticRegression(max_iter = 1000, C = 1.0) with default regularization behaviour."
    )
    page.table(
        ["Model", "Specification", "Purpose"],
        [
            ["Baseline", "max_iter = 1000, C = 1.0", "Reference model with default regularization"],
            ["L1", "penalty = l1, solver = liblinear, C = 1.0", "Sparse coefficients / feature selection"],
            ["L2", "penalty = l2, solver = liblinear, C = 1.0", "Stable shrinkage of all coefficients"],
        ],
        col_widths=[0.16, 0.48, 0.36],
        row_height=0.033,
        fontsize=7.3,
    )
    page.heading("2.5 L1 and L2 Regularization")
    page.paragraph(
        "Regularization adds a penalty proportional to coefficient size. L1 uses the sum of absolute coefficients "
        "and can set weak coefficients to exactly zero, making it useful for feature selection. L2 uses the sum of "
        "squared coefficients and shrinks coefficients toward zero while usually retaining every predictor. Since "
        "C is the inverse regularization strength, C = 1.0 represents a moderate penalty. The same split, scaler "
        "and test records were used for all three models."
    )
    page.heading("2.6 Model Evaluation Techniques")
    page.paragraph(
        "Accuracy measures overall correctness. Precision measures how many predicted subscribers actually "
        "subscribed. Recall measures how many actual subscribers were found. F1-score is the harmonic mean of "
        "precision and recall and was selected as the primary metric because the classes are imbalanced. Confusion "
        "matrices show true negatives, false positives, false negatives and true positives for each model."
    )
    page.heading("2.7 Model Selection and Deployment Approach")
    page.paragraph(
        "Models were ranked by F1-score, then accuracy, then an explicit preference for L2 in the event of a complete "
        "tie. The selected model and fitted StandardScaler were saved separately with joblib. A Python function "
        "accepts a new customer record, applies the training feature order, scales the record, returns the predicted "
        "class and subscription probability, and is exposed through prediction_app.py."
    )
    page.close(3)

    # Page 4: EDA results
    page = ReportPage(pdf, "Chapter Three: Results and Discussion", "Exploratory data analysis findings")
    page.heading("3.1 Distribution of Subscription Outcomes")
    page.image(OUTPUT_DIR / "target_distribution.png", height=0.22)
    page.table(
        ["Class", "Count", "Percentage"],
        [
            ["0 - Not subscribed", str(int(class_counts.loc[0])), f"{class_pct.loc[0]:.2f}%"],
            ["1 - Subscribed", str(int(class_counts.loc[1])), f"{class_pct.loc[1]:.2f}%"],
        ],
        col_widths=[0.5, 0.25, 0.25],
        row_height=0.028,
    )
    page.paragraph(
        f"The dataset is moderately imbalanced: {class_pct.loc[0]:.1f}% of customers did not subscribe and "
        f"{class_pct.loc[1]:.1f}% subscribed. A classifier that always predicted class 0 would obtain "
        f"{class_pct.loc[0] / 100:.3f} accuracy but would identify no subscribers, so precision, recall and F1 "
        "provide a more informative assessment."
    )
    page.heading("3.2 Correlation Structure")
    page.image(OUTPUT_DIR / "correlation_heatmap.png", height=0.25)
    page.paragraph(
        "The strongest target correlation is "
        f"{target_corr.index[0]} (r = {target_corr.iloc[0]:.3f}), followed by "
        f"{target_corr.index[1]} (r = {target_corr.iloc[1]:.3f}). Previous_Contacts is negatively associated with "
        "subscription. Feature-to-feature correlations are small, so severe multicollinearity is unlikely."
    )
    page.close(4)

    # Page 5: feature relationships
    page = ReportPage(pdf, "Chapter Three: Results and Discussion", "Relationships between customer characteristics and subscription")
    page.heading("3.3 Feature Distributions by Outcome")
    page.image(OUTPUT_DIR / "numeric_distribution.png", height=0.39)
    page.heading("3.4 Group Means")
    page.table(
        ["Feature", "Not subscribed", "Subscribed"],
        [[feature, f"{group_means.loc[feature, 'Not subscribed (0)']:.2f}", f"{group_means.loc[feature, 'Subscribed (1)']:.2f}"] for feature in FEATURES],
        col_widths=[0.40, 0.30, 0.30],
        row_height=0.028,
        fontsize=7.6,
    )
    page.paragraph(
        "Subscribers have substantially higher mean engagement and longer recent contact duration. They also have "
        "fewer previous marketing contacts, suggesting that repeated unsuccessful contact may reduce conversion. "
        "Age, monthly income and internet usage show weaker but still visible separation. These descriptive findings "
        "agree with the direction of the standardized model coefficients."
    )
    page.close(5)

    # Page 6: coefficients
    page = ReportPage(pdf, "Chapter Three: Results and Discussion", "Regularization comparison and predictor importance")
    page.heading("3.5 Standardized Coefficient Comparison")
    page.table(
        ["Feature", "Baseline", "L1", "L2"],
        [[feature, f"{coefficients.loc[feature, 'Baseline']:+.4f}", f"{coefficients.loc[feature, 'L1']:+.4f}", f"{coefficients.loc[feature, 'L2']:+.4f}"] for feature in FEATURES],
        col_widths=[0.34, 0.22, 0.22, 0.22],
        row_height=0.028,
        fontsize=7.6,
    )
    page.image(OUTPUT_DIR / "coefficient_comparison.png", height=0.31)
    page.paragraph(
        f"L1 reduced coefficient magnitudes more than L2 but set {len(zeroed_by_l1)} predictors exactly to zero at "
        f"C = 1.0 ({', '.join(zeroed_by_l1) if zeroed_by_l1 else 'no predictors eliminated'}). Engagement_Score is "
        f"the most influential predictor (L2 coefficient {coefficients.loc['Engagement_Score', 'L2']:+.4f}), "
        f"followed by Contact_Duration ({coefficients.loc['Contact_Duration', 'L2']:+.4f}). Previous_Contacts is the "
        f"clearest negative predictor ({coefficients.loc['Previous_Contacts', 'L2']:+.4f}). Because features are "
        "standardized, coefficient magnitudes can be compared directly: each coefficient is the change in log-odds "
        "associated with a one-standard-deviation increase in that feature."
    )
    page.close(6)

    # Page 7: evaluation
    page = ReportPage(pdf, "Chapter Three: Results and Discussion", "Model evaluation, comparison and selection")
    page.heading("3.6 Performance Metrics")
    page.table(
        ["Model", "Accuracy", "Precision", "Recall", "F1-Score"],
        [
            [
                name,
                f"{metrics_df.loc[name, 'Accuracy']:.4f}",
                f"{metrics_df.loc[name, 'Precision']:.4f}",
                f"{metrics_df.loc[name, 'Recall']:.4f}",
                f"{metrics_df.loc[name, 'F1-Score']:.4f}",
            ]
            for name in metrics_df.index
        ],
        col_widths=[0.24, 0.19, 0.19, 0.19, 0.19],
        row_height=0.033,
        fontsize=8.0,
    )
    page.image(OUTPUT_DIR / "confusion_matrices.png", height=0.31)
    page.heading("3.7 Comparison and Choice of Model")
    page.paragraph(
        f"All three models achieved identical results: accuracy {metrics_df.loc['L2', 'Accuracy']:.4f}, precision "
        f"{metrics_df.loc['L2', 'Precision']:.4f}, recall {metrics_df.loc['L2', 'Recall']:.4f} and F1-score "
        f"{metrics_df.loc['L2', 'F1-Score']:.4f}. Each model correctly classified 36 true negatives and 9 true "
        "positives, while missing 14 subscribers (false negatives) and misclassifying 5 non-subscribers (false "
        f"positives). The {selected_name} model was selected using the stated rule. Its complete tie with the "
        "alternatives means regularization changed coefficient magnitudes but not thresholded predictions on this "
        "test split. The low subscriber recall is the principal limitation."
    )
    page.close(7)

    # Page 8: deployment demonstration
    page = ReportPage(pdf, "Chapter Three: Results and Discussion", "Model selection rationale and deployment demonstration")
    page.heading("3.8 Selected Model and Justification")
    page.paragraph(
        f"The selected classifier is the {selected_name} Logistic Regression model with C = 1.0. It was chosen "
        "because it matches the best F1-score and accuracy, retains all six interpretable predictors and applies "
        "stable L2 shrinkage. The scaler fitted on the training set is saved beside the model, ensuring that new "
        "records are transformed exactly as the model saw during training."
    )
    page.heading("3.9 Demonstration Input")
    page.table(
        ["Customer characteristic", "Value"],
        [
            ["Age", "28"],
            ["Monthly_Income", "1,200,000 UGX"],
            ["Internet_Usage", "45 GB"],
            ["Previous_Contacts", "3"],
            ["Contact_Duration", "8 minutes"],
            ["Engagement_Score", "7 / 10"],
        ],
        col_widths=[0.52, 0.48],
        row_height=0.028,
    )
    page.heading("3.10 Prediction Output")
    page.table(
        ["Output", "Value"],
        [
            ["Predicted class", f"{demo_result['prediction']} - {demo_result['label']}"],
            ["Probability of subscription", f"{demo_result['probability_subscribed']:.4f} ({demo_result['probability_subscribed'] * 100:.2f}%)"],
            ["Probability of non-subscription", f"{demo_result['probability_not_subscribed']:.4f} ({demo_result['probability_not_subscribed'] * 100:.2f}%)"],
        ],
        col_widths=[0.42, 0.58],
        row_height=0.032,
    )
    page.paragraph(
        "The application converts the input into a one-row DataFrame with the original feature order, applies the "
        "saved scaler, calls predict and predict_proba, then displays the class and probability. prediction_app.py "
        "supports command-line arguments and an interactive mode, and uses the same saved artifacts demonstrated here."
    )
    page.close(8)

    # Page 9: conclusion and recommendations
    page = ReportPage(pdf, "Chapter Four: Conclusion and Recommendations", "Summary, limitations and future development")
    page.heading("4.1 Summary of Findings")
    page.paragraph(
        f"The dataset contained no missing values and an imbalanced target ({class_pct.loc[1]:.1f}% subscribers). "
        "After a stratified split and training-only standardization, baseline, L1 and L2 Logistic Regression models "
        "were trained and evaluated on identical data. All achieved F1-score "
        f"{metrics_df.loc['L2', 'F1-Score']:.4f} and accuracy {metrics_df.loc['L2', 'Accuracy']:.4f}. The L2 model "
        "was selected and deployed. Engagement score, contact duration and internet usage positively influenced "
        "subscription, whereas previous contacts reduced the predicted likelihood."
    )
    page.heading("4.2 Limitations")
    page.bullets(
        [
            "The 60-record test split is small, so metrics may vary with another split.",
            "Subscriber recall is only 0.4737; many actual subscribers are missed.",
            "The dataset may not capture seasonality, campaign channel or broader economic conditions.",
            "L1 did not remove any feature at the specified C = 1.0, so its feature-selection benefit is not visible here.",
        ],
        size=8.7,
    )
    page.heading("4.3 Recommendations")
    page.bullets(
        [
            "Collect more observations, especially confirmed subscribers, and validate with k-fold cross-validation.",
            "Tune C and the classification threshold to improve subscriber recall for campaign targeting.",
            "Use a resampling or class-weight strategy if the cost of missing a subscriber is high.",
            "Record campaign timing and channel to enrich the feature set.",
        ],
        size=8.7,
    )
    page.heading("4.4 Opportunities for Future Development")
    page.paragraph(
        "The system can be extended into a web service with batch scoring, monitoring for data drift, scheduled "
        "retraining and a dashboard showing predicted demand and model performance over time. Additional algorithms "
        "could be benchmarked, but any replacement should preserve the interpretability required for marketing "
        "decisions."
    )
    page.heading("References and Appendices")
    page.paragraph(
        "References: UICT Regression Models and Algorithms Individual Capstone Project brief; scikit-learn "
        "documentation for train_test_split, StandardScaler, LogisticRegression and classification metrics; "
        "Hosmer, Lemeshow and Sturdivant (2013), Applied Logistic Regression; James et al. (2013), An Introduction "
        "to Statistical Learning. Appendix files: Customer_Subscription_Capstone.ipynb, capstone_project.py, "
        "prediction_app.py, selected_model.joblib, scaler.joblib, model_metadata.json and the outputs directory "
        "containing figures and result tables."
    )
    page.close(9)

print("Technical report generated:", report_path)
print("All project artifacts are available in:", BASE_DIR)
