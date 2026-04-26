"""
Customer Churn Prediction - Private Banking / Wealth Management
Algorithm: Gradient Boosting Classifier (sklearn)
Data: Synthetic, modeled on realistic private banking client features
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

# =============================================================================
# 1. Synthetic Data Generation
# =============================================================================

def generate_private_banking_data(n=2000):
    """Generate realistic synthetic private-banking client records."""

    # Demographics
    age = np.random.normal(55, 12, n).clip(28, 85).astype(int)
    tenure_years = np.random.exponential(7, n).clip(0.5, 35)
    gender = np.random.choice(["Male", "Female"], n, p=[0.60, 0.40])

    # Wealth & Portfolio
    aum_m = np.random.lognormal(mean=1.5, sigma=0.8, size=n)      # Assets Under Mgmt in $M
    portfolio_return_pct = np.random.normal(7.2, 4.5, n)           # annualised %
    benchmark_gap = portfolio_return_pct - np.random.normal(7.0, 1.5, n)
    num_products = np.random.randint(1, 9, n)                       # cross-sell depth
    credit_utilisation = np.random.beta(2, 5, n)

    # Relationship & Service
    rm_changes = np.random.poisson(0.8, n)                         # RM turnover count
    num_complaints = np.random.poisson(0.4, n)
    nps_score = np.random.randint(1, 11, n)                        # Net Promoter Score 1-10
    digital_engagement = np.random.beta(3, 2, n)                   # portal usage 0-1
    meeting_frequency = np.random.choice(
        ["Monthly", "Quarterly", "Semi-Annual", "Annual"],
        n, p=[0.15, 0.40, 0.30, 0.15]
    )
    months_since_last_contact = np.random.exponential(2.5, n).clip(0, 24).astype(int)

    # Competitor signals
    competing_offer = np.random.choice([0, 1], n, p=[0.70, 0.30])
    fee_sensitivity = np.random.beta(2, 3, n)

    # Churn label via logistic model with domain logic
    log_odds = (
        -1.8                                    # intercept -> ~18% base churn rate
        + 0.15 * rm_changes
        + 0.50 * num_complaints
        - 0.18 * nps_score
        - 0.30 * np.log1p(aum_m)
        - 0.06 * tenure_years
        - 0.10 * benchmark_gap
        - 1.20 * digital_engagement
        + 0.80 * competing_offer
        + 0.06 * months_since_last_contact
        + 1.00 * fee_sensitivity
        - 0.15 * num_products
    )
    prob_churn = 1 / (1 + np.exp(-log_odds))
    churn = (np.random.rand(n) < prob_churn).astype(int)

    df = pd.DataFrame({
        "age": age,
        "tenure_years": tenure_years.round(1),
        "gender": gender,
        "aum_million_usd": aum_m.round(2),
        "portfolio_return_pct": portfolio_return_pct.round(2),
        "benchmark_gap_pct": benchmark_gap.round(2),
        "num_products": num_products,
        "credit_utilisation": credit_utilisation.round(3),
        "rm_changes": rm_changes,
        "num_complaints": num_complaints,
        "nps_score": nps_score,
        "digital_engagement": digital_engagement.round(3),
        "meeting_frequency": meeting_frequency,
        "months_since_last_contact": months_since_last_contact,
        "competing_offer": competing_offer,
        "fee_sensitivity": fee_sensitivity.round(3),
        "churn": churn,
    })
    return df


# =============================================================================
# 2. Preprocessing
# =============================================================================

def preprocess(df):
    df = df.copy()
    le = LabelEncoder()
    df["gender_enc"] = le.fit_transform(df["gender"])
    meeting_map = {"Monthly": 4, "Quarterly": 3, "Semi-Annual": 2, "Annual": 1}
    df["meeting_freq_enc"] = df["meeting_frequency"].map(meeting_map)

    feature_cols = [
        "age", "tenure_years", "gender_enc",
        "aum_million_usd", "portfolio_return_pct", "benchmark_gap_pct",
        "num_products", "credit_utilisation",
        "rm_changes", "num_complaints", "nps_score", "digital_engagement",
        "meeting_freq_enc", "months_since_last_contact",
        "competing_offer", "fee_sensitivity",
    ]
    X = df[feature_cols]
    y = df["churn"]
    return X, y, feature_cols


# =============================================================================
# 3. Model Training
# =============================================================================

def train_model(X_train, y_train):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=20,
            subsample=0.8,
            random_state=SEED,
        )),
    ])
    model.fit(X_train, y_train)
    return model


# =============================================================================
# 4. Evaluation & Plots
# =============================================================================

def evaluate(model, X_test, y_test, feature_cols):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 60)
    print("  CUSTOMER CHURN MODEL -- EVALUATION REPORT")
    print("=" * 60)
    print(f"\nROC-AUC Score : {roc_auc_score(y_test, y_prob):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Private Banking - Churn Model Results", fontsize=15, fontweight="bold")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0, 0],
                xticklabels=["Retained", "Churned"],
                yticklabels=["Retained", "Churned"])
    axes[0, 0].set_title("Confusion Matrix")
    axes[0, 0].set_ylabel("Actual")
    axes[0, 0].set_xlabel("Predicted")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    axes[0, 1].plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC = {auc:.3f}")
    axes[0, 1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0, 1].set_title("ROC Curve")
    axes[0, 1].set_xlabel("False Positive Rate")
    axes[0, 1].set_ylabel("True Positive Rate")
    axes[0, 1].legend()

    # Feature Importance
    clf = model.named_steps["clf"]
    importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values()
    importances.plot(kind="barh", ax=axes[1, 0], color="steelblue")
    axes[1, 0].set_title("Feature Importances")
    axes[1, 0].set_xlabel("Importance Score")

    # Churn Probability Distribution
    churned_probs = y_prob[y_test == 1]
    retained_probs = y_prob[y_test == 0]
    axes[1, 1].hist(retained_probs, bins=30, alpha=0.6, label="Retained", color="steelblue")
    axes[1, 1].hist(churned_probs, bins=30, alpha=0.6, label="Churned", color="tomato")
    axes[1, 1].axvline(0.5, color="black", linestyle="--", lw=1, label="Threshold 0.5")
    axes[1, 1].set_title("Predicted Churn Probability Distribution")
    axes[1, 1].set_xlabel("Predicted Probability")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].legend()

    plt.tight_layout()
    out_path = "c:/Users/gopal/OneDrive/Desktop/GenAI_handson/churn_model_results.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlots saved -> {out_path}")
    plt.show()


# =============================================================================
# 5. Cross-Validation
# =============================================================================

def cross_validate_model(model, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"\n5-Fold CV ROC-AUC: {scores.mean():.4f} +/- {scores.std():.4f}")
    print(f"  Fold scores: {[round(s, 4) for s in scores]}")


# =============================================================================
# 6. Business Risk Segmentation
# =============================================================================

def risk_segment(df, probs):
    df = df.copy()
    df["churn_probability"] = probs
    df["risk_tier"] = pd.cut(
        probs,
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=["Low", "Medium", "High", "Critical"],
    )

    print("\n-- Churn Risk Segmentation Summary --")
    summary = (
        df.groupby("risk_tier", observed=True)
        .agg(
            clients=("churn_probability", "count"),
            avg_aum_m=("aum_million_usd", "mean"),
            avg_nps=("nps_score", "mean"),
            avg_tenure=("tenure_years", "mean"),
        )
        .round(2)
    )
    print(summary.to_string())
    return df


# =============================================================================
# Main
# =============================================================================

def main():
    print("Generating synthetic private-banking client data ...")
    df = generate_private_banking_data(n=2000)

    print(f"Dataset shape  : {df.shape}")
    print(f"Churn rate     : {df['churn'].mean():.1%}")
    print(f"Churned clients: {df['churn'].sum()} / {len(df)}\n")
    print(df.describe().T[["mean", "std", "min", "max"]].round(2).to_string())

    X, y, feature_cols = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    # Balance training set with SMOTE to handle class imbalance
    smote = SMOTE(random_state=SEED)
    resample_result = smote.fit_resample(X_train, y_train)
    X_train_bal = resample_result[0]
    y_train_bal = resample_result[1]
    vals, counts = np.unique(np.array(y_train_bal), return_counts=True)
    print(f"\nAfter SMOTE - train class distribution: {dict(zip(vals.tolist(), counts.tolist()))}")

    print("\nTraining Gradient Boosting Classifier ...")
    model = train_model(X_train_bal, y_train_bal)

    evaluate(model, X_test, y_test, feature_cols)
    cross_validate_model(model, X, y)

    # Risk segmentation on full dataset
    X_all, _, _ = preprocess(df)
    all_probs = model.predict_proba(X_all)[:, 1]
    segmented = risk_segment(df, all_probs)

    # Top at-risk high-AUM clients
    print("\n-- Top 10 High-Risk, High-AUM Clients --")
    top_risk = (
        segmented[segmented["risk_tier"].isin(["High", "Critical"])]
        .sort_values(["churn_probability", "aum_million_usd"], ascending=[False, False])
        .head(10)[["age", "tenure_years", "aum_million_usd",
                    "nps_score", "num_complaints", "churn_probability", "risk_tier"]]
    )
    print(top_risk.to_string(index=False))
    print("\nDone.")


if __name__ == "__main__":
    main()
