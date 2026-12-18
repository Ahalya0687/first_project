# %% [markdown]
# # Airline Passenger Satisfaction — Machine Learning Pipeline
# End-to-end training, evaluation, and model persistence pipeline.

# %%
# ==============================================================================
# STEP 1: Import Libraries & Set Reproducibility Seed
# ==============================================================================
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so charts save cleanly on headless/CLI runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Fix random seed everywhere so splits and model results are reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Suppress non-critical plotting/convergence warnings during exploratory steps
warnings.filterwarnings("ignore", category=FutureWarning)

# Define project directories relative to this file (airline-satisfaction-project/notebooks/)
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
EDA_DIR = PROJECT_DIR / "eda_charts"
MODELS_DIR = PROJECT_DIR / "models"

for directory in (DATA_DIR, EDA_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)


def resolve_dataset_path() -> Path:
    """Locate the dataset CSV in data/ first, then fall back to the workspace root."""
    default_path = DATA_DIR / "airline_passenger_satisfaction.csv"
    if default_path.exists():
        return default_path

    # Auto-detect any CSV inside data/ or parent workspace if filename differs
    for search_dir in (DATA_DIR, PROJECT_DIR.parent):
        csv_files = sorted(search_dir.glob("*.csv"))
        if csv_files:
            return csv_files[0]

    raise FileNotFoundError(
        f"No CSV dataset found in {DATA_DIR} or {PROJECT_DIR.parent}."
    )


# %%
# ==============================================================================
# STEP 2: Load Dataset
# ==============================================================================
DATA_PATH = resolve_dataset_path()
df = pd.read_csv(DATA_PATH)

TARGET_COL = "Satisfaction"
ID_COL = "ID"
CATEGORICAL_COLS = ["Gender", "Customer Type", "Type of Travel", "Class"]
RATING_COLS = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]


def run_step_3_exploration(raw_df: pd.DataFrame) -> None:
    """Print dataset info, summary statistics, target balance, and categorical values."""
    print("\n" + "=" * 70)
    print("STEP 3: Initial Data Exploration")
    print("=" * 70)
    print("\n--- df.info() ---")
    raw_df.info()

    print("\n--- Numeric summary (df.describe()) ---")
    print(raw_df.describe().T)

    print(f"\n--- Target value counts & class balance ({TARGET_COL}) ---")
    counts = raw_df[TARGET_COL].value_counts()
    pcts = raw_df[TARGET_COL].value_counts(normalize=True) * 100
    print(pd.DataFrame({"count": counts, "percent": pcts.round(2)}))

    print("\n--- Categorical column unique values ---")
    for col in CATEGORICAL_COLS + [TARGET_COL]:
        print(f"  {col}: {raw_df[col].value_counts(dropna=False).to_dict()}")

    print("\n--- Missing values per column ---")
    missing = raw_df.isna().sum()
    print(missing[missing > 0] if (missing > 0).any() else "No missing values")

    print(f"\n--- Exact duplicate rows: {raw_df.duplicated().sum()} ---")
    print(f"--- Duplicate rows ignoring {ID_COL}: {raw_df.drop(columns=[ID_COL]).duplicated().sum()} ---")

    print("\n--- Zero counts in 0-5 service rating columns ---")
    zero_counts = (raw_df[RATING_COLS] == 0).sum()
    print(zero_counts[zero_counts > 0] if (zero_counts > 0).any() else "No zeros")


def run_step_4_cleaning(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, duplicates, identifier columns, and inspect rating zeros."""
    print("\n" + "=" * 70)
    print("STEP 4: Data Cleaning")
    print("=" * 70)
    clean_df = raw_df.copy()

    # 1. Drop pure identifier column so the model never memorizes row IDs
    if ID_COL in clean_df.columns:
        clean_df = clean_df.drop(columns=[ID_COL])
        print(f"Dropped identifier column: {ID_COL}")

    # 2. Remove exact duplicate rows (checked after dropping ID)
    before_dups = len(clean_df)
    clean_df = clean_df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before_dups - len(clean_df)} duplicate rows -> {len(clean_df):,} rows remain")

    # 3. Impute missing 'Arrival Delay' values with the median
    # Justification: Arrival Delay is strongly right-skewed (mean ~15.1 min, median 0.0 min,
    # max 1584 min), so the median is robust against extreme flight-delay outliers.
    missing_arrival = int(clean_df["Arrival Delay"].isna().sum())
    arrival_median = float(clean_df["Arrival Delay"].median())
    clean_df["Arrival Delay"] = clean_df["Arrival Delay"].fillna(arrival_median)
    print(f"Imputed {missing_arrival} missing 'Arrival Delay' values with median={arrival_median:.1f}")

    # 4. Inspect and decide how to treat 0s in 0-5 service rating columns
    # In this survey, 0 represents 'Not Applicable' (passenger did not use that service).
    # We KEEP 0s as-is rather than dropping rows (which would discard >10% of data) or imputing
    # with the mean/median (which would falsely invent ratings for unused services). Keeping 0
    # preserves a valid input across the 0-5 scale for tree splits and inference sliders.
    rows_with_zero = int((clean_df[RATING_COLS] == 0).any(axis=1).sum())
    print(
        f"Kept 0 ratings ('Not Applicable') as-is across {rows_with_zero:,} rows "
        f"({rows_with_zero / len(clean_df) * 100:.2f}% of dataset) to preserve valid 0-5 inputs."
    )
    print(f"Remaining missing values in cleaned DataFrame: {int(clean_df.isna().sum().sum())}")
    return clean_df


def run_step_5_eda(clean_df: pd.DataFrame) -> None:
    """Generate and save all required EDA charts into eda_charts/."""
    print("\n" + "=" * 70)
    print("STEP 5: Exploratory Data Analysis (EDA)")
    print("=" * 70)
    sns.set_theme(style="whitegrid", palette="Set2")

    # Helper binary flag strictly for plotting rates & correlations without mutating clean_df
    eda_df = clean_df.copy()
    eda_df["Satisfied_Flag"] = (eda_df[TARGET_COL] == "Satisfied").astype(int)

    # 1. Count plot of the target variable
    fig, ax = plt.subplots(figsize=(7, 5))
    order = ["Neutral or Dissatisfied", "Satisfied"]
    sns.countplot(data=eda_df, x=TARGET_COL, order=order, hue=TARGET_COL, legend=False, ax=ax)
    ax.set_title("Passenger Satisfaction Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Satisfaction")
    ax.set_ylabel("Passenger Count")
    for patch in ax.patches:
        height = patch.get_height()
        ax.annotate(
            f"{int(height):,}\n({height / len(eda_df) * 100:.1f}%)",
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylim(0, eda_df[TARGET_COL].value_counts().max() * 1.15)
    fig.tight_layout()
    p1 = EDA_DIR / "01_target_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 2. Satisfaction rate broken down by Class, Type of Travel, Customer Type, and Gender
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, col in zip(axes.flat, CATEGORICAL_COLS):
        rates = (
            eda_df.groupby(col)["Satisfied_Flag"]
            .mean()
            .sort_values(ascending=False)
            * 100
        )
        bars = ax.bar(rates.index, rates.values, color=sns.color_palette("viridis", len(rates)))
        ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Satisfied (%)")
        ax.set_ylim(0, 100)
        for bar, val in zip(bars, rates.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 2,
                f"{val:.1f}%",
                ha="center",
                fontsize=10,
            )
    fig.suptitle("Satisfaction Rate Across Categorical Segments", fontsize=15, fontweight="bold")
    fig.tight_layout()
    p2 = EDA_DIR / "02_satisfaction_by_categoricals.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # 3. Distribution plots for Age and Flight Distance vs Satisfaction
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(
        data=eda_df, x="Age", hue=TARGET_COL, kde=True, bins=30,
        stat="density", common_norm=False, ax=axes[0]
    )
    axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
    sns.histplot(
        data=eda_df, x="Flight Distance", hue=TARGET_COL, kde=True, bins=35,
        stat="density", common_norm=False, ax=axes[1]
    )
    axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p3 = EDA_DIR / "03_age_distance_distributions.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    # 4. Correlation heatmap of all numeric features (including Satisfied_Flag)
    numeric_cols = eda_df.select_dtypes(include=[np.number]).columns.tolist()
    corr = eda_df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
        annot_kws={"size": 7}, linewidths=0.4, ax=ax
    )
    ax.set_title("Correlation Heatmap of Numeric Features", fontsize=15, fontweight="bold")
    fig.tight_layout()
    p4 = EDA_DIR / "04_correlation_heatmap.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)

    # 5. Bar plots showing average satisfaction rate vs each 0-5 service-rating column
    fig, axes = plt.subplots(4, 4, figsize=(18, 15))
    for idx, col in enumerate(RATING_COLS):
        ax = axes.flat[idx]
        rating_rates = eda_df.groupby(col)["Satisfied_Flag"].mean() * 100
        ax.bar(rating_rates.index.astype(str), rating_rates.values, color="#2b7bba")
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("Rating (0 = N/A)")
        ax.set_ylabel("Satisfied (%)")
        ax.set_ylim(0, 105)
    # Hide the 2 unused subplot slots in the 4x4 grid (14 ratings total)
    for extra_idx in range(len(RATING_COLS), 16):
        axes.flat[extra_idx].axis("off")
    fig.suptitle(
        "Average Satisfaction Rate (%) by Service Rating (0-5)",
        fontsize=16, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p5 = EDA_DIR / "05_service_ratings_vs_satisfaction.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)

    saved = [p1, p2, p3, p4, p5]
    print("Saved EDA charts:")
    for path in saved:
        print(f"  - {path.name} ({path.stat().st_size:,} bytes)")


BINARY_CAT_COLS = ["Gender", "Customer Type", "Type of Travel"]
ONEHOT_CAT_COLS = ["Class"]
TARGET_MAPPING = {"Neutral or Dissatisfied": 0, "Satisfied": 1}


def run_step_6_encoding(clean_df: pd.DataFrame):
    """
    Encode target and categorical features, returning X, y, and fitted encoders.

    Encoding choice justification:
    - Target ('Satisfaction'): mapped explicitly to 1 ('Satisfied') and 0 ('Neutral or Dissatisfied').
    - Binary categoricals (Gender, Customer Type, Type of Travel): LabelEncoder maps each
      2-category column cleanly to 0/1 without introducing collinear dummy columns.
    - Multi-class categorical ('Class': Business, Economy, Economy Plus): OneHotEncoder avoids
      imposing an artificial equal-spacing numeric order across cabin classes for linear models.
    """
    print("\n" + "=" * 70)
    print("STEP 6: Feature Engineering & Encoding")
    print("=" * 70)

    encoded_df = clean_df.copy()

    # Encode target
    y = encoded_df[TARGET_COL].map(TARGET_MAPPING)
    if y.isna().any():
        raise ValueError("Unexpected target labels found during target encoding.")
    y = y.astype(int)
    X_raw = encoded_df.drop(columns=[TARGET_COL])

    # Label-encode binary categorical columns
    label_encoders: dict[str, LabelEncoder] = {}
    for col in BINARY_CAT_COLS:
        le = LabelEncoder()
        X_raw[col] = le.fit_transform(X_raw[col].astype(str))
        label_encoders[col] = le
        mapping = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
        print(f"  LabelEncoded '{col}': {mapping}")

    # One-hot encode multi-class categorical column ('Class')
    onehot_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    class_encoded = onehot_encoder.fit_transform(X_raw[ONEHOT_CAT_COLS].astype(str))
    class_col_names = list(onehot_encoder.get_feature_names_out(ONEHOT_CAT_COLS))
    class_df = pd.DataFrame(class_encoded, columns=class_col_names, index=X_raw.index)
    print(f"  OneHotEncoded {ONEHOT_CAT_COLS} -> {class_col_names}")

    X = pd.concat([X_raw.drop(columns=ONEHOT_CAT_COLS), class_df], axis=1)
    feature_columns = list(X.columns)

    encoders_bundle = {
        "label_encoders": label_encoders,
        "onehot_encoder": onehot_encoder,
        "binary_cols": BINARY_CAT_COLS,
        "onehot_cols": ONEHOT_CAT_COLS,
        "target_mapping": TARGET_MAPPING,
        "inverse_target_mapping": {v: k for k, v in TARGET_MAPPING.items()},
        "arrival_delay_median": float(clean_df["Arrival Delay"].median()),
    }
    joblib.dump(encoders_bundle, MODELS_DIR / "encoders.joblib")
    print(f"Saved encoders to {MODELS_DIR / 'encoders.joblib'}")
    print(f"Total model features ({len(feature_columns)}): {feature_columns}")
    return X, y, feature_columns, encoders_bundle


def run_step_7_split(X: pd.DataFrame, y: pd.Series):
    """Perform an 80/20 stratified train-test split on the encoded dataset."""
    print("\n" + "=" * 70)
    print("STEP 7: Train-Test Split (80/20 Stratified)")
    print("=" * 70)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"X_train: {X_train.shape}, y_train satisfied rate: {y_train.mean() * 100:.2f}%")
    print(f"X_test:  {X_test.shape}, y_test satisfied rate:  {y_test.mean() * 100:.2f}%")
    return X_train, X_test, y_train, y_test


def run_step_8_scaling(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Fit StandardScaler ONLY on X_train to prevent test leakage, then transform both splits."""
    print("\n" + "=" * 70)
    print("STEP 8: Feature Scaling (StandardScaler on Train Only)")
    print("=" * 70)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    scaler_path = MODELS_DIR / "scaler.joblib"
    joblib.dump(scaler, scaler_path)
    print(f"Fitted StandardScaler on {X_train.shape[0]:,} training samples and saved to {scaler_path}")
    return X_train_scaled, X_test_scaled, scaler


def run_step_9_model_building(X_train_scaled: np.ndarray, y_train: pd.Series) -> dict:
    """Train Logistic Regression, Decision Tree, Random Forest, and XGBoost classifiers."""
    print("\n" + "=" * 70)
    print("STEP 9: Model Building")
    print("=" * 70)

    # Regularized hyperparameters chosen to balance accuracy and generalization (prevent overfitting)
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=20, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=18,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
    print("All 4 models trained successfully.")
    return models


def run_step_10_evaluation(
    models: dict,
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
):
    """Evaluate all 4 models on train and test sets, check overfitting/underfitting, and plot comparison."""
    print("\n" + "=" * 70)
    print("STEP 10: Model Evaluation & Comparison")
    print("=" * 70)

    results = []
    roc_data = {}

    for name, model in models.items():
        y_train_pred = model.predict(X_train_scaled)
        y_test_pred = model.predict(X_test_scaled)
        y_test_prob = model.predict_proba(X_test_scaled)[:, 1]

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        prec = precision_score(y_test, y_test_pred)
        rec = recall_score(y_test, y_test_pred)
        f1 = f1_score(y_test, y_test_pred)
        roc_auc = roc_auc_score(y_test, y_test_prob)
        cm = confusion_matrix(y_test, y_test_pred)

        results.append(
            {
                "Model": name,
                "Train Accuracy": train_acc,
                "Test Accuracy": test_acc,
                "Train-Test Gap": train_acc - test_acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "ROC-AUC": roc_auc,
            }
        )
        roc_data[name] = roc_curve(y_test, y_test_prob)

        print(f"\n--- {name} ---")
        print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | Gap: {train_acc - test_acc:+.4f}")
        print(f"Confusion Matrix:\n{cm}")
        print("Classification Report:")
        print(
            classification_report(
                y_test,
                y_test_pred,
                target_names=["Neutral or Dissatisfied", "Satisfied"],
                digits=4,
            )
        )

    comparison_df = pd.DataFrame(results).sort_values(by="Test Accuracy", ascending=False).reset_index(drop=True)
    print("\n=== Model Comparison Summary ===")
    print(comparison_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row["Model"])
    print(
        f"\nWINNER: {best_model_name} with Test Accuracy = {best_row['Test Accuracy']:.4f} "
        f"(F1 = {best_row['F1-Score']:.4f}, ROC-AUC = {best_row['ROC-AUC']:.4f}, "
        f"Train-Test Gap = {best_row['Train-Test Gap']:+.4f})."
    )

    # Grouped bar chart of Test Accuracy, F1-Score, and ROC-AUC
    metrics_to_plot = comparison_df.set_index("Model")[["Test Accuracy", "F1-Score", "ROC-AUC"]]
    ax = metrics_to_plot.plot(kind="bar", figsize=(10, 6), rot=15, colormap="viridis")
    ax.set_title("Model Performance Comparison (Test Set)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.80, 1.01)
    ax.legend(loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    comp_chart_path = EDA_DIR / "06_model_comparison.png"
    plt.savefig(comp_chart_path, dpi=150)
    plt.close()

    # ROC curve comparison plot
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (fpr, tpr, _) in roc_data.items():
        auc_val = comparison_df.loc[comparison_df["Model"] == name, "ROC-AUC"].values[0]
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance")
    ax.set_title("ROC Curves Across Classifiers", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    roc_chart_path = EDA_DIR / "07_roc_curves.png"
    fig.savefig(roc_chart_path, dpi=150)
    plt.close(fig)

    print(f"Saved comparison charts: {comp_chart_path.name}, {roc_chart_path.name}")
    return comparison_df, best_model_name


def run_step_11_importance_and_persist(
    models: dict,
    best_model_name: str,
    feature_columns: list[str],
    encoders_bundle: dict,
    comparison_df: pd.DataFrame,
) -> None:
    """Plot top feature importances for winner & Random Forest, summarize drivers, and persist artifacts."""
    print("\n" + "=" * 70)
    print("STEP 11: Feature Importance & Model Persistence")
    print("=" * 70)

    best_model = models[best_model_name]
    rf_model = models["Random Forest"]

    def get_importances(model) -> pd.Series:
        if hasattr(model, "feature_importances_"):
            return pd.Series(model.feature_importances_, index=feature_columns).sort_values(ascending=False)
        if hasattr(model, "coef_"):
            vals = np.abs(model.coef_[0])
            vals = vals / vals.sum()
            return pd.Series(vals, index=feature_columns).sort_values(ascending=False)
        raise AttributeError(f"Model {type(model)} does not expose feature importances.")

    best_imp = get_importances(best_model)
    rf_imp = get_importances(rf_model)

    print(f"\nTop 10 Features — Winning Model ({best_model_name}):")
    print(best_imp.head(10).round(4))
    print("\nTop 10 Features — Random Forest (for comparison):")
    print(rf_imp.head(10).round(4))

    # Plot top 12 features side-by-side for winner and Random Forest
    if best_model_name == "Random Forest":
        fig, ax = plt.subplots(figsize=(10, 6))
        top12 = best_imp.head(12)[::-1]
        top12.plot(kind="barh", color="#1f77b4", ax=ax)
        ax.set_title("Top 12 Feature Importances — Random Forest (Winner)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Importance Score")
        fig.tight_layout()
    else:
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        best_imp.head(12)[::-1].plot(kind="barh", color="#1b9e77", ax=axes[0])
        axes[0].set_title(f"Top 12 Features — {best_model_name} (Winner)", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Importance Score")

        rf_imp.head(12)[::-1].plot(kind="barh", color="#386cb0", ax=axes[1])
        axes[1].set_title("Top 12 Features — Random Forest (Comparison)", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Importance Score")
        fig.tight_layout()

    imp_chart_path = EDA_DIR / "08_feature_importance.png"
    fig.savefig(imp_chart_path, dpi=150)
    plt.close(fig)
    print(f"Saved feature importance chart: {imp_chart_path.name}")

    # Persist model, feature column list, and metadata
    best_model_path = MODELS_DIR / "best_model.joblib"
    feature_cols_path = MODELS_DIR / "feature_columns.joblib"
    metadata_path = MODELS_DIR / "model_metadata.joblib"

    joblib.dump(best_model, best_model_path)
    joblib.dump(feature_columns, feature_cols_path)
    joblib.dump(
        {
            "best_model_name": best_model_name,
            "comparison": comparison_df.to_dict(orient="records"),
            "top_features": best_imp.head(10).to_dict(),
        },
        metadata_path,
    )
    print(f"Persisted best model to {best_model_path}")
    print(f"Persisted feature list to {feature_cols_path}")
    print(f"Persisted metadata to {metadata_path}")


if __name__ == "__main__":
    print("Step 1 completed successfully!")
    print(f"Python libraries imported (RANDOM_STATE={RANDOM_STATE}):")
    print(f"  pandas={pd.__version__}, numpy={np.__version__}, seaborn={sns.__version__}")
    import sklearn, xgboost
    print(f"  scikit-learn={sklearn.__version__}, xgboost={xgboost.__version__}, joblib={joblib.__version__}")
    print(f"  Project root: {PROJECT_DIR}")

    print("\n" + "=" * 70)
    print("STEP 2: Load Dataset")
    print("=" * 70)
    print(f"Loaded file: {DATA_PATH}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\nColumn dtypes:")
    print(df.dtypes)
    print("\nFirst 5 rows (df.head()):")
    print(df.head())

    run_step_3_exploration(df)
    df_clean = run_step_4_cleaning(df)
    run_step_5_eda(df_clean)
    X, y, feature_columns, encoders_bundle = run_step_6_encoding(df_clean)
    X_train, X_test, y_train, y_test = run_step_7_split(X, y)
    X_train_scaled, X_test_scaled, scaler = run_step_8_scaling(X_train, X_test)
    models = run_step_9_model_building(X_train_scaled, y_train)
    comparison_df, best_model_name = run_step_10_evaluation(
        models, X_train_scaled, y_train, X_test_scaled, y_test
    )
    run_step_11_importance_and_persist(
        models, best_model_name, feature_columns, encoders_bundle, comparison_df
    )
