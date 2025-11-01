from flask import Flask, render_template, request, redirect, url_for, flash
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, Binarizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB

from joblib import dump

app = Flask(__name__)
app.secret_key = "change-me"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOADS, exist_ok=True)
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def build_preprocessor(df, target_col):
    # Identify feature columns
    X = df.drop(columns=[target_col])
    # Basic type split
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    # Numeric: impute median, then scale
    num_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler(with_mean=False))  # sparse-safe
    ])

    # Categorical: impute most_frequent, encode ordinal
    cat_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols)
        ],
        remainder="drop",
        sparse_threshold=0.3
    )
    return pre, num_cols, cat_cols

def evaluate_models(X_train, X_test, y_train, y_test):
    results = []

    # Core models from the document
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=None),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Bagging": BaggingClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Naive Bayes (GaussianNB)": GaussianNB(),
        # BernoulliNB expects (roughly) binary features; we binarize as a tiny pipeline
        "Naive Bayes (BernoulliNB)": Pipeline(steps=[
            ("bin", Binarizer()) ,
            ("clf", BernoulliNB())
        ])
    }

    best = {"name": None, "f1": -1, "model": None, "y_pred": None}

    for name, clf in models.items():
        # Fit + predict
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        results.append({
            "model": name,
            "accuracy": round(acc*100, 2),
            "precision": round(prec*100, 2),
            "recall": round(rec*100, 2),
            "f1": round(f1*100, 2)
        })

        if f1 > best["f1"]:
            best = {"name": name, "f1": f1, "model": clf, "y_pred": y_pred}

    # Confusion matrix & report for best model
    cm = confusion_matrix(y_test, best["y_pred"])
    report = classification_report(y_test, best["y_pred"], zero_division=0)

    return results, best, cm, report

@app.route("/", methods=["GET"])
def index():
    return render_template("quality.html", results=None, target_guess="quality")

@app.route("/train", methods=["POST"])
def train():
    if "dataset" not in request.files or request.files["dataset"].filename == "":
        flash("Please choose a CSV dataset file.")
        return redirect(url_for("index"))

    f = request.files["dataset"]
    filename = os.path.basename(f.filename)
    save_path = os.path.join(UPLOADS, filename)
    f.save(save_path)

    target_col = (request.form.get("target") or "quality").strip()

    try:
        df = pd.read_csv(save_path)
    except Exception as e:
        flash(f"Failed to read CSV: {e}")
        return redirect(url_for("index"))

    # Try to auto-detect a target if user left default and it’s missing
    if target_col not in df.columns:
        candidates = [c for c in ["quality", "defect_density_class", "class", "target"] if c in df.columns]
        if not candidates:
            flash(f"Target column '{target_col}' not found. Please provide one that exists in your CSV.")
            return redirect(url_for("index"))
        target_col = candidates[0]

    # Drop rows with a missing target
    df = df.dropna(subset=[target_col])

    # Ensure target is categorical labels (string or int)
    y = df[target_col].astype(str)

    # Feature selection (very simple): if > 30 features, keep top 30 by variance
    # (You can swap in SelectKBest later if you like.)
    pre, num_cols, cat_cols = build_preprocessor(df, target_col)
    X = df.drop(columns=[target_col])

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
    )

    # Fit preprocessor on train; transform
    X_train_t = pre.fit_transform(X_train)
    X_test_t = pre.transform(X_test)

    # Evaluate models
    results, best, cm, report = evaluate_models(X_train_t, X_test_t, y_train, y_test)

    # Save the best model as a pipeline (preprocessor + classifier)
    final_pipe = Pipeline(steps=[("pre", pre), ("clf", best["model"])])
    dump(final_pipe, os.path.join(MODELS_DIR, "best_model.joblib"))

    # For display
    classes = sorted(y.unique())
    cm_rows = []
    for i, row in enumerate(cm.tolist()):
        cm_rows.append({"label": classes[i] if i < len(classes) else str(i), "row": row})

    return render_template(
        "quality.html",
        results=results,
        target_guess=target_col,
        best_name=best["name"],
        classes=classes,
        cm_rows=cm_rows,
        report_text=report
    )

if __name__ == "__main__":
    app.run(debug=True)
