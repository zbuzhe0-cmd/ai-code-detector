"""Нақты белгіленген деректерден модель үйрету.

CSV міндетті бағандары:
  code      — Python коды
  label     — human немесе ai
  task_id   — бір тапсырманың барлық шешіміне ортақ топ атауы
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_NAMES, StyleTransformer, TextTransformer


def build_model():
    features = FeatureUnion([
        ("style", Pipeline([
            ("extract", StyleTransformer()),
            ("scale", StandardScaler()),
        ])),
        ("tokens", Pipeline([
            ("text", TextTransformer()),
            ("tfidf", TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=2,
                max_features=12000,
            )),
        ])),
    ])
    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="code,label,task_id бағандары бар CSV")
    parser.add_argument("--model", default="models/detector_real.joblib")
    parser.add_argument("--report", default="models/evaluation_real.json")
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    required = {"code", "label", "task_id"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"CSV файлында бағандар жоқ: {sorted(missing)}")

    data = data.dropna(subset=list(required)).copy()
    label_map = {"human": 0, "ai": 1, 0: 0, 1: 1, "0": 0, "1": 1}
    data["target"] = data["label"].map(label_map)
    if data["target"].isna().any():
        bad = sorted(data.loc[data["target"].isna(), "label"].astype(str).unique())
        raise ValueError(f"Белгісіз label мәндері: {bad}")
    if data["task_id"].nunique() < 4:
        raise ValueError("Әділ бөлу үшін кемінде төрт түрлі task_id қажет.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    train_idx, test_idx = next(splitter.split(data, data["target"], data["task_id"]))
    train, test = data.iloc[train_idx], data.iloc[test_idx]

    model = build_model()
    model.fit(train["code"].tolist(), train["target"].astype(int))
    predicted = model.predict(test["code"].tolist())
    probability = model.predict_proba(test["code"].tolist())[:, 1]

    report = {
        "dataset_rows": int(len(data)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_tasks": int(train["task_id"].nunique()),
        "test_tasks": int(test["task_id"].nunique()),
        "accuracy": float(accuracy_score(test["target"], predicted)),
        "roc_auc": float(roc_auc_score(test["target"], probability)),
        "confusion_matrix": confusion_matrix(test["target"], predicted).tolist(),
        "classification_report": classification_report(
            test["target"], predicted,
            target_names=["human", "ai"],
            output_dict=True,
        ),
        "split_rule": "task_id бойынша топталған 80/20 бөлу",
    }

    model_path, report_path = Path(args.model), Path(args.report)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_names": FEATURE_NAMES, "version": "real-data-1.0"}, model_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Модель: {model_path}\nЕсеп: {report_path}")


if __name__ == "__main__":
    main()

