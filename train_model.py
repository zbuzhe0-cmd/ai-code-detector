from pathlib import Path
import random
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from features import StyleTransformer, TextTransformer, FEATURE_NAMES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "detector.joblib"


TASKS = [
    ("sum", "sum", "total += value", "return total"),
    ("max", "best", "if value > best: best = value", "return best"),
    ("even", "result", "if value % 2 == 0: result.append(value)", "return result"),
    ("positive", "count", "if value > 0: count += 1", "return count"),
    ("square", "result", "result.append(value * value)", "return result"),
    ("unique", "result", "if value not in result: result.append(value)", "return result"),
    ("reverse", "result", "result.insert(0, value)", "return result"),
    ("contains", "found", "if value == target: found = True", "return found"),
]


def human_sample(task, idx):
    name, acc, step, ret = task
    v = random.choice(["x", "a", "n", "i"])
    init = "0" if acc in ("total", "count") else ("[]" if acc == "result" else ("False" if acc == "found" else "values[0]"))
    target = ", target" if name in ("contains",) else ""
    return f"def {name}_{idx}(values{target}):\n    {acc}={init}\n    for {v} in values:\n        {step.replace('value',v)}\n    {ret}\n"


def ai_sample(task, idx):
    name, acc, step, ret = task
    init = "0" if acc in ("total", "count") else ("[]" if acc == "result" else ("False" if acc == "found" else "values[0]"))
    target = ", target: int" if name == "contains" else ""
    return f'''def calculate_{name}_{idx}(values: list[int]{target}):\n    """Process the supplied values and return the requested result."""\n    {acc} = {init}\n\n    for value in values:\n        {step}\n\n    {ret}\n'''


def dataset(seed=42, per_task=50):
    random.seed(seed); codes=[]; labels=[]; groups=[]
    for tid, task in enumerate(TASKS):
        for i in range(per_task):
            codes += [human_sample(task, i), ai_sample(task, i)]
            labels += [0, 1]; groups += [tid, tid]
    return np.array(codes, dtype=object), np.array(labels), np.array(groups)


def train():
    X, y, groups = dataset()
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(split.split(X, y, groups))
    features = FeatureUnion([
        ("style", Pipeline([("extract", StyleTransformer()), ("scale", StandardScaler())])),
        ("tokens", Pipeline([("text", TextTransformer()), ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=6000))])),
    ])
    model = Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
    ])
    model.fit(X[train_idx].tolist(), y[train_idx])
    pred = model.predict(X[test_idx].tolist())
    proba = model.predict_proba(X[test_idx].tolist())[:, 1]
    print(classification_report(y[test_idx], pred, target_names=["human", "AI"]))
    print("Confusion matrix:\n", confusion_matrix(y[test_idx], pred))
    print("ROC-AUC:", round(roc_auc_score(y[test_idx], proba), 4))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "feature_names": FEATURE_NAMES, "version": "0.1-demo"}, MODEL_PATH)
    print("Saved:", MODEL_PATH)


if __name__ == "__main__": train()

