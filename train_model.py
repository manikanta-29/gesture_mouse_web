"""Train + evaluate gesture classifiers on data/gestures.csv (accuracy, precision, recall, F1)."""
import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix
import os
import config

df = pd.read_csv(config.DATA_PATH)
print(df.label.value_counts().to_string())
X, y = df.drop(columns="label").values, df.label.values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
models = {"RandomForest": RandomForestClassifier(n_estimators=150, random_state=42),
          "MLP": MLPClassifier((64, 32), max_iter=600, random_state=42)}
best, best_acc = None, -1
for name, m in models.items():
    m.fit(Xtr, ytr); pred = m.predict(Xte); acc = (pred == yte).mean()
    print(f"\n=== {name}  accuracy {acc:.3f} ===")
    print(classification_report(yte, pred, digits=3)); print(confusion_matrix(yte, pred))
    if acc > best_acc: best, best_acc = m, acc
os.makedirs(os.path.dirname(config.MODEL_PATH) or ".", exist_ok=True)
joblib.dump(best, config.MODEL_PATH); print(f"\nSaved best model -> {config.MODEL_PATH}")
