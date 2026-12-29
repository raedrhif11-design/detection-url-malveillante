"""Evaluation honnete : est-ce que le modele apprend vraiment le phishing,
ou juste une difference de FORMAT entre les deux listes ?

Probleme connu : les URLs legitimes de Tranco sont des pages d'accueil
(https://site.com/), alors que les URLs de phishing ont souvent un chemin
(/login/verify.php...). Le modele peut tricher en regardant seulement le chemin.

Test : on compare
  1. URL complete
  2. NOM D'HOTE SEUL (on retire le chemin des deux classes) -> plus de triche possible
Resultats ecrits dans results_honest.md
"""
import sys
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent))
from features import extract_features_df

PARAMS = dict(n_estimators=150, max_depth=6, learning_rate=0.1, subsample=0.8,
              eval_metric="logloss", random_state=42)


def evaluate(urls, y, title):
    X = extract_features_df(urls)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    m = xgb.XGBClassifier(**PARAMS).fit(Xtr, ytr)
    pred, proba = m.predict(Xte), m.predict_proba(Xte)[:, 1]
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    top = sorted(zip(X.columns, m.feature_importances_), key=lambda t: -t[1])[:3]
    return (f"| {title} | {accuracy_score(yte, pred):.3f} | {f1_score(yte, pred):.3f} | "
            f"{roc_auc_score(yte, proba):.3f} | {fp / (fp + tn):.2%} | {fn / (fn + tp):.2%} | "
            f"{', '.join(n for n, _ in top)} |")


rows = ["# Evaluation honnete - detection d'URL de phishing\n",
        "| Donnees | Accuracy | F1 | ROC-AUC | Faux positifs | Phishing manques | Top features |",
        "|---|---|---|---|---|---|---|"]

for path, name in [("data/raw/urls_synthetic.csv", "ANCIEN jeu genere (URL complete)"),
                   ("data/raw/urls.csv", "VRAIES donnees (URL complete)")]:
    if Path(path).exists():
        d = pd.read_csv(path)
        rows.append(evaluate(d.url.tolist(), d.label.to_numpy(), name))

d = pd.read_csv("data/raw/urls.csv")
hosts = [f"https://{urlparse(u if '://' in u else 'http://' + u).hostname or ''}/" for u in d.url]
rows.append(evaluate(hosts, d.label.to_numpy(), "VRAIES donnees (nom d'hote seul)"))

out = "\n".join(rows)
Path("results_honest.md").write_text(out, encoding="utf-8")
print(out)
