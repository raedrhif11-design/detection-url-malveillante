"""Remplace le jeu de donnees genere par de VRAIES URLs.

- PHISHING : liste publique Phishing.Database (URLs de phishing actives, retestees
             regulierement) + flux OpenPhish.
- LEGITIME : sites reels les plus visites (classement Tranco, tranco-list.eu).

L'ancien jeu genere est conserve dans data/raw/urls_synthetic.csv pour comparer.
"""
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

N_PER_CLASS = 10000
RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

PHISH_SOURCES = [
    "https://phish.co.za/latest/phishing-links-ACTIVE.txt",
    "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE.txt",
]
OPENPHISH = "https://openphish.com/feed.txt"
TRANCO = "https://tranco-list.eu/top-1m.csv.zip"


def get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def lines(raw):
    return [l.strip() for l in raw.decode("utf-8", errors="ignore").splitlines()
            if l.strip() and not l.startswith("#")]


# --- sauvegarde de l'ancien jeu genere ---
if (RAW / "urls.csv").exists() and not (RAW / "urls_synthetic.csv").exists():
    shutil.copy(RAW / "urls.csv", RAW / "urls_synthetic.csv")
    print("Ancien jeu genere sauvegarde -> data/raw/urls_synthetic.csv")

# --- phishing ---
phish = []
for src in PHISH_SOURCES:
    try:
        phish = lines(get(src))
        print(f"Phishing.Database : {len(phish)} URLs ({src})")
        break
    except Exception as e:
        print(f"  echec {src} : {e}")
try:
    op = lines(get(OPENPHISH, 30))
    print(f"OpenPhish : {len(op)} URLs")
    phish += op
except Exception as e:
    print(f"  OpenPhish indisponible : {e}")
phish = [u for u in dict.fromkeys(phish) if u.startswith("http")]
if len(phish) < 1000:
    raise SystemExit("Pas assez d'URLs de phishing telechargees, verifie ta connexion.")

# --- legitime ---
with zipfile.ZipFile(io.BytesIO(get(TRANCO))) as z:
    tranco = pd.read_csv(z.open(z.namelist()[0]), header=None, names=["rank", "domain"])
phish_hosts = {urlparse(u).hostname or "" for u in phish}
legit_domains = [d for d in tranco["domain"].head(100000).astype(str)
                 if d not in phish_hosts]
print(f"Tranco : {len(legit_domains)} domaines legitimes (top 100 000)")

phish_s = pd.Series(phish).sample(min(N_PER_CLASS, len(phish)), random_state=42).tolist()
legit_s = pd.Series(legit_domains).sample(len(phish_s), random_state=42)
legit_s = [f"https://{d}/" for d in legit_s]

df = pd.DataFrame({"url": phish_s + legit_s, "label": [1] * len(phish_s) + [0] * len(legit_s)})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv(RAW / "urls.csv", index=False)
print(f"\nNouveau jeu de donnees REEL : {len(df)} URLs ({len(phish_s)} phishing / {len(legit_s)} legitimes)")
print(f"URLs uniques : {df.url.nunique()}")
