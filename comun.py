"""Cod comun pentru toate caietele proiectului.

Fiecare caiet începe cu `from comun import *` și primește de aici:
  * datele BRMH curățate (`df`) și împărțirea antrenare/test (aceeași peste tot);
  * blocurile de atribute, validarea încrucișată `cv`, țintele `y7`, `y_binar`;
  * construcția pipeline-urilor (`construieste`) și modelele de bază;
  * parametrii aleși în caietul 03 (citiți din `rezultate/parametri.json`);
  * salvarea / încărcarea rezultatelor (`salveaza`, `incarca`), ca un caiet să poată folosi
    ce a calculat altul fără să-l ruleze din nou;
  * formatarea numerelor pentru textele generate (`nr`, `pr`, `p_sci`).
Nimic din acest fișier nu modifică valori din date; singura intervenție pe rânduri este
excluderea unui pacient întreg (regula din Etapa 1)."""
import json, os, time, warnings, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Markdown

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import (train_test_split, StratifiedKFold, GroupKFold, KFold,
                                     cross_val_score, cross_val_predict, cross_validate)
from sklearn.metrics import (balanced_accuracy_score, accuracy_score, recall_score, precision_score,
                             f1_score, confusion_matrix, roc_auc_score, classification_report)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

ALEATOR = 42                                   # sămânță unică, pentru reproductibilitate
CALE = "EEG.machinelearing_data_BRMH.csv"
PRAG_EXCLUDERE = 10                            # ≥10 valori AB extreme → pacient exclus (Etapa 1.3)
REZULTATE = "rezultate"
os.makedirs(REZULTATE, exist_ok=True)


# ------------------------------------------------------------------ formatare pentru texte
def nr(x, z=3):
    '''Număr cu virgulă zecimală: nr(0.2854) → "0,285".'''
    return f"{x:.{z}f}".replace(".", ",")

def pr(x, z=1):
    '''Procent dintr-o fracție: pr(0.906) → "90,6%".'''
    return f"{100 * x:.{z}f}%".replace(".", ",")

def semn(x, z=3):
    '''Număr cu semn: semn(-0.019) → "−0,019".'''
    if round(x, z) == 0:
        return nr(0.0, z)
    return (f"{x:+.{z}f}").replace(".", ",").replace("-", "−")

def p_sci(p, z=1):
    '''p-valoare în notație științifică: p_sci(3.1e-23) → "3,1·10⁻²³".'''
    if p >= 0.001:
        return nr(p, 3)
    m, e = f"{p:.{z}e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m.replace('.', ',')}·10{str(int(e)).translate(sup)}"

SCURT = {"Mood disorder": "Mood", "Addictive disorder": "Addictive", "Trauma and stress related disorder": "Trauma",
         "Schizophrenia": "Schizophrenia", "Anxiety disorder": "Anxiety", "Obsessive compulsive disorder": "OCD",
         "Healthy control": "Sănătos"}

def scurt(boala):
    '''Nume scurt pentru texte și grafice: "Obsessive compulsive disorder" → "OCD".'''
    return SCURT.get(boala, boala.replace(" disorder", ""))

def scrie(s):
    '''Afișează un paragraf Markdown (textele interpretative sunt generate din variabile).'''
    display(Markdown(s))


# ------------------------------------------------------------------ salvări între caiete
def salveaza(nume, obiect):
    '''Salvează un rezultat: JSON dacă se poate (ușor de citit), altfel pickle.'''
    try:
        with open(os.path.join(REZULTATE, nume + ".json"), "w", encoding="utf-8") as f:
            json.dump(obiect, f, ensure_ascii=False, indent=1, default=_json_default)
        p = os.path.join(REZULTATE, nume + ".pkl")
        if os.path.exists(p):
            os.remove(p)
    except TypeError:
        with open(os.path.join(REZULTATE, nume + ".pkl"), "wb") as f:
            pickle.dump(obiect, f)

def _json_default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))

def incarca(nume, implicit=None):
    '''Citește un rezultat salvat de alt caiet; întoarce `implicit` dacă nu există încă.'''
    for ext, mod in ((".json", "r"), (".pkl", "rb")):
        p = os.path.join(REZULTATE, nume + ext)
        if os.path.exists(p):
            with open(p, mod, **({"encoding": "utf-8"} if mod == "r" else {})) as f:
                return json.load(f) if ext == ".json" else pickle.load(f)
    return implicit

def din_cache(nume):
    '''Rezultat salvat la o rulare anterioară (sau None). Șterge fișierul din rezultate/ ca să recalculezi.'''
    o = incarca_obiect(nume)
    if o is None:
        o = incarca(nume)
    if o is not None:
        print(f"(rezultat încărcat din rezultate/{nume} — șterge fișierul ca să recalculezi)")
    return o

def salveaza_obiect(nume, obiect):
    '''Pentru tabele și obiecte Python (DataFrame, dicționare cu chei tuplu etc.).'''
    with open(os.path.join(REZULTATE, nume + ".pkl"), "wb") as f:
        pickle.dump(obiect, f)

def incarca_obiect(nume, implicit=None):
    p = os.path.join(REZULTATE, nume + ".pkl")
    if not os.path.exists(p):
        return implicit
    with open(p, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------ datele BRMH
def incarca_brmh(cale=CALE):
    '''Exact pașii din Etapa 1: coloane goale scoase, typo corectat, "no." și "eeg.date"
    excluse ca atribute (anul se păstrează separat, în coloana "an", doar pentru analize
    și pentru împărțirea pe loturi), pacienții cu ≥10 valori AB extreme excluși.'''
    brut = pd.read_csv(cale)
    df = brut.drop(columns=[c for c in brut.columns if brut[c].isna().all()])
    df["specific.disorder"] = df["specific.disorder"].replace(
        "Obsessive compulsitve disorder", "Obsessive compulsive disorder")
    an = pd.to_datetime(df["eeg.date"], errors="coerce").dt.year
    df = df.drop(columns=["no.", "eeg.date"])
    ab = [c for c in df.columns if c.startswith("AB.")]
    l = np.log1p(df[ab]); q1, q3 = l.quantile(0.25), l.quantile(0.75)
    extreme = ((l < q1 - 3 * (q3 - q1)) | (l > q3 + 3 * (q3 - q1))).sum(axis=1)
    pastrat = extreme < PRAG_EXCLUDERE
    df = df[pastrat].reset_index(drop=True)
    df["sanatos"] = df["main.disorder"] == "Healthy control"
    df["an"] = an[pastrat].reset_index(drop=True)
    return df

df = incarca_brmh() if os.path.exists(CALE) else None

def exclusi_brut(cale=CALE):
    '''Indicii (în fișierul brut) pacienților excluși de regula din Etapa 1.3.'''
    b = pd.read_csv(cale); l = np.log1p(b[[c for c in b.columns if c.startswith("AB.")]])
    q1, q3 = l.quantile(0.25), l.quantile(0.75)
    return list(b.index[((l < q1 - 3 * (q3 - q1)) | (l > q3 + 3 * (q3 - q1))).sum(axis=1) >= PRAG_EXCLUDERE])
if df is None:
    raise FileNotFoundError(f"Pune fișierul {CALE} în același folder cu caietele.")

BLOC_DEMO = ["age", "education", "IQ", "sex"]
BLOC_AB = [c for c in df.columns if c.startswith("AB.")]
BLOC_COH = [c for c in df.columns if c.startswith("COH.")]
TINTE = ["main.disorder", "specific.disorder"]
ELECTROZI = [c.split(".")[-1] for c in BLOC_AB if ".delta." in c]
BENZI = list(dict.fromkeys(c.split(".")[2] for c in BLOC_AB))
CUL_BOLI = {"Healthy control": "#1a1a19", "Mood disorder": "#2a78d6", "Addictive disorder": "#eb6834",
            "Trauma and stress related disorder": "#2a9d5c", "Schizophrenia": "#A33573",
            "Anxiety disorder": "#8a6d3b", "Obsessive compulsive disorder": "#9AA0A6"}

# Împărțirea din Etapa 2.1 — aceeași în toate caietele; setul de test se atinge doar în 06
i_tr, i_te = train_test_split(df.index, test_size=0.2, stratify=df["main.disorder"], random_state=ALEATOR)
antrenare, test = df.loc[i_tr], df.loc[i_te]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=ALEATOR)
y7 = antrenare["main.disorder"]
y_tr = y7
y_binar = (~antrenare["sanatos"]).astype(int)
ant_an = antrenare.dropna(subset=["an"])
y_an = ant_an["main.disorder"]


# ------------------------------------------------------------------ cohorta potrivită (2.2)
def potriveste(sub, variabile=("IQ", "age", "education"), seed=0):
    '''Potrivire 1:1 fără repetiție: fiecărui sănătos îi asociem cel mai apropiat pacient.'''
    variabile = list(variabile)
    s = sub.dropna(subset=variabile)
    Z = (s[variabile] - s[variabile].mean()) / s[variabile].std()
    sanatosi, pacienti = s.index[s["sanatos"]], s.index[~s["sanatos"]]
    rng = np.random.default_rng(seed)
    folositi, perechi = set(), []
    for i in rng.permutation(sanatosi.values):
        dist = ((Z.loc[pacienti] - Z.loc[i]) ** 2).sum(axis=1)
        dist = dist[~dist.index.isin(folositi)]
        if len(dist) == 0:
            break
        j = dist.idxmin()
        folositi.add(j)
        perechi += [i, j]
    return perechi

potrivit = df.loc[potriveste(antrenare)]


# ------------------------------------------------------------------ pipeline (2.3)
def cale_demo():
    '''sex → numeric, completare mediană, standardizare.'''
    return Pipeline([
        ("sex", ColumnTransformer([("cod", OrdinalEncoder(), ["sex"])], remainder="passthrough")),
        ("comp", SimpleImputer(strategy="median")),
        ("scal", StandardScaler()),
    ])

def preprocesare(blocuri=("DEMO", "AB", "COH"), pca_eeg=None):
    '''Construiește ColumnTransformer-ul pentru combinația de blocuri cerută.'''
    parti, parti_eeg, coloane_eeg = [], [], []
    if "DEMO" in blocuri:
        parti.append(("demo", cale_demo(), BLOC_DEMO))
    if "AB" in blocuri:
        parti_eeg.append(("ab", Pipeline([("log", FunctionTransformer(np.log1p)),
                                          ("scal", StandardScaler())]), BLOC_AB))
        coloane_eeg += BLOC_AB
    if "COH" in blocuri:
        parti_eeg.append(("coh", StandardScaler(), BLOC_COH))
        coloane_eeg += BLOC_COH
    if pca_eeg and parti_eeg:
        parti.append(("eeg", Pipeline([("ct", ColumnTransformer(parti_eeg)),
                                       ("pca", PCA(n_components=pca_eeg, random_state=ALEATOR))]),
                      coloane_eeg))
    else:
        parti += parti_eeg
    return ColumnTransformer(parti)

def construieste(clasificator, blocuri=("DEMO", "AB", "COH"), pca_eeg=None):
    return Pipeline([("pre", preprocesare(blocuri, pca_eeg)), ("clf", clasificator)])


# ------------------------------------------------------------------ modele și parametri aleși
MODEL_TEST = dict(n_estimators=300, class_weight="balanced", max_features=0.2,
                  max_leaf_nodes=12, random_state=ALEATOR, n_jobs=-1)

def scor(cv_, grupuri=None):
    '''Random Forest de test (2.4), acuratețe echilibrată pe 7 clase, doar pacienții cu dată.'''
    return cross_val_score(construieste(RandomForestClassifier(**MODEL_TEST)),
                           ant_an, y_an, cv=cv_, groups=grupuri,
                           scoring="balanced_accuracy").mean()

def elastic_net(C=0.05, l1_ratio=0.5):
    return LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=l1_ratio, C=C,
                              max_iter=3000, class_weight="balanced")

# Aleși în caietul 03 (4.3 și 4.5). Valorile de rezervă sunt cele obținute acolo; caietul 03 le rescrie.
PARAMETRI = incarca("parametri", {"C_bun": 0.05, "l1_bun": 0.5, "FRUNZE_ALES": 4})
C_bun, l1_bun = PARAMETRI["C_bun"], PARAMETRI["l1_bun"]
FRUNZE_ALES = PARAMETRI["FRUNZE_ALES"]
BAZA_RF = dict(n_estimators=300, class_weight="balanced", max_features=0.2,
               random_state=ALEATOR, n_jobs=-1)


# ------------------------------------------------------------------ date din alte spitale (caietul 10)
def spatiu_comun(X):
    '''AB pe scară logaritmică (ca în model); COH rămâne în procente.'''
    Y = X.copy()
    Y[BLOC_AB] = np.log1p(Y[BLOC_AB].clip(lower=0))
    return Y

def armonizeaza(X_nou, sanatosi_nou, sanatosi_ref):
    '''Aduce pacienții unui spital nou pe scara spitalului de referință, atribut cu atribut:
    "cu câte abateri standard e față de sănătoșii propriului spital", exprimat apoi în unitățile
    sănătoșilor de referință. Valorile din fișiere rămân neatinse; se construiește un tabel nou.'''
    a, s, r = (spatiu_comun(X[BLOC_AB + BLOC_COH]) for X in (X_nou, sanatosi_nou, sanatosi_ref))
    Y = r.mean() + (a - s.mean()) / (s.std() + 1e-9) * r.std()
    Y[BLOC_AB] = np.expm1(Y[BLOC_AB])
    return Y

def armonizeaza_loo(X_nou, este_sanatos, sanatosi_ref):
    '''Ca mai sus, dar un sănătos nou nu contribuie la propria normă (fără scurgere de informație).'''
    return pd.concat([armonizeaza(X_nou.loc[[i]], X_nou[este_sanatos & (X_nou.index != i)], sanatosi_ref)
                      for i in X_nou.index])

def smote(X, n_nou, k=5, seed=0):
    '''SMOTE simplu: fiecare pacient sintetic e un punct pe segmentul dintre un pacient real și unul
    dintre cei k vecini ai săi. Nu adaugă informație nouă: doar recombină pacienții existenți.'''
    rng = np.random.default_rng(seed)
    S = spatiu_comun(X[BLOC_AB + BLOC_COH]).values
    S = (S - S.mean(0)) / (S.std(0) + 1e-9)
    d = ((S[:, None, :] - S[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    vecini = np.argsort(d, axis=1)[:, :k]
    V = X[BLOC_AB + BLOC_COH].values
    i = rng.integers(0, len(X), n_nou)
    j = vecini[i, rng.integers(0, k, n_nou)]
    t = rng.random((n_nou, 1))
    return pd.DataFrame(V[i] + t * (V[j] - V[i]), columns=BLOC_AB + BLOC_COH)

def auc_interval(y, p, n=2000, seed=0):
    '''AUC cu interval de încredere 95% prin bootstrap pe pacienți.'''
    rng = np.random.default_rng(seed); y, p = np.asarray(y), np.asarray(p); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), np.percentile(v, 2.5), np.percentile(v, 97.5)

def auc_permutare(y, p, n=5000, seed=0):
    '''p-valoare: cât de des un AUC cel puțin la fel de bun apare din etichete amestecate.'''
    rng = np.random.default_rng(seed); a = roc_auc_score(y, p)
    return (1 + sum(roc_auc_score(rng.permutation(y), p) >= a for _ in range(n))) / (n + 1)
