"""
Airline Sentiment : l'humeur d'un tweet, lue par trois modèles.

- L'interface est une page web : dossier interface/ (index.html, modele.js, rubik.woff2, icone.png).
- Ce fichier répond à ses demandes : il nettoie le tweet et interroge les modèles.
- DistilBERT vient du Hub Hugging Face ; BiLSTM et TF-IDF viennent de ce dépôt.
"""
import html
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn
import torch.nn.functional as F

ICI = Path(__file__).parent
HF_MODEL = "Belsemm/airline-sentiment-distilbert"
MODELES = ("distilbert", "bilstm", "baseline")
CLASSES = ("négatif", "neutre", "positif")  # ordre des probabilités
VOCAB_SIZE, MAXLEN, EMB_DIM, PAD_IDX, OOV_IDX = 10000, 30, 100, 0, 1
MAX_CARACTERES, MAX_MOTS, PATIENCE = 280, 45, 180  # PATIENCE : secondes

ICONE = ICI / "interface" / "icone.png"
st.set_page_config(page_title="Airline Sentiment", page_icon=str(ICONE) if ICONE.exists() else "✈️", layout="wide")

# ---------------- nettoyage : le même que dans les notebooks ----------------
CONTRACTIONS = {"won't": "will not", "can't": "cannot", "n't": " not", "'re": " are", "'s": " is",
                "'d": " would", "'ll": " will", "'ve": " have", "'m": " am", "let's": "let us", "y'all": "you all"}
EMO_POS = [':)', ':-)', ':D', ':-D', '=)', ';)', ';-)', ':p', ':-p', '<3', ':]', '(:', ':))', ':-))']
EMO_NEG = [':(', ':-(', ':/', ':-/', ':|', ':-|', '=(', '):', ':((', "':('"]


def clean_light(t):
    """Pour DistilBERT : on retire seulement les liens et les mentions."""
    t = html.unescape(str(t))
    t = re.sub(r'http\S+|www\.\S+', ' ', t, flags=re.I)
    t = re.sub(r'@\w+', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def clean_full(t):
    """Pour BiLSTM et TF-IDF : émoticônes traduites, contractions développées, ponctuation retirée."""
    t = html.unescape(str(t))
    t = re.sub(r'http\S+|www\.\S+', ' ', t, flags=re.I)
    t = re.sub(r'@\w+', ' ', t)
    for e in EMO_POS:
        t = t.replace(e, ' emopos ')
    for e in EMO_NEG:
        t = t.replace(e, ' emoneg ')
    t = t.lower().replace("\u2019", "'")
    for k, v in CONTRACTIONS.items():
        t = t.replace(k, v)
    t = re.sub(r'[^a-z\s]', ' ', t.replace('#', ' '))
    return re.sub(r'\s+', ' ', t).strip()


# ---------------- BiLSTM : la même architecture que dans le notebook PyTorch ----------------
class _SpatialDropout1D(nn.Module):
    def __init__(self, p=0.3):
        super().__init__()
        self.drop = nn.Dropout2d(p)

    def forward(self, x):
        x = self.drop(x.permute(0, 2, 1).unsqueeze(3))
        return x.squeeze(3).permute(0, 2, 1)


class _BiLSTMNet(nn.Module):
    def __init__(self, hid=64, nclass=3):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, EMB_DIM, padding_idx=PAD_IDX)
        self.sd = _SpatialDropout1D(0.3)
        self.lstm = nn.LSTM(EMB_DIM, hid, batch_first=True, bidirectional=True)
        self.fc1 = nn.Linear(2 * hid, 64)
        self.drop = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, nclass)

    def forward(self, x):
        _, (h, _) = self.lstm(self.sd(self.emb(x)))
        return self.fc2(self.drop(torch.relu(self.fc1(torch.cat([h[-2], h[-1]], 1)))))


# ---------------- chargement : une seule fois, partagé entre les visiteurs ----------------
def load_distilbert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_MODEL)
    return tok, AutoModelForSequenceClassification.from_pretrained(HF_MODEL).eval()


@st.cache_resource(show_spinner=False)
def distilbert():
    """Se charge en arrière-plan dès la première visite (268 Mo) : la page reste libre."""
    return ThreadPoolExecutor(1).submit(load_distilbert)


@st.cache_resource(show_spinner=False)
def load_bilstm():
    with open(ICI / "vocab_torch.pkl", "rb") as f:
        w2i = pickle.load(f)
    mdl = _BiLSTMNet()
    mdl.load_state_dict(torch.load(ICI / "bilstm_torch.pt", map_location="cpu"))
    return w2i, mdl.eval()


@st.cache_resource(show_spinner=False)
def load_baseline():
    with open(ICI / "baseline.pkl", "rb") as f:
        obj = pickle.load(f)
    return obj["tfidf"], obj["clf"]


# ---------------- réponses ----------------
def probas(modele, textes):
    """Une liste [négatif, neutre, positif] pour chaque texte."""
    if modele == "distilbert":
        tok, mdl = distilbert().result(timeout=PATIENCE)
        enc = tok([clean_light(t) for t in textes], truncation=True, padding=True, max_length=64, return_tensors="pt")
        with torch.inference_mode():
            return F.softmax(mdl(**enc).logits, dim=1).tolist()
    if modele == "bilstm":
        w2i, mdl = load_bilstm()
        lots = [[w2i.get(w, OOV_IDX) for w in clean_full(t).split()][:MAXLEN] for t in textes]
        x = torch.tensor([ids + [PAD_IDX] * (MAXLEN - len(ids)) for ids in lots])
        with torch.inference_mode():
            return F.softmax(mdl(x), dim=1).tolist()
    tfidf, clf = load_baseline()
    return clf.predict_proba(tfidf.transform([clean_full(t) for t in textes])).tolist()


def analyser(demande, modeles):
    """Renvoie (réponses, erreurs) : un modèle en panne ne bloque pas les autres."""
    reponses, erreurs = {}, {}
    for m in modeles:
        try:
            reponses[m] = probas(m, [demande["texte"]])[0]
        except Exception as e:
            erreurs[m] = type(e).__name__
            print(f"[{m}] {type(e).__name__}: {e}")
            if m == "distilbert":
                distilbert.clear()  # on retentera à la prochaine demande
    return reponses, erreurs


def peser_les_mots(demande):
    """On retire chaque mot, un par un : de combien la confiance baisse-t-elle ?"""
    rep = {"id": demande["id"], "type": "mots", "modele": demande["modele"], "mots": [], "effet": None}
    try:
        mots, c = demande["texte"].split()[:MAX_MOTS], int(demande["classe"])
        p = probas(demande["modele"], [demande["texte"]] + [" ".join(mots[:k] + mots[k + 1:]) for k in range(len(mots))])
        rep["mots"], rep["effet"] = mots, [p[0][c] - q[c] for q in p[1:]]
    except Exception as e:
        print(f"[mots] {type(e).__name__}: {e}")
    return rep


def valide(d):
    """Ne garde que les demandes bien formées de la page."""
    if not isinstance(d, dict) or not isinstance(d.get("texte"), str) or not d["texte"].strip() or not d.get("cle"):
        return None
    if d.get("type") == "mots" and (d.get("modele") not in MODELES or d.get("classe") not in range(len(CLASSES))):
        return None
    return {**d, "id": str(d.get("id")), "texte": d["texte"][:MAX_CARACTERES]}


# ---------------- page ----------------
if not (ICI / "interface" / "index.html").exists():
    st.error("Le dossier « interface » manque dans le dépôt GitHub. Ajoutez-le à côté de streamlit_app.py.")
    st.stop()

# la page web occupe tout l'écran, à la place du décor Streamlit
st.markdown("""<style>
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stStatusWidget"],[data-testid="stDecoration"],footer{display:none!important}
.stApp{background:#1d9bf0}[data-stale="true"]{opacity:1!important}
iframe[title$=".interface"]{position:fixed!important;inset:0;width:100vw!important;height:100dvh!important;border:0;z-index:999}
</style>""", unsafe_allow_html=True)

interface = components.declare_component("interface", path=str(ICI / "interface"))
etat = st.session_state
demande = valide(interface(reponses=etat.get("reponses", []), key="ui", default=None))


def repondre(rep):
    """Garde les dernières réponses : la page ignore celles qu'elle a déjà lues."""
    etat.numero = etat.get("numero", 0) + 1
    etat.reponses = (etat.get("reponses", []) + [{**rep, "n": etat.numero}])[-8:]


if demande and demande["cle"] != etat.get("cle"):  # nouvelle demande : les deux petits modèles d'abord
    etat.cle = demande["cle"]
    if demande.get("type") == "mots":
        repondre(peser_les_mots(demande))
    else:
        ok, ko = analyser(demande, ("baseline", "bilstm"))
        repondre({"id": demande["id"], "type": "analyse", "reponses": ok, "erreurs": ko, "fini": False})
        etat.attente = {**demande, "ok": ok, "ko": ko, "debut": time.time()}
    st.rerun()

d = etat.get("attente")
if d:  # puis DistilBERT, dès qu'il est réveillé
    if distilbert().done() or time.time() - d["debut"] > PATIENCE:
        ok, ko = analyser(d, ("distilbert",)) if distilbert().done() else ({}, {"distilbert": "Timeout"})
        repondre({"id": d["id"], "type": "analyse", "reponses": {**d["ok"], **ok}, "erreurs": {**d["ko"], **ko}, "fini": True})
        etat.attente = None
    else:
        time.sleep(0.4)
    st.rerun()

distilbert()  # première visite : on lance le réveil pendant que le visiteur écrit
