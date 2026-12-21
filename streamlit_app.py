"""
Analyse de sentiment de tweets — app Streamlit (style X/Twitter), multi-modèles.
DistilBERT (défaut) chargé depuis le Hub HF ; BiLSTM + baseline depuis le dépôt.
"""
import re, html, pickle
import streamlit as st
import torch, torch.nn as nn
import torch.nn.functional as F

# ⚙️ Dépôt HF (gratuit) où est hébergé DistilBERT — remplace si besoin
HF_MODEL = "Belsemm/airline-sentiment-distilbert"

st.set_page_config(page_title="Airline Sentiment", page_icon="✈️", layout="centered")

# ---------------- préprocessing ----------------
CONTRACTIONS = {"won't":"will not","can't":"cannot","n't":" not","'re":" are","'s":" is",
    "'d":" would","'ll":" will","'ve":" have","'m":" am","let's":"let us","y'all":"you all"}
EMO_POS = [':)',':-)',':D',':-D','=)',';)',';-)',':p',':-p','<3',':]','(:',':))',':-))']
EMO_NEG = [':(',':-(',':/',':-/',':|',':-|','=(','):',':((',"':('"]
def _emo(t):
    for e in EMO_POS: t = t.replace(e, ' emopos ')
    for e in EMO_NEG: t = t.replace(e, ' emoneg ')
    return t
def clean_full(t):
    t = html.unescape(str(t)); t = re.sub(r'http\S+|www\.\S+', ' ', t, flags=re.I)
    t = re.sub(r'@\w+', ' ', t); t = _emo(t); t = t.lower(); t = t.replace("\u2019", "'")
    for k, v in CONTRACTIONS.items(): t = t.replace(k, v)
    t = t.replace('#', ' '); t = re.sub(r'[^a-z\s]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()
def clean_light(t):
    t = html.unescape(str(t)); t = re.sub(r'http\S+|www\.\S+', ' ', t, flags=re.I)
    t = re.sub(r'@\w+', ' ', t); return re.sub(r'\s+', ' ', t).strip()

IDX = {0: "Négatif", 1: "Neutre", 2: "Positif"}
VOCAB_SIZE, MAXLEN, EMB_DIM, PAD_IDX, OOV_IDX = 10000, 30, 100, 0, 1

# ---------------- BiLSTM ----------------
class _SpatialDropout1D(nn.Module):
    def __init__(s, p=0.3): super().__init__(); s.drop = nn.Dropout2d(p)
    def forward(s, x):
        x = x.permute(0,2,1).unsqueeze(3); x = s.drop(x); return x.squeeze(3).permute(0,2,1)
class _BiLSTMNet(nn.Module):
    def __init__(s, hid=64, nclass=3):
        super().__init__(); s.emb = nn.Embedding(VOCAB_SIZE, EMB_DIM, padding_idx=PAD_IDX)
        s.sd = _SpatialDropout1D(0.3); s.lstm = nn.LSTM(EMB_DIM, hid, batch_first=True, bidirectional=True)
        s.fc1 = nn.Linear(2*hid, 64); s.drop = nn.Dropout(0.5); s.fc2 = nn.Linear(64, 3)
    def forward(s, x):
        e = s.sd(s.emb(x)); _, (h, _) = s.lstm(e); h = torch.cat([h[-2], h[-1]], 1)
        return s.fc2(s.drop(torch.relu(s.fc1(h))))

# ---------------- chargement (mis en cache) ----------------
@st.cache_resource(show_spinner=False)
def load_distilbert():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(HF_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(HF_MODEL).eval()
    return tok, mdl
@st.cache_resource(show_spinner=False)
def load_bilstm():
    w2i = pickle.load(open("vocab_torch.pkl", "rb"))
    mdl = _BiLSTMNet(); mdl.load_state_dict(torch.load("bilstm_torch.pt", map_location="cpu")); mdl.eval()
    return w2i, mdl
@st.cache_resource(show_spinner=False)
def load_baseline():
    obj = pickle.load(open("baseline.pkl", "rb")); return obj["tfidf"], obj["clf"]

def scores_for(name, text):
    try:
        if name == "distilbert":
            tok, mdl = load_distilbert()
            enc = tok(clean_light(text), truncation=True, padding=True, max_length=64, return_tensors="pt")
            with torch.no_grad(): p = F.softmax(mdl(**enc).logits, dim=1)[0].tolist()
        elif name == "bilstm":
            w2i, mdl = load_bilstm()
            ids = [w2i.get(w, OOV_IDX) for w in clean_full(text).split()][:MAXLEN]
            ids = ids + [PAD_IDX]*(MAXLEN-len(ids))
            with torch.no_grad(): p = F.softmax(mdl(torch.tensor([ids])), dim=1)[0].tolist()
        else:
            tf, clf = load_baseline(); p = clf.predict_proba(tf.transform([clean_full(text)]))[0].tolist()
        return {IDX[i]: float(p[i]) for i in range(3)}, None
    except Exception as e:
        return None, str(e)

# ---------------- rendu (carte tweet) ----------------
ORDER = ["Positif", "Neutre", "Négatif"]
EMO = {"Positif":"🟢","Neutre":"😐","Négatif":"🔴"}
BAR = {"Positif":"#00ba7c","Neutre":"#536471","Négatif":"#f4212e"}
BIG = {"Positif":"🥳","Neutre":"🤔","Négatif":"😡"}
def result_card(scores, model_label):
    top = max(scores, key=scores.get); conf = int(round(scores[top]*100)); c = BAR[top]
    bars = ""
    for l in ORDER:
        pct = int(round(scores[l]*100))
        bars += (f"<div style='display:flex;justify-content:space-between;font-size:13px;color:#536471;margin-bottom:3px;'>"
                 f"<span>{EMO[l]} {l}</span><span style='font-weight:700;color:#0f1419;'>{pct}%</span></div>"
                 f"<div style='height:8px;background:#eff3f4;border-radius:40px;overflow:hidden;margin-bottom:9px;'>"
                 f"<div style='width:{max(pct,1)}%;height:100%;background:{BAR[l]};'></div></div>")
    return (f"<div style='display:flex;gap:12px;background:#fff;border:1px solid #eff3f4;border-radius:16px;padding:14px 16px;'>"
            f"<div style='width:44px;height:44px;border-radius:50%;flex-shrink:0;background:{c};display:flex;align-items:center;justify-content:center;font-size:22px;'>🤖</div>"
            f"<div style='flex:1;'><div style='font-size:14.5px;'><b style='color:#0f1419;'>Sentiment Bot</b> "
            f"<span style='color:#1d9bf0;'>✔️</span> <span style='color:#536471;'>@sentiment_ai · {model_label}</span></div>"
            f"<div style='margin-top:8px;display:flex;align-items:center;gap:10px;'><span style='font-size:30px;'>{BIG[top]}</span>"
            f"<div><div style='font-size:19px;font-weight:800;color:{c};'>{top}</div>"
            f"<div style='font-size:13px;color:#536471;'>{conf}% de confiance</div></div></div>"
            f"<div style='margin-top:14px;'>{bars}</div>"
            f"<div style='display:flex;gap:26px;margin-top:12px;color:#536471;font-size:14px;'><span>💬</span>"
            f"<span style='color:#00ba7c;'>🔁</span><span style='color:#f91880;'>❤️</span><span>📊</span></div></div></div>")

# ---------------- UI ----------------
st.markdown("""<style>
.block-container{max-width:600px;}
#hdr{display:flex;align-items:center;gap:9px;margin-bottom:6px;}
#hdr .t{font-size:22px;font-weight:800;color:#0f1419;}
#hdr .b{margin-left:auto;font-size:13px;color:#1d9bf0;font-weight:700;}
.stButton>button{background:#1d9bf0;color:#fff;border:none;border-radius:40px;font-weight:800;padding:6px 22px;}
</style>""", unsafe_allow_html=True)

st.markdown("<div id='hdr'><span style='font-size:24px;'>✈️</span><span class='t'>Airline Sentiment</span>"
            "<span class='b'>powered by DistilBERT</span></div>", unsafe_allow_html=True)

MODELS = {"🤖 DistilBERT (transformer)":"distilbert", "🔁 BiLSTM (PyTorch)":"bilstm",
          "⚡ TF-IDF + Régression logistique":"baseline"}

if "tweet" not in st.session_state: st.session_state.tweet = ""
txt = st.text_area("Ton tweet", key="tweet", height=90,
                   placeholder="Quoi de neuf ? Colle un tweet ici…")
col1, col2 = st.columns([3, 1])
model_label = col1.selectbox("Modèle", list(MODELS.keys()))
go = col2.button("Analyser")

st.caption("Essaie un exemple :")
EXAMPLES = ["Best flight ever, amazing crew! :)", "Flight cancelled, no help at all. Worst airline.",
            "Is the 3pm flight to Boston on time?"]
ec = st.columns(len(EXAMPLES))
for i, ex in enumerate(EXAMPLES):
    if ec[i].button(ex, key=f"ex{i}"):
        st.session_state.tweet = ex; st.rerun()

if go or (txt and txt.strip()):
    if txt and txt.strip():
        with st.spinner("Analyse en cours…"):
            sc, err = scores_for(MODELS[model_label], txt)
        if err:
            st.error(f"Le modèle « {model_label} » n'est pas disponible : {err}")
        else:
            st.markdown(result_card(sc, model_label.split(' (')[0]), unsafe_allow_html=True)

st.caption("Projet Deep Learning · ENIT — Dataset Twitter US Airline Sentiment · F1 macro ≈ 0.78")
