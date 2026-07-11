import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import time
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analysis Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .main { background: #0d1117; }

  /* gradient header */
  .hero {
    background: linear-gradient(135deg, #1a1f2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 40px 48px;
    margin-bottom: 28px;
    border: 1px solid #1e3a5f;
  }
  .hero h1 { font-size: 2.6rem; font-weight: 700;
    background: linear-gradient(90deg, #4fc3f7, #7c4dff, #e040fb);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0; }
  .hero p  { color: #8892b0; font-size: 1.05rem; margin-top: 8px; }

  /* metric cards */
  .metric-card {
    background: linear-gradient(135deg, #1a1f2e, #16213e);
    border: 1px solid #1e3a5f;
    border-radius: 12px; padding: 20px 24px; text-align: center;
  }
  .metric-card .val { font-size: 2rem; font-weight: 700; color: #4fc3f7; }
  .metric-card .lbl { font-size: 0.8rem; color: #8892b0; margin-top: 4px; }

  /* prediction badge */
  .badge-positive { background: linear-gradient(135deg,#00c853,#69f0ae);
    color:#003300; border-radius:50px; padding:12px 32px;
    font-size:1.4rem; font-weight:700; display:inline-block; }
  .badge-negative { background: linear-gradient(135deg,#d50000,#ff6d00);
    color:#fff; border-radius:50px; padding:12px 32px;
    font-size:1.4rem; font-weight:700; display:inline-block; }
  .badge-neutral  { background: linear-gradient(135deg,#f9a825,#ffd54f);
    color:#3e2723; border-radius:50px; padding:12px 32px;
    font-size:1.4rem; font-weight:700; display:inline-block; }

  /* section headers */
  .section-header {
    font-size: 1.2rem; font-weight: 600; color: #ccd6f6;
    border-left: 4px solid #7c4dff; padding-left: 12px;
    margin: 24px 0 16px;
  }

  /* stButton */
  .stButton > button {
    background: linear-gradient(135deg, #7c4dff, #4fc3f7) !important;
    color: white !important; border: none !important;
    border-radius: 8px !important; font-weight: 600 !important;
    padding: 10px 28px !important; font-size: 1rem !important;
  }
  .stButton > button:hover { opacity: 0.88 !important; }

  /* sidebar */
  [data-testid="stSidebar"] { background: #0d1117 !important; }
  [data-testid="stSidebar"] .stSelectbox label,
  [data-testid="stSidebar"] .stSlider label { color: #ccd6f6 !important; }
</style>
""", unsafe_allow_html=True)

# ── Imports (lazy so spinner shows) ──────────────────────────────────────────
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.preprocessing import LabelEncoder
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ── NLTK downloads ────────────────────────────────────────────────────────────
@st.cache_resource
def download_nltk():
    for pkg in ['stopwords', 'wordnet', 'punkt', 'punkt_tab', 'omw-1.4']:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
download_nltk()

# ── Text cleaning ─────────────────────────────────────────────────────────────
STOP_WORDS = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r"won't", "will not", text)
    text = re.sub(r"can't", "cannot", text)
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'re", " are", text)
    text = re.sub(r"'s", " is", text)
    text = re.sub(r"'d", " would", text)
    text = re.sub(r"'ll", " will", text)
    text = re.sub(r"'ve", " have", text)
    text = re.sub(r"'m", " am", text)
    unwanted = set(string.punctuation + string.digits)
    text = ''.join(c for c in text if c not in unwanted)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return ' '.join(tokens)

def rule_based_sentiment(text: str) -> str:
    """Lightweight rule-based fallback for real-time prediction."""
    pos_words = {'good','great','excellent','wonderful','amazing','love','best',
                 'fantastic','beautiful','brilliant','perfect','happy','enjoy',
                 'positive','recommend','outstanding','superb','awesome','nice'}
    neg_words = {'bad','terrible','awful','horrible','worst','hate','poor',
                 'disgusting','boring','waste','disappointing','negative','fail',
                 'mediocre','garbage','trash','ugly','dull','slow','stupid'}
    tokens = set(text.lower().split())
    pos = len(tokens & pos_words)
    neg = len(tokens & neg_words)
    if pos > neg: return 'Positive'
    if neg > pos: return 'Negative'
    return 'Neutral'

# ── Word2Vec feature builder ──────────────────────────────────────────────────
@st.cache_resource
def build_w2v_features(_corpus, vector_size=100):
    from gensim.models import Word2Vec
    sentences = [t.split() for t in _corpus]
    model = Word2Vec(sentences, vector_size=vector_size, window=5,
                     min_count=2, workers=4, epochs=5)
    def doc_vector(doc):
        words = [w for w in doc.split() if w in model.wv]
        return model.wv[words].mean(axis=0) if words else np.zeros(vector_size)
    return np.vstack([doc_vector(d) for d in _corpus])

# ── Model training ─────────────────────────────────────────────────────────────
@st.cache_resource
def train_all_models(sample_size, vectorizer_choice):
    df_raw = pd.read_csv('IMDB Dataset.csv')
    df = df_raw.sample(min(sample_size, len(df_raw)), random_state=42).reset_index(drop=True)

    with st.spinner("🧹 Cleaning & preprocessing text…"):
        df['clean'] = df['review'].apply(clean_text)

    X = df['clean']
    enc = LabelEncoder()
    Y = enc.fit_transform(df['sentiment'])   # negative=0, positive=1

    X_tr, X_te, y_tr, y_te = train_test_split(X, Y, test_size=0.2, random_state=42)

    # ── vectorise ──
    with st.spinner("🔢 Vectorising with " + vectorizer_choice + "…"):
        if vectorizer_choice == "Bag of Words":
            vec = CountVectorizer(max_features=15000)
            Xtr_v = vec.fit_transform(X_tr)
            Xte_v = vec.transform(X_te)

        elif vectorizer_choice == "TF-IDF":
            vec = TfidfVectorizer(max_features=15000, ngram_range=(1, 2))
            Xtr_v = vec.fit_transform(X_tr)
            Xte_v = vec.transform(X_te)

        else:  # Word2Vec
            vec = None
            all_vec = build_w2v_features(tuple(X.tolist()))
            tr_idx = X_tr.index.tolist()
            te_idx = X_te.index.tolist()
            Xtr_v = all_vec[tr_idx]
            Xte_v = all_vec[te_idx]

    # ── classifiers ──
    classifiers = {
        "Logistic Regression":    LogisticRegression(max_iter=300, C=1.0),
        "Random Forest":          RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
        "Naive Bayes":            MultinomialNB() if vectorizer_choice != "Word2Vec" else LogisticRegression(max_iter=300),
        "Gradient Boosting":      GradientBoostingClassifier(n_estimators=80, random_state=42),
    }

    results = {}
    trained_models = {}
    for name, clf in classifiers.items():
        with st.spinner(f"🤖 Training {name}…"):
            clf.fit(Xtr_v, y_tr)
            y_pred = clf.predict(Xte_v)
            results[name] = {
                "accuracy":  accuracy_score(y_te, y_pred),
                "precision": precision_score(y_te, y_pred, zero_division=0),
                "recall":    recall_score(y_te, y_pred, zero_division=0),
                "f1":        f1_score(y_te, y_pred, zero_division=0),
                "cm":        confusion_matrix(y_te, y_pred).tolist(),
            }
            trained_models[name] = clf

    return results, trained_models, vec, vectorizer_choice, enc

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    sample_size = st.slider("Training samples", 2000, 10000, 5000, 500)
    vectorizer_choice = st.selectbox(
        "Feature Extraction",
        ["TF-IDF", "Bag of Words", "Word2Vec"],
        index=0,
    )
    run_btn = st.button("🚀 Train Models", use_container_width=True)
    st.markdown("---")
    st.markdown("### 📋 About")
    st.markdown("""
**Models trained:**
- Logistic Regression
- Random Forest
- Naive Bayes / LR
- Gradient Boosting

**Preprocessing:**
- HTML tag removal
- Contraction expansion
- Punctuation / digit removal
- Stop-word removal
- Lemmatization
""")

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🧠 Sentiment Analysis Studio</h1>
  <p>Multi-model NLP pipeline · Word2Vec · TF-IDF · Real-time prediction · IMDB Reviews</p>
</div>
""", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Model Comparison", "🔮 Real-time Prediction", "📈 Detailed Metrics"])

# ════════════════════════════════════════════════════════════
# TAB 1 – Model Comparison
# ════════════════════════════════════════════════════════════
with tab1:
    if "results" not in st.session_state:
        st.info("👈  Configure settings in the sidebar and click **Train Models** to begin.")
    else:
        results = st.session_state["results"]
        models  = list(results.keys())
        metrics = ["accuracy","precision","recall","f1"]

        # ── KPI strip ──
        best = max(results, key=lambda m: results[m]["accuracy"])
        col1, col2, col3, col4 = st.columns(4)
        for col, model in zip([col1,col2,col3,col4], models):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                  <div class="val">{results[model]['accuracy']*100:.1f}%</div>
                  <div class="lbl">{model}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-header">Model Performance Comparison</div>', unsafe_allow_html=True)

        # grouped bar chart
        fig = go.Figure()
        colors = ['#4fc3f7','#7c4dff','#e040fb','#69f0ae']
        for i, metric in enumerate(metrics):
            fig.add_trace(go.Bar(
                name=metric.capitalize(),
                x=models,
                y=[results[m][metric] for m in models],
                marker_color=colors[i],
                text=[f"{results[m][metric]*100:.1f}%" for m in models],
                textposition='outside',
            ))
        fig.update_layout(
            barmode='group', template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#ccd6f6', legend_font_color='#ccd6f6',
            yaxis=dict(range=[0,1.12], tickformat='.0%', gridcolor='#1e3a5f'),
            xaxis=dict(gridcolor='#1e3a5f'),
            height=400, margin=dict(t=30,b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        # radar chart
        st.markdown('<div class="section-header">Radar Overview</div>', unsafe_allow_html=True)
        categories = ['Accuracy','Precision','Recall','F1']
        radar_fig = go.Figure()
        for i, model in enumerate(models):
            vals = [results[model][m] for m in ["accuracy","precision","recall","f1"]]
            vals += [vals[0]]
            radar_fig.add_trace(go.Scatterpolar(
                r=vals, theta=categories + [categories[0]],
                fill='toself', name=model,
                line_color=colors[i], opacity=0.75,
            ))
        radar_fig.update_layout(
            polar=dict(bgcolor='rgba(0,0,0,0)',
                       radialaxis=dict(visible=True, range=[0,1], gridcolor='#1e3a5f', color='#8892b0')),
            paper_bgcolor='rgba(0,0,0,0)', template='plotly_dark',
            font_color='#ccd6f6', height=420, margin=dict(t=30,b=20),
        )
        st.plotly_chart(radar_fig, use_container_width=True)

        # confusion matrices
        st.markdown('<div class="section-header">Confusion Matrices</div>', unsafe_allow_html=True)
        cm_cols = st.columns(2)
        for idx, model in enumerate(models):
            cm = np.array(results[model]["cm"])
            with cm_cols[idx % 2]:
                cm_fig = px.imshow(
                    cm, text_auto=True,
                    x=['Negative','Positive'], y=['Negative','Positive'],
                    color_continuous_scale='Blues', title=model,
                )
                cm_fig.update_layout(
                    template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
                    font_color='#ccd6f6', height=300, margin=dict(t=50,b=20),
                )
                st.plotly_chart(cm_fig, use_container_width=True)

# ════════════════════════════════════════════════════════════
# TAB 2 – Real-time Prediction
# ════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">🔮 Real-time Sentiment Predictor</div>', unsafe_allow_html=True)

    user_text = st.text_area(
        "Enter any text below:",
        placeholder="e.g. The movie was absolutely fantastic — I loved every moment of it!",
        height=150,
    )

    pred_col1, pred_col2 = st.columns([1, 2])

    with pred_col1:
        predict_btn = st.button("Analyze Sentiment", use_container_width=True)

    if predict_btn and user_text.strip():
        cleaned = clean_text(user_text)

        # ── try trained model first, else rule-based ──
        if "trained_models" in st.session_state and "vec" in st.session_state:
            best_model_name = max(
                st.session_state["results"],
                key=lambda m: st.session_state["results"][m]["f1"]
            )
            clf = st.session_state["trained_models"][best_model_name]
            vec = st.session_state["vec"]
            vec_type = st.session_state.get("vec_type", "TF-IDF")

            if vec_type == "Word2Vec":
                from gensim.models import Word2Vec
                # use rule-based for word2vec (no stored w2v model separately)
                label = rule_based_sentiment(cleaned)
                source = "Rule-based (Word2Vec mode)"
                prob = None
            else:
                X_new = vec.transform([cleaned])
                pred = clf.predict(X_new)[0]
                label = "Positive" if pred == 1 else "Negative"
                source = best_model_name
                try:
                    prob = clf.predict_proba(X_new)[0]
                except Exception:
                    prob = None
        else:
            label = rule_based_sentiment(cleaned)
            source = "Rule-based (train models for ML predictions)"
            prob = None

        # ── display result ──
        badge_class = f"badge-{label.lower()}"
        emoji = "🟢" if label == "Positive" else ("🔴" if label == "Negative" else "🟡")
        st.markdown(f"""
        <div style="text-align:center; margin: 28px 0;">
          <div class="{badge_class}">{emoji}  {label.upper()}</div>
          <p style="color:#8892b0; margin-top:14px; font-size:0.9rem;">Model: {source}</p>
        </div>""", unsafe_allow_html=True)

        if prob is not None:
            st.markdown('<div class="section-header">Confidence Breakdown</div>', unsafe_allow_html=True)
            conf_fig = go.Figure(go.Bar(
                x=['Negative','Positive'], y=prob,
                marker_color=['#d50000','#00c853'],
                text=[f"{p*100:.1f}%" for p in prob],
                textposition='outside',
            ))
            conf_fig.update_layout(
                template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)', font_color='#ccd6f6',
                yaxis=dict(range=[0,1.2], tickformat='.0%', gridcolor='#1e3a5f'),
                height=300, margin=dict(t=20,b=20),
            )
            st.plotly_chart(conf_fig, use_container_width=True)

        with st.expander("🔍 View preprocessed text"):
            st.code(cleaned, language="text")

    elif predict_btn:
        st.warning("Please enter some text first.")

    if "results" not in st.session_state:
        st.caption("💡 Tip: Train models first for ML-powered predictions. Until then, a rule-based engine is used.")

# ════════════════════════════════════════════════════════════
# TAB 3 – Detailed Metrics Table
# ════════════════════════════════════════════════════════════
with tab3:
    if "results" not in st.session_state:
        st.info("Train models to see detailed metrics here.")
    else:
        results = st.session_state["results"]
        rows = []
        for model, m in results.items():
            rows.append({
                "Model": model,
                "Accuracy":  f"{m['accuracy']*100:.2f}%",
                "Precision": f"{m['precision']*100:.2f}%",
                "Recall":    f"{m['recall']*100:.2f}%",
                "F1 Score":  f"{m['f1']*100:.2f}%",
            })
        df_metrics = pd.DataFrame(rows)
        st.markdown('<div class="section-header">📋 Full Metrics Table</div>', unsafe_allow_html=True)
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)

        # F1 line chart
        st.markdown('<div class="section-header">F1 Score Trend Across Models</div>', unsafe_allow_html=True)
        f1_fig = go.Figure()
        f1_fig.add_trace(go.Scatter(
            x=list(results.keys()),
            y=[results[m]['f1'] for m in results],
            mode='lines+markers+text',
            text=[f"{results[m]['f1']*100:.1f}%" for m in results],
            textposition='top center',
            line=dict(color='#7c4dff', width=3),
            marker=dict(size=10, color='#e040fb'),
        ))
        f1_fig.update_layout(
            template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)', font_color='#ccd6f6',
            yaxis=dict(range=[0.5,1.05], tickformat='.0%', gridcolor='#1e3a5f'),
            xaxis=dict(gridcolor='#1e3a5f'),
            height=350, margin=dict(t=20,b=20),
        )
        st.plotly_chart(f1_fig, use_container_width=True)

        # Vectorizer info
        st.markdown(f"""
        <div class="metric-card" style="margin-top:16px;">
          <div class="val" style="font-size:1.1rem;">🔢 {st.session_state.get('vec_type','—')}</div>
          <div class="lbl">Feature Extraction Method Used</div>
        </div>
        """, unsafe_allow_html=True)

# ── Training trigger (outside tabs so state updates propagate) ────────────────
if run_btn:
    # clear cache so new params take effect
    train_all_models.clear()
    build_w2v_features.clear()

    with st.spinner("⚙️ Starting training pipeline…"):
        results, trained_models, vec, vec_type, enc = train_all_models(sample_size, vectorizer_choice)

    st.session_state["results"]       = results
    st.session_state["trained_models"] = trained_models
    st.session_state["vec"]            = vec
    st.session_state["vec_type"]       = vec_type
    st.session_state["enc"]            = enc
    st.success("✅ All models trained successfully! Switch to the tabs above.")
    st.rerun()
