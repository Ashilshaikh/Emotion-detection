
import streamlit as st
import joblib
import os
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

st.set_page_config(page_title="Emotion Check-in", page_icon="💬", layout="centered")

# Download NLTK data if not already present
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('tokenizers/punkt_tab') # Add this line to download punkt_tab
except LookupError:
    nltk.download('punkt_tab')

stop_words = set(stopwords.words('english'))

# --- Text Preprocessing Functions (replicate what was done during training) ---
def remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))

def remove_numbers(txt):
    new = ""
    for i in txt:
        if not i.isdigit():
            new = new + i
    return new

def remove_emj(txt):
    new = ""
    for i in txt:
        if i.isascii():
            new += i
    return new

def remove_stopwords_and_tokenize(txt):
    words = word_tokenize(txt)
    cleaned = []
    for i in words:
        if i not in stop_words:
            cleaned.append(i)
    return ' '.join(cleaned)

def preprocess_text(text):
    text = text.lower()
    text = remove_punctuation(text)
    text = remove_numbers(text)
    text = remove_emj(text)
    text = remove_stopwords_and_tokenize(text)
    return text

# --- Load Models and Vectorizer ---
@st.cache_resource # Cache resource to avoid re-loading on every rerun
def load_resources():
    # The models are copied to the current directory before app.py is run.
    # So, we don't need to mount Google Drive or specify a Drive path here.
    model_save_dir = '.' # Load from current directory

    st.info(f"Loading models from: {model_save_dir}")
    loaded_ensemble_model = joblib.load(os.path.join(model_save_dir, 'ensemble_model.joblib'))
    st.info("Ensemble model loaded.")
    loaded_TfidfVectorizer = joblib.load(os.path.join(model_save_dir, 'TfidfVectorizer.joblib'))
    st.info("TfidfVectorizer loaded.")

    # Assuming unique_emotion was determined during training. Let's recreate it if not explicitly saved.
    emotion_labels = ['sadness', 'anger', 'love', 'surprise', 'fear', 'joy']
    return loaded_ensemble_model, loaded_TfidfVectorizer, emotion_labels

ensemble_model, TfidfVectorizer, emotion_labels = load_resources()

# --- Streamlit App ---
st.markdown(
    """
    <style>
    .block-container{max-width:820px;padding-top:2.4rem;padding-bottom:3.5rem}
    [data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 12% 0%,rgba(139,92,246,.13),transparent 40%)}
    .eyebrow{color:#8b5cf6;font-weight:750;letter-spacing:.13em;text-transform:uppercase;font-size:.76rem}
    .hero{border:1px solid rgba(139,92,246,.24);border-radius:22px;padding:26px 28px;background:linear-gradient(120deg,rgba(139,92,246,.12),rgba(139,92,246,.025));margin:12px 0 22px}
    .hero p{font-size:1.03rem;opacity:.78;margin-bottom:0}
    [data-testid="stTextArea"] textarea{border-radius:14px;line-height:1.6}
    [data-testid="stButton"] button{border-radius:12px;min-height:3rem;font-weight:700}
    .result{border-radius:18px;padding:22px;border:1px solid rgba(139,92,246,.25);background:rgba(139,92,246,.08);text-align:center}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="eyebrow">A MOMENT TO CHECK IN</div>', unsafe_allow_html=True)
st.markdown('<div class="hero">', unsafe_allow_html=True)
st.title("What’s on your mind?")
st.markdown("<p>Write a sentence and the model will look for the emotion it expresses.</p>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

with st.form("emotion_checkin"):
    user_input = st.text_area(
        "Your text",
        placeholder="For example: I’m looking forward to seeing my friends this weekend.",
        height=150,
        max_chars=2000,
        label_visibility="collapsed",
    )
    st.caption("A sentence or two works best. Your text is used to produce this prediction.")
    submitted = st.form_submit_button("Detect emotion", type="primary", use_container_width=True)

if submitted:
    if not user_input.strip():
        st.warning("Add a sentence first, and the model can estimate its emotion.")
    else:
        processed_input = preprocess_text(user_input)
        if not processed_input.strip():
            st.warning("Try adding a few words beyond numbers, punctuation, or emojis.")
        else:
            input_vectorized = TfidfVectorizer.transform([processed_input])
            prediction = ensemble_model.predict(input_vectorized)
            predicted_emotion = emotion_labels[prediction[0]]
            st.markdown('<div class="result">', unsafe_allow_html=True)
            st.caption("MODEL ESTIMATE")
            st.subheader(f"This text may express {predicted_emotion.capitalize().lower()}.")
            st.markdown('</div>', unsafe_allow_html=True)
            st.caption("This is an automated estimate from text and may not reflect how you actually feel.")
