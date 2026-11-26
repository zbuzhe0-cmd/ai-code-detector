from pathlib import Path
import joblib
import streamlit as st

from features import code_features, FEATURE_NAMES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "detector.joblib"

st.set_page_config(page_title="AI Code Detector", page_icon="🧠", layout="wide")
st.title("Бағдарламалық код авторлығын бағалау")
st.caption("Машиналық оқыту жобасы — Ғабдуллаұлы Дінмұхаммед, ИМАЖ 611 • v0.2")

if not MODEL_PATH.exists():
    st.error("Модель табылмады. Алдымен: python train_model.py")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


bundle = load_model()
model = bundle["model"]

default = '''def filter_even(values: list[int]) -> list[int]:
    """Return only even integers from the supplied collection."""
    result = []
    for value in values:
        if value % 2 == 0:
            result.append(value)
    return result
'''

code = st.text_area("Python кодын енгізіңіз", default, height=330)
if st.button("Талдау", type="primary", use_container_width=True):
    try:
        compile(code, "<input>", "exec")
    except SyntaxError as exc:
        st.error(f"Python синтаксис қатесі: {exc}")
        st.stop()
    p = float(model.predict_proba([code])[0, 1])
    if p < 0.35:
        decision, color = "Адам жазған кодқа ұқсайды", "green"
    elif p > 0.65:
        decision, color = "AI жазған кодқа ұқсайды", "orange"
    else:
        decision, color = "Белгісіз — сарапшы тексеруі қажет", "blue"
    left, right = st.columns([1, 1])
    with left:
        st.metric("AI ықтималдығы", f"{p:.1%}")
        st.markdown(f":{color}[**{decision}**]")
        st.progress(p)
    with right:
        vals = code_features(code)
        rows = sorted(zip(FEATURE_NAMES, vals), key=lambda x: abs(float(x[1])), reverse=True)[:8]
        st.write("Код сипаттамалары")
        st.dataframe({"Белгі": [x[0] for x in rows], "Мән": [round(float(x[1]), 3) for x in rows]}, hide_index=True, use_container_width=True)
    st.warning("Нәтиже авторлықтың дәлелі емес. Бұл демонстрациялық модель тек ықтималдық береді.")

with st.expander("Жоба туралы"):
    st.write("Модель Python кодының стильдік, AST және символдық TF-IDF белгілерін логистикалық регрессияда біріктіреді. Шешімде 0,35–0,65 белгісіздік аймағы қолданылады.")

