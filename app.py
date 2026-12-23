from pathlib import Path
import html
import json
from datetime import datetime, timezone
import joblib
import streamlit as st

from features import code_features, FEATURE_NAMES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "detector.joblib"

st.set_page_config(page_title="Код авторлығын анықтау", page_icon="🤖", layout="wide", initial_sidebar_state="collapsed")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Модель табылмады. Алдымен: python train_model.py")
    st.stop()

model = load_model()["model"]
st.session_state.setdefault("result", None)
st.session_state.setdefault("robot_mode", "wave")
st.session_state.setdefault("history", [])

FEATURE_LABELS = {
    "lines": "Код жолдарының саны",
    "mean_line_length": "Жолдың орташа ұзындығы",
    "blank_ratio": "Бос жолдардың үлесі",
    "comment_ratio": "Түсіндірме жолдарының үлесі",
    "docstring": "Функция сипаттамасының болуы",
    "type_hint_count": "Дерек түрлерін көрсету саны",
    "mean_identifier_length": "Атаулардың орташа ұзындығы",
    "unique_token_ratio": "Код элементтерінің әртүрлілігі",
    "ast_nodes": "Код құрылымындағы элементтер саны",
    "ast_depth": "Код құрылымының тереңдігі",
    "functions": "Функциялар саны",
    "returns": "Нәтиже қайтару саны",
    "ifs": "Шарттар саны",
    "loops": "Қайталау әрекеттерінің саны",
    "calls": "Функция шақыруларының саны",
    "complexity_proxy": "Код күрделілігінің жуық бағасы",
}


def explain_prediction(values, probability):
    data = dict(zip(FEATURE_NAMES, values))
    ai_signals, human_signals = [], []
    if data["docstring"]:
        ai_signals.append("Функцияның мақсатын түсіндіретін арнайы сипаттама берілген.")
    else:
        human_signals.append("Функцияға арналған толық сипаттама жазылмаған.")
    if data["type_hint_count"] >= 2:
        ai_signals.append("Кіріс пен нәтиженің дерек түрлері бірнеше жерде нақты көрсетілген.")
    elif data["type_hint_count"] == 0:
        human_signals.append("Айнымалылар мен нәтиженің дерек түрлері көрсетілмеген.")
    if data["mean_identifier_length"] >= 7:
        ai_signals.append("Айнымалы және функция атаулары ұзын әрі түсінікті таңдалған.")
    elif data["mean_identifier_length"] <= 3.5:
        human_signals.append("Қысқа айнымалы атаулары жиі қолданылған.")
    if data["blank_ratio"] >= .12:
        ai_signals.append("Код мағыналық бөліктерге бос жолдармен ұқыпты бөлінген.")
    if data["comment_ratio"] >= .08:
        ai_signals.append("Кодта түсіндірме жолдары салыстырмалы түрде көп.")
    if data["lines"] <= 6 and data["mean_identifier_length"] < 5:
        human_signals.append("Шешім өте ықшам жазылған және қысқа атауларға сүйенеді.")
    if data["complexity_proxy"] >= 6:
        ai_signals.append("Шешім бірнеше шарт пен әрекетке реттеліп бөлінген.")

    if probability > .65:
        chosen = ai_signals[:4]
        if not chosen:
            chosen = ["Кодтағы таңбалар мен құрылым үлгісі үйретілген ЖИ мысалдарына көбірек ұқсайды."]
    elif probability < .35:
        chosen = human_signals[:4]
        if not chosen:
            chosen = ["Кодтың ықшам жазылуы үйретілген адам мысалдарына көбірек ұқсайды."]
    else:
        chosen = (ai_signals[:2] + human_signals[:2])
        if not chosen:
            chosen = ["Адам және ЖИ кодына тән белгілер шамалас болғандықтан нақты шешім шығару қиын."]
    return chosen

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
:root{--cyan:#58e9ff;--violet:#8b5cf6;--pink:#ff4f9a;--panel:rgba(10,17,35,.72)}
html,body,[class*="css"]{font-family:Inter,sans-serif}.stApp{color:#eef7ff;background:radial-gradient(circle at 15% 15%,rgba(88,233,255,.16),transparent 26%),radial-gradient(circle at 85% 15%,rgba(139,92,246,.20),transparent 25%),linear-gradient(145deg,#050816,#0a1126 55%,#050711)}
.stApp:before{content:"";position:fixed;inset:0;pointer-events:none;opacity:.18;background-image:linear-gradient(rgba(88,233,255,.18) 1px,transparent 1px),linear-gradient(90deg,rgba(88,233,255,.18) 1px,transparent 1px);background-size:52px 52px;transform:perspective(550px) rotateX(62deg) scale(1.8) translateY(25%);transform-origin:center bottom;animation:grid 14s linear infinite}@keyframes grid{to{background-position:0 52px,52px 0}}
.block-container{max-width:1180px;padding-top:2rem;padding-bottom:4rem}header[data-testid="stHeader"]{background:transparent}#MainMenu,footer{visibility:hidden}
.hero{position:relative;min-height:300px;overflow:hidden;display:flex;align-items:center;padding:36px 43px;border:1px solid rgba(130,224,255,.24);border-radius:30px;background:linear-gradient(125deg,rgba(11,19,39,.90),rgba(16,19,46,.65));box-shadow:0 30px 80px rgba(0,0,0,.4),inset 0 1px rgba(255,255,255,.09);backdrop-filter:blur(20px);margin-bottom:24px}.copy{position:relative;z-index:4;max-width:650px}.badge{display:inline-flex;gap:8px;align-items:center;color:#b8f7ff;font-size:11px;font-weight:800;letter-spacing:.14em;border:1px solid rgba(88,233,255,.3);background:rgba(88,233,255,.08);border-radius:999px;padding:8px 13px}.dot{width:7px;height:7px;border-radius:50%;background:#58e9ff;box-shadow:0 0 14px #58e9ff;animation:pulse 1.4s infinite}@keyframes pulse{50%{opacity:.35;transform:scale(.7)}}
.hero h1{margin:19px 0 12px;font-size:clamp(32px,4vw,54px);line-height:1.04;letter-spacing:-.045em;color:white}.gradient{background:linear-gradient(90deg,#58e9ff,#a78bfa 55%,#ff7ab6);-webkit-background-clip:text;color:transparent}.hero p{color:#a9b9cf;font-size:16px;line-height:1.65;margin:0;max-width:590px}
.robot-stage{position:absolute;right:24px;top:8px;width:300px;height:285px;perspective:800px;z-index:3}.robot{position:absolute;left:80px;top:38px;width:150px;height:215px;animation:float 3.2s ease-in-out infinite;filter:drop-shadow(0 25px 22px rgba(0,0,0,.45))}@keyframes float{50%{transform:translateY(-11px) rotateY(-5deg)}}
.antenna{position:absolute;left:72px;top:-25px;width:6px;height:28px;background:linear-gradient(#8ef7ff,#596ed8);border-radius:6px;transform:rotate(-8deg)}.antenna:before{content:"";position:absolute;left:-5px;top:-9px;width:16px;height:16px;border-radius:50%;background:#ff5ea9;box-shadow:0 0 18px #ff5ea9}
.head{position:absolute;left:20px;top:0;width:112px;height:78px;border-radius:36px 36px 28px 28px;background:linear-gradient(145deg,#e0fbff,#7796c9 62%,#3e4a79);border:2px solid rgba(255,255,255,.55);box-shadow:inset -12px -12px 20px rgba(24,31,70,.4),inset 8px 8px 14px rgba(255,255,255,.5)}.face{position:absolute;left:12px;top:18px;width:86px;height:42px;border-radius:19px;background:linear-gradient(#101b3a,#071022)}.eye{position:absolute;top:14px;width:10px;height:10px;border-radius:50%;background:#58e9ff;box-shadow:0 0 13px #58e9ff}.eye.l{left:20px}.eye.r{right:20px}.mouth{position:absolute;left:34px;top:31px;width:18px;height:3px;border-radius:3px;background:#ff75b4;box-shadow:0 0 8px #ff75b4}
.body{position:absolute;left:28px;top:76px;width:96px;height:102px;border-radius:22px 22px 32px 32px;background:linear-gradient(145deg,#a6bff0,#536aa6 55%,#303962);border:2px solid rgba(255,255,255,.4);box-shadow:inset 8px 8px 14px rgba(255,255,255,.28),inset -10px -12px 16px rgba(20,25,58,.42)}.core{position:absolute;left:31px;top:23px;width:32px;height:32px;border-radius:50%;background:#0a1530;border:3px solid #67e8f9;box-shadow:0 0 22px #58e9ff}.core b{display:block;text-align:center;line-height:32px;font-size:11px;color:white}
.arm{position:absolute;width:30px;height:92px;border-radius:18px;background:linear-gradient(90deg,#596fa7,#a8c7ec);border:2px solid rgba(255,255,255,.35);transform-origin:15px 15px}.arm.left{left:3px;top:86px;transform:rotate(18deg)}.arm.right{right:0;top:84px;animation:wave 1.2s ease-in-out infinite}@keyframes wave{0%,100%{transform:rotate(-142deg)}50%{transform:rotate(-103deg)}}.hand{position:absolute;left:2px;bottom:-12px;width:23px;height:25px;border-radius:10px;background:#b9dbf5;border:2px solid rgba(255,255,255,.5)}.robot.thumb .arm.right{animation:thumb 1.8s ease-in-out infinite}@keyframes thumb{0%,100%{transform:rotate(-118deg)}50%{transform:rotate(-108deg) scale(1.04)}}
.gesture{position:absolute;right:4px;top:18px;z-index:6;font-size:42px;filter:drop-shadow(0 0 15px rgba(88,233,255,.7));animation:pop 1.6s ease-in-out infinite}@keyframes pop{50%{transform:scale(1.14) rotate(4deg)}}.shadow{position:absolute;left:70px;bottom:20px;width:180px;height:26px;border-radius:50%;background:rgba(70,111,255,.25);filter:blur(13px)}
div[data-testid="stTextArea"] label{font-weight:700;color:#d8f7ff}div[data-testid="stTextArea"] textarea{background:rgba(8,13,29,.84);color:#e8f7ff;border:1px solid rgba(88,233,255,.24);border-radius:18px;padding:18px;font-family:Consolas,monospace;line-height:1.55;box-shadow:inset 0 0 30px rgba(0,0,0,.2)}div[data-testid="stTextArea"] textarea:focus{border-color:#58e9ff;box-shadow:0 0 0 1px #58e9ff,0 0 26px rgba(88,233,255,.14)}
.stButton>button{min-height:52px;border:0;border-radius:15px;background:linear-gradient(90deg,#5ce1ff,#7767ff 52%,#ef5fa7);color:white;font-size:16px;font-weight:800;box-shadow:0 12px 34px rgba(86,103,255,.3);transition:.25s}.stButton>button:hover{transform:translateY(-2px);color:white;box-shadow:0 17px 40px rgba(86,103,255,.42)}
div[data-testid="stMetric"],div[data-testid="stDataFrame"],div[data-testid="stAlert"]{background:var(--panel);border:1px solid rgba(128,220,255,.17);border-radius:18px;padding:18px;box-shadow:0 18px 45px rgba(0,0,0,.22)}div[data-testid="stMetricValue"]{color:#73ebff;font-weight:800}div[data-testid="stProgressBar"]>div>div{background:linear-gradient(90deg,#58e9ff,#8b5cf6,#ff4f9a)}div[data-testid="stExpander"]{border:1px solid rgba(128,220,255,.17);border-radius:16px;background:rgba(9,15,31,.55)}
@media(max-width:850px){.robot-stage{opacity:.32;right:-75px}.hero{padding:28px 23px}.copy{max-width:82%}.hero h1{font-size:34px}}
</style>
""", unsafe_allow_html=True)

def hero_html(mode):
    cls, gesture = {"wave":("wave","👋"),"human":("thumb","👍"),"ai":("thumb","🤖"),"unknown":("wave","❔"),"error":("wave","⚠️")}.get(mode,("wave","👋"))
    return f'''<section class="hero"><div class="copy"><div class="badge"><span class="dot"></span> МАШИНАЛЫҚ ОҚЫТУ ЖҮЙЕСІ БЕЛСЕНДІ</div><h1>Кодтың авторын<br><span class="gradient">бір сәтте бағала</span></h1><p>Python кодын енгізіңіз. Жүйе оның жазылу ерекшеліктерін талдап, адам немесе жасанды интеллект жазған болуы мүмкін екенін көрсетеді.</p></div><div class="robot-stage"><div class="shadow"></div><div class="gesture">{gesture}</div><div class="robot {cls}"><div class="antenna"></div><div class="head"><div class="face"><i class="eye l"></i><i class="eye r"></i><i class="mouth"></i></div></div><div class="body"><div class="core"><b>ЖИ</b></div></div><div class="arm left"><div class="hand"></div></div><div class="arm right"><div class="hand"></div></div></div></div></section>'''

hero = st.empty()
default = '''def filter_even(values: list[int]) -> list[int]:
    """Return only even integers from the supplied collection."""
    result = []
    for value in values:
        if value % 2 == 0:
            result.append(value)
    return result
'''
EXAMPLES = {
    "ЖИ стиліндегі мысал": default,
    "Адам стиліндегі қысқа код": """def avg(a):
    s = 0
    for x in a:
        s += x
    return s / len(a) if a else 0
""",
    "Аралас стиль": '''def find_max(numbers):
    """Find maximum value."""
    m = numbers[0]
    for x in numbers:
        if x > m:
            m = x
    return m
''',
}
st.session_state.setdefault("code_input", default)

control_left, control_right = st.columns([1, 1], gap="medium")
with control_left:
    selected_example = st.selectbox("Дайын мысал", list(EXAMPLES))
    if st.button("Мысалды енгізу", use_container_width=True):
        st.session_state.code_input = EXAMPLES[selected_example]
with control_right:
    uploaded = st.file_uploader("Немесе .py файлын жүктеңіз", type=["py"])
    if uploaded is not None:
        try:
            st.session_state.code_input = uploaded.getvalue().decode("utf-8")
        except UnicodeDecodeError:
            st.error("Файл UTF-8 форматында сақталуы керек.")

code = st.text_area("Python кодын енгізіңіз", height=310, key="code_input")

if st.button("✦  Кодты талдау", type="primary", use_container_width=True):
    try:
        compile(code, "<input>", "exec")
        probability = float(model.predict_proba([code])[0, 1])
        if probability < .35: decision, mode = "Адам жазған кодқа ұқсайды", "human"
        elif probability > .65: decision, mode = "ЖИ жазған кодқа ұқсайды", "ai"
        else: decision, mode = "Белгісіз — сарапшы тексеруі қажет", "unknown"
        values = code_features(code)
        rows = sorted(zip(FEATURE_NAMES, values), key=lambda x: abs(float(x[1])), reverse=True)[:8]
        reasons = explain_prediction(values, probability)
        st.session_state.result = {"probability":probability,"decision":decision,"mode":mode,"rows":rows,"reasons":reasons}
        st.session_state.robot_mode = mode
        st.session_state.history.insert(0, {
            "Уақыт": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M (әлемдік уақыт)"),
            "Нәтиже": decision,
            "ЖИ ықтималдығы": f"{probability:.1%}",
            "Жол саны": len(code.splitlines()),
        })
        st.session_state.history = st.session_state.history[:10]
    except SyntaxError as exc:
        st.session_state.result = {"error":str(exc),"mode":"error"}
        st.session_state.robot_mode = "error"

hero.markdown(hero_html(st.session_state.robot_mode), unsafe_allow_html=True)
result = st.session_state.result
if result:
    if "error" in result:
        st.error(f"Python синтаксис қатесі: {html.escape(result['error'])}")
    else:
        left,right=st.columns([.82,1.18],gap="large")
        with left:
            st.metric("ЖИ ықтималдығы",f"{result['probability']:.1%}")
            st.subheader(result["decision"]); st.progress(result["probability"])
            st.markdown("#### Неліктен осындай нәтиже шықты?")
            for reason in result["reasons"]:
                st.markdown(f"- {reason}")
        with right:
            rows=result["rows"]; st.markdown("#### Код сипаттамалары")
            st.dataframe({"Белгі":[FEATURE_LABELS.get(x[0],x[0]) for x in rows],"Мән":[round(float(x[1]),3) for x in rows]},hide_index=True,use_container_width=True)
        st.warning("Нәтиже авторлықтың дәлелі емес. Бұл демонстрациялық модель тек ықтималдық береді.")

        report = {
            "жоба": "Код авторлығын анықтау жүйесі",
            "модель_нұсқасы": "0.2",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "probability_ai": round(result["probability"], 6),
            "decision": result["decision"],
            "reasons": result["reasons"],
            "code_statistics": {FEATURE_LABELS.get(k, k): round(float(v), 4) for k, v in result["rows"]},
            "warning": "Бұл нәтиже авторлықтың дәлелі емес.",
        }
        st.download_button(
            "Нәтиже есебін JSON пішімінде жүктеу",
            json.dumps(report, ensure_ascii=False, indent=2),
            file_name="ai_code_detector_report.json",
            mime="application/json",
            use_container_width=True,
        )

with st.expander("Бірнеше Python файлын бірге тексеру"):
    batch_files = st.file_uploader(".py файлдарын таңдаңыз", type=["py"], accept_multiple_files=True, key="batch_files")
    if st.button("Файлдарды тексеру", use_container_width=True, disabled=not batch_files):
        batch_results = []
        for item in batch_files:
            try:
                batch_code = item.getvalue().decode("utf-8")
                compile(batch_code, item.name, "exec")
                batch_p = float(model.predict_proba([batch_code])[0, 1])
                batch_decision = "Адамға ұқсайды" if batch_p < .35 else "ЖИ-ға ұқсайды" if batch_p > .65 else "Белгісіз"
                batch_results.append({"Файл": item.name, "ЖИ ықтималдығы": f"{batch_p:.1%}", "Нәтиже": batch_decision})
            except (UnicodeDecodeError, SyntaxError) as exc:
                batch_results.append({"Файл": item.name, "ЖИ ықтималдығы": "—", "Нәтиже": f"Қате: {exc}"})
        st.dataframe(batch_results, hide_index=True, use_container_width=True)

if st.session_state.history:
    with st.expander("Соңғы тексерулер тарихы"):
        st.dataframe(st.session_state.history, hide_index=True, use_container_width=True)

with st.expander("Жоба туралы"):
    about_left, about_right = st.columns(2)
    with about_left:
        st.markdown("**Орындаған:** Ғабдуллаұлы Дінмұхаммед  \n**Тобы:** ИМАЖ 611  \n**Пән:** Машиналық оқыту  \n**Нұсқа:** 0.2")
    with about_right:
        st.markdown("**Белгілер:** код стилі, ішкі құрылым, таңбалық үлгілер  \n**Шешім:** адам / ЖИ / белгісіз  \n**Құпиялылық:** енгізілген код серверде тұрақты сақталмайды")
    st.info("Қазіргі модель оқу мақсатындағы жасанды деректермен үйретілген. Нақты ғылыми қорытынды үшін әртүрлі адамдар мен ЖИ жүйелерінен жиналған тәуелсіз деректер қажет.")
