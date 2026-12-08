
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path
from datetime import datetime, date, time
import random

# =====================================================
# TRAFFIC VISION AI — NEON GALAXY EDITION
# =====================================================

st.set_page_config(
    page_title="TRAFFIC VISION AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "traffic_model.pkl"
DATA_PATH = BASE / "dataset.csv"

# =====================================================
# ANIMATED BACKGROUND + COMPLETE CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;600;700;800;900&family=Inter:wght@500;600;700;800;900&family=Rajdhani:wght@600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
      radial-gradient(ellipse at 5% 10%, #52106f 0%, transparent 36%),
      radial-gradient(ellipse at 95% 15%, #004f7e 0%, transparent 35%),
      radial-gradient(ellipse at 50% 100%, #461047 0%, transparent 40%),
      linear-gradient(135deg,#050313,#100a2c,#06182d);
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    max-width: 1500px;
}

h1,h2,h3 {
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 900 !important;
    font-style: italic !important;
    letter-spacing: 1.5px;
    color: #ffffff;
    text-shadow: 0 0 12px #00eaff, 0 0 25px #b23aff;
}

h1 {font-size: clamp(32px,5vw,57px) !important;}
h2 {font-size: 27px !important;}
h3 {font-size: 20px !important;}

p,label,span {
    color: #e5ddff;
    font-weight: 600;
}

/* ANIMATED HERO */

.hero {
    position: relative;
    overflow: hidden;
    padding: 40px 34px;
    border-radius: 27px;
    background: linear-gradient(
      120deg,
      rgba(0,238,255,.25),
      rgba(130,45,255,.35),
      rgba(255,35,175,.25),
      rgba(0,255,185,.18)
    );
    background-size: 400% 400%;
    animation: gradientMove 9s ease infinite, heroGlow 3s infinite alternate;
    border: 1px solid rgba(100,240,255,.75);
    margin-bottom: 28px;
}

.hero h1 {
    font-family: 'Orbitron', sans-serif !important;
    font-size: clamp(35px,5vw,62px) !important;
    font-weight: 900 !important;
    font-style: italic !important;
    background: linear-gradient(
      90deg,#00f5ff,#bd71ff,#ff51c8,#9dffdc,#00f5ff
    );
    background-size: 300%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradientMove 5s linear infinite;
}

.hero p {
    font-size: 17px;
    font-weight: 700;
    font-style: italic;
    color: #f0eaff;
}

.hero-tag {
    color: #70f7ff;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 900;
}

@keyframes gradientMove {
    0% {background-position:0% 50%;}
    50% {background-position:100% 50%;}
    100% {background-position:0% 50%;}
}

@keyframes heroGlow {
    from {box-shadow:0 0 18px #00eaff66,0 0 35px #a52cff33;}
    to {box-shadow:0 0 35px #00eaffaa,0 0 75px #ff35bd66;}
}

/* GLASS METRIC CARDS */

.metric-card {
    padding: 25px;
    border-radius: 23px;
    min-height: 145px;
    background: linear-gradient(
      135deg,
      rgba(0,220,255,.18),
      rgba(130,55,255,.25),
      rgba(255,45,175,.18)
    );
    border: 1px solid rgba(0,240,255,.65);
    box-shadow:
      0 0 15px #00eaff55,
      0 0 30px #a52cff33,
      inset 0 0 20px #ff35bd22;
    transition: all .35s ease;
    animation: appear .8s ease both;
}

.metric-card:hover {
    transform: translateY(-8px) scale(1.025);
    box-shadow: 0 0 28px #00eaff, 0 0 55px #c135ff88;
}

.metric-icon {
    font-size: 31px;
}

.metric-label {
    font-size: 12px;
    font-weight: 900;
    font-style: italic;
    color: #d6caff;
    letter-spacing: 2px;
    margin-top: 8px;
}

.metric-value {
    font-family: 'Rajdhani',sans-serif;
    font-size: 43px;
    font-weight: 900;
    font-style: italic;
    background: linear-gradient(90deg,#00f5ff,#ff5bc8,#baffd8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-top: 5px;
}

/* SIDEBAR */

div[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#100629,#211047,#071e3c,#16072e);
    border-right: 1px solid #00eaff88;
    box-shadow: 5px 0 35px #00cfff22;
}

div[data-testid="stSidebar"] * {
    color: #eee5ff;
}

div[data-testid="stSidebar"] .stRadio label {
    font-weight: 800;
    font-style: italic;
    font-size: 14px;
}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
      100deg,#00dfff,#7950ff,#ff35b5,#00dfff
    );
    background-size: 300%;
    color: white !important;
    font-family: 'Orbitron',sans-serif;
    font-size: 13px;
    font-weight: 900;
    font-style: italic;
    border: 1px solid #ffffff77;
    border-radius: 14px;
    box-shadow: 0 0 18px #00eaff77,0 0 35px #a33aff44;
    transition: .3s;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-position: 100%;
    transform: scale(1.035);
    box-shadow: 0 0 28px #00eaff,0 0 55px #ff35bd;
}

/* INPUTS */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #110d32 !important;
    color: white !important;
    border: 1px solid #00eaff !important;
    border-radius: 13px !important;
    font-weight: 700 !important;
    font-size: 16px !important;
}

.stSelectbox div[data-baseweb="select"] {
    background: #160e38 !important;
    border: 1px solid #b54aff !important;
    border-radius: 12px;
}

/* SECTION HEADINGS */

.section-title {
    font-family: 'Orbitron',sans-serif;
    font-size: 23px;
    font-weight: 900;
    font-style: italic;
    color: #00efff;
    text-shadow: 0 0 12px #00eaff,0 0 28px #a42fff;
    letter-spacing: 2px;
    padding: 15px 0;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #4a61a5;
    border-radius: 15px;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg,#00eaff,#a34dff,#ff35bd);
}

footer {visibility:hidden;}
#MainMenu {visibility:hidden;}

@keyframes appear {
    from {opacity:0;transform:translateY(18px);}
    to {opacity:1;transform:translateY(0);}
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# FLOATING GLITTER PARTICLES
# =====================================================

components.html("""
<div id="particles"></div>
<style>
#particles {
    position:fixed;
    inset:0;
    width:100%;
    height:100%;
    pointer-events:none;
    overflow:hidden;
    z-index:999999;
}
.spark {
    position:absolute;
    border-radius:50%;
    background:white;
    box-shadow:0 0 8px #00eaff,0 0 18px #ff35c7,0 0 28px #a94dff;
    animation:sparkle linear infinite;
}
@keyframes sparkle {
    0% {transform:translateY(105vh) scale(.2);opacity:0;}
    20% {opacity:1;}
    80% {opacity:1;}
    100% {transform:translateY(-10vh) scale(1.5);opacity:0;}
}
</style>
<script>
const p=document.getElementById("particles");
for(let i=0;i<85;i++){
    let s=document.createElement("div");
    s.className="spark";
    let size=Math.random()*4+2;
    s.style.width=size+"px";
    s.style.height=size+"px";
    s.style.left=Math.random()*100+"%";
    s.style.animationDuration=(Math.random()*10+5)+"s";
    s.style.animationDelay=(Math.random()*-15)+"s";
    p.appendChild(s);
}
</script>
""", height=0)

# =====================================================
# LOAD MODEL AND DATA
# =====================================================

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return pd.DataFrame()

    df=pd.read_csv(DATA_PATH)

    if "date_time" in df.columns:
        df["date_time"]=pd.to_datetime(df["date_time"],errors="coerce")

    df["traffic_level"]=pd.cut(
        df["traffic_volume"],
        bins=[-1,2999,5999,float("inf")],
        labels=["Low","Medium","High"]
    )
    return df

model=load_model()
data=load_data()

if model is None:
    st.error("MODEL NOT FOUND — RUN py train.py")
    st.stop()

if data.empty:
    st.error("DATASET NOT FOUND OR EMPTY")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history=[]

# =====================================================
# REUSABLE COMPONENTS
# =====================================================

def hero(title,subtitle):
    st.markdown(f"""
    <div class="hero">
       <h1>{title}</h1>
       <p>{subtitle}</p>
       <div class="hero-tag">
       ✦ ARTIFICIAL INTELLIGENCE • MACHINE LEARNING • TRAFFIC INTELLIGENCE ✦
       </div>
    </div>
    """,unsafe_allow_html=True)

def metric(icon,label,value):
    st.markdown(f"""
    <div class="metric-card">
       <div class="metric-icon">{icon}</div>
       <div class="metric-label">{label}</div>
       <div class="metric-value">{value}</div>
    </div>
    """,unsafe_allow_html=True)

def style_chart(fig,height=350):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8ddff",family="Inter"),
        margin=dict(l=15,r=15,t=50,b=15)
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(160,180,255,.14)")
    return fig

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:18px 4px;">
      <div style="font-size:58px;">🚦</div>
      <div style="
       font-family:Orbitron;
       font-size:22px;
       font-weight:900;
       font-style:italic;
       background:linear-gradient(90deg,#00f5ff,#bb63ff,#ff55c7);
       -webkit-background-clip:text;
       -webkit-text-fill-color:transparent;">
       TRAFFIC VISION
      </div>
      <div style="color:#70efff;letter-spacing:3px;font-size:10px;">
       NEON AI SYSTEM
      </div>
    </div>
    """,unsafe_allow_html=True)

    st.markdown("---")

    page=st.radio(
        "✦ EXPLORE SYSTEM",
        [
            "🏠 Command Center",
            "🧠 Prediction Lab",
            "📊 Traffic Analytics",
            "🌈 Weather Explorer",
            "🗂️ Prediction History",
            "💎 About Project"
        ]
    )

    st.markdown("---")
    st.success("● AI MODEL ONLINE")
    st.info("● DATASET CONNECTED")
    st.caption("NEON EDITION • 2026")

# =====================================================
# COMMAND CENTER
# =====================================================

if page=="🏠 Command Center":

    hero(
        "TRAFFIC COMMAND CENTER",
        "Welcome to your next-generation intelligent traffic universe."
    )

    c1,c2,c3,c4=st.columns(4)

    with c1:
        metric("🚘","TOTAL RECORDS",f"{len(data):,}")
    with c2:
        metric("📈","AVERAGE TRAFFIC",f"{int(data.traffic_volume.mean()):,}")
    with c3:
        metric("⚡","PEAK TRAFFIC",f"{int(data.traffic_volume.max()):,}")
    with c4:
        metric("🧠","PREDICTIONS",len(st.session_state.history))

    st.markdown('<div class="section-title">✦ LIVE-STYLE TRAFFIC VISUALIZATION</div>',unsafe_allow_html=True)
    st.caption("Historical dataset visualization — not a live traffic feed.")

    if "date_time" in data.columns:
        temp=data.dropna(subset=["date_time"]).copy()
        temp["hour"]=temp["date_time"].dt.hour
        hourly=temp.groupby("hour",as_index=False)["traffic_volume"].mean()

        fig=px.area(
            hourly,x="hour",y="traffic_volume",
            title="TRAFFIC FLOW ACROSS HOURS",
            color_discrete_sequence=["#00eaff"]
        )
        fig.update_traces(fill="tozeroy",line=dict(width=4))
        st.plotly_chart(style_chart(fig),use_container_width=True)

    left,right=st.columns(2)

    with left:
        levels=data["traffic_level"].value_counts().reset_index()
        levels.columns=["Level","Count"]
        fig=px.pie(
            levels,names="Level",values="Count",hole=.65,
            title="TRAFFIC LEVEL DISTRIBUTION",
            color="Level",
            color_discrete_map={
                "Low":"#43f5c0",
                "Medium":"#ffc14f",
                "High":"#ff4caa"
            }
        )
        st.plotly_chart(style_chart(fig,350),use_container_width=True)

    with right:
        weather=data["weather_main"].value_counts().reset_index()
        weather.columns=["Weather","Count"]
        fig=px.bar(
            weather,x="Weather",y="Count",
            title="WEATHER CONDITIONS",
            color="Weather",
            color_discrete_sequence=["#00eaff","#ad5cff","#ff4cba","#6effc8"]
        )
        st.plotly_chart(style_chart(fig,350),use_container_width=True)

    st.markdown('<div class="section-title">✦ DATA STREAM</div>',unsafe_allow_html=True)
    st.dataframe(data.tail(10),use_container_width=True,hide_index=True)

# =====================================================
# PREDICTION LAB
# =====================================================

elif page=="🧠 Prediction Lab":

    hero(
        "AI PREDICTION LAB",
        "Enter environmental conditions and explore the model's traffic prediction."
    )

    st.info("Educational predictions based on your synthetic training dataset. Not real-time traffic.")

    weather_options=sorted(data.weather_main.dropna().astype(str).unique())
    holiday_options=sorted(data.holiday.dropna().astype(str).unique())

    with st.form("prediction"):

        st.markdown("### 🕒 TIME DIMENSION")
        a,b,c=st.columns(3)

        with a:
            selected_date=st.date_input("DATE",date.today())
        with b:
            selected_time=st.time_input("TIME",time(8,30))
        with c:
            weekend=st.checkbox("WEEKEND")

        st.markdown("### 🌦️ ENVIRONMENTAL DIMENSION")
        a,b=st.columns(2)

        with a:
            temp=st.number_input("TEMPERATURE °C",-50.0,60.0,20.0)
            rain=st.number_input("RAIN MM",0.0,500.0,0.0)
            snow=st.number_input("SNOW MM",0.0,500.0,0.0)

        with b:
            clouds=st.slider("CLOUD COVERAGE",0,100,40)
            weather=st.selectbox("WEATHER",weather_options)
            holiday=st.selectbox("HOLIDAY",holiday_options)

        submit=st.form_submit_button(
            "⚡ GENERATE AI PREDICTION",
            use_container_width=True
        )

    if submit:
        dt=datetime.combine(selected_date,selected_time)

        x=pd.DataFrame([{
            "hour":dt.hour,
            "day_of_week":dt.weekday(),
            "month":dt.month,
            "is_weekend":int(weekend or dt.weekday()>=5),
            "temp":temp+273.15,
            "rain_1h":rain,
            "snow_1h":snow,
            "clouds_all":clouds,
            "holiday":holiday,
            "weather_main":weather
        }])

        try:
            result=model.predict(x)[0]
            confidence=None

            if hasattr(model,"predict_proba"):
                confidence=float(max(model.predict_proba(x)[0])*100)

            colors={
                "Low":"#43f5c0",
                "Medium":"#ffc14f",
                "High":"#ff4caa"
            }
            color=colors.get(str(result),"#00eaff")

            st.markdown("---")
            st.markdown(f"""
            <div style="
              text-align:center;
              padding:40px 20px;
              border-radius:25px;
              background:linear-gradient(120deg,#101c42,#351451,#092c45);
              border:2px solid {color};
              box-shadow:0 0 25px {color},0 0 65px {color}55;">
              <div style="font-family:Orbitron;font-size:16px;
              color:#ffffff;letter-spacing:4px;">AI PREDICTION RESULT</div>
              <div style="font-family:Orbitron;font-size:55px;
              font-weight:900;font-style:italic;color:{color};
              text-shadow:0 0 20px {color};padding:15px;">
              {result.upper()}
              </div>
              <div style="color:#dce8ff;font-weight:700;">
              TRAFFIC INTELLIGENCE CLASSIFICATION
              </div>
            </div>
            """,unsafe_allow_html=True)

            if confidence is not None:
                st.progress(min(1.0,confidence/100))
                st.write(f"Model confidence: **{confidence:.1f}%**")

            st.session_state.history.append({
                "Date":dt.strftime("%Y-%m-%d %H:%M"),
                "Temperature":temp,
                "Weather":weather,
                "Rain":rain,
                "Snow":snow,
                "Prediction":str(result),
                "Confidence":round(confidence,1) if confidence is not None else "N/A"
            })

        except Exception as e:
            st.error(f"Prediction error: {e}")

# =====================================================
# TRAFFIC ANALYTICS
# =====================================================

elif page=="📊 Traffic Analytics":

    hero("TRAFFIC ANALYTICS","Discover the hidden patterns inside traffic data.")

    temp=data.copy()
    temp["date_time"]=pd.to_datetime(temp["date_time"],errors="coerce")
    temp=temp.dropna(subset=["date_time"])
    temp["Hour"]=temp["date_time"].dt.hour
    temp["Weekday"]=temp["date_time"].dt.day_name()

    hourly=temp.groupby("Hour",as_index=False)["traffic_volume"].mean()

    fig=px.line(
        hourly,x="Hour",y="traffic_volume",
        title="HOURLY TRAFFIC INTENSITY",
        markers=True,
        color_discrete_sequence=["#ff48bd"]
    )
    fig.update_traces(line=dict(width=5),marker=dict(size=10))
    st.plotly_chart(style_chart(fig),use_container_width=True)

    heat=temp.pivot_table(
        index="Weekday",columns="Hour",
        values="traffic_volume",aggfunc="mean"
    )

    fig=px.imshow(
        heat,title="TRAFFIC INTENSITY MATRIX",
        color_continuous_scale=[
            "#120b34","#4520a5","#d52fbc","#00cfff","#75ffcc"
        ],
        aspect="auto"
    )
    st.plotly_chart(style_chart(fig,420),use_container_width=True)

    a,b=st.columns(2)

    with a:
        fig=px.histogram(
            data,x="traffic_volume",nbins=20,
            title="TRAFFIC VOLUME DISTRIBUTION",
            color_discrete_sequence=["#b45aff"]
        )
        st.plotly_chart(style_chart(fig),use_container_width=True)

    with b:
        fig=px.box(
            data,x="weather_main",y="traffic_volume",
            title="WEATHER VS TRAFFIC",
            color="weather_main"
        )
        st.plotly_chart(style_chart(fig),use_container_width=True)

# =====================================================
# WEATHER EXPLORER
# =====================================================

elif page=="🌈 Weather Explorer":

    hero("WEATHER EXPLORER","Explore the relationship between weather and traffic.")

    choice=st.selectbox(
        "SELECT WEATHER CONDITION",
        sorted(data.weather_main.dropna().unique())
    )

    filtered=data[data.weather_main==choice]

    a,b,c=st.columns(3)

    with a:
        metric("🌦️","RECORDS",len(filtered))
    with b:
        metric("🚘","AVERAGE",int(filtered.traffic_volume.mean()))
    with c:
        metric("⚡","MAXIMUM",int(filtered.traffic_volume.max()))

    fig=px.scatter(
        filtered,x="temp",y="traffic_volume",
        color="traffic_level",
        size="clouds_all",
        title="TEMPERATURE VS TRAFFIC",
        color_discrete_map={
            "Low":"#43f5c0",
            "Medium":"#ffc14f",
            "High":"#ff4caa"
        }
    )
    st.plotly_chart(style_chart(fig),use_container_width=True)
    st.dataframe(filtered,use_container_width=True,hide_index=True)

# =====================================================
# PREDICTION HISTORY
# =====================================================

elif page=="🗂️ Prediction History":

    hero("PREDICTION HISTORY","Your AI prediction records in one place.")

    if st.session_state.history:
        history=pd.DataFrame(st.session_state.history)

        a,b=st.columns(2)
        with a:
            metric("🧠","TOTAL PREDICTIONS",len(history))
        with b:
            metric("📋","RECORDED SESSIONS",len(history))

        st.dataframe(history,use_container_width=True,hide_index=True)

        st.download_button(
            "⬇️ EXPORT PREDICTIONS",
            history.to_csv(index=False).encode("utf-8"),
            "traffic_history.csv",
            "text/csv"
        )

        if st.button("🗑️ CLEAR HISTORY"):
            st.session_state.history=[]
            st.rerun()
    else:
        st.info("Your prediction history is empty. Create your first prediction in the Prediction Lab.")

# =====================================================
# ABOUT
# =====================================================

elif page=="💎 About Project":

    hero("THE AI UNIVERSE","Inside the technology behind Traffic Vision AI.")

    st.markdown("""
    ### 🚦 TRAFFIC VISION AI

    An educational machine learning dashboard that classifies traffic
    volume into three categories using weather and time features.

    ### ✨ TECHNOLOGY STACK

    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Random Forest Classifier
    - Plotly

    ### 🧠 CLASSIFICATION

    - 🟢 LOW — below 3,000
    - 🟡 MEDIUM — 3,000 to 5,999
    - 🔴 HIGH — 6,000 and above

    ### 📡 DATASET

    This version uses 50 synthetic demonstration records.
    It is designed for learning and testing, not real-world traffic measurement.

    ### ⚠️ PROJECT LIMITATION

    This is not a live traffic monitoring system. Predictions are educational
    estimates and must not be used for actual road-safety decisions.
    """)

# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div style="
 text-align:center;
 padding:45px 10px 15px;
 margin-top:40px;
 border-top:1px solid #00eaff55;">
 <div style="
 font-family:Orbitron;
 font-size:22px;
 font-weight:900;
 font-style:italic;
 background:linear-gradient(90deg,#00f5ff,#b45aff,#ff4cbd);
 -webkit-background-clip:text;
 -webkit-text-fill-color:transparent;">
 TRAFFIC VISION AI
 </div>
 <p style="font-size:11px;letter-spacing:3px;">
 ✦ INTELLIGENCE IN EVERY JOURNEY ✦
 </p>
 <p style="font-size:10px;color:#a69acb;">
 NEON GALAXY EDITION • 2026
 </p>
</div>
""",unsafe_allow_html=True)
