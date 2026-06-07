import streamlit as st
import numpy as np
import math
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# ── Tarea 2 imports ───────────────────────────────────────────────────────────
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
)

# ── Tarea 4 imports ───────────────────────────────────────────────────────────
from sklearn.datasets import fetch_openml
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score as acc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Guía de Machine Learning — Tareas 1, 2 y 4",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Fondo general */
  .stApp { background: #0f1117; }

  /* Secciones */
  .sec-title {
    font-size: 1.7rem; font-weight: 700;
    background: linear-gradient(90deg, #667eea, #a78bfa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: .4rem;
  }

  /* Tarjetas de factores */
  .factor-card {
    border-radius: 10px; padding: 1rem 1.2rem;
    margin-bottom: .9rem; transition: transform .15s;
  }
  .factor-card:hover { transform: translateY(-3px); }

  /* Bloque de fórmula centrada */
  .formula-box {
    text-align: center; font-size: 1.6rem; font-weight: 700;
    padding: 1rem; border-radius: 10px;
    background: linear-gradient(135deg, #667eea22, #a78bfa22);
    border: 1px solid #667eea55; margin: 1rem 0;
  }

  /* Texto general — mayor contraste */
  .stApp p, .stApp li, .stApp span,
  .stMarkdown p, .stMarkdown li, .stMarkdown span { color: #e8edf5 !important; }
  .stApp h1, .stApp h2, .stApp h3,
  .stApp h4, .stApp h5, .stApp h6 { color: #f1f5f9 !important; }
  /* Captions y textos secundarios */
  .stCaption, .stCaption p { color: #94a3b8 !important; }

  /* Tabla limpia */
  thead tr th { background: #1c1f2e !important; color: #a78bfa !important; }
  tbody tr:nth-child(even) { background: #16192600; }
  tbody td { color: #e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# AUTENTICACIÓN SIMPLE
# ─────────────────────────────────────────────────────────────────────────────
APP_PASSWORD = "regresion2026"

if "auth" not in st.session_state:
    st.session_state.auth = False

if not st.session_state.auth:
    st.markdown("""
    <h1 style='text-align:center; margin-top:3rem;
               background: linear-gradient(90deg,#667eea,#a78bfa,#f472b6);
               -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
        🤖 Guía de Machine Learning
    </h1>
    <p style='text-align:center; color:#94a3b8;'>Ingresa la contraseña para continuar</p>
    """, unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns([1, 1, 1])
    with col_b:
        pwd = st.text_input("🔑 Contraseña", type="password", placeholder="Escribe la clave aquí")
        if st.button("Entrar →", use_container_width=True, type="primary"):
            if pwd == APP_PASSWORD:
                st.session_state.auth = True
                st.rerun()
            else:
                st.error("Contraseña incorrecta. Inténtalo de nuevo.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# ENCABEZADO PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; margin-bottom:.3rem;'>
  <span style='background:linear-gradient(90deg,#667eea,#a78bfa);
               color:transparent; -webkit-background-clip:text;
               font-size:1rem; font-weight:700; letter-spacing:.12em;
               text-transform:uppercase;'>
    TAREA 1
  </span>
</div>
<h1 style='text-align:center;
           background: linear-gradient(90deg,#667eea,#a78bfa,#f472b6);
           -webkit-background-clip:text; -webkit-text-fill-color:transparent;
           font-size:2.8rem; margin-bottom:.2rem;'>
    📈 Regresión Lineal
</h1>
<p style='text-align:center; color:#c4cfe0; font-size:1.1rem; margin-bottom:1.5rem;'>
    Guía interactiva · Desde la ecuación hasta el modelo de Machine Learning
</p>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 1 — ¿QUÉ ES LA REGRESIÓN LINEAL?
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<div class='sec-title'>🔍 ¿Qué es la Regresión Lineal?</div>", unsafe_allow_html=True)

col_txt, col_chart = st.columns([1.1, 1])

with col_txt:
    st.markdown("""
La **regresión lineal** es el algoritmo de Machine Learning supervisado más fundamental.
Su misión es sencilla: encontrar **la línea recta que mejor describe la relación**
entre una o más variables de entrada y una variable de salida.

**¿Para qué se usa en ML?**
- 🏠 Predecir precios de propiedades según sus características
- ⚡ Estimar el consumo de energía de un edificio
- 📦 Proyectar las ventas del próximo mes
- 🩺 Modelar la dosis-respuesta en farmacología

> El modelo **aprende** los parámetros de esa línea durante el entrenamiento,
> ajustándolos hasta minimizar el error entre lo que predice y la realidad.
    """)

with col_chart:
    rng = np.random.RandomState(7)
    xd = np.linspace(1, 9, 25)
    yd = 2.2 * xd + 3.5 + rng.normal(0, 2.5, 25)
    lr0 = LinearRegression().fit(xd.reshape(-1, 1), yd)
    fig0 = go.Figure()
    fig0.add_trace(go.Scatter(
        x=xd, y=yd, mode="markers", name="Datos reales",
        marker=dict(color="#667eea", size=9, opacity=.85,
                    line=dict(color="white", width=1))))
    fig0.add_trace(go.Scatter(
        x=[1, 9], y=lr0.predict([[1], [9]]).tolist(),
        mode="lines", name="Línea aprendida",
        line=dict(color="#f472b6", width=3)))
    fig0.update_layout(
        height=270, margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="rgba(15,17,23,.9)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"),
        legend=dict(x=.01, y=.99, bgcolor="rgba(0,0,0,.3)"),
        xaxis=dict(title="X (feature)", gridcolor="#1e293b"),
        yaxis=dict(title="Y (target)", gridcolor="#1e293b"),
    )
    st.plotly_chart(fig0, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 2 — LA ECUACIÓN Y SUS FACTORES
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<div class='sec-title'>🧮 La Ecuación y sus Factores</div>", unsafe_allow_html=True)

st.markdown("""
La ecuación de la regresión lineal simple es:

$$\\hat{y} = \\beta_0 + \\beta_1 \\cdot x + \\varepsilon$$

En versión **múltiple** (varias features):

$$\\hat{y} = \\beta_0 + \\beta_1 x_1 + \\beta_2 x_2 + \\cdots + \\beta_n x_n + \\varepsilon$$

Cada símbolo cumple un papel distinto en el modelo. Aquí los tienes:
""")

FACTORS = [
    {
        "symbol": "ŷ  (y-hat)",
        "name": "Predicción / Target",
        "emoji": "🎯",
        "color": "#f87171",
        "desc": (
            "Es el **valor que el modelo genera** como respuesta. "
            "En ML se llama **target** o **label**. Ejemplo: el precio estimado de un apartamento."
        ),
        "ml": "`y_pred = model.predict(X)`",
    },
    {
        "symbol": "x",
        "name": "Variable de entrada / Feature",
        "emoji": "📥",
        "color": "#60a5fa",
        "desc": (
            "Es el **dato que le entregamos al modelo** para que haga su predicción. "
            "En ML se llama **feature**, **atributo** o **variable independiente**. "
            "Ejemplo: metros cuadrados, temperatura, antigüedad."
        ),
        "ml": "`X_train` — columnas del DataFrame de entrada",
    },
    {
        "symbol": "β₀  (beta cero)",
        "name": "Intercepto · Sesgo (Bias)",
        "emoji": "⚓",
        "color": "#fbbf24",
        "desc": (
            "Es el valor de ŷ **cuando todas las X valen 0**. Desplaza la línea "
            "hacia arriba o hacia abajo. En redes neuronales equivale al **bias** de una neurona."
        ),
        "ml": "`model.intercept_`  (scikit-learn)",
    },
    {
        "symbol": "β₁  (beta uno)",
        "name": "Pendiente · Coeficiente (Weight)",
        "emoji": "📐",
        "color": "#34d399",
        "desc": (
            "Define **cuánto cambia ŷ por cada unidad que sube x**. "
            "Es el 'peso' que el modelo asigna a esa feature. "
            "β₁ > 0 → relación positiva; β₁ < 0 → relación negativa; β₁ ≈ 0 → sin relación."
        ),
        "ml": "`model.coef_[0]`  (scikit-learn)",
    },
    {
        "symbol": "ε  (épsilon)",
        "name": "Error · Residual",
        "emoji": "📊",
        "color": "#c084fc",
        "desc": (
            "Es la **diferencia entre el valor real y el valor predicho** "
            "(ε = y − ŷ). Durante el entrenamiento, el algoritmo ajusta β₀ y β₁ "
            "para **minimizar la suma de estos errores** (criterio OLS / MSE)."
        ),
        "ml": "Se minimiza con `MSE` o `MAE` durante el entrenamiento",
    },
]

col_left, col_right = st.columns(2)
for i, f in enumerate(FACTORS):
    target_col = col_left if i % 2 == 0 else col_right
    with target_col:
        st.markdown(f"""
<div class='factor-card' style='background:{f["color"]}14; border-left:4px solid {f["color"]};'>
  <h4 style='margin:0; color:{f["color"]};'>{f["emoji"]} &nbsp;{f["symbol"]}</h4>
  <p style='margin:.25rem 0; font-weight:600; color:#e2e8f0;'>{f["name"]}</p>
  <p style='margin:.25rem 0; font-size:.9rem; color:#dde5f2;'>{f["desc"]}</p>
  <code style='font-size:.78rem; background:#1e293b; padding:2px 8px; border-radius:4px;
               color:{f["color"]};'>🖥 En ML: {f["ml"]}</code>
</div>
""", unsafe_allow_html=True)

# Gráfico de pendientes comparadas
st.markdown("#### Cómo afectan β₀ y β₁ a la recta")
pc1, pc2 = st.columns([1, 1.5])
with pc1:
    st.markdown("""
| Caso | β₁ | Efecto |
|---|---|---|
| Relación positiva | > 0 | La recta **sube** ↗ |
| Relación negativa | < 0 | La recta **baja** ↘ |
| Sin relación | ≈ 0 | Recta **horizontal** → |
| Intercepto alto | β₀ grande | Recta desplazada **arriba** |
| Intercepto bajo | β₀ pequeño | Recta desplazada **abajo** |
""")
with pc2:
    x_r = np.linspace(0, 8, 100)
    combos = [
        (2.0, 1.0, "#34d399", "β₁=2, β₀=1 · positiva"),
        (-1.5, 12.0, "#f87171", "β₁=-1.5, β₀=12 · negativa"),
        (0.0, 5.5, "#fbbf24", "β₁=0, β₀=5.5 · sin relación"),
        (1.2, 6.0, "#60a5fa", "β₁=1.2, β₀=6 · intercepto alto"),
    ]
    fig_eq = go.Figure()
    for sl, ic, col, lbl in combos:
        fig_eq.add_trace(go.Scatter(
            x=x_r, y=sl * x_r + ic, mode="lines",
            name=lbl, line=dict(color=col, width=2.5)))
    fig_eq.update_layout(
        height=300, margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="rgba(15,17,23,.9)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"),
        legend=dict(x=.01, y=.99, bgcolor="rgba(0,0,0,.4)", font=dict(size=11)),
        xaxis=dict(title="X", gridcolor="#1e293b"),
        yaxis=dict(title="Y", gridcolor="#1e293b"),
    )
    st.plotly_chart(fig_eq, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 3 — ZONA INTERACTIVA
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<div class='sec-title'>🎮 Zona Interactiva — Juega con los parámetros</div>",
            unsafe_allow_html=True)
st.markdown(
    "Mueve los controles y observa **en tiempo real** cómo el modelo aprende y qué pasa con los errores:",
    unsafe_allow_html=False,
)

# ── Controles ────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    pendiente = st.slider(
        "📐 Pendiente real (β₁)", -5.0, 5.0, 2.0, 0.1,
        help="Pendiente verdadera con la que se generan los datos.")
with c2:
    intercepto = st.slider(
        "⚓ Intercepto real (β₀)", -15.0, 15.0, 5.0, 0.5,
        help="Intercepto verdadero con el que se generan los datos.")
with c3:
    ruido = st.slider(
        "📊 Ruido (ε)", 0.0, 15.0, 4.0, 0.5,
        help="Dispersión de los datos alrededor de la línea ideal.")
with c4:
    n_pts = st.slider(
        "🔢 N° de puntos", 10, 300, 60, 10,
        help="Cantidad de observaciones del dataset.")

col_seed, col_info = st.columns([1, 3])
with col_seed:
    refresh = st.toggle("🔄 Nuevos datos aleatorios", value=False,
                        help="Genera una semilla diferente cada vez.")
with col_info:
    st.caption("ℹ️ El modelo de scikit-learn se entrena con los datos generados y aprende sus propios β₀ y β₁. "
               "Compara los valores aprendidos con los reales en las métricas de abajo.")

# ── Generar datos ─────────────────────────────────────────────────────────────
rng2 = np.random.RandomState(None if refresh else 99)
X_raw = rng2.uniform(0, 10, n_pts)
y_ideal = pendiente * X_raw + intercepto
y_data = y_ideal + rng2.normal(0, ruido, n_pts)

# ── Entrenar modelo ────────────────────────────────────────────────────────────
mdl = LinearRegression()
mdl.fit(X_raw.reshape(-1, 1), y_data)
y_pred_pts = mdl.predict(X_raw.reshape(-1, 1))
y_line_pts = mdl.predict(np.array([[0], [10]]))

# ── Métricas ──────────────────────────────────────────────────────────────────
r2 = r2_score(y_data, y_pred_pts)
mse = mean_squared_error(y_data, y_pred_pts)
rmse = math.sqrt(mse)
residuals = y_data - y_pred_pts

# ── Subplots ──────────────────────────────────────────────────────────────────
fig_main = make_subplots(
    rows=1, cols=2,
    subplot_titles=(
        "Datos reales · Recta aprendida · Línea ideal",
        "Distribución de residuales (ε = y − ŷ)",
    ),
    column_widths=[0.62, 0.38],
)

# Puntos
fig_main.add_trace(go.Scatter(
    x=X_raw, y=y_data, mode="markers", name="Datos reales",
    marker=dict(color="#667eea", size=8, opacity=.8,
                line=dict(color="white", width=.8))),
    row=1, col=1)

# Recta aprendida
fig_main.add_trace(go.Scatter(
    x=[0, 10], y=y_line_pts.tolist(), mode="lines",
    name="Recta aprendida (modelo)", line=dict(color="#f87171", width=3)),
    row=1, col=1)

# Línea ideal
fig_main.add_trace(go.Scatter(
    x=[0, 10],
    y=[pendiente * 0 + intercepto, pendiente * 10 + intercepto],
    mode="lines", name="Línea ideal (sin ruido)",
    line=dict(color="#34d399", width=2, dash="dash")),
    row=1, col=1)

# Residuales como segmentos verticales
for xi, yi_r, yi_p in zip(X_raw, y_data, y_pred_pts):
    fig_main.add_trace(go.Scatter(
        x=[xi, xi], y=[yi_r, yi_p], mode="lines",
        line=dict(color="#c084fc", width=1),
        showlegend=False), row=1, col=1)

# Histograma de residuales
fig_main.add_trace(go.Histogram(
    x=residuals, nbinsx=25, name="Distribución residuales",
    marker_color="#c084fc", opacity=.75),
    row=1, col=2)
fig_main.add_vline(x=0, line_dash="dash", line_color="#fbbf24",
                   annotation_text="ε = 0", annotation_position="top",
                   row=1, col=2)

fig_main.update_layout(
    height=430, margin=dict(l=15, r=15, t=45, b=15),
    plot_bgcolor="rgba(15,17,23,.9)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#cbd5e1"),
    legend=dict(x=.01, y=.99, bgcolor="rgba(0,0,0,.45)", font=dict(size=11)),
)
fig_main.update_xaxes(gridcolor="#1e293b", zeroline=False)
fig_main.update_yaxes(gridcolor="#1e293b", zeroline=False)

st.plotly_chart(fig_main, use_container_width=True)

# ── Panel de métricas ─────────────────────────────────────────────────────────
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("β₀ real", f"{intercepto:.1f}")
m2.metric("β₀ aprendido", f"{mdl.intercept_:.2f}",
          delta=f"{mdl.intercept_ - intercepto:+.2f}")
m3.metric("β₁ real", f"{pendiente:.1f}")
m4.metric("β₁ aprendido", f"{mdl.coef_[0]:.2f}",
          delta=f"{mdl.coef_[0] - pendiente:+.2f}")
m5.metric("R² Score", f"{r2:.3f}", help="1.0 = ajuste perfecto · 0 = sin poder predictivo")
m6.metric("RMSE", f"{rmse:.2f}", help="Error promedio en las mismas unidades de Y")

# ── Interpretación automática ─────────────────────────────────────────────────
st.markdown("##### 💬 Interpretación automática del modelo")
if r2 >= 0.90:
    calidad = "🟢 **Excelente** — el modelo explica el 90 %+ de la variabilidad"
elif r2 >= 0.70:
    calidad = "🟡 **Bueno** — hay variabilidad sin explicar; prueba reducir el ruido"
elif r2 >= 0.45:
    calidad = "🟠 **Regular** — el ruido supera la señal; modelo poco confiable"
else:
    calidad = "🔴 **Bajo** — el modelo no capta la relación; reduce el ruido o aumenta la pendiente"

if mdl.coef_[0] > 0.15:
    relacion = f"positiva 📈 — cuando X sube 1 unidad, Y sube **{mdl.coef_[0]:.2f}**"
elif mdl.coef_[0] < -0.15:
    relacion = f"negativa 📉 — cuando X sube 1 unidad, Y baja **{abs(mdl.coef_[0]):.2f}**"
else:
    relacion = "casi nula ➡️ — X no explica a Y en este dataset"

st.info(f"""
- **Calidad del ajuste (R²):** {calidad}
- **Relación entre X e Y:** {relacion}
- **Intercepto aprendido:** cuando X = 0 el modelo predice Y = **{mdl.intercept_:.2f}** (real: {intercepto:.1f})
- **Residuales:** la distribución ideal es simétrica alrededor de 0; si está sesgada, hay patrones sin capturar
""")

# ── Slider manual: explora un punto ──────────────────────────────────────────
st.markdown("##### 🔎 Predice un valor manualmente")
col_pred, col_res = st.columns([1, 2])
with col_pred:
    x_manual = st.slider("Elige un valor de X", 0.0, 10.0, 5.0, 0.1)
    y_manual = mdl.predict([[x_manual]])[0]
    y_ideal_manual = pendiente * x_manual + intercepto
    st.markdown(f"""
<div style='background:#1e293b; border-radius:8px; padding:.8rem 1rem; margin-top:.5rem;'>
  <p style='margin:0; color:#b8c5d8; font-size:.85rem;'>Para X = <b style="color:#60a5fa">{x_manual:.1f}</b></p>
  <p style='margin:.2rem 0; font-size:1.1rem; color:#f1f5f9;'>🎯 Predicción del modelo: <b style="color:#f87171">{y_manual:.2f}</b></p>
  <p style='margin:.2rem 0; font-size:.9rem; color:#c4cfe0;'>Línea ideal: {y_ideal_manual:.2f}</p>
  <p style='margin:.2rem 0; font-size:.9rem; color:#d0a8f8;'>Diferencia: {y_manual - y_ideal_manual:+.2f}</p>
</div>
""", unsafe_allow_html=True)

with col_res:
    fig_point = go.Figure()
    fig_point.add_trace(go.Scatter(
        x=X_raw, y=y_data, mode="markers", name="Datos",
        marker=dict(color="#667eea", size=7, opacity=.6)))
    fig_point.add_trace(go.Scatter(
        x=[0, 10], y=y_line_pts.tolist(), mode="lines",
        name="Recta aprendida", line=dict(color="#f87171", width=2.5)))
    fig_point.add_trace(go.Scatter(
        x=[x_manual], y=[y_manual], mode="markers", name="Tu predicción",
        marker=dict(color="#fbbf24", size=16, symbol="star",
                    line=dict(color="white", width=2))))
    fig_point.update_layout(
        height=240, margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="rgba(15,17,23,.9)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"),
        legend=dict(x=.01, y=.99, bgcolor="rgba(0,0,0,.4)"),
        xaxis=dict(gridcolor="#1e293b"),
        yaxis=dict(gridcolor="#1e293b"),
    )
    st.plotly_chart(fig_point, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# TAREA 2 — CLASIFICACIÓN CON KNN (Telco Customer Churn)
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div style='text-align:center; margin-bottom:.3rem;'>
  <span style='background:linear-gradient(90deg,#38bdf8,#818cf8);
               color:transparent; -webkit-background-clip:text;
               font-size:1rem; font-weight:700; letter-spacing:.12em;
               text-transform:uppercase;'>
    TAREA 2
  </span>
</div>
<h1 style='text-align:center;
           background: linear-gradient(90deg,#38bdf8,#818cf8,#c084fc);
           -webkit-background-clip:text; -webkit-text-fill-color:transparent;
           font-size:2.4rem; margin-bottom:.2rem;'>
    🔵 Clasificación con KNN — Telco Customer Churn
</h1>
<p style='text-align:center; color:#c4cfe0; font-size:1rem; margin-bottom:1.5rem;'>
    Análisis exploratorio · Preparación de datos · K-Nearest Neighbors
</p>
""", unsafe_allow_html=True)

# ── Carga de datos ────────────────────────────────────────────────────────────
CSV_PATH = "archive/WA_Fn-UseC_-Telco-Customer-Churn.csv"

@st.cache_data
def load_telco():
    df = pd.read_csv(CSV_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

df_telco = load_telco()

# ─────────────────────────────────────────────────────────────────────────────
# PASO 1 — Resumen del dataset
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='sec-title'>📂 Paso 1 · Carga y Resumen del Dataset</div>",
            unsafe_allow_html=True)
st.markdown("""
El conjunto de datos **Telco Customer Churn** contiene información sobre
7 043 clientes de una empresa de telecomunicaciones. La variable objetivo es
**Churn** (abandono del servicio). A continuación se presenta un resumen
de las características numéricas del dataset.
""")

c_shape, c_null = st.columns(2)
with c_shape:
    st.metric("Registros", df_telco.shape[0])
    st.metric("Características", df_telco.shape[1] - 1)
with c_null:
    st.metric("Valores nulos (post-limpieza)", int(df_telco.isnull().sum().sum()))
    st.metric("Tasa de Churn",
              f"{(df_telco['Churn'] == 'Yes').mean()*100:.1f}%")

st.dataframe(
    df_telco.describe(include=[np.number]).T.style
    .background_gradient(cmap="Blues", subset=["mean", "std"])
    .format(precision=2),
    use_container_width=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# PASO 2 — Análisis Exploratorio
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<div class='sec-title'>🔍 Paso 2 · Análisis Exploratorio de Datos</div>",
            unsafe_allow_html=True)

tab_dist, tab_cat, tab_corr, tab_hist = st.tabs([
    "Distribución de Churn",
    "Variables Categóricas",
    "Correlación Numérica",
    "Histograma de Cargos",
])

with tab_dist:
    st.markdown("""
La distribución de la variable objetivo **Churn** indica un desbalance de clases:
aproximadamente el 73 % de los clientes no abandonan el servicio, mientras que el
27 % sí lo hace. Este desbalance es relevante para el entrenamiento del modelo.
    """)
    churn_counts = df_telco["Churn"].value_counts()
    fig_churn = go.Figure(go.Bar(
        x=churn_counts.index.tolist(),
        y=churn_counts.values.tolist(),
        marker_color=["#38bdf8", "#f87171"],
        text=churn_counts.values.tolist(),
        textposition="outside",
    ))
    fig_churn.update_layout(
        height=340, margin=dict(l=20, r=20, t=30, b=20),
        plot_bgcolor="rgba(15,17,23,.9)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"), title="Distribución de la Variable Objetivo — Churn",
        xaxis=dict(title="Churn", gridcolor="#1e293b"),
        yaxis=dict(title="Cantidad de clientes", gridcolor="#1e293b"),
    )
    st.plotly_chart(fig_churn, use_container_width=True)

with tab_cat:
    st.markdown("""
El análisis de las variables categóricas más relevantes permite identificar
patrones de abandono según contrato, método de pago y tipo de acceso a internet.
Los contratos de mes a mes presentan la mayor tasa de Churn.
    """)
    cat_var = st.selectbox(
        "Seleccionar variable categórica",
        ["Contract", "InternetService", "PaymentMethod", "gender", "MultipleLines"],
        key="cat_sel",
    )
    cat_grp = df_telco.groupby([cat_var, "Churn"]).size().reset_index(name="count")
    fig_cat = go.Figure()
    for churn_val, color in [("No", "#38bdf8"), ("Yes", "#f87171")]:
        sub = cat_grp[cat_grp["Churn"] == churn_val]
        fig_cat.add_trace(go.Bar(
            x=sub[cat_var].tolist(), y=sub["count"].tolist(),
            name=f"Churn = {churn_val}", marker_color=color,
        ))
    fig_cat.update_layout(
        barmode="group", height=350,
        margin=dict(l=20, r=20, t=30, b=20),
        plot_bgcolor="rgba(15,17,23,.9)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"),
        xaxis=dict(title=cat_var, gridcolor="#1e293b"),
        yaxis=dict(title="Clientes", gridcolor="#1e293b"),
        legend=dict(bgcolor="rgba(0,0,0,.4)"),
    )
    st.plotly_chart(fig_cat, use_container_width=True)

with tab_corr:
    st.markdown("""
La matriz de correlación revela la relación lineal entre las variables numéricas
del dataset. **tenure** y **TotalCharges** presentan una alta correlación positiva
(≈ 0.83), lo cual indica multicolinealidad potencial.
    """)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    corr_mat = df_telco[num_cols].corr()
    fig_corr = go.Figure(go.Heatmap(
        z=corr_mat.values.tolist(),
        x=num_cols, y=num_cols,
        colorscale="RdBu", zmid=0,
        text=[[f"{v:.2f}" for v in row] for row in corr_mat.values.tolist()],
        texttemplate="%{text}",
    ))
    fig_corr.update_layout(
        height=340, margin=dict(l=20, r=20, t=30, b=20),
        plot_bgcolor="rgba(15,17,23,.9)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"), title="Matriz de Correlación — Variables Numéricas",
    )
    st.plotly_chart(fig_corr, use_container_width=True)

with tab_hist:
    st.markdown("""
El histograma de la variable **MonthlyCharges** muestra una distribución bimodal:
un grupo de clientes con cargos bajos (≈ 20 USD) y otro con cargos altos (≈ 80 USD).
Esta estructura sugiere la existencia de segmentos diferenciados de consumo.
    """)
    fig_hist = go.Figure(go.Histogram(
        x=df_telco["MonthlyCharges"].tolist(),
        nbinsx=40, marker_color="#818cf8", opacity=.8,
    ))
    fig_hist.update_layout(
        height=320, margin=dict(l=20, r=20, t=30, b=20),
        plot_bgcolor="rgba(15,17,23,.9)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"), title="Distribución de Cargos Mensuales (MonthlyCharges)",
        xaxis=dict(title="USD / mes", gridcolor="#1e293b"),
        yaxis=dict(title="Frecuencia", gridcolor="#1e293b"),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PASO 3 — Preparación de Datos
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<div class='sec-title'>⚙️ Paso 3 · Preparación de Datos</div>",
            unsafe_allow_html=True)
st.markdown("""
**Normalización con StandardScaler:** se estandarizan las variables numéricas
(media = 0, desviación estándar = 1). Esta elección es obligatoria para KNN,
ya que el algoritmo mide distancias euclidianas; sin escalar, variables con rangos
amplios dominarían la métrica y sesgarían las predicciones.

Las variables categóricas se codifican con **Label Encoding** antes del escalado.
El dataset se divide en **80 % entrenamiento / 20 % prueba**.
""")

@st.cache_data
def prepare_telco(df):
    df2 = df.drop(columns=["customerID"]).copy()
    le = LabelEncoder()
    for col in df2.select_dtypes(include="object").columns:
        df2[col] = le.fit_transform(df2[col])
    X = df2.drop(columns=["Churn"])
    y = df2["Churn"]
    sc = StandardScaler()
    X_sc = sc.fit_transform(X)
    return train_test_split(X_sc, y, test_size=0.2, random_state=42, stratify=y)

X_tr, X_te, y_tr, y_te = prepare_telco(df_telco)

prep_c1, prep_c2 = st.columns(2)
prep_c1.metric("Muestras de entrenamiento", len(X_tr))
prep_c2.metric("Muestras de prueba", len(X_te))

# ─────────────────────────────────────────────────────────────────────────────
# PASO 4 — KNN Interactivo
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<div class='sec-title'>🤖 Paso 4 · Implementación de KNN</div>",
            unsafe_allow_html=True)
st.markdown("""
El clasificador **K-Nearest Neighbors (KNN)** predice la clase de un nuevo punto
basándose en las *k* observaciones de entrenamiento más cercanas (distancia euclidiana).
A menor *k*, mayor varianza; a mayor *k*, mayor sesgo.
Selecciona el valor de *k* y observa cómo cambia la precisión del modelo.
""")

k_val = st.slider("Número de vecinos (k)", 1, 25, 7, 1,
                  help="Controla la complejidad del clasificador KNN.")

@st.cache_data
def run_knn(k, _X_tr, _X_te, _y_tr, _y_te):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(_X_tr, _y_tr)
    preds = knn.predict(_X_te)
    acc = accuracy_score(_y_te, preds)
    report = classification_report(_y_te, preds, output_dict=True)
    cm = confusion_matrix(_y_te, preds)
    return acc, report, cm, preds

acc_knn, report_knn, cm_knn, preds_knn = run_knn(k_val, X_tr, X_te, y_tr, y_te)

knn_c1, knn_c2 = st.columns([1, 1.4])

with knn_c1:
    st.metric("Precisión del modelo (k=" + str(k_val) + ")", f"{acc_knn*100:.2f}%")
    st.markdown("**Reporte de clasificación:**")
    report_df = pd.DataFrame(report_knn).T.iloc[:2].round(3)
    report_df.index = ["Churn = 0 (No)", "Churn = 1 (Sí)"]
    st.dataframe(report_df[["precision", "recall", "f1-score", "support"]],
                 use_container_width=True)
    st.markdown("""
**Interpretación:** La precisión global refleja la proporción de predicciones
correctas sobre el total de clientes del conjunto de prueba.
El *recall* para Churn = 1 indica la capacidad del modelo de detectar abandonos reales.
    """)

with knn_c2:
    # Matriz de confusión con Plotly
    cm_labels = ["No Churn (0)", "Churn (1)"]
    fig_cm = go.Figure(go.Heatmap(
        z=cm_knn.tolist(), x=cm_labels, y=cm_labels,
        colorscale="Blues",
        text=[[str(v) for v in row] for row in cm_knn.tolist()],
        texttemplate="<b>%{text}</b>",
        textfont=dict(size=18),
    ))
    fig_cm.update_layout(
        height=300, margin=dict(l=10, r=10, t=40, b=10),
        title=f"Matriz de Confusión — KNN (k={k_val})",
        plot_bgcolor="rgba(15,17,23,.9)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"),
        xaxis=dict(title="Predicción"),
        yaxis=dict(title="Valor real"),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

# Curva k vs accuracy
st.markdown("#### Precisión vs Número de Vecinos (k = 1 … 25)")
st.markdown("""
La curva siguiente permite identificar el valor óptimo de *k*. En general,
el modelo alcanza su mejor equilibrio sesgo-varianza entre k = 5 y k = 15
para este conjunto de datos.
""")

@st.cache_data
def knn_curve(_X_tr, _X_te, _y_tr, _y_te):
    ks = list(range(1, 26))
    accs = [accuracy_score(_y_te, KNeighborsClassifier(n_neighbors=k).fit(_X_tr, _y_tr).predict(_X_te))
            for k in ks]
    return ks, accs

ks_range, accs_range = knn_curve(X_tr, X_te, y_tr, y_te)
best_k = ks_range[int(np.argmax(accs_range))]

fig_kc = go.Figure()
fig_kc.add_trace(go.Scatter(
    x=ks_range, y=[a * 100 for a in accs_range], mode="lines+markers",
    line=dict(color="#38bdf8", width=2.5),
    marker=dict(size=7, color=["#f87171" if k == k_val else "#38bdf8" for k in ks_range]),
    name="Precisión (%)",
))
fig_kc.add_vline(x=best_k, line_dash="dash", line_color="#34d399",
                 annotation_text=f"Mejor k={best_k}", annotation_position="top right")
fig_kc.update_layout(
    height=310, margin=dict(l=20, r=20, t=20, b=20),
    plot_bgcolor="rgba(15,17,23,.9)", paper_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#cbd5e1"),
    xaxis=dict(title="Número de vecinos (k)", gridcolor="#1e293b", dtick=2),
    yaxis=dict(title="Precisión (%)", gridcolor="#1e293b"),
    legend=dict(bgcolor="rgba(0,0,0,.4)"),
)
st.plotly_chart(fig_kc, use_container_width=True)
st.info(f"El valor óptimo de *k* encontrado es **k = {best_k}**, con una precisión de **{max(accs_range)*100:.2f}%** sobre el conjunto de prueba.")

# ═════════════════════════════════════════════════════════════════════════════
# TAREA 4 — CLASIFICADOR MNIST (Desde cero + scikit-learn)
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div style='text-align:center; margin-bottom:.3rem;'>
  <span style='background:linear-gradient(90deg,#fb923c,#f472b6);
               color:transparent; -webkit-background-clip:text;
               font-size:1rem; font-weight:700; letter-spacing:.12em;
               text-transform:uppercase;'>
    TAREA 4
  </span>
</div>
<h1 style='text-align:center;
           background: linear-gradient(90deg,#fb923c,#f472b6,#a78bfa);
           -webkit-background-clip:text; -webkit-text-fill-color:transparent;
           font-size:2.4rem; margin-bottom:.2rem;'>
    🧠 Clasificador MNIST — Desde Cero vs. scikit-learn
</h1>
<p style='text-align:center; color:#c4cfe0; font-size:1rem; margin-bottom:1.5rem;'>
    Red neuronal implementada manualmente · Comparación con MLPClassifier
</p>
""", unsafe_allow_html=True)

st.markdown("""
El conjunto de datos **MNIST** contiene 70 000 imágenes en escala de grises de
dígitos escritos a mano (28 × 28 píxeles). La tarea consiste en clasificar
correctamente cada imagen en uno de los 10 dígitos posibles (0–9).

Se presentan dos enfoques:
1. **Red neuronal implementada desde cero** con NumPy (una capa oculta, activación sigmoide,
   gradiente descendente con backpropagation).
2. **MLPClassifier de scikit-learn** como referencia de rendimiento.
""")

# ── Carga MNIST ───────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Cargando MNIST …")
def load_mnist_data():
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X_m = mnist.data.astype(np.float32) / 255.0
    y_m = mnist.target.astype(int)
    return X_m, y_m

with st.spinner("Cargando dataset MNIST (primera vez puede tardar unos segundos) …"):
    X_mnist, y_mnist = load_mnist_data()

# Subconjunto para demo rápida
N_TRAIN, N_TEST = 5000, 1000
X_mtr, X_mte, y_mtr, y_mte = train_test_split(
    X_mnist, y_mnist, train_size=N_TRAIN, test_size=N_TEST,
    random_state=42, stratify=y_mnist,
)

# ─────────────────────────────────────────────────────────────────────────────
# Visualización de muestras (máx 4 imágenes)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='sec-title'>🖼️ Muestras del Dataset MNIST</div>",
            unsafe_allow_html=True)
st.markdown("""
A continuación se presentan cuatro ejemplos representativos del conjunto de datos MNIST.
Cada imagen corresponde a un dígito diferente; el modelo debe aprender a distinguir
los patrones visuales de los 10 clases.
""")

sample_indices = [np.where(y_mnist == d)[0][0] for d in [0, 3, 5, 8]]
fig_samples, axes_s = plt.subplots(1, 4, figsize=(9, 2.5))
fig_samples.patch.set_facecolor("#0f1117")
for ax, idx in zip(axes_s, sample_indices):
    ax.imshow(X_mnist[idx].reshape(28, 28), cmap="gray")
    ax.set_title(f"Dígito: {y_mnist[idx]}", color="#e2e8f0", fontsize=11)
    ax.axis("off")
    ax.set_facecolor("#0f1117")
plt.tight_layout()
st.pyplot(fig_samples)
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Implementación desde cero
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<div class='sec-title'>🔧 Implementación Desde Cero (NumPy)</div>",
            unsafe_allow_html=True)
st.markdown("""
La red neuronal implementada manualmente consta de:
- **Capa de entrada:** 784 neuronas (un píxel por neurona)
- **Capa oculta:** neuronas con activación **sigmoide** — configurable
- **Capa de salida:** 10 neuronas con activación **softmax** (una por dígito)
- **Optimización:** Gradiente descendente con backpropagation
- **Función de pérdida:** Entropía cruzada categórica

Los parámetros (pesos y sesgos) se inicializan con distribución normal escalada
(inicialización de Xavier) para evitar problemas de gradientes explosivos o nulos.
""")

sc1, sc2, sc3 = st.columns(3)
with sc1:
    hidden_scratch = st.slider("Neuronas capa oculta", 16, 128, 64, 16, key="hs")
with sc2:
    epochs_scratch = st.slider("Épocas de entrenamiento", 5, 50, 20, 5, key="es")
with sc3:
    lr_scratch = st.select_slider(
        "Tasa de aprendizaje (α)",
        options=[0.001, 0.005, 0.01, 0.05, 0.1], value=0.01, key="ls")

# ── Red neuronal manual ───────────────────────────────────────────────────────
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

def sigmoid_deriv(a):
    return a * (1.0 - a)

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def one_hot(y, n_classes=10):
    oh = np.zeros((len(y), n_classes))
    oh[np.arange(len(y)), y] = 1
    return oh

@st.cache_data
def train_from_scratch(X_tr, y_tr, X_te, y_te, hidden, lr, epochs, batch=256):
    rng = np.random.default_rng(42)
    n_in, n_h, n_out = X_tr.shape[1], hidden, 10
    W1 = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_h))
    b1 = np.zeros((1, n_h))
    W2 = rng.normal(0, np.sqrt(2.0 / n_h), (n_h, n_out))
    b2 = np.zeros((1, n_out))
    loss_hist, acc_hist = [], []
    y_oh = one_hot(y_tr)

    for ep in range(epochs):
        idx = rng.permutation(len(X_tr))
        X_sh, y_sh = X_tr[idx], y_oh[idx]
        for i in range(0, len(X_sh), batch):
            Xb = X_sh[i:i + batch]
            yb = y_sh[i:i + batch]
            # Forward
            Z1 = Xb @ W1 + b1; A1 = sigmoid(Z1)
            Z2 = A1 @ W2 + b2; A2 = softmax(Z2)
            # Backward
            dZ2 = (A2 - yb) / len(Xb)
            dW2 = A1.T @ dZ2;  db2 = dZ2.sum(axis=0, keepdims=True)
            dA1 = dZ2 @ W2.T
            dZ1 = dA1 * sigmoid_deriv(A1)
            dW1 = Xb.T @ dZ1;  db1 = dZ1.sum(axis=0, keepdims=True)
            W1 -= lr * dW1; b1 -= lr * db1
            W2 -= lr * dW2; b2 -= lr * db2
        # Eval
        Z1t = X_te @ W1 + b1; A1t = sigmoid(Z1t)
        Z2t = A1t @ W2 + b2; A2t = softmax(Z2t)
        preds_t = A2t.argmax(axis=1)
        acc_t = (preds_t == y_te).mean()
        # Loss on training (last batch for speed)
        Z1s = X_sh @ W1 + b1; A1s = sigmoid(Z1s)
        Z2s = A1s @ W2 + b2; A2s = softmax(Z2s)
        loss = -np.mean(np.sum(y_oh * np.log(A2s + 1e-12), axis=1))
        loss_hist.append(float(loss))
        acc_hist.append(float(acc_t))

    # Final predictions
    Z1f = X_te @ W1 + b1; A1f = sigmoid(Z1f)
    Z2f = A1f @ W2 + b2
    preds_f = softmax(Z2f).argmax(axis=1)
    final_acc = (preds_f == y_te).mean()
    return loss_hist, acc_hist, final_acc, preds_f

with st.spinner("Entrenando red neuronal desde cero …"):
    loss_h, acc_h, final_acc_scratch, preds_scratch = train_from_scratch(
        X_mtr, y_mtr, X_mte, y_mte, hidden_scratch, lr_scratch, epochs_scratch
    )

# Gráficos de entrenamiento
fig_train = make_subplots(rows=1, cols=2,
                           subplot_titles=("Pérdida por época (Entropía cruzada)",
                                           "Precisión en prueba por época"))
fig_train.add_trace(go.Scatter(
    y=loss_h, mode="lines+markers", name="Pérdida",
    line=dict(color="#fb923c", width=2.5)), row=1, col=1)
fig_train.add_trace(go.Scatter(
    y=[a * 100 for a in acc_h], mode="lines+markers", name="Precisión (%)",
    line=dict(color="#a78bfa", width=2.5)), row=1, col=2)
fig_train.update_layout(
    height=310, margin=dict(l=15, r=15, t=45, b=15),
    plot_bgcolor="rgba(15,17,23,.9)", paper_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#cbd5e1"),
    legend=dict(bgcolor="rgba(0,0,0,.4)"),
)
fig_train.update_xaxes(gridcolor="#1e293b", title_text="Época")
fig_train.update_yaxes(gridcolor="#1e293b")
st.plotly_chart(fig_train, use_container_width=True)

st.metric("Precisión final (red desde cero)", f"{final_acc_scratch*100:.2f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Implementación con scikit-learn
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<div class='sec-title'>📦 Implementación con scikit-learn (MLPClassifier)</div>",
            unsafe_allow_html=True)
st.markdown("""
**MLPClassifier** de scikit-learn implementa una red neuronal de múltiples capas
con optimización Adam y regularización L2 integrada. Utiliza la misma arquitectura
de referencia para facilitar la comparación de resultados.
""")

@st.cache_data
def train_sklearn_mlp(X_tr, y_tr, X_te, y_te, hidden):
    mlp = MLPClassifier(
        hidden_layer_sizes=(hidden,),
        activation="logistic",
        solver="adam",
        max_iter=30,
        random_state=42,
        early_stopping=True,
        n_iter_no_change=5,
    )
    mlp.fit(X_tr, y_tr)
    preds = mlp.predict(X_te)
    acc = acc_score(y_te, preds)
    return acc, preds, mlp.loss_curve_ if hasattr(mlp, "loss_curve_") else []

acc_skl, preds_skl, loss_skl = train_sklearn_mlp(
    X_mtr, y_mtr, X_mte, y_mte, hidden_scratch)

st.metric("Precisión final (MLPClassifier sklearn)", f"{acc_skl*100:.2f}%")

if loss_skl:
    fig_skl = go.Figure(go.Scatter(
        y=loss_skl, mode="lines", name="Pérdida (sklearn)",
        line=dict(color="#f472b6", width=2.5)))
    fig_skl.update_layout(
        height=280, margin=dict(l=15, r=15, t=15, b=15),
        plot_bgcolor="rgba(15,17,23,.9)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"),
        xaxis=dict(title="Iteración", gridcolor="#1e293b"),
        yaxis=dict(title="Pérdida", gridcolor="#1e293b"),
    )
    st.plotly_chart(fig_skl, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# Comparación y visualización de predicciones
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<div class='sec-title'>📊 Comparación de Modelos y Predicciones</div>",
            unsafe_allow_html=True)

comp_c1, comp_c2 = st.columns(2)
with comp_c1:
    st.markdown("""
| Modelo | Precisión |
|---|---|
| Red desde cero (NumPy) | **{:.2f}%** |
| MLPClassifier (sklearn) | **{:.2f}%** |
""".format(final_acc_scratch * 100, acc_skl * 100))
    st.markdown("""
**Análisis comparativo:**
La implementación manual con gradiente descendente estocástico sirve como base
conceptual para comprender el funcionamiento interno de una red neuronal.
MLPClassifier logra mayor precisión gracias al optimizador Adam y la regularización
incorporada, lo que acelera la convergencia y reduce el sobreajuste.
    """)

with comp_c2:
    # Visualizar 4 predicciones del modelo desde cero
    fig_preds, axes_p = plt.subplots(1, 4, figsize=(9, 2.5))
    fig_preds.patch.set_facecolor("#0f1117")
    wrong_idx = np.where(preds_scratch != y_mte)[0]
    correct_idx = np.where(preds_scratch == y_mte)[0]
    show_idx = list(correct_idx[:2]) + list(wrong_idx[:2])
    for ax, idx in zip(axes_p, show_idx):
        ax.imshow(X_mte[idx].reshape(28, 28), cmap="gray")
        real, pred = y_mte[idx], preds_scratch[idx]
        color = "#34d399" if real == pred else "#f87171"
        ax.set_title(f"Real:{real}  Pred:{pred}", color=color, fontsize=9)
        ax.axis("off")
        ax.set_facecolor("#0f1117")
    plt.tight_layout()
    st.pyplot(fig_preds)
    plt.close()
    st.caption("Verde = predicción correcta · Rojo = predicción incorrecta")



