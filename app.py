import streamlit as st
import numpy as np
import math
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Guía de Regresión Lineal",
    page_icon="📈",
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
               background: linear-gradient(90deg,#667eea,#a78bfa);
               -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
        📈 Guía de Regresión Lineal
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

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style='text-align:center; color:#8896a8; font-size:.82rem;'>
    📈 Guía Interactiva de Regresión Lineal · Streamlit + scikit-learn + Plotly
</p>
""", unsafe_allow_html=True)
