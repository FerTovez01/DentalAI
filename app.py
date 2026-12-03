
import streamlit as st
from PIL import Image
from pathlib import Path
import pandas as pd
import cv2
import io
import hashlib

st.set_page_config(
    page_title="DentalAI | Imaging Studio",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent
MODELO = BASE / "models" / "best.pt"

CLASES = {
    0: "Caries dental",
    1: "Endodoncia existente",
    2: "Tercer molar impactado",
    3: "Diente ausente",
    4: "Raíz retenida"
}

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">

<style>

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F4F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #10263B;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

[data-testid="stSidebar"] button {
    background: transparent;
    border: 1px solid #334155;
    color: white;
    text-align: left;
    border-radius: 9px;
    min-height: 46px;
}

[data-testid="stSidebar"] button:hover {
    background: #1D4053;
    border-color: #2DD4BF;
}

.brand {
    font-size: 29px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: white;
}

.brand span {
    color: #2DD4BF;
}

.brand-sub {
    color: #94A3B8;
    font-size: 11px;
    letter-spacing: 2px;
    margin-bottom: 35px;
}

.menu-label {
    font-size: 10px;
    letter-spacing: 2px;
    color: #94A3B8;
    margin: 18px 0;
}

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 0;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 28px;
    font-size: 12px;
    color: #64748B;
}

.hero {
    background: linear-gradient(110deg, #10263B, #145D65);
    border-radius: 18px;
    padding: 35px;
    margin-bottom: 25px;
    color: white;
}

.hero h1 {
    color: white;
    font-size: 35px;
    font-weight: 800;
    letter-spacing: -1px;
    margin: 8px 0;
}

.hero p {
    color: #CBD5E1;
    font-size: 14px;
    max-width: 650px;
}

.eyebrow {
    color: #5EEAD4;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 600;
}

.stat {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 23px;
    min-height: 135px;
    box-shadow: 0 3px 10px #10263B06;
}

.stat-label {
    font-size: 12px;
    color: #64748B;
    font-weight: 600;
}

.stat-value {
    font-size: 32px;
    font-weight: 800;
    color: #10263B;
    margin-top: 10px;
}

.stat-note {
    font-size: 11px;
    color: #0D9488;
    margin-top: 5px;
}

.section-title {
    font-size: 20px;
    font-weight: 700;
    color: #10263B;
    margin: 20px 0 10px;
}

.feature {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
}

.feature h4 {
    margin: 0 0 6px;
    font-size: 15px;
    color: #10263B;
}

.feature p {
    color: #64748B;
    font-size: 13px;
    margin: 0;
}

.viewer {
    background: #0B1725;
    border-radius: 14px;
    padding: 55px 20px;
    text-align: center;
    color: #94A3B8;
    min-height: 240px;
}

.viewer h3 {
    color: #E2E8F0;
}

.stButton > button[kind="primary"] {
    background: #0D9488;
    border: none;
    color: white;
    border-radius: 9px;
    min-height: 45px;
    font-weight: 600;
}

[data-testid="stFileUploaderDropzone"] {
    background: white;
    border: 2px dashed #CBD5E1;
    border-radius: 12px;
}

.footer {
    border-top: 1px solid #E2E8F0;
    padding-top: 20px;
    margin-top: 35px;
    color: #64748B;
    font-size: 11px;
}

</style>
""", unsafe_allow_html=True)


# Funciones reutilizables

def tarjeta(titulo, valor, nota):
    st.markdown(f"""
    <div class="stat">
        <div class="stat-label">{titulo}</div>
        <div class="stat-value">{valor}</div>
        <div class="stat-note">{nota}</div>
    </div>
    """, unsafe_allow_html=True)


def caracteristica(titulo, descripcion):
    st.markdown(f"""
    <div class="feature">
        <h4>{titulo}</h4>
        <p>{descripcion}</p>
    </div>
    """, unsafe_allow_html=True)


@st.cache_resource
def cargar_modelo():
    from ultralytics import YOLO
    return YOLO(str(MODELO))


if "pagina" not in st.session_state:
    st.session_state.pagina = "Dashboard"


def navegar(pagina):
    st.session_state.pagina = pagina


# Barra lateral

with st.sidebar:

    st.markdown("""
    <div class="brand">Dental<span>AI</span></div>
    <div class="brand-sub">IMAGING STUDIO</div>
    <div class="menu-label">WORKSPACE</div>
    """, unsafe_allow_html=True)

    opciones = [
        ("Dashboard", "space_dashboard"),
        ("Análisis radiográfico", "document_scanner"),
        ("Rendimiento", "monitoring"),
        ("Dataset", "database"),
        ("Proyecto", "info")
    ]

    for nombre, icono in opciones:
        st.button(
            nombre,
            icon=f":material/{icono}:",
            use_container_width=True,
            key=f"nav_{nombre}",
            on_click=navegar,
            args=(nombre,)
        )

    st.divider()

    st.markdown("**MOTOR DE DETECCIÓN**")

    if MODELO.exists():
        st.markdown("""
<div style="
    background: #064E3B;
    color: #6EE7B7;
    border: 1px solid #10B981;
    padding: 14px;
    border-radius: 10px;
    font-weight: 600;
    text-align: center;
">
    ● YOLO11m disponible
</div>
""", unsafe_allow_html=True)
    else:
        st.info("Modelo pendiente de integración")

    st.caption("Arquitectura YOLO11m")
    st.caption("DentalAI Studio · v1.0")


pagina = st.session_state.pagina

st.markdown("""
<div class="topbar">
    <span>DENTALAI / WORKSPACE</span>
    <span>RESEARCH EDITION · 2026</span>
</div>
""", unsafe_allow_html=True)


# DASHBOARD

if pagina == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">
            COMPUTER VISION · DEEP LEARNING
        </div>
        <h1>Inteligencia artificial odontológica</h1>
        <p>
            Plataforma experimental para la localización
            automatizada de hallazgos en radiografías
            panorámicas mediante redes neuronales profundas.
        </p>
    </div>
    """, unsafe_allow_html=True)

    a, b, c, d = st.columns(4)

    with a:
        tarjeta("RADIOGRAFÍAS", "1,295", "Dataset PanoraDent")

    with b:
        tarjeta("CATEGORÍAS", "05", "Clases seleccionadas")

    with c:
        tarjeta("ANOTACIONES", "7,792", "Cajas delimitadoras")

    with d:
        tarjeta("ARQUITECTURA", "YOLO11m", "Transfer Learning")

    izquierda, derecha = st.columns([1.6, 1])

    with izquierda:

        st.markdown(
            '<div class="section-title">Workspace</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="viewer">
            <h3>Visor radiográfico</h3>
            <p>Selecciona una radiografía panorámica</p>
            <p>JPG · JPEG · PNG</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Iniciar análisis",
            icon=":material/arrow_forward:",
            type="primary",
            use_container_width=True,
            on_click=navegar,
            args=("Análisis radiográfico",)
        )

    with derecha:

        st.markdown(
            '<div class="section-title">Capacidades del modelo</div>',
            unsafe_allow_html=True
        )

        for nombre in CLASES.values():
            caracteristica(nombre, "Detección de objetos")

    st.subheader("Flujo de procesamiento")

    a, b, c, d = st.columns(4)

    with a:
        caracteristica("01 · Carga", "Radiografía panorámica")

    with b:
        caracteristica("02 · Procesamiento", "Preparación de imagen")

    with c:
        caracteristica("03 · Inferencia", "Red neuronal YOLO11m")

    with d:
        caracteristica("04 · Resultados", "Detecciones y confianza")


# ANÁLISIS RADIOGRÁFICO

elif pagina == "Análisis radiográfico":

    st.title("Análisis radiográfico")

    st.caption(
        "Utiliza exclusivamente imágenes desidentificadas "
        "y autorizadas para investigación académica."
    )

    archivo = st.file_uploader(
        "Importar radiografía panorámica",
        type=["jpg", "jpeg", "png"]
    )

    confianza = st.slider(
        "Umbral de confianza del detector",
        0.10, 0.90, 0.25, 0.05
    )

    if archivo is None:

        st.markdown("""
        <div class="viewer">
            <h3>No hay una imagen seleccionada</h3>
            <p>Importa una radiografía para comenzar.</p>
        </div>
        """, unsafe_allow_html=True)

    else:

        contenido = archivo.getvalue()
        identificador = hashlib.sha256(contenido).hexdigest()

        try:
            imagen = Image.open(
                io.BytesIO(contenido)
            ).convert("RGB")
        except Exception:
            st.error("No se pudo abrir la imagen.")
            st.stop()

        a, b = st.columns(2)

        with a:
            st.subheader("Imagen original")
            st.image(imagen, use_container_width=True)

        with b:
            st.subheader("Imagen procesada")

            if not MODELO.exists():

                st.markdown("""
                <div class="viewer">
                    <h3>Motor no disponible</h3>
                    <p>El modelo entrenado todavía
                    no se ha incorporado.</p>
                </div>
                """, unsafe_allow_html=True)

            else:

                if st.button(
                    "Ejecutar detección",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner("Procesando imagen..."):

                        try:
                            modelo = cargar_modelo()

                            resultado = modelo.predict(
                                source=imagen,
                                conf=confianza,
                                imgsz=1280,
                                device="cpu",
                                verbose=False
                            )[0]

                            procesada = cv2.cvtColor(
                                resultado.plot(),
                                cv2.COLOR_BGR2RGB
                            )

                            detecciones = []

                            for caja in resultado.boxes:

                                clase = int(caja.cls.item())
                                score = float(caja.conf.item())

                                detecciones.append({
                                    "Categoría": CLASES.get(
                                        clase, "Desconocida"
                                    ),
                                    "Confianza (%)": round(
                                        score * 100, 2
                                    )
                                })

                            st.session_state.resultado = {
                                "id": identificador,
                                "umbral": confianza,
                                "imagen": procesada,
                                "datos": detecciones
                            }

                        except Exception:
                            st.error(
                                "No fue posible ejecutar el modelo. "
                                "Revisa los registros de la aplicación."
                            )

                datos = st.session_state.get("resultado")

                if (
                    datos
                    and datos["id"] == identificador
                    and datos["umbral"] == confianza
                ):

                    st.image(
                        datos["imagen"],
                        use_container_width=True
                    )

                    buffer = io.BytesIO()

                    Image.fromarray(
                        datos["imagen"]
                    ).save(buffer, format="PNG")

                    st.download_button(
                        "Exportar imagen procesada",
                        data=buffer.getvalue(),
                        file_name="DentalAI_resultado.png",
                        mime="image/png",
                        use_container_width=True
                    )

        datos = st.session_state.get("resultado")

        if (
            datos
            and datos["id"] == identificador
            and datos["umbral"] == confianza
        ):

            st.subheader("Resultados de detección")

            detecciones = datos["datos"]

            a, b = st.columns(2)

            with a:
                tarjeta(
                    "DETECCIONES",
                    len(detecciones),
                    "Recuadros generados"
                )

            with b:
                tarjeta(
                    "UMBRAL",
                    f"{confianza:.0%}",
                    "Confianza mínima"
                )

            if detecciones:

                tabla = pd.DataFrame(detecciones)

                st.dataframe(
                    tabla,
                    hide_index=True,
                    use_container_width=True
                )

                st.bar_chart(
                    tabla["Categoría"].value_counts()
                )

            else:
                st.info(
                    "No se encontraron detecciones con este "
                    "umbral. Esto no descarta enfermedades."
                )


# RENDIMIENTO

elif pagina == "Rendimiento":

    st.title("Rendimiento del modelo")

    st.caption("Evaluación experimental de YOLO11m")

    a, b, c, d = st.columns(4)

    with a:
        tarjeta("PRECISION", "—", "Pendiente de evaluación")

    with b:
        tarjeta("RECALL", "—", "Pendiente de evaluación")

    with c:
        tarjeta("mAP50", "—", "Pendiente de evaluación")

    with d:
        tarjeta("mAP50-95", "—", "Pendiente de evaluación")

    st.subheader("Configuración experimental")

    configuracion = {
        "Arquitectura": "YOLO11m",
        "Framework": "PyTorch",
        "Épocas máximas": 150,
        "Batch size": 4,
        "Resolución": "1280 px",
        "Optimizador": "AdamW",
        "Learning rate": 0.001,
        "Early Stopping": 25,
        "GPU de entrenamiento": "Tesla T4"
    }

    st.dataframe(
        pd.DataFrame(
            [(k, str(v)) for k, v in configuracion.items()],
            columns=["Parámetro", "Configuración"]
        ),
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Las métricas reales se incorporarán cuando "
        "finalice la evaluación del modelo."
    )


# DATASET

elif pagina == "Dataset":

    st.title("Exploración del dataset")

    st.caption("PanoraDent · Radiografías panorámicas")

    a, b, c = st.columns(3)

    with a:
        tarjeta("ENTRENAMIENTO", "915", "70.66 %")

    with b:
        tarjeta("VALIDACIÓN", "191", "14.75 %")

    with c:
        tarjeta("PRUEBA", "189", "14.59 %")

    st.subheader("Distribución de anotaciones")

    df = pd.DataFrame({
        "Categoría": list(CLASES.values()),
        "Entrenamiento": [912, 753, 735, 2676, 572],
        "Validación": [183, 169, 159, 453, 104],
        "Prueba": [186, 137, 149, 499, 105]
    })

    st.bar_chart(df.set_index("Categoría"))

    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Fuente y licencia")

    st.write(
        "PanoraDent — Adult Dental Panoramic "
        "Radiograph Dataset. Licencia CC BY 4.0."
    )

    st.write(
        "Adaptación: selección de cinco clases y "
        "reasignación de sus identificadores."
    )

    st.link_button(
        "Consultar dataset original",
        "https://data.mendeley.com/datasets/2w8ppb94s4/1"
    )


# PROYECTO

elif pagina == "Proyecto":

    st.title("Acerca del proyecto")

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">RESEARCH PROJECT</div>
        <h1>DentalAI Imaging Studio</h1>
        <p>
            Investigación académica sobre la aplicación
            de redes neuronales profundas al análisis
            de imágenes odontológicas.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Objetivo general")

    st.write(
        "Desarrollar un prototipo de inteligencia artificial "
        "para localizar cinco categorías de hallazgos "
        "odontológicos en radiografías panorámicas."
    )

    st.subheader("Tecnologías")

    a, b, c = st.columns(3)

    with a:
        caracteristica("Python", "Lenguaje de programación")
        caracteristica("PyTorch", "Deep Learning")

    with b:
        caracteristica("YOLO11m", "Detección de objetos")
        caracteristica("OpenCV", "Procesamiento de imágenes")

    with c:
        caracteristica("Streamlit", "Aplicación web")
        caracteristica("Google Colab", "Entrenamiento GPU")

    st.subheader("Limitaciones")

    st.write("""
    - Dataset procedente de dos hospitales de Bangladesh.
    - Distribución desigual de las clases.
    - No se dispone de identificadores de pacientes.
    - No existe validación clínica externa.
    - El modelo se limita a cinco categorías.
    """)


# Pie de página

st.markdown("""
<div class="footer">
    DENTALAI IMAGING STUDIO · 2026
    <br><br>
    Prototipo exclusivamente académico.
    No constituye un diagnóstico médico ni sustituye
    la evaluación de un profesional odontológico.
    La confianza del detector no representa una
    probabilidad clínica de enfermedad.
</div>
""", unsafe_allow_html=True)
