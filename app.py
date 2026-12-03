
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import pandas as pd
import numpy as np
import cv2
import io

# Configuración
st.set_page_config(
    page_title="DentalAI",
    page_icon="🦷",
    layout="wide"
)

# Diseño visual
st.markdown("""
<style>
    .encabezado {
        background: linear-gradient(120deg, #164E63, #0891B2);
        padding: 30px;
        border-radius: 15px;
        color: white;
        margin-bottom: 25px;
    }

    .encabezado h1 {
        color: white;
        margin: 0;
        font-size: 40px;
    }

    .encabezado p {
        color: #E0F2FE;
        font-size: 17px;
    }

    [data-testid="stMetric"] {
        background: #F0F7FA;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #DCE9EF;
    }

    .stButton > button {
        background-color: #0891B2;
        color: white;
        border-radius: 8px;
        width: 100%;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

# Clases del modelo
CLASES = {
    0: "Caries dental",
    1: "Endodoncia existente",
    2: "Tercer molar impactado",
    3: "Diente ausente",
    4: "Raíz retenida"
}

RUTA_MODELO = Path("models/best.pt")

@st.cache_resource
def cargar_modelo():
    return YOLO(str(RUTA_MODELO))

# Encabezado
st.markdown("""
<div class="encabezado">
    <h1>🦷 DentalAI</h1>
    <p>Sistema inteligente de análisis radiográfico odontológico</p>
    <p>Deep Learning | YOLO11m | Visión por computadora</p>
</div>
""", unsafe_allow_html=True)

# Barra lateral
with st.sidebar:

    st.title("🦷 DentalAI")

    pagina = st.radio(
        "Menú principal",
        [
            "Inicio",
            "Análisis radiográfico",
            "Información del modelo",
            "Acerca del proyecto"
        ]
    )

    st.divider()

    st.subheader("Configuración")

    confianza = st.slider(
        "Umbral de confianza",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05
    )

    st.divider()

    if RUTA_MODELO.exists():
        st.success("Modelo disponible")
    else:
        st.info("Modelo en entrenamiento")

    st.caption("Proyecto académico de Inteligencia Artificial")

# Página de inicio
if pagina == "Inicio":

    st.header("Bienvenido a DentalAI")

    st.write("""
    DentalAI es un prototipo académico basado en inteligencia
    artificial y visión por computadora, diseñado para localizar
    hallazgos odontológicos en radiografías panorámicas.
    """)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Radiografías", "1,295")
    c2.metric("Clases", "5")
    c3.metric("Anotaciones seleccionadas", "7,792")
    c4.metric("Arquitectura", "YOLO11m")

    st.subheader("Categorías del modelo")

    for nombre in CLASES.values():
        st.write("•", nombre)

    st.info("""
    Para comenzar, selecciona Análisis radiográfico
    en el menú lateral.
    """)

# Análisis radiográfico
elif pagina == "Análisis radiográfico":

    st.header("Análisis de radiografía panorámica")

    st.caption(
        "Utiliza únicamente radiografías desidentificadas "
        "y autorizadas para fines académicos."
    )

    archivo = st.file_uploader(
        "Seleccionar radiografía",
        type=["jpg", "jpeg", "png"]
    )

    if archivo is not None:

        imagen = Image.open(archivo).convert("RGB")

        izquierda, derecha = st.columns(2)

        with izquierda:
            st.subheader("Radiografía original")
            st.image(imagen, use_container_width=True)

        with derecha:

            st.subheader("Resultado del modelo")

            if not RUTA_MODELO.exists():

                st.warning("""
                El modelo todavía no está disponible.
                Cuando finalice el entrenamiento,
                se incorporará el archivo best.pt.
                """)

            elif st.button("Procesar radiografía"):

                with st.spinner("Procesando radiografía..."):

                    modelo = cargar_modelo()

                    resultado = modelo.predict(
                        source=imagen,
                        conf=confianza,
                        imgsz=1280,
                        device="cpu",
                        verbose=False
                    )[0]

                    procesada = resultado.plot()

                    procesada = cv2.cvtColor(
                        procesada,
                        cv2.COLOR_BGR2RGB
                    )

                    detecciones = []

                    for caja in resultado.boxes:

                        clase = int(caja.cls.item())
                        probabilidad = float(caja.conf.item())

                        detecciones.append({
                            "Hallazgo": CLASES.get(
                                clase, "Desconocido"
                            ),
                            "Confianza (%)": round(
                                probabilidad * 100, 2
                            )
                        })

                    st.session_state["resultado"] = {
                        "imagen": procesada,
                        "detecciones": detecciones,
                        "archivo": archivo.name
                    }

            datos = st.session_state.get("resultado")

            if datos and datos["archivo"] == archivo.name:

                st.image(
                    datos["imagen"],
                    use_container_width=True
                )

                detecciones = datos["detecciones"]

                st.metric(
                    "Detecciones realizadas",
                    len(detecciones)
                )

                if detecciones:

                    tabla = pd.DataFrame(detecciones)

                    st.dataframe(
                        tabla,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Distribución de detecciones")

                    st.bar_chart(
                        tabla["Hallazgo"].value_counts()
                    )

                else:
                    st.info(
                        "No se encontraron detecciones "
                        "con el umbral seleccionado. "
                        "Esto no descarta enfermedades."
                    )

                buffer = io.BytesIO()

                Image.fromarray(
                    datos["imagen"]
                ).save(buffer, format="PNG")

                st.download_button(
                    "Descargar imagen procesada",
                    data=buffer.getvalue(),
                    file_name="DentalAI_resultado.png",
                    mime="image/png"
                )

# Información técnica
elif pagina == "Información del modelo":

    st.header("Información técnica del modelo")

    informacion = {
        "Arquitectura": "YOLO11m",
        "Aprendizaje": "Supervisado",
        "Técnica": "Deep Learning",
        "Framework": "PyTorch",
        "Dataset": "PanoraDent",
        "Entrenamiento": "915 radiografías",
        "Validación": "191 radiografías",
        "Prueba": "189 radiografías",
        "Épocas máximas": "150",
        "Resolución": "1280 px",
        "Optimizador": "AdamW",
        "Early Stopping": "25 épocas"
    }

    st.table(pd.DataFrame(
        informacion.items(),
        columns=["Parámetro", "Descripción"]
    ))

    st.subheader("Métricas de evaluación")

    st.info("""
    Las métricas definitivas se incorporarán después
    de evaluar el modelo entrenado sobre el conjunto de prueba.
    """)

# Acerca del proyecto
elif pagina == "Acerca del proyecto":

    st.header("Acerca de DentalAI")

    st.write("""
    Proyecto final de Inteligencia Artificial orientado
    a la detección automatizada de hallazgos odontológicos
    mediante redes neuronales profundas.
    """)

    st.subheader("Tecnologías utilizadas")

    st.write("""
    - Python
    - YOLO11m
    - PyTorch
    - OpenCV
    - Google Colab
    - Streamlit
    - GitHub
    """)

    st.subheader("Fuente de datos")

    st.write("PanoraDent — Licencia CC BY 4.0")

    st.link_button(
        "Consultar dataset original",
        "https://data.mendeley.com/datasets/2w8ppb94s4/1"
    )

# Advertencia permanente
st.divider()

st.warning("""
DentalAI es un prototipo exclusivamente académico.
Sus detecciones no constituyen un diagnóstico médico
ni sustituyen la evaluación de un profesional odontológico.
La confianza del modelo no representa una probabilidad
clínica de enfermedad.
""")

st.caption(
    "DentalAI © 2026 | Proyecto de Inteligencia Artificial"
)
