
import streamlit as st
from PIL import Image
from pathlib import Path
import pandas as pd
import cv2
import io
import hashlib
import numpy as np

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

ETIQUETAS = {0: "Caries", 1: "Endodoncia", 2: "Molar impactado", 3: "Ausente", 4: "Raíz retenida"}
COLORES = {0: "#EF4444", 1: "#22C55E", 2: "#06B6D4", 3: "#EAB308", 4: "#D946EF"}


def dibujar_resultado(imagen, resultado):
    # Numeración compacta: el nombre completo se consulta en la tabla.
    lienzo = np.array(imagen.convert("RGB")).copy()
    alto, ancho = lienzo.shape[:2]
    escala = max(0.4, min(0.85, ancho / 2200))
    grosor = max(1, round(ancho / 1000))
    datos = []
    cajas = sorted(resultado.boxes, key=lambda c: float(c.conf.item()), reverse=True)
    ocupadas = []
    for numero, caja in enumerate(cajas, 1):
        clase = int(caja.cls.item())
        score = float(caja.conf.item())
        color_hex = COLORES.get(clase, "#94A3B8")
        color = tuple(int(color_hex[i:i+2], 16) for i in (1, 3, 5))
        x1, y1, x2, y2 = map(int, caja.xyxy[0].cpu().tolist())
        x1, x2 = sorted((max(0, min(ancho-1, x1)), max(0, min(ancho-1, x2))))
        y1, y2 = sorted((max(0, min(alto-1, y1)), max(0, min(alto-1, y2))))
        cv2.rectangle(lienzo, (x1,y1), (x2,y2), color, grosor)
        texto = f"{numero} | {score:.0%}"
        (tw, th), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)
        w, h = tw+10, th+base+8
        candidatos = [(x1,y1-h), (x1,y2+2), (x2-w,y1-h), (x1,y1)]
        candidatos += [(x1,y1-h-k*h) for k in range(1,5)]
        elegido = None
        for x,y in candidatos:
            x=max(0,min(ancho-w,x)); y=max(0,min(alto-h,y))
            rect=(x,y,x+w,y+h)
            if not any(rect[0]<r[2] and rect[2]>r[0] and rect[1]<r[3] and rect[3]>r[1] for r in ocupadas):
                elegido=rect; break
        if elegido is not None:
            x,y,xx,yy=elegido; ocupadas.append(elegido)
            cv2.rectangle(lienzo,(x,y),(xx,yy),color,-1)
            cv2.putText(lienzo,texto,(x+5,y+th+3),cv2.FONT_HERSHEY_SIMPLEX,escala,(0,0,0),1,cv2.LINE_AA)
        datos.append({"ID": numero, "Categoría": CLASES.get(clase,"Desconocida"), "Confianza (%)": round(score*100,2)})
    return lienzo, datos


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
        tarjeta("ANOTACIONES", "7,792", "Cajas de las cinco clases")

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
    st.warning("Prototipo académico: las predicciones no son diagnósticos ni recomendaciones de tratamiento.")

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

                            procesada, detecciones = dibujar_resultado(imagen, resultado)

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
            st.caption("Los números de los recuadros corresponden a la columna ID. La confianza no equivale a exactitud clínica.")
            st.markdown(" ".join(f'<span style="display:inline-block;margin:4px;padding:5px 9px;border:1px solid {COLORES[i]};border-left:6px solid {COLORES[i]};border-radius:5px;color:#10263B;background:white">{nombre}</span>' for i,nombre in CLASES.items()), unsafe_allow_html=True)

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

                st.download_button("Exportar tabla CSV", tabla.to_csv(index=False).encode("utf-8-sig"), "DentalAI_predicciones.csv", "text/csv")
                st.bar_chart(tabla["Categoría"].value_counts())

            else:
                st.info(
                    "No se encontraron detecciones con este "
                    "umbral. Esto no descarta enfermedades."
                )

# RENDIMIENTO

elif pagina == "Rendimiento":

    st.title("Rendimiento del modelo")

    st.caption("Evaluación experimental de YOLO11m")

    # INFORMACIÓN DEL ENTRENAMIENTO

    e1, e2, e3 = st.columns(3)

    with e1:
        tarjeta("ÉPOCAS COMPLETADAS", "45", "De 150 máximas")

    with e2:
        tarjeta("MEJOR ÉPOCA", "20", "Checkpoint best.pt")

    with e3:
        tarjeta("ENTRENAMIENTO", "89 min", "Parada temprana")

    # MÉTRICAS GENERALES

    a, b, c, d = st.columns(4)

    with a:
        tarjeta("PRECISION", "62.78%", "Conjunto de prueba")

    with b:
        tarjeta("RECALL", "63.63%", "Conjunto de prueba")

    with c:
        tarjeta("mAP50", "64.61%", "Conjunto de prueba")

    with d:
        tarjeta("mAP50-95", "25.81%", "Conjunto de prueba")

    st.divider()

    tarjeta(
        "F1-SCORE",
        "63.02%",
        "Promedio de las cinco categorías"
    )

    # MÉTRICAS POR CATEGORÍA

    st.subheader("Rendimiento por categoría")

    metricas = pd.DataFrame({
        "Categoría": [
            "Caries dental",
            "Endodoncia existente",
            "Tercer molar impactado",
            "Diente ausente",
            "Raíz retenida"
        ],
        "Precision": [
            43.86, 75.77, 75.56, 62.48, 56.22
        ],
        "Recall": [
            41.94, 91.30, 74.50, 59.06, 51.36
        ],
        "F1-Score": [
            42.87, 82.82, 75.03, 60.72, 53.68
        ],
        "AP50": [
            35.23, 90.83, 83.87, 60.94, 52.18
        ],
        "AP50-95": [
            11.44, 40.92, 37.33, 21.72, 17.66
        ]
    })

    st.dataframe(
        metricas,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Precision": st.column_config.NumberColumn(
                format="%.2f%%"
            ),
            "Recall": st.column_config.NumberColumn(
                format="%.2f%%"
            ),
            "F1-Score": st.column_config.NumberColumn(
                format="%.2f%%"
            ),
            "AP50": st.column_config.NumberColumn(
                format="%.2f%%"
            ),
            "AP50-95": st.column_config.NumberColumn(
                format="%.2f%%"
            )
        }
    )

    # GRÁFICAS COMPARATIVAS

    st.subheader("Comparación de métricas")

    st.caption("Precision, Recall y F1-Score por categoría")

    st.bar_chart(
        metricas.set_index("Categoría")[
            ["Precision", "Recall", "F1-Score"]
        ]
    )

    st.subheader("Rendimiento en detección de objetos")

    st.caption("Comparación de AP50 y AP50-95")

    st.bar_chart(
        metricas.set_index("Categoría")[
            ["AP50", "AP50-95"]
        ]
    )

    # ANÁLISIS DE RESULTADOS

    st.subheader("Interpretación de resultados")

    st.success(
        "La categoría con mejor rendimiento fue "
        "Endodoncia existente, con un AP50 de 90.83% "
        "y un F1-Score de 82.82%."
    )

    st.info(
        "La categoría Tercer molar impactado obtuvo "
        "un AP50 de 83.87% y un F1-Score de 75.03%."
    )

    st.warning(
        "La detección de caries dental presenta "
        "mayores dificultades, con un AP50 de 35.23%. "
        "Se requiere mejorar el modelo y ampliar "
        "la diversidad de los datos."
    )

    # EXPORTACIÓN DE MÉTRICAS

    st.download_button(
        label="Descargar métricas CSV",
        data=metricas.to_csv(index=False).encode("utf-8-sig"),
        file_name="DentalAI_metricas_test.csv",
        mime="text/csv"
    )

    st.divider()

    # CONFIGURACIÓN EXPERIMENTAL

    st.subheader("Configuración experimental")

    configuracion = {
        "Arquitectura": "YOLO11m",
        "Framework": "PyTorch",
        "Dataset": "PanoraDent",
        "Radiografías": 1295,
        "Categorías seleccionadas": 5,
        "Épocas máximas": 150,
        "Épocas completadas": 45,
        "Mejor época": 20,
        "Batch size": 4,
        "Resolución": "1280 px",
        "Optimizador": "AdamW",
        "Learning rate": 0.001,
        "Early Stopping": 25,
        "GPU de entrenamiento": "Tesla T4",
        "Tiempo de entrenamiento": "89 minutos",
        "Semilla aleatoria": 42
    }

    st.dataframe(
        pd.DataFrame(
            [(k, str(v)) for k, v in configuracion.items()],
            columns=["Parámetro", "Configuración"]
        ),
        hide_index=True,
        use_container_width=True
    )

    # LIMITACIONES

    st.subheader("Limitaciones del modelo")

    st.markdown("""
    - Desbalance entre las categorías del dataset.
    - Dificultad para detectar lesiones pequeñas.
    - Posibilidad de falsos positivos y falsos negativos.
    - Dependencia de la calidad de las radiografías.
    - Ausencia de validación clínica externa.
    - Necesidad de ampliar y diversificar los datos.
    """)

    st.warning(
        "DentalAI es un prototipo experimental de uso "
        "exclusivamente académico. Sus predicciones "
        "no constituyen diagnósticos odontológicos "
        "ni sustituyen la evaluación de un profesional."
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
