# -*- coding: utf-8 -*-
"""PROYECTO FINAL: ASISTENTE DE SOPORTE TÉCNICO EN UN SOLO ARCHIVO.

Python recomendado: 3.12 de 64 bits. Guarda este .py en una carpeta de tu PC.

1) Instala las librerías una sola vez (PowerShell):
   py -3.12 -m pip install nltk==3.10.4 scikit-learn==1.8.0 pillow==13.0.0 flask==3.1.3 waitress==3.0.2 streamlit==1.68.0 requests==2.34.2
   py -3.12 -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

2) Ejecuta:
   py -3.12 Proyecto_final_desarrollo_aplicaciones_IA.py

Se inician Flask y Streamlit automáticamente y se abre el navegador. Deja la
terminal abierta. Usa Ctrl+C para cerrar ambos servicios. Si un puerto está
ocupado, se elige otro libre y se muestra la URL real en la terminal.

Este archivo incluye los datos textuales, el agente, Flask, Streamlit, la capa
visual ya entrenada y la foto de ejemplo. En el modo local no necesita
app_streamlit.py, iniciar_api.py, modelos propios externos ni secrets.toml.
Las librerías siguen siendo necesarias. La primera ejecución visual descarga
los pesos oficiales de ResNet50 (aprox. 100 MB), que se conservan en caché.
Las consultas no descargan Caltech ni entrenan la red. La evaluación visual
completa y el reentrenamiento sí requieren Caltech-101 (aprox. 137 MB).

En Streamlit Community Cloud, sube este archivo y requirements.txt al mismo
repositorio. Streamlit inicia automáticamente la API Flask en un puerto interno,
la conserva entre consultas y genera una clave temporal para comunicarse con
ella. No necesitas otro servidor ni configurar Secrets para este modo integrado.
La primera preparación de la visión puede tardar mientras descarga ResNet50.

Opciones adicionales:
   --consola                  Chat interactivo en la terminal.
   --escritorio               Ventana Tkinter de la versión anterior.
   --autopruebas              20 pruebas de API/agente; incluye casos por intención.
   --pruebas --solo-texto     Evalúa las 40 consultas reservadas.
   --pruebas                  Evalúa 40 textos y 47 imágenes.
   --evaluar                  Guarda métricas y predicciones en JSON en caché.
   --evaluar --solo-texto     Solo métricas textuales y del chatbot.
   --entrenar                 Reentrena y guarda la capa visual en caché.
   --no-abrir                 Inicia todo sin abrir el navegador automáticamente.
   --puerto 5001              Cambia el puerto preferido de Flask.
   --puerto-web 8502          Cambia el puerto preferido de Streamlit.

Opcional: para usar frontend y backend en máquinas diferentes, el archivo admite:
   py -3.12 Proyecto_final_desarrollo_aplicaciones_IA.py --api
   py -3.12 -m streamlit run Proyecto_final_desarrollo_aplicaciones_IA.py
En ese caso configura SOPORTE_API_TOKEN (24 caracteres aleatorios o más) en
ambos servicios y SOPORTE_API_URL en el frontend, por entorno o Secrets. Cuando
SOPORTE_API_URL está configurada, se usa esa API y no se inicia otra. El modo
normal local genera un token temporal y lo comparte sin mostrarlo ni guardarlo.
El mismo archivo es compatible con la ruta de despliegue documentada del proyecto;
no crea cuentas ni publica en GitHub, Streamlit o Cloudflare automáticamente.

NLP: NLTK + Bolsa de Palabras + Naive Bayes. Visión: ResNet50 congelada y capa
lineal de cuatro clases (cámara, teléfono, audífonos y laptop). Un agente
reactivo coordina la respuesta. No crea tickets, no modifica cuentas y no
diagnostica averías. Cada consulta se interpreta por separado.

Fuentes: Caltech-101 https://doi.org/10.22002/D1.20086;
ResNet50 https://arxiv.org/abs/1512.03385; documentos oficiales de PyTorch,
NLTK, scikit-learn, Flask y Streamlit. No envíes credenciales ni fotos sensibles.
"""

import argparse
import base64
import struct
import zlib
import hashlib
import os
import re
import shutil
import sys
import tarfile
import unicodedata
import zipfile
from functools import lru_cache
from io import BytesIO
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from PIL import Image
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# 1. Datos y limpieza del texto. Se copian del cuaderno de la Fase 2.
tokenizer = RegexpTokenizer(r"\w+")

stemmer = SnowballStemmer("spanish")

stopwords = set(
    "a al algo como con cual cuando de del desde donde el ella en es esa ese esta "
    "este esto ha hay la las le les lo los mas me mi mis muy o para pero por "
    "porque que quien se ser si su sus te tu tus un una unas unos y ya yo".split()
)

def normalizar_texto(texto):
    """Minúsculas, sin tildes ni puntuación. Unifica las variantes de Wi-Fi."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = texto.encode("ascii", "ignore").decode("ascii")
    texto = texto.replace("wi-fi", "wifi").replace("wi fi", "wifi")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", texto)).strip()

def tokenizar_y_stem(texto):
    tokens = tokenizer.tokenize(normalizar_texto(texto))
    raices = [stemmer.stem(palabra) for palabra in tokens if palabra not in stopwords]
    return tokens, raices

def preparar_texto(texto):
    _, raices = tokenizar_y_stem(texto)
    return " ".join(raices)

intenciones = {
    "saludo": {
        "ejemplos": ["hola", "buenos dias", "buenas tardes", "saludos"],
        "respuestas": [
            "Hola. Soy tu asistente de soporte técnico. Escribe ayuda para ver los temas.",
            "Bienvenido al asistente de soporte. Escribe ayuda para consultar el menú."]},
    "ayuda": {
        "ejemplos": ["ayuda", "menu", "opciones", "temas disponibles"],
        "respuestas": [
            "Puedo orientar sobre wifi, internet, contraseña, correo, impresora, ticket y seguimiento.",
            "Consulta wifi, internet, contraseña, correo, impresora, ticket o seguimiento. Escribe salir para terminar."]},
    "soporte_wifi": {
        "ejemplos": ["no conecta wifi", "red inalambrica", "wifi desconectado"],
        "respuestas": [
            "Revisa que el wifi esté activo y elige la red autorizada. Si persiste, reporta el mensaje de error a soporte.",
            "Comprueba el wifi y la red seleccionada. Si sigue sin conectar, solicita ayuda a soporte con el error observado."]},
    "soporte_internet": {
        "ejemplos": ["no tengo internet", "no puedo navegar", "navegacion lenta"],
        "respuestas": [
            "Comprueba si fallan varias páginas y si tu equipo está conectado a la red. Si persiste, reporta el alcance a soporte.",
            "Verifica la conexión de tu equipo y prueba otra página. Informa a soporte si la falla afecta a más personas."]},
    "recuperar_contrasena": {
        "ejemplos": ["olvide mi contrasena", "recuperar clave", "restablecer password", "acceso cuenta bloqueada"],
        "respuestas": [
            "Usa la recuperación oficial de tu organización. Si no puedes validar tu identidad, contacta a soporte. No compartas contraseñas ni códigos aquí.",
            "Solicita a soporte el procedimiento oficial de recuperación. Este asistente no restablece cuentas ni necesita tu contraseña."]},
    "soporte_correo": {
        "ejemplos": ["no abre outlook", "error correo electronico", "email no envia"],
        "respuestas": [
            "Comprueba tu conexión e intenta entrar al correo por la web oficial. Si falla, reporta el mensaje de error a soporte.",
            "Prueba el acceso al correo desde su web oficial. Si continúa el error, informa a soporte qué aplicación utilizas y qué mensaje aparece."]},
    "soporte_impresora": {
        "ejemplos": ["impresora no imprime", "error impresion", "necesito imprimir"],
        "respuestas": [
            "Revisa encendido, papel y la impresora seleccionada. Si hay un error, reporta el nombre del equipo y el mensaje.",
            "Comprueba que la impresora esté encendida, tenga papel y sea la seleccionada. Si persiste, solicita apoyo a soporte."]},
    "crear_ticket": {
        "ejemplos": ["crear ticket", "levantar reporte", "registrar incidencia", "necesito soporte"],
        "respuestas": [
            "Para solicitar atención sobre {servicio}, envía a soporte el equipo, problema, hora e impacto. Este prototipo no crea tickets.",
            "Reporta a soporte el equipo, la hora y el impacto del problema en {servicio}. El registro real debe hacerse por el canal oficial."]},
    "consultar_seguimiento": {
        "ejemplos": ["seguimiento", "estado de mi folio", "consultar avance"],
        "respuestas": [
            "Contacta a la mesa de soporte con tu folio. Este prototipo no consulta el estado real de los tickets.",
            "Para conocer el avance de tu atención, consulta el canal oficial de soporte e indica tu folio."]},
    "despedida": {
        "ejemplos": ["gracias", "hasta luego", "adios", "salir", "nos vemos"],
        "respuestas": [
            "Gracias por consultar. La conversación ha terminado.",
            "Hasta pronto. Puedes iniciar otra conversación cuando necesites orientación."]}
}

ejemplos_nuevos = {
    "saludo": ["qué tal", "hola equipo de soporte", "buenas noches", "un saludo cordial",
               "hola buen día", "les doy los buenos días"],
    "ayuda": ["qué puedes hacer", "mostrar el menú", "qué temas atiendes", "cómo funciona el chatbot",
              "qué opciones tengo", "lista de servicios disponibles"],
    "soporte_wifi": ["mi laptop no encuentra el wifi", "la red inalámbrica no aparece",
                     "el wifi se desconecta seguido", "no puedo unirme a la red wifi",
                     "el adaptador inalámbrico no detecta redes", "falla la conexión inalámbrica",
                     "el wifi tiene poca señal"],
    "soporte_internet": ["las páginas no cargan", "se cayó el acceso a internet", "internet funciona lento",
                         "la web no responde", "el navegador no abre páginas",
                         "no hay acceso a los sitios web", "ninguna página de internet abre"],
    "recuperar_contrasena": ["no recuerdo mi contraseña", "cómo recupero mi cuenta",
                             "se bloqueó mi usuario", "olvidé la clave de acceso",
                             "quiero cambiar mi contraseña", "no puedo iniciar sesión con mi clave"],
    "soporte_correo": ["outlook no sincroniza mensajes", "no recibo correos", "mi buzón no carga",
                       "falla la aplicación de correo", "no puedo enviar mensajes desde outlook",
                       "los correos se quedan en bandeja de salida", "el email rebota al enviar"],
    "soporte_impresora": ["la impresora dice sin papel", "el trabajo no sale de la cola de impresión",
                          "no aparece mi impresora", "la impresora imprime en blanco",
                          "se atascó el papel al imprimir", "la impresora está sin conexión",
                          "la impresión salió incompleta"],
    "crear_ticket": ["abrir un caso de soporte", "quiero generar un ticket nuevo",
                     "cómo reporto una falla", "solicito registrar un problema",
                     "quiero abrir un folio", "necesito levantar una solicitud de atención"],
    "consultar_seguimiento": ["cómo va mi ticket", "ya reporté la incidencia y quiero saber el estado",
                              "quiero revisar mi folio", "qué avance tiene mi reporte",
                              "cuándo atenderán mi caso", "me pueden actualizar el estado del ticket",
                              "quién atiende mi solicitud pendiente"],
    "despedida": ["muchas gracias", "hasta pronto", "me despido", "gracias por la ayuda", "ya terminé"],
}

ejemplos_prueba = {
    "saludo": ["hola, buen día a todos", "buenos días, equipo", "saludos desde el área de ventas", "buenas, ¿qué tal?"],
    "ayuda": ["muéstrame los temas que atiendes", "¿qué servicios incluye el menú?",
              "necesito conocer las opciones de ayuda", "¿cómo te utilizo?"],
    "soporte_wifi": ["la señal del wi-fi desapareció", "no encuentro mi red inalámbrica",
                     "se desconectó el wifi al mover la laptop", "la red corporativa no sale en la lista"],
    "soporte_internet": ["no puedo abrir sitios en internet", "la navegación va demasiado lenta",
                         "ninguna página web carga en mi equipo", "la conexión se corta cuando navego"],
    "recuperar_contrasena": ["olvidé el password de mi usuario", "necesito restablecer la clave de mi cuenta",
                             "no recuerdo con qué contraseña entrar", "me bloquearon el inicio de sesión"],
    "soporte_correo": ["no entra ningún correo al buzón", "outlook dejó de actualizar el correo",
                       "no salen los mensajes que mando por email", "no puedo mandar el archivo adjunto"],
    "soporte_impresora": ["mi impresora no encuentra papel", "quiero imprimir pero sale una hoja en blanco",
                          "se quedó atorada la impresión", "el documento quedó detenido en la cola"],
    "crear_ticket": ["quiero registrar una incidencia nueva", "ayúdame a abrir un ticket de soporte",
                     "necesito reportar un problema nuevo", "solicito que me asignen un folio"],
    "consultar_seguimiento": ["dime el estado de mi folio anterior", "¿qué pasó con el ticket que abrí?",
                              "¿ya revisaron el reporte de ayer?", "quiero saber cuándo resolverán mi incidencia"],
    "despedida": ["gracias, ya quedó resuelto", "adiós, nos vemos mañana", "hasta luego y buen día", "muchas gracias, me retiro"],
}

catalogo_servicios = {
    "wifi": ["wifi", "red inalambrica"],
    "internet": ["internet", "navegar", "navegacion"],
    "cuenta": ["cuenta", "usuario", "contrasena", "clave", "password"],
    "correo": ["correo", "outlook", "email"],
    "impresora": ["impresora", "imprimir", "impresion"],
    "mesa de ayuda": ["ticket", "reporte", "incidencia", "folio"]
}

def detectar_entidades(mensaje):
    texto = normalizar_texto(mensaje)
    for servicio, palabras in catalogo_servicios.items():
        for palabra in palabras:
            if re.search(r"\b" + re.escape(palabra) + r"\b", texto):
                return {"servicio": servicio}
    return {"servicio": "no especificado"}

orientaciones = {
    "cámara": "Comprueba si enciende y si la aplicación reconoce la cámara.",
    "teléfono": "Indica si la falla es de encendido, conexión o una aplicación.",
    "audífonos": "Revisa la conexión y la salida de audio seleccionada.",
    "laptop": "Indica si la falla es de encendido, conexión o una aplicación.",
}

CLASES = ["camera", "cellphone", "headphone", "laptop"]
NOMBRES = ["cámara", "teléfono", "audífonos", "laptop"]
MENSAJE_DEMO = "No puedo abrir Outlook. Adjunto la foto de mi equipo."
LIMITE_FOTO = 5_000_000
URL_CALTECH = "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip"
MD5_CALTECH = "3138e1922a9193bfa496528edbbc45d0"  # Identificador de la versión publicada.
CARPETA_CACHE = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".cache") / "ChatbotSoporteFinalUnico"
CARPETA_MODELOS = Path(os.getenv("SOPORTE_MODELOS", CARPETA_CACHE / "modelos"))
MODELO_VISUAL = CARPETA_MODELOS / "capa_resnet50.pt"

# 2. Entrenar el clasificador de texto una vez por sesión.
@lru_cache(maxsize=1)
def entrenar_texto():
    mensajes, etiquetas = [], []
    for etiqueta, datos in intenciones.items():
        for mensaje in datos["ejemplos"] + ejemplos_nuevos[etiqueta]:
            mensajes.append(preparar_texto(mensaje))
            etiquetas.append(etiqueta)

    vectorizador = CountVectorizer(token_pattern=r"\b\w+\b")
    conteos = vectorizador.fit_transform(mensajes)
    modelo = MultinomialNB().fit(conteos, etiquetas)
    return vectorizador, modelo

def detectar_intencion(mensaje):
    vectorizador, modelo = entrenar_texto()
    vector = vectorizador.transform([preparar_texto(mensaje)])
    if vector.nnz == 0:
        return "desconocida"
    return str(modelo.predict(vector)[0])

# 3. Obtener el mismo conjunto de entrenamiento y prueba visual de Colab.
def obtener_caltech():
    """Guarda el ZIP oficial. También acepta ese ZIP al lado del programa."""
    junto_al_programa = Path(__file__).resolve().with_name("caltech-101.zip")
    if junto_al_programa.is_file():
        return junto_al_programa
    CARPETA_CACHE.mkdir(parents=True, exist_ok=True)
    archivo = CARPETA_CACHE / "caltech-101.zip"
    if archivo.is_file():
        return archivo

    temporal = archivo.with_suffix(".part")
    print("Descargando Caltech-101 (137 MB)…", flush=True)
    try:
        solicitud = Request(URL_CALTECH, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(solicitud, timeout=60) as origen, temporal.open("wb") as destino:
            shutil.copyfileobj(origen, destino)
        with temporal.open("rb") as descarga:
            md5 = hashlib.file_digest(descarga, "md5").hexdigest()
        if md5 != MD5_CALTECH:
            raise ValueError("La descarga de Caltech-101 está incompleta. Intenta de nuevo.")
        temporal.replace(archivo)
    finally:
        temporal.unlink(missing_ok=True)
    return archivo

@lru_cache(maxsize=1)
def preparar_datos_visuales():
    imagenes = []
    # Leemos solo las cuatro clases; no extraemos el ZIP en la computadora.
    with zipfile.ZipFile(obtener_caltech()) as datos_zip:
        with datos_zip.open("caltech-101/101_ObjectCategories.tar.gz") as comprimido:
            with tarfile.open(fileobj=comprimido, mode="r|gz") as datos_tar:
                for miembro in datos_tar:
                    partes = PurePosixPath(miembro.name).parts
                    if (miembro.isfile() and len(partes) == 3 and partes[1] in CLASES
                            and partes[2].lower().endswith(".jpg")):
                        nombre, clase = partes[2], CLASES.index(partes[1])
                        imagenes.append((nombre, clase, datos_tar.extractfile(miembro).read()))

    if len(imagenes) != 232:
        raise ValueError("El archivo caltech-101.zip no tiene las 232 imágenes esperadas de estas cuatro clases.")
    imagenes.sort(key=lambda foto: (foto[1], foto[0]))
    return train_test_split(imagenes, test_size=0.20, random_state=42,
                            stratify=[foto[1] for foto in imagenes])

def foto_ejemplo():
    """La misma imagen reservada de laptop, incluida en este archivo."""
    return ("image_0006.jpg", CLASES.index("laptop"),
            _dato_incluido(_FOTO_EJEMPLO_B64, _SHA_FOTO_EJEMPLO))

# 4. Transferencia de aprendizaje. La base se congela y se ajusta la última capa.
@lru_cache(maxsize=1)
def preparar_base_visual():
    # El modo de texto puede funcionar incluso sin tener instalado PyTorch.
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    torch.set_num_threads(2)
    pesos = ResNet50_Weights.IMAGENET1K_V2
    base = resnet50(weights=pesos)
    base.requires_grad_(False)
    base.fc = torch.nn.Identity()
    base.eval()
    return base, pesos.transforms()

def preparar_imagen(archivo_imagen, transformar):
    with Image.open(archivo_imagen) as foto:
        return transformar(foto.convert("RGB"))

def extraer_caracteristicas(fotos, base, transformar):
    import torch
    bloques = []
    with torch.no_grad():
        for inicio in range(0, len(fotos), 16):
            lote = torch.stack([
                preparar_imagen(BytesIO(foto[2]), transformar)
                for foto in fotos[inicio:inicio + 16]
            ])
            bloques.append(base(lote))
    return torch.cat(bloques)

@lru_cache(maxsize=2)
def entrenar_vision(forzar=False):
    import torch
    # En la versión final la inferencia reutiliza una capa guardada y no reentrena.
    if not forzar:
        return cargar_vision_guardada()
    base, transformar = preparar_base_visual()
    fotos_entrenamiento, _ = preparar_datos_visuales()
    caracteristicas = extraer_caracteristicas(fotos_entrenamiento, base, transformar)
    etiquetas = torch.tensor([foto[1] for foto in fotos_entrenamiento])
    torch.manual_seed(42)
    capa_final = torch.nn.Linear(2048, len(CLASES))
    optimizador = torch.optim.Adam(capa_final.parameters(), lr=0.001)
    perdida = torch.nn.CrossEntropyLoss()
    print("Entrenando la capa final de ResNet50…", flush=True)

    for epoca in range(30):
        optimizador.zero_grad()
        error = perdida(capa_final(caracteristicas), etiquetas)
        error.backward()
        optimizador.step()
        if (epoca + 1) % 10 == 0:
            print(f"Época {epoca + 1}: pérdida = {error.item():.3f}", flush=True)

    CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
    temporal = MODELO_VISUAL.with_suffix(".tmp")
    torch.save({"version": 1, "clases": CLASES,
                "pesos_base": "IMAGENET1K_V2", "state_dict": capa_final.state_dict()}, temporal)
    temporal.replace(MODELO_VISUAL)
    return base, transformar, capa_final.eval()

def clasificar_imagen(archivo_imagen):
    import torch
    base, transformar, capa_final = entrenar_vision()
    tensor = preparar_imagen(archivo_imagen, transformar).unsqueeze(0)
    with torch.no_grad():
        puntuaciones = capa_final(base(tensor)).softmax(dim=1)[0]
    indice = int(puntuaciones.argmax())
    return NOMBRES[indice], float(puntuaciones[indice])

# 5. Unir la intención del texto con la clase de la foto, cuando exista.
def validar_foto(datos):
    if len(datos) > LIMITE_FOTO:
        raise ValueError("La foto debe pesar como máximo 5 MB.")
    imagen = BytesIO(datos)
    try:
        with Image.open(imagen) as foto:
            if foto.format not in ("JPEG", "PNG"):
                raise ValueError("Selecciona una foto JPG o PNG.")
            if foto.width * foto.height > 12_000_000:
                raise ValueError("La foto debe tener como máximo 12 megapíxeles.")
            foto.load()
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("No pude leer la foto. Selecciona otra imagen JPG o PNG.") from error
    imagen.seek(0)
    return imagen

def generar_respuesta(mensaje, datos_foto=None):
    # Se mantiene esta función para que escritorio y consola también usen el agente.
    return agente_soporte(mensaje, datos_foto)

def leer_foto(ruta):
    try:
        with Path(ruta).expanduser().open("rb") as archivo:
            return archivo.read(LIMITE_FOTO + 1)
    except OSError as error:
        raise ValueError("No pude abrir el archivo seleccionado.") from error

def detalle_resultado(resultado):
    servicio = resultado["entidades"]["servicio"]
    detalle = f"Intención: {resultado['intencion']} | Servicio: {servicio}"
    if resultado["clase_visual"]:
        detalle += f" | Equipo: {resultado['clase_visual']} ({resultado['puntuacion_visual']:.3f})"
    return detalle

# 6. Pruebas y métricas. Este modo no abre una ventana.
def evaluar(reales, predichas, etiquetas):
    aciertos = sum(real == predicha for real, predicha in zip(reales, predichas))
    print(f"Aciertos: {aciertos}/{len(reales)} ({aciertos / len(reales):.2%})")
    print(classification_report(reales, predichas, labels=etiquetas, digits=3, zero_division=0))
    etiquetas_matriz = etiquetas + sorted(set(predichas) - set(etiquetas))
    print("Matriz de confusión (filas reales, columnas predichas)")
    print("Orden:", ", ".join(etiquetas_matriz))
    print(confusion_matrix(reales, predichas, labels=etiquetas_matriz))

def ejecutar_pruebas(solo_texto=False):
    print("=== Clasificación de texto ===")
    reales, predichas = [], []
    errores = []
    for etiqueta, mensajes in ejemplos_prueba.items():
        for mensaje in mensajes:
            prediccion = detectar_intencion(mensaje)
            reales.append(etiqueta)
            predichas.append(prediccion)
            if etiqueta != prediccion:
                errores.append((mensaje, etiqueta, prediccion))
    evaluar(reales, predichas, list(intenciones))
    for mensaje, esperada, obtenida in errores:
        print(f"  {mensaje} | Esperada: {esperada} | Obtenida: {obtenida}")

    casos = [("Solo texto", "Quiero abrir un ticket nuevo.", None),
             ("Fuera de vocabulario", "Receta de enchiladas", None)]
    if not solo_texto:
        import torch
        print("\n=== Clasificación de imágenes ===")
        base, transformar, capa_final = entrenar_vision()
        _, fotos_prueba = preparar_datos_visuales()
        caracteristicas = extraer_caracteristicas(fotos_prueba, base, transformar)
        with torch.no_grad():
            indices = capa_final(caracteristicas).argmax(dim=1).tolist()
        reales = [NOMBRES[foto[1]] for foto in fotos_prueba]
        predichas = [NOMBRES[indice] for indice in indices]
        evaluar(reales, predichas, NOMBRES)
        for foto, real, predicha in zip(fotos_prueba, reales, predichas):
            if real != predicha:
                print(f"  {foto[0]} | Esperada: {real} | Obtenida: {predicha}")
        casos.insert(0, ("Texto con foto", MENSAJE_DEMO, foto_ejemplo()[2]))

    print("\n=== Ejemplos de conversación ===")
    for nombre, mensaje, datos in casos:
        resultado = generar_respuesta(mensaje, datos)
        print(f"\n{nombre}\nTú: {mensaje}\nTexto procesado: {resultado['texto_procesado']}")
        print(detalle_resultado(resultado))
        print(f"Asistente: {resultado['respuesta']}")

def iniciar_consola():
    print("Asistente de soporte técnico. Escribe «salir» para terminar.")
    while True:
        try:
            mensaje = input("\nTú: ").strip()
            if normalizar_texto(mensaje) == "salir":
                break
            if not mensaje:
                continue
            ruta = input("Ruta de la foto (opcional; pulsa Enter para omitir): ").strip().strip('"')
            resultado = generar_respuesta(mensaje, leer_foto(ruta) if ruta else None)
            print("Asistente:", resultado["respuesta"])
            print(detalle_resultado(resultado))
        except (EOFError, KeyboardInterrupt):
            break
        except ValueError as error:
            print(error)
        except (ImportError, RuntimeError, OSError, zipfile.BadZipFile, tarfile.TarError) as error:
            print("No se pudo completar la consulta:", error)
    print("Hasta pronto.")


# 7. Interfaz de escritorio con Tkinter.
def iniciar_ventana():
    import tkinter as tk
    from tkinter import ttk, filedialog, font
    from queue import Queue, Empty
    from threading import Thread

    ventana = tk.Tk()
    ventana.title("Asistente de soporte técnico | Proyecto final")
    ancho = min(860, ventana.winfo_screenwidth() - 45)
    alto = min(690, ventana.winfo_screenheight() - 85)
    ventana.geometry(f"{ancho}x{alto}")
    ventana.minsize(565, 480)
    ventana.configure(bg="#edf3f1")
    fuente = font.nametofont("TkDefaultFont").actual("family")
    estilo = ttk.Style(ventana)
    estilo.theme_use("clam")
    estilo.configure("TFrame", background="#edf3f1")
    estilo.configure("TLabel", background="#edf3f1", foreground="#203431")
    estilo.configure("TButton", padding=(10, 6))
    estilo.configure("Principal.TButton", background="#146a57", foreground="white")
    estilo.map("Principal.TButton", background=[("active", "#1b7d66"), ("disabled", "#a0b8b1")])

    cabecera = tk.Frame(ventana, bg="#123e35", padx=19, pady=13)
    cabecera.pack(fill="x")
    tk.Label(cabecera, text="PROYECTO FINAL  /  MESA DE AYUDA", bg="#123e35", fg="#c9e6dc",
             font=(fuente, 9, "bold"), anchor="w").pack(fill="x")
    tk.Label(cabecera, text="Asistente de soporte técnico", bg="#123e35", fg="white",
             font=(fuente, 19, "bold"), anchor="w").pack(fill="x")
    tk.Label(cabecera, text="Describe tu consulta y agrega una foto si te ayuda a mostrar el equipo.",
             bg="#123e35", fg="#f0fbf7", font=(fuente, 10), anchor="w").pack(fill="x")

    cuerpo = ttk.Frame(ventana, padding=(18, 12))
    cuerpo.pack(fill="both", expand=True)

    ttk.Label(cuerpo, text="Tu consulta", font=(fuente, 10, "bold")).pack(anchor="w")
    entrada = tk.Text(cuerpo, height=3, wrap="word", font=(fuente, 11),
                      padx=8, pady=6, relief="solid", borderwidth=1)
    entrada.pack(fill="x", pady=(4, 8))

    barra_foto = ttk.Frame(cuerpo)
    barra_foto.pack(fill="x")
    etiqueta_foto = tk.StringVar(value="Sin foto adjunta")
    estado = tk.StringVar(value="Escribe tu consulta o pulsa Cargar ejemplo.")
    ruta_foto = None
    usar_ejemplo = False
    en_proceso = False
    tareas = Queue()

    def quitar_foto():
        nonlocal ruta_foto, usar_ejemplo
        ruta_foto, usar_ejemplo = None, False
        etiqueta_foto.set("Sin foto adjunta")
        quitar.state(["disabled"])

    def elegir_foto():
        nonlocal ruta_foto, usar_ejemplo
        ruta = filedialog.askopenfilename(
            parent=ventana, title="Selecciona una foto del equipo",
            filetypes=[("Imágenes JPG o PNG", "*.jpg *.jpeg *.png")],
        )
        if ruta:
            ruta_foto, usar_ejemplo = Path(ruta), False
            etiqueta_foto.set(f"Foto: {ruta_foto.name}")
            quitar.state(["!disabled"])
            estado.set("Foto adjunta. Pulsa Consultar.")

    def cargar_ejemplo():
        nonlocal usar_ejemplo
        quitar_foto()
        usar_ejemplo = True
        entrada.delete("1.0", "end")
        entrada.insert("1.0", MENSAJE_DEMO)
        etiqueta_foto.set("Foto de ejemplo: laptop")
        quitar.state(["!disabled"])
        estado.set("Ejemplo cargado. Pulsa Consultar.")

    def habilitar_controles(habilitados):
        control = "!disabled" if habilitados else "disabled"
        for boton in (consultar, adjuntar, ejemplo, limpiar):
            boton.state([control])
        quitar.state(["!disabled" if habilitados and (ruta_foto or usar_ejemplo) else "disabled"])
        entrada.configure(state="normal" if habilitados else "disabled")

    def mostrar_resultado():
        nonlocal en_proceso
        # Solo el hilo de la ventana modifica los controles gráficos.
        try:
            texto, nombre, resultado, error = tareas.get_nowait()
        except Empty:
            ventana.after(90, mostrar_resultado)
            return

        en_proceso = False
        habilitar_controles(True)
        if error:
            estado.set(error)
            return
        chat.configure(state="normal")
        chat.insert("end", "Tú: ", "persona")
        chat.insert("end", resultado.get("mostrar_mensaje", texto)
                    + ("  [Foto: " + nombre + "]" if nombre else "") + "\n")
        chat.insert("end", "Asistente: ", "asistente")
        chat.insert("end", resultado["respuesta"] + "\n")
        chat.insert("end", detalle_resultado(resultado) + "\n\n", "detalle")
        chat.configure(state="disabled")
        chat.see("end")
        entrada.delete("1.0", "end")
        quitar_foto()
        estado.set("Consulta completada. Puedes escribir otra.")
        entrada.focus_set()

    def enviar(evento=None):
        nonlocal en_proceso
        if en_proceso:
            return "break"
        texto = entrada.get("1.0", "end-1c").strip()
        if not texto:
            estado.set("Escribe una consulta antes de enviarla.")
            entrada.focus_set()
            return "break"
        ruta, con_ejemplo = ruta_foto, usar_ejemplo
        en_proceso = True
        habilitar_controles(False)
        estado.set("Preparando o analizando la foto; la primera vez puede tardar." if ruta or con_ejemplo
                   else "Consultando al asistente…")

        def procesar():
            # Descargar y entrenar en segundo plano mantiene la ventana disponible.
            nombre = "Laptop de ejemplo" if con_ejemplo else (ruta.name if ruta else None)
            try:
                datos = foto_ejemplo()[2] if con_ejemplo else (leer_foto(ruta) if ruta else None)
                resultado = generar_respuesta(texto, datos)
                tareas.put((texto, nombre, resultado, None))
            except ValueError as error:
                tareas.put((texto, nombre, None, str(error)))
            except ImportError:
                tareas.put((texto, nombre, None, "Instala PyTorch y torchvision para analizar fotos."))
            except Exception as error:
                print(f"No se pudo completar la consulta: {error}", file=sys.stderr)
                tareas.put((texto, nombre, None,
                            "No se pudo analizar la foto. Revisa la conexión y la terminal; también puedes quitarla."))

        Thread(target=procesar, daemon=True).start()
        ventana.after(90, mostrar_resultado)
        return "break"

    def limpiar_chat():
        chat.configure(state="normal")
        chat.delete("1.0", "end")
        chat.configure(state="disabled")
        entrada.delete("1.0", "end")
        quitar_foto()
        estado.set("Conversación limpia. Escribe una nueva consulta.")
        entrada.focus_set()

    adjuntar = ttk.Button(barra_foto, text="Adjuntar foto", command=elegir_foto)
    adjuntar.pack(side="left")
    quitar = ttk.Button(barra_foto, text="Quitar foto", command=quitar_foto)
    quitar.pack(side="left", padx=6)
    ttk.Label(barra_foto, textvariable=etiqueta_foto, width=34).pack(side="left", fill="x", expand=True)
    ttk.Label(cuerpo, text="Foto opcional: JPG o PNG, hasta 5 MB. Evita contraseñas y datos personales.",
              font=(fuente, 9)).pack(anchor="w", pady=(4, 9))

    acciones = ttk.Frame(cuerpo)
    acciones.pack(fill="x")
    consultar = ttk.Button(acciones, text="Consultar", command=enviar, style="Principal.TButton")
    consultar.pack(side="left")
    ejemplo = ttk.Button(acciones, text="Cargar ejemplo", command=cargar_ejemplo)
    ejemplo.pack(side="left", padx=6)
    limpiar = ttk.Button(acciones, text="Limpiar chat", command=limpiar_chat)
    limpiar.pack(side="left")
    ttk.Label(cuerpo, textvariable=estado, wraplength=ancho - 55).pack(anchor="w", pady=(7, 10))
    ttk.Label(cuerpo, text="Conversación", font=(fuente, 10, "bold")).pack(anchor="w", pady=(0, 4))

    cuadro_chat = ttk.Frame(cuerpo)
    cuadro_chat.pack(fill="both", expand=True)
    scroll = ttk.Scrollbar(cuadro_chat, orient="vertical")
    scroll.pack(side="right", fill="y")
    chat = tk.Text(cuadro_chat, height=8, wrap="word", state="disabled", font=(fuente, 10),
                   padx=10, pady=8, relief="solid", borderwidth=1, yscrollcommand=scroll.set)
    chat.pack(side="left", fill="both", expand=True)
    scroll.configure(command=chat.yview)
    chat.tag_configure("persona", foreground="#184959", font=(fuente, 10, "bold"))
    chat.tag_configure("asistente", foreground="#13604c", font=(fuente, 10, "bold"))
    chat.tag_configure("detalle", foreground="#526466", font=(fuente, 9))

    quitar_foto()
    entrada.bind("<Control-Return>", enviar)
    entrada.focus_set()
    ventana.mainloop()


# 8. Agente reactivo del proyecto final.
# Esta sección es nueva; reutiliza los datos, NLP y visión de las secciones 1 a 7.
import hmac
import json
import logging
import time
from collections import Counter, deque
from datetime import datetime, timezone
from threading import BoundedSemaphore, Lock
from uuid import uuid4

VERSION_FINAL = "3.1.1-unico"
UMBRAL_VISUAL = 0.60  # Heurística de revisión; no es una probabilidad calibrada.
PATRON_CREDENCIAL = re.compile(
    r"(?:contrasena|password|clave|codigo\s+(?:mfa|otp)|token)\s*(?:es\s+|[:=]\s*)\S+"
)


def cargar_vision_guardada():
    """Usa la capa incluida o un reentrenamiento propio guardado en caché."""
    import torch
    base, transformar = preparar_base_visual()
    capa = torch.nn.Linear(2048, len(CLASES))
    if MODELO_VISUAL.is_file():
        estado = torch.load(MODELO_VISUAL, map_location="cpu", weights_only=True)
        if (estado.get("version") != 1 or estado.get("clases") != CLASES
                or estado.get("pesos_base") != "IMAGENET1K_V2"):
            raise ValueError("La capa reentrenada en caché no corresponde a esta versión.")
        capa.load_state_dict(estado["state_dict"])
    else:
        # Solo números float32: los datos incluidos no son código ni pickle.
        datos = _dato_incluido(_CAPA_VISUAL_B64, _SHA_CAPA_VISUAL)
        n = (2048 + 1) * len(CLASES)
        numeros = torch.tensor(struct.unpack("<" + str(n) + "f", datos), dtype=torch.float32)
        capa.load_state_dict({"weight": numeros[:2048 * len(CLASES)].reshape(len(CLASES), 2048),
                              "bias": numeros[2048 * len(CLASES):]})
    return base, transformar, capa.eval()


def servicios_en_mensaje(mensaje):
    limpio = normalizar_texto(mensaje)
    return [servicio for servicio, claves in catalogo_servicios.items()
            if servicio != "mesa de ayuda" and any(
                re.search(r"\b" + re.escape(clave) + r"\b", limpio) for clave in claves)]


def agente_soporte(mensaje, datos_foto=None):
    """Percibe texto/foto, aplica políticas y entrega una acción y una respuesta.

    Es reactivo: no llama a un LLM, no modifica cuentas y no aprende del historial.
    Las decisiones se devuelven con códigos explícitos para poder verificarlas.
    """
    if not isinstance(mensaje, str) or not mensaje.strip():
        raise ValueError("Escribe una consulta antes de enviarla.")
    mensaje = mensaje.strip()
    if len(mensaje) > 600:
        raise ValueError("Describe un problema en hasta 600 caracteres.")
    limpio = normalizar_texto(mensaje)
    resultado = {"intencion": "desconocida", "entidades": {"servicio": "no especificado"},
                 "texto_procesado": "", "clase_visual": None, "puntuacion_visual": None,
                 "accion": "orientar", "regla": "R5_ORIENTACION",
                 "advertencia": None, "mostrar_mensaje": mensaje}

    # R1: evitar que una credencial detectada se repita en pantalla o historial.
    if PATRON_CREDENCIAL.search(limpio):
        resultado.update(accion="proteger_datos", regla="R1_CREDENCIAL",
                         mostrar_mensaje="[Consulta con posible credencial omitida]",
                         respuesta="No compartas contraseñas, tokens ni códigos de acceso. "
                         "Si ya expusiste una credencial, usa el canal oficial para cambiarla. "
                         "Reformula tu consulta sin ese dato.")
        return resultado

    # R2: derivación prioritaria ante indicadores concretos de riesgo.
    riesgos = ("sale humo", "olor a quemado", "bateria hinchada", "ransomware",
               "archivos cifrados", "correo sospechoso", "phishing")
    if any(riesgo in limpio for riesgo in riesgos):
        resultado.update(accion="derivar_soporte", regla="R2_RIESGO",
                         respuesta="Este caso requiere revisión de la mesa de TI o seguridad. "
                         "Evita manipular el equipo o abrir enlaces y archivos sospechosos. "
                         "Contacta al canal oficial e indica qué observaste. No envíes credenciales.")
        return resultado

    # R3: procesar el texto con el mismo clasificador de la Fase 2.
    # Los comandos del menú deben ser estables aunque el modelo prefiera otra clase.
    intencion = "ayuda" if limpio in ("ayuda", "menu", "opciones", "temas disponibles") else detectar_intencion(mensaje)
    entidades = detectar_entidades(mensaje)
    resultado.update(intencion=intencion, entidades=entidades,
                     texto_procesado=preparar_texto(mensaje))
    varios = servicios_en_mensaje(mensaje)
    if intencion == "desconocida" or (len(varios) > 1 and intencion not in
                                       ("crear_ticket", "consultar_seguimiento")):
        resultado.update(accion="pedir_aclaracion", regla="R3_ACLARACION",
                         respuesta="Describe un solo problema de soporte e indica si es de Wi-Fi, "
                         "internet, cuenta, correo o impresora. También puedes escribir ayuda.")
    else:
        resultado["respuesta"] = intenciones[intencion]["respuestas"][0].format(**entidades)
        if intencion in ("crear_ticket", "consultar_seguimiento", "recuperar_contrasena"):
            resultado.update(accion="derivar_soporte", regla="R4_CANAL_OFICIAL")

    # R6: visión es opcional. La política no altera la predicción bruta del modelo.
    if datos_foto is not None:
        clase, puntuacion = clasificar_imagen(validar_foto(datos_foto))
        resultado.update(clase_visual=clase, puntuacion_visual=puntuacion)
        if puntuacion < UMBRAL_VISUAL:
            resultado["advertencia"] = "La puntuación visual es baja; confirma el tipo de equipo."
            if resultado["accion"] == "orientar":
                resultado.update(accion="confirmar_equipo", regla="R6_REVISION_VISUAL")
            resultado["respuesta"] += (f" La foto sugiere {clase}, pero conviene confirmar "
                                       "el equipo con soporte o enviar una foto más clara.")
        else:
            resultado["respuesta"] += f" La foto sugiere {clase}. {orientaciones[clase]}"
        resultado["respuesta"] += " La foto no diagnostica la falla ni confirma el tipo de equipo."
    return resultado


# 9. API REST con Flask. Streamlit consume esta API por HTTP, sin importar modelos.
def crear_api(token=None, cargar_vision=True):
    from flask import Flask, g, jsonify, request, send_file
    from werkzeug.exceptions import HTTPException

    token = token or os.getenv("SOPORTE_API_TOKEN", "")
    if len(token) < 24:
        raise ValueError("Configura SOPORTE_API_TOKEN con al menos 24 caracteres aleatorios.")
    app = Flask(__name__)
    # Límite total del formulario, además de los 5 MB del contenido de la foto.
    app.config.update(MAX_CONTENT_LENGTH=5_300_000, MAX_FORM_MEMORY_SIZE=650_000)
    app.json.ensure_ascii = False
    entrenar_texto()
    app.config["VISION_LISTA"] = False
    if cargar_vision:
        try:
            entrenar_vision()
            app.config["VISION_LISTA"] = True
        except Exception:
            logging.getLogger("soporte").warning("vision_no_disponible")

    # Registros agregados en RAM. Nunca se registra mensaje, foto, token o IP.
    bloqueo, capacidad = Lock(), BoundedSemaphore(2)
    app.extensions["soporte_capacidad"] = capacidad
    estadisticas = {"inicio": time.monotonic(), "codigos": Counter(),
                    "duraciones": deque(maxlen=500), "consultas": 0,
                    "consultas_con_foto": 0, "acciones": Counter()}
    app.extensions["soporte_metricas"] = estadisticas

    @app.before_request
    def antes_de_solicitud():
        g.inicio = time.perf_counter()
        g.request_id = uuid4().hex[:16]
        # Salud no expone métricas internas ni necesita el secreto del cliente.
        if request.path == "/salud":
            return None
        autorizado = request.headers.get("Authorization", "")
        if not hmac.compare_digest(autorizado.encode("utf-8"), ("Bearer " + token).encode("utf-8")):
            return jsonify(error="No autorizado.", request_id=g.request_id), 401

    @app.after_request
    def despues_de_solicitud(respuesta):
        duracion = (time.perf_counter() - g.inicio) * 1000
        with bloqueo:
            estadisticas["codigos"][str(respuesta.status_code)] += 1
            estadisticas["duraciones"].append(duracion)
        respuesta.headers["X-Request-ID"] = g.request_id
        respuesta.headers["Cache-Control"] = "no-store"
        respuesta.headers["X-Content-Type-Options"] = "nosniff"
        # No escribir rutas aportadas por usuarios: solo el endpoint reconocido.
        logging.getLogger("soporte").info(json.dumps(
            {"request_id": g.request_id, "endpoint": request.endpoint or "no_encontrado",
             "codigo": respuesta.status_code, "duracion_ms": round(duracion, 2)}))
        return respuesta

    @app.errorhandler(Exception)
    def error_controlado(error):
        if isinstance(error, HTTPException):
            codigo = error.code
            mensajes = {400: "Solicitud no válida. Revisa el texto y la foto.",
                        404: "Ruta no disponible.", 405: "Método no permitido.",
                        413: "La solicitud supera el tamaño permitido.",
                        415: "Envía JSON o un formulario con una foto JPG o PNG."}
            return jsonify(error=mensajes.get(codigo, "No se pudo procesar la solicitud."),
                           request_id=g.request_id), codigo
        if isinstance(error, ValueError):
            return jsonify(error=str(error), request_id=g.request_id), 400
        # No devolver traceback ni detalles de rutas internas.
        logging.getLogger("soporte").error("error_interno request_id=%s", g.request_id)
        return jsonify(error="No se pudo completar la consulta. Intenta de nuevo o quita la foto.",
                       request_id=g.request_id), 500

    @app.get("/salud")
    def salud():
        return jsonify(estado="listo", version=VERSION_FINAL, texto_listo=True,
                       vision_lista=app.config["VISION_LISTA"])

    @app.post("/api/v1/consulta")
    def consulta():
        foto = None
        if request.is_json:
            contenido = request.get_json()
            if not isinstance(contenido, dict):
                raise ValueError("La solicitud JSON debe ser un objeto con mensaje.")
            mensaje = contenido.get("mensaje")
        elif request.mimetype == "multipart/form-data":
            mensaje = request.form.get("mensaje")
            if (len(request.files) > 1 or set(request.files) - {"imagen"}
                    or len(request.files.getlist("imagen")) > 1):
                raise ValueError("Adjunta solo una imagen con el campo imagen.")
            archivo = request.files.get("imagen")
            if archivo is not None:
                foto = archivo.stream.read(LIMITE_FOTO + 1)
                validar_foto(foto)
        else:
            from werkzeug.exceptions import UnsupportedMediaType
            raise UnsupportedMediaType()
        if not isinstance(mensaje, str) or not mensaje.strip() or len(mensaje.strip()) > 600:
            raise ValueError("Escribe una consulta de 1 a 600 caracteres.")
        if foto is not None and not app.config["VISION_LISTA"]:
            return jsonify(error="Visión no disponible. Consulta sin foto o pide preparar el modelo.",
                           request_id=g.request_id), 503
        if not capacidad.acquire(blocking=False):
            r = jsonify(error="El asistente está ocupado. Intenta de nuevo en unos segundos.",
                        request_id=g.request_id)
            r.headers["Retry-After"] = "3"
            return r, 429
        try:
            resultado = agente_soporte(mensaje, foto)
        finally:
            capacidad.release()
        with bloqueo:
            estadisticas["consultas"] += 1
            estadisticas["consultas_con_foto"] += int(foto is not None)
            estadisticas["acciones"][resultado["accion"]] += 1
        resultado.update(request_id=g.request_id, version=VERSION_FINAL)
        return jsonify(resultado)

    @app.get("/api/v1/ejemplo")
    def ejemplo():
        if not app.config["VISION_LISTA"]:
            return jsonify(error="Ejemplo visual no disponible.", request_id=g.request_id), 503
        return send_file(BytesIO(foto_ejemplo()[2]), mimetype="image/jpeg",
                         download_name="laptop_ejemplo.jpg", max_age=0)

    @app.get("/api/v1/metricas")
    def metricas():
        with bloqueo:
            valores = sorted(estadisticas["duraciones"])
            copia = {"codigos_http": dict(estadisticas["codigos"]),
                     "consultas": estadisticas["consultas"],
                     "consultas_con_foto": estadisticas["consultas_con_foto"],
                     "acciones": dict(estadisticas["acciones"])}
        copia.update(tiempo_activo_s=round(time.monotonic() - estadisticas["inicio"], 2),
                     ventana=len(valores),
                     media_ms=round(sum(valores) / len(valores), 2) if valores else 0,
                     p95_ms=round(valores[max(0, __import__("math").ceil(.95 * len(valores))-1)], 2)
                     if valores else 0,
                     vision_lista=app.config["VISION_LISTA"])
        return jsonify(copia)

    return app


def iniciar_api(host="127.0.0.1", puerto=5000):
    from waitress import serve
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    api = crear_api()
    print(f"API lista en http://{host}:{puerto}; usa /salud para verificar.", flush=True)
    # WSGI real, sin debug ni reloader. Válido también en Windows.
    serve(api, host=host, port=puerto, threads=4, max_request_body_size=5_300_000)


def preparar_entrega_visual():
    """Solo se reentrena cuando el usuario selecciona --entrenar."""
    entrenar_vision.cache_clear()
    entrenar_vision(forzar=True)
    entrenar_vision.cache_clear()
    print("Capa visual reentrenada y guardada en:", MODELO_VISUAL)





def detener_api_streamlit(recurso):
    """Libera el servidor cuando se descarta el recurso de Streamlit."""
    servidor = recurso["servidor"]
    servidor.task_dispatcher.shutdown(timeout=2)
    servidor.close()
    recurso["hilo"].join(timeout=2)


def api_streamlit_activa(recurso):
    return recurso["hilo"].is_alive()


def crear_api_streamlit(token_configurado=""):
    """API interna para `streamlit run`, sin abrir otro proceso de Streamlit."""
    import secrets
    from threading import Thread
    import requests
    from waitress import create_server

    token = token_configurado or secrets.token_urlsafe(32)
    if len(token) < 24:
        raise ValueError("SOPORTE_API_TOKEN debe tener al menos 24 caracteres; corrige ese valor o elimínalo para usar una clave automática.")
    api = crear_api(token=token)
    # El sistema elige un puerto y Waitress lo reserva antes de iniciar el hilo.
    # Solo escucha en este servidor; el navegador sigue usando Streamlit.
    servidor = create_server(api, host="127.0.0.1", port=0, threads=4,
                             max_request_body_size=5_300_000)
    hilo = Thread(target=servidor.run, name="soporte-api-interna", daemon=True)
    recurso = {"url": f"http://127.0.0.1:{servidor.effective_port}",
               "token": token, "servidor": servidor, "hilo": hilo}
    hilo.start()
    try:
        with requests.Session() as cliente:
            cliente.trust_env = False
            limite = time.monotonic() + 10
            while hilo.is_alive() and time.monotonic() < limite:
                try:
                    r = cliente.get(recurso["url"] + "/salud", timeout=1)
                    if r.status_code == 200 and r.json().get("texto_listo"):
                        return recurso
                except (requests.RequestException, ValueError):
                    pass
                time.sleep(0.1)
        raise RuntimeError("El servicio interno no pudo iniciar. Revisa los registros de Streamlit.")
    except Exception:
        detener_api_streamlit(recurso)
        raise


# Interfaz web del mismo archivo. Siempre consume Flask por HTTP.
def iniciar_interfaz_streamlit():
    import os
    import requests
    import streamlit as st

    st.set_page_config(page_title="Soporte técnico inteligente", page_icon="💬", layout="wide")


    def configuracion(nombre, predeterminado=""):
        valor = os.getenv(nombre)
        if valor is not None:
            return valor
        try:
            return st.secrets.get(nombre, predeterminado)
        except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
            return predeterminado


    API_URL = configuracion("SOPORTE_API_URL").strip().rstrip("/")
    TOKEN = configuracion("SOPORTE_API_TOKEN").strip()

    @st.cache_resource(show_spinner="Preparando el servicio de soporte…",
                       validate=api_streamlit_activa, on_release=detener_api_streamlit,
                       max_entries=1)
    def servicio_integrado(token_configurado):
        return crear_api_streamlit(token_configurado)

    if not API_URL:
        try:
            servicio = servicio_integrado(TOKEN)
            API_URL, TOKEN = servicio["url"], servicio["token"]
        except (ImportError, OSError, RuntimeError, ValueError):
            logging.getLogger("soporte").exception("inicio_api_interna_fallido")
            st.error("No se pudo iniciar el servicio interno. Verifica requirements.txt y los registros en Manage app. Si configuraste SOPORTE_API_TOKEN, debe tener al menos 24 caracteres.")
            st.stop()
    HEADERS = {"Authorization": "Bearer " + TOKEN}


    def solicitar(metodo, ruta, **kwargs):
        """No reintentar automáticamente POST: evita duplicar consultas."""
        try:
            r = requests.request(metodo, API_URL + ruta, headers=HEADERS,
                                 timeout=(5, 60), allow_redirects=False, **kwargs)
            if r.status_code != 200:
                try:
                    datos = r.json()
                    detalle = datos.get("error", "La operación no pudo completarse.")
                    referencia = datos.get("request_id", "")
                except ValueError:
                    detalle, referencia = "El servicio devolvió una respuesta no válida.", ""
                raise RuntimeError(f"{detalle}" + (f" Referencia: {referencia}." if referencia else ""))
            return r
        except requests.Timeout as error:
            raise RuntimeError("El servicio tardó demasiado. Intenta de nuevo o consulta sin foto.") from error
        except requests.RequestException as error:
            raise RuntimeError("No se pudo contactar al asistente. Revisa el estado del servicio.") from error


    if "historial" not in st.session_state:
        st.session_state.historial = []
        st.session_state.formulario = 0

    st.markdown("**PROYECTO FINAL · MESA DE AYUDA**")
    st.title("Asistente de soporte técnico")
    st.write("Describe una falla. Puedes añadir una foto del equipo para recibir una orientación inicial.")
    st.caption("Wi-Fi, internet, cuentas, correo, impresoras y orientación sobre tickets.")

    with st.sidebar:
        st.subheader("Antes de consultar")
        st.write("Evita contraseñas, códigos de acceso, rostros y datos personales en las fotos.")
        st.write("La foto identifica un posible equipo; no diagnostica daños. No se crean tickets ni se cambian cuentas.")
        if st.button("Verificar servicio", use_container_width=True):
            try:
                salud = solicitar("GET", "/salud").json()
                st.success("Texto disponible.")
                st.info("Visión disponible." if salud["vision_lista"] else "Visión no disponible; puedes consultar sin foto.")
            except (RuntimeError, ValueError, KeyError) as error:
                st.error(str(error) if isinstance(error, RuntimeError) else "No se pudo interpretar el estado del servicio.")
        if st.button("Limpiar conversación", use_container_width=True):
            st.session_state.historial = []
            st.session_state.formulario += 1
            st.rerun()
        if st.checkbox("Mostrar monitoreo", key="mostrar_monitoreo"):
            st.caption("Resumen agregado de la API; sin mensajes ni fotos. Se reinicia al reiniciar el servidor.")
            if st.button("Actualizar métricas"):
                try:
                    m = solicitar("GET", "/api/v1/metricas").json()
                    st.metric("Consultas atendidas", m["consultas"])
                    st.metric("Con foto", m["consultas_con_foto"])
                    st.metric("p95 del servidor (ms)", m["p95_ms"])
                    st.json({"HTTP": m["codigos_http"], "acciones": m["acciones"]})
                except (RuntimeError, ValueError, KeyError):
                    st.error("No se pudieron obtener las métricas.")

    if not TOKEN:
        st.error("Configuraste una API externa. Agrega su SOPORTE_API_TOKEN en Secrets o elimina SOPORTE_API_URL para usar el servicio integrado.")
        st.stop()

    col_chat, col_ayuda = st.columns([3, 1], gap="large")
    with col_ayuda:
        st.subheader("Cómo probarlo")
        st.write("1. Describe un solo problema.\n2. Adjunta una foto si es útil.\n3. Pulsa Consultar.")
        st.write("El ejemplo usa una foto de laptop de Caltech-101 y una consulta sobre Outlook.")
        st.caption("La conversación se conserva solo en esta sesión del navegador. Cada consulta se analiza por separado.")

    with col_chat:
        for intercambio in st.session_state.historial:
            with st.chat_message("user"):
                st.write(intercambio["mensaje"])
                if intercambio.get("con_foto"):
                    st.caption("Se adjuntó una foto a esta consulta.")
            r = intercambio["resultado"]
            with st.chat_message("assistant"):
                st.write(r["respuesta"])
                if r.get("advertencia"):
                    st.warning(r["advertencia"])
                with st.expander("Ver cómo se atendió"):
                    st.write("Intención:", r["intencion"])
                    st.write("Servicio:", r["entidades"]["servicio"])
                    st.write("Acción del agente:", r["accion"])
                    if r["clase_visual"]:
                        st.write("Equipo propuesto:", r["clase_visual"])
                        st.write("Puntuación visual:", f"{r['puntuacion_visual']:.3f}")
                    st.caption("Referencia de la consulta: " + r["request_id"])

        clave = str(st.session_state.formulario)
        with st.form("consulta_" + clave, clear_on_submit=False):
            mensaje = st.text_area("Describe el problema", max_chars=600, height=95,
                                   placeholder="Ejemplo: No puedo abrir Outlook.", key="texto_"+clave)
            foto = st.file_uploader("Foto opcional (JPG o PNG, hasta 5 MB)", type=["jpg", "jpeg", "png"],
                                    key="foto_"+clave)
            st.caption("La imagen debe tener hasta 12 megapíxeles. Tipos: cámara, teléfono, audífonos o laptop.")
            consultar = st.form_submit_button("Consultar", type="primary", use_container_width=True)
        ejemplo = st.button("Probar ejemplo con foto", use_container_width=True)

        if consultar or ejemplo:
            try:
                if ejemplo:
                    mensaje = "No puedo abrir Outlook. Adjunto la foto de mi equipo."
                    with st.spinner("Cargando la foto del ejemplo…"):
                        datos_foto = solicitar("GET", "/api/v1/ejemplo").content
                else:
                    datos_foto = foto.getvalue() if foto else None
                if not mensaje.strip():
                    raise RuntimeError("Escribe una consulta antes de enviarla.")
                if datos_foto is not None and len(datos_foto) > 5_000_000:
                    raise RuntimeError("La foto debe pesar como máximo 5 MB.")
                with st.spinner("Consultando al asistente…"):
                    if datos_foto is None:
                        respuesta = solicitar("POST", "/api/v1/consulta", json={"mensaje": mensaje})
                    else:
                        respuesta = solicitar("POST", "/api/v1/consulta", data={"mensaje": mensaje},
                                              files={"imagen": ("consulta.jpg", datos_foto, "application/octet-stream")})
                    resultado = respuesta.json()
                    if not isinstance(resultado, dict) or not all(k in resultado for k in
                         ("respuesta", "accion", "regla", "intencion", "entidades", "mostrar_mensaje", "request_id")):
                        raise ValueError("Respuesta incompleta")
                # No se conservan fotos ni la consulta original si se detectó una credencial.
                st.session_state.historial.append({"mensaje": resultado["mostrar_mensaje"],
                                                  "resultado": resultado, "con_foto": datos_foto is not None})
                st.session_state.historial = st.session_state.historial[-10:]
                st.session_state.formulario += 1
                st.rerun()
            except RuntimeError as error:
                st.error(str(error))
            except (ValueError, KeyError):
                st.error("El servicio devolvió un resultado no válido. Puedes intentarlo nuevamente.")



def evaluar_y_guardar(solo_texto=False):
    """Guarda predicciones reales y métricas en la caché, sin archivos fuente adicionales."""
    from importlib.metadata import version
    import platform
    from sklearn.metrics import accuracy_score

    def resumir(reales, predichas, clases):
        orden = clases + sorted(set(predichas) - set(clases))
        return {"n": len(reales), "aciertos": sum(a == b for a, b in zip(reales, predichas)),
                "accuracy": accuracy_score(reales, predichas),
                "reporte": classification_report(reales, predichas, labels=clases,
                                                output_dict=True, zero_division=0),
                "orden_matriz": orden,
                "matriz": confusion_matrix(reales, predichas, labels=orden).tolist()}

    datos = {"fecha_utc": datetime.now(timezone.utc).isoformat(),
             "python": platform.python_version(), "version_aplicacion": VERSION_FINAL,
             "versiones": {p: version(p) for p in ("nltk", "scikit-learn", "pillow")}}
    casos = []
    for etiqueta, mensajes in ejemplos_prueba.items():
        for mensaje in mensajes:
            agente = agente_soporte(mensaje)
            casos.append({"mensaje": mensaje, "esperada": etiqueta,
                          "prediccion_modelo": detectar_intencion(mensaje),
                          "prediccion_agente": agente["intencion"], "accion": agente["accion"],
                          "respuesta": agente["respuesta"]})
    datos["texto"] = resumir([c["esperada"] for c in casos],
                              [c["prediccion_modelo"] for c in casos], list(intenciones))
    datos["texto"].update(casos=casos, vocabulario=len(entrenar_texto()[0].vocabulary_),
                           n_entrenamiento=sum(len(v["ejemplos"]) + len(ejemplos_nuevos[k])
                                               for k, v in intenciones.items()))
    datos["chatbot"] = {"n": len(casos), "respuestas_no_vacias": sum(bool(c["respuesta"]) for c in casos),
                        "intenciones_correctas": sum(c["esperada"] == c["prediccion_agente"] for c in casos),
                        "cobertura_intencion": sum(c["prediccion_agente"] != "desconocida" for c in casos) / len(casos),
                        "aclaraciones": sum(c["accion"] == "pedir_aclaracion" for c in casos),
                        "satisfaccion": None, "resolucion_real": None}
    if not solo_texto:
        import torch
        datos["versiones"].update(torch=version("torch"), torchvision=version("torchvision"))
        base, transformar, capa = entrenar_vision()
        entrenamiento, prueba = preparar_datos_visuales()
        caracteristicas = extraer_caracteristicas(prueba, base, transformar)
        with torch.no_grad():
            probabilidades = capa(caracteristicas).softmax(dim=1)
            indices = probabilidades.argmax(dim=1).tolist()
        reales = [NOMBRES[f[1]] for f in prueba]
        predichas = [NOMBRES[i] for i in indices]
        datos["vision"] = resumir(reales, predichas, NOMBRES)
        datos["vision"].update(n_entrenamiento=len(entrenamiento), semilla=42,
            casos=[{"archivo": CLASES[f[1]] + "/" + f[0], "real": real, "prediccion": predicha,
                    "puntuacion": float(probabilidades[n, indices[n]])}
                   for n, (f, real, predicha) in enumerate(zip(prueba, reales, predichas))])
        datos["demo_multimodal"] = agente_soporte(MENSAJE_DEMO, foto_ejemplo()[2])
    carpeta = CARPETA_CACHE / "evidencias"
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / "metricas_proyecto_final.json"
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Texto:", datos["texto"]["aciertos"], "/", datos["texto"]["n"])
    if "vision" in datos:
        print("Visión:", datos["vision"]["aciertos"], "/", datos["vision"]["n"])
    print("Métricas y predicciones guardadas en:", ruta)
    return ruta



# Datos incluidos: capa final entrenada y ejemplo de Caltech-101.
# Estas cadenas contienen datos numéricos e imagen, no archivos de código.
def _dato_incluido(cadena, sha_esperado):
    datos = zlib.decompress(base64.b64decode(cadena, validate=True))
    if hashlib.sha256(datos).hexdigest() != sha_esperado:
        raise ValueError("Los datos incluidos en el archivo fueron modificados o están incompletos.")
    return datos

_SHA_CAPA_VISUAL = "36085e1803dd2f2a8ac7f499613170bd13753347eeda22419e3691d37700cad6"
_CAPA_VISUAL_B64 = (
    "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"
    "7s518PK2KwjGNoBFTh7GWqlTOq/FZmef5FLDw/kVG/7Cmpw74Gzch1J9O9BB+hVE3gkBDZdO7G735PEkocZrPdrXJ0iWqy+i+agP"
    "KOOpTq3mmmTwMw29psli7Ksk7trzCvD7/hd2jLKisHYVFqAVzPedmInHQZTk+S1c6dRr3POgpxhAn9Grt4V/9VedMssncQPd7+BI"
    "wSOUzJ6Hq7xzIMDZhlm6laDabAd21OETXy5pSaPKFSjihAabZiZVnv+fPcXvLURnNTFy8XLmv/60Zno3noHDPGG86peMIdNdGalL"
    "kWr9CKf3fcVLsYYk1C1Dl1/9goa+Lkx2WwmT1tShQUsjJL/5glKCRtj+2ZCqHJ9DrnYSN7DVjnSHmrH5wU1edKkD//zFOJxw+y9f"
    "raVHq884YsdLV7bjuBsVq/7m5NyW44ZpudjlbUrns00pxV2WddrGYL5tLZxXdSDXnDS+5YsibVgrwNTnjLh6Wgt8mGaF0rUOuPXu"
    "U+x80Qo7XkyGcTIBqHCmAG5IjcwkdQ2Wp5SEk6vMyHwGYx9FJaj/3QP+UuIPXBaXUz6qLRIvXm/AzMWnUW6gHVsEh/G8qx1b0GvI"
    "rDe14MB8U89sZUTP9LmwR1+S2ryFWVGAKG2YrMo27+r3vDb+JSSu0qVj40SZ0YWW8tm3VuPrr8LU9siKnr7vRZluZfIqmwA3podw"
    "Yad34PXzyO25HoOrVtlSzeL7ULj2O+b+1cNokWIY/6sJlT9E8Q1ZJ7H2tgVv8OYs1OmoY79JOn49lQOCwcfgmUw6b8ERhspaoJOH"
    "K7dIR47WdIjCcPQ1dC27i0pfLuKyAmmyZG186/5KWGcaDveW6OCFe1Z0b1IsBEAR9umkoesmDzw5ijh/uQGMOCpKd8vX8xnaP+FL"
    "yhC6uezC5JJqvJe3jG+/vxQ3ZWvRFT9HFoKvcLjzBuSd+gMpJ+aWx9z/A9p5PrT70CdMTwcm8ygUBBVG3vPhKGetrEgZk4cwI/AH"
    "PDqhxhQXerMJjySx2L4S65/IobqLK5YfdYJbJ2Zh8VQjcCsSRK14GbrXHo2pMwpRp3QGru17CtdsLOijlxV6cnr4tnEeXJovTy6b"
    "TKmt9zVa7SyF8KFylBarRueV3/DBHnkWf+8ZUJYAFd76jmU9kbh45298Hl7GPZiTgofrLemzwkS8YbebP1OsRH+0lemm0D9um6oA"
    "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"
)

_SHA_FOTO_EJEMPLO = "889de209773bb6955863ec0fe4f54862f15c1d8506b15276673314983c8d45ff"
_FOTO_EJEMPLO_B64 = (
    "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"
    "e1YMpWIshnIC/zmd+gv33/8PtLDlNw=="
)


# 10. Arranque integrado: un archivo fuente, dos servicios locales.
def ejecutado_por_streamlit():
    """Evita que cada rerun vuelva a lanzar servidores."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx(suppress_warning=True) is not None
    except ImportError:
        return False


def _puerto_disponible(preferido, excluir=()):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", preferido if preferido not in excluir else 0))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _esperar_servicio(url, proceso, segundos=300):
    import requests
    cliente = requests.Session()
    cliente.trust_env = False  # Las conexiones locales no pasan por un proxy.
    limite = time.monotonic() + segundos
    while time.monotonic() < limite:
        if proceso.poll() is not None:
            raise RuntimeError("El servicio terminó al iniciar. Revisa la instalación de las librerías.")
        try:
            r = cliente.get(url, timeout=1)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.2)
    raise RuntimeError("El servicio tardó demasiado al iniciar. Revisa la conexión y vuelve a ejecutar el archivo.")


def iniciar_aplicacion_integrada(puerto_api=5000, puerto_web=8501, abrir=True):
    """Inicia Flask y Streamlit con el mismo .py; cierra ambos con Ctrl+C."""
    import importlib.util
    import secrets
    import signal
    import subprocess
    import webbrowser

    for paquete in ("streamlit", "flask", "waitress", "requests"):
        if importlib.util.find_spec(paquete) is None:
            raise RuntimeError("Falta la librería " + paquete + ". Instala las dependencias indicadas al inicio de este archivo.")
    archivo = str(Path(__file__).resolve())
    api_port = _puerto_disponible(puerto_api)
    web_port = _puerto_disponible(puerto_web, excluir=(api_port,))
    token = os.getenv("SOPORTE_API_TOKEN") or secrets.token_urlsafe(32)
    if len(token) < 24:
        raise ValueError("SOPORTE_API_TOKEN debe tener al menos 24 caracteres; elimina ese valor o genera uno seguro.")
    entorno = os.environ.copy()
    entorno.update(SOPORTE_API_TOKEN=token, SOPORTE_API_URL=f"http://127.0.0.1:{api_port}")
    procesos = []
    manejador_anterior = signal.getsignal(signal.SIGTERM)

    def terminar_desde_senal(numero, marco):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, terminar_desde_senal)
    try:
        print("Iniciando el asistente. La primera ejecución puede descargar los pesos de ResNet50 (aprox. 100 MB).", flush=True)
        api = subprocess.Popen([sys.executable, archivo, "--api", "--puerto", str(api_port)], env=entorno)
        procesos.append(api)
        _esperar_servicio(f"http://127.0.0.1:{api_port}/salud", api)
        comando = [sys.executable, "-m", "streamlit", "run", archivo,
                   "--server.address", "127.0.0.1", "--server.port", str(web_port),
                   "--server.headless", "true", "--server.maxUploadSize", "5",
                   "--browser.gatherUsageStats", "false", "--global.developmentMode", "false",
                   "--client.toolbarMode", "viewer", "--theme.primaryColor", "#176b5a",
                   "--theme.backgroundColor", "#ffffff", "--theme.secondaryBackgroundColor", "#eef4f1",
                   "--theme.textColor", "#19362f", "--", "--interfaz"]
        web = subprocess.Popen(comando, env=entorno)
        procesos.append(web)
        _esperar_servicio(f"http://127.0.0.1:{web_port}/_stcore/health", web, segundos=60)
        url = f"http://127.0.0.1:{web_port}"
        print("\nAPLICACIÓN LISTA: " + url, flush=True)
        print("Mantén esta terminal abierta. Usa Ctrl+C para detener la aplicación y la API.", flush=True)
        if abrir:
            webbrowser.open(url, new=2)
        while all(proceso.poll() is None for proceso in procesos):
            time.sleep(0.25)
        raise RuntimeError("Uno de los servicios se detuvo. Revisa la terminal y ejecuta nuevamente el archivo.")
    except KeyboardInterrupt:
        print("\nCerrando la aplicación…", flush=True)
    finally:
        signal.signal(signal.SIGTERM, manejador_anterior)
        for proceso in reversed(procesos):
            if proceso.poll() is None:
                proceso.terminate()
        for proceso in reversed(procesos):
            try:
                proceso.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proceso.kill()
                proceso.wait(timeout=8)


# 11. Pruebas HTTP integradas: no requieren pytest ni archivos del proyecto.
def ejecutar_autopruebas():
    import unittest
    clave = "solo_para_autopruebas_locales_0123456789"
    cabeceras = {"Authorization": "Bearer " + clave}
    api = crear_api(token=clave)

    class Integracion(unittest.TestCase):
        def setUp(self):
            self.cliente = api.test_client()

        def consultar(self, texto):
            return self.cliente.post("/api/v1/consulta", json={"mensaje": texto}, headers=cabeceras)

        def test_01_diez_intenciones(self):
            for mensaje, esperada in (("hola", "saludo"), ("ayuda", "ayuda"),
                 ("no conecta wifi", "soporte_wifi"), ("no tengo internet", "soporte_internet"),
                 ("olvide mi contrasena", "recuperar_contrasena"), ("no abre outlook", "soporte_correo"),
                 ("impresora no imprime", "soporte_impresora"), ("crear ticket", "crear_ticket"),
                 ("estado de mi folio", "consultar_seguimiento"), ("gracias", "despedida")):
                with self.subTest(intencion=esperada):
                    r = self.consultar(mensaje)
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json["intencion"], esperada)
                    self.assertTrue(r.json["respuesta"])

        def test_02_desconocido(self):
            self.assertEqual(self.consultar("Receta de enchiladas").json["accion"], "pedir_aclaracion")

        def test_03_varios_servicios(self):
            self.assertEqual(self.consultar("Fallan wifi y correo").json["accion"], "pedir_aclaracion")

        def test_04_privacidad(self):
            r = self.consultar("mi password es DATO_FICTICIO_123456")
            self.assertEqual(r.json["accion"], "proteger_datos")
            self.assertNotIn("DATO_FICTICIO_123456", r.get_data(as_text=True))

        def test_05_riesgo(self):
            self.assertEqual(self.consultar("De mi laptop sale humo").json["accion"], "derivar_soporte")

        def test_06_entrada_invalida(self):
            for texto in (None, 123, "", " ", "x" * 601):
                with self.subTest(entrada=type(texto).__name__):
                    self.assertEqual(self.consultar(texto).status_code, 400)

        def test_07_autorizacion(self):
            self.assertEqual(self.cliente.post("/api/v1/consulta", json={"mensaje": "hola"}).status_code, 401)

        def test_08_json_invalido(self):
            r = self.cliente.post("/api/v1/consulta", data="{", content_type="application/json", headers=cabeceras)
            self.assertEqual(r.status_code, 400)

        def test_09_formato_http(self):
            r = self.cliente.post("/api/v1/consulta", data="hola", content_type="text/plain", headers=cabeceras)
            self.assertEqual(r.status_code, 415)

        def test_10_foto_invalida(self):
            r = self.cliente.post("/api/v1/consulta", data={"mensaje": "no abre outlook",
                    "imagen": (BytesIO(b"no es imagen"), "falsa.jpg")}, headers=cabeceras)
            self.assertEqual(r.status_code, 400)

        def test_11_foto_grande(self):
            r = self.cliente.post("/api/v1/consulta", data={"mensaje": "no abre outlook",
                    "imagen": (BytesIO(b"x" * (LIMITE_FOTO + 1)), "grande.jpg")}, headers=cabeceras)
            self.assertEqual(r.status_code, 400)

        def test_12_limite_http(self):
            r = self.cliente.post("/api/v1/consulta", data=b"x" * 5_300_001,
                                  content_type="application/json", headers=cabeceras)
            self.assertEqual(r.status_code, 413)

        def test_13_ruta_y_metodo(self):
            self.assertEqual(self.cliente.get("/api/v1/consulta", headers=cabeceras).status_code, 405)
            self.assertEqual(self.cliente.get("/no-existe", headers=cabeceras).status_code, 404)

        def test_14_salud(self):
            self.assertEqual(self.cliente.get("/salud").status_code, 200)

        def test_15_metricas_sin_contenido(self):
            self.consultar("hola")
            r = self.cliente.get("/api/v1/metricas", headers=cabeceras)
            self.assertEqual(r.status_code, 200)
            self.assertGreaterEqual(r.json["consultas"], 1)
            self.assertNotIn("mensaje", r.json)
            self.assertNotIn("foto", r.json)

        def test_16_capacidad(self):
            cupos = api.extensions["soporte_capacidad"]
            cupos.acquire(); cupos.acquire()
            try:
                r = self.consultar("hola")
                self.assertEqual(r.status_code, 429)
                self.assertEqual(r.headers["Retry-After"], "3")
            finally:
                cupos.release(); cupos.release()

        def test_17_vision_no_disponible(self):
            servidor = crear_api(token=clave, cargar_vision=False)
            r = servidor.test_client().post("/api/v1/consulta", data={"mensaje": "no abre outlook",
                    "imagen": (BytesIO(foto_ejemplo()[2]), "laptop.jpg")}, headers=cabeceras)
            self.assertEqual(r.status_code, 503)

        def test_18_integracion_multimodal(self):
            self.assertTrue(api.config["VISION_LISTA"], "Instala PyTorch y permite descargar los pesos base para esta prueba.")
            f = self.cliente.get("/api/v1/ejemplo", headers=cabeceras)
            self.assertEqual(f.status_code, 200)
            r = self.cliente.post("/api/v1/consulta", data={"mensaje": MENSAJE_DEMO,
                    "imagen": (BytesIO(f.data), "laptop.jpg")}, headers=cabeceras)
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json["intencion"], "soporte_correo")
            self.assertEqual(r.json["clase_visual"], "laptop")
            self.assertIn("laptop", r.json["respuesta"])
            self.assertEqual(r.json["accion"], "orientar")

        def test_19_negaciones(self):
            self.assertIn("no", preparar_texto("no tengo internet").split())
            self.assertIn("sin", preparar_texto("impresora sin papel").split())

        def test_20_separacion_textual(self):
            entrenamiento = {preparar_texto(m) for k, v in intenciones.items()
                             for m in v["ejemplos"] + ejemplos_nuevos[k]}
            prueba = {preparar_texto(m) for textos in ejemplos_prueba.values() for m in textos}
            self.assertTrue(entrenamiento.isdisjoint(prueba))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Integracion)
    resultado = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if resultado.wasSuccessful() else 1


# 12. Selección del modo de ejecución.
def principal():
    parser = argparse.ArgumentParser(description="Proyecto final de soporte técnico en un solo archivo.")
    modos = parser.add_mutually_exclusive_group()
    modos.add_argument("--api", action="store_true", help="Solo API Flask; requiere SOPORTE_API_TOKEN en el entorno.")
    modos.add_argument("--web", action="store_true", help="Aplicación completa; es el modo predeterminado.")
    modos.add_argument("--interfaz", action="store_true", help="Uso interno de Streamlit.")
    modos.add_argument("--consola", action="store_true", help="Conversar en la terminal.")
    modos.add_argument("--escritorio", action="store_true", help="Abrir la ventana Tkinter anterior.")
    modos.add_argument("--pruebas", action="store_true", help="Evaluar modelos sobre 40 textos y 47 imágenes.")
    modos.add_argument("--autopruebas", action="store_true", help="Validar API y agente, sin pytest.")
    modos.add_argument("--evaluar", action="store_true", help="Guardar las métricas y predicciones como JSON.")
    modos.add_argument("--entrenar", action="store_true", help="Reentrenar deliberadamente la capa visual y guardarla en caché.")
    parser.add_argument("--solo-texto", action="store_true", help="Con --pruebas o --evaluar, omitir la evaluación visual.")
    parser.add_argument("--host", default="127.0.0.1", help="Interfaz para el modo --api.")
    parser.add_argument("--puerto", type=int, default=5000, help="Puerto de la API.")
    parser.add_argument("--puerto-web", type=int, default=8501, help="Puerto de Streamlit.")
    parser.add_argument("--no-abrir", action="store_true", help="Iniciar los servicios sin abrir el navegador automáticamente.")
    args = parser.parse_args()
    if args.solo_texto and not (args.pruebas or args.evaluar):
        parser.error("--solo-texto se usa con --pruebas o --evaluar.")
    if not (1 <= args.puerto <= 65535 and 1 <= args.puerto_web <= 65535):
        parser.error("Los puertos deben estar entre 1 y 65535.")
    try:
        if args.api:
            iniciar_api(args.host, args.puerto)
        elif args.interfaz:
            parser.error("La interfaz se inicia mediante Streamlit; ejecuta este archivo sin opciones para abrir todo.")
        elif args.consola:
            iniciar_consola()
        elif args.escritorio:
            iniciar_ventana()
        elif args.pruebas:
            ejecutar_pruebas(args.solo_texto)
        elif args.autopruebas:
            return ejecutar_autopruebas()
        elif args.evaluar:
            evaluar_y_guardar(args.solo_texto)
        elif args.entrenar:
            preparar_entrega_visual()
        else:
            iniciar_aplicacion_integrada(args.puerto, args.puerto_web, not args.no_abrir)
    except (ImportError, ValueError, RuntimeError, OSError) as error:
        print("No se pudo completar la operación:", error, file=sys.stderr)
        print("Revisa las instrucciones al principio de este archivo.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if ejecutado_por_streamlit():
        iniciar_interfaz_streamlit()
    else:
        raise SystemExit(principal())
