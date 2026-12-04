# -*- coding: utf-8 -*-
"""PROYECTO FINAL: ASISTENTE DE SOPORTE TÉCNICO CON MODELO SEPARADO.

Python recomendado: 3.12 de 64 bits. Conserva este .py y la carpeta modelos
en el mismo directorio. El modelo entrenado es modelos/capa_resnet50.pt.

1) Instala las librerías una sola vez (PowerShell):
   py -3.12 -m pip install nltk==3.10.4 scikit-learn==1.8.0 pillow==13.0.0 flask==3.1.3 waitress==3.0.2 streamlit==1.68.0 requests==2.34.2
   py -3.12 -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

2) Ejecuta:
   py -3.12 Proyecto_final_desarrollo_aplicaciones_IA.py

Se inician Flask y Streamlit automáticamente y se abre el navegador. Deja la
terminal abierta. Usa Ctrl+C para cerrar ambos servicios. Si un puerto está
ocupado, se elige otro libre y se muestra la URL real en la terminal.

Este archivo incluye los datos textuales, el agente, Flask y Streamlit. La capa
visual entrenada se carga desde modelos/capa_resnet50.pt, junto a este archivo.
En el modo local no necesita app_streamlit.py, iniciar_api.py ni secrets.toml.
Las librerías siguen siendo necesarias. La primera ejecución visual descarga
los pesos oficiales de ResNet50 (aprox. 100 MB), que se conservan en caché.
Las consultas no descargan Caltech ni entrenan la red. La evaluación visual
completa y el reentrenamiento sí requieren Caltech-101 (aprox. 137 MB).

En Streamlit Community Cloud, sube este archivo, requirements.txt y la carpeta
modelos al mismo repositorio. Streamlit inicia la API Flask en un puerto interno,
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
LIMITE_FOTO = 5_000_000
URL_CALTECH = "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip"
MD5_CALTECH = "3138e1922a9193bfa496528edbbc45d0"  # Identificador de la versión publicada.
CARPETA_CACHE = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".cache") / "ChatbotSoporteFinalUnico"
CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_MODELOS = Path(os.getenv("SOPORTE_MODELOS", CARPETA_PROYECTO / "modelos"))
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
    estado = tk.StringVar(value="Escribe tu consulta y adjunta una foto si lo necesitas.")
    ruta_foto = None
    en_proceso = False
    tareas = Queue()

    def quitar_foto():
        nonlocal ruta_foto
        ruta_foto = None
        etiqueta_foto.set("Sin foto adjunta")
        quitar.state(["disabled"])

    def elegir_foto():
        nonlocal ruta_foto
        ruta = filedialog.askopenfilename(
            parent=ventana, title="Selecciona una foto del equipo",
            filetypes=[("Imágenes JPG o PNG", "*.jpg *.jpeg *.png")],
        )
        if ruta:
            ruta_foto = Path(ruta)
            etiqueta_foto.set(f"Foto: {ruta_foto.name}")
            quitar.state(["!disabled"])
            estado.set("Foto adjunta. Pulsa Consultar.")

    def habilitar_controles(habilitados):
        control = "!disabled" if habilitados else "disabled"
        for boton in (consultar, adjuntar, limpiar):
            boton.state([control])
        quitar.state(["!disabled" if habilitados and ruta_foto else "disabled"])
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
        ruta = ruta_foto
        en_proceso = True
        habilitar_controles(False)
        estado.set("Preparando o analizando la foto; la primera vez puede tardar." if ruta
                   else "Consultando al asistente…")

        def procesar():
            # Descargar y entrenar en segundo plano mantiene la ventana disponible.
            nombre = ruta.name if ruta else None
            try:
                datos = leer_foto(ruta) if ruta else None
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

VERSION_FINAL = "3.2.0-modelo-separado"
UMBRAL_VISUAL = 0.60  # Heurística de revisión; no es una probabilidad calibrada.
PATRON_CREDENCIAL = re.compile(
    r"(?:contrasena|password|clave|codigo\s+(?:mfa|otp)|token)\s*(?:es\s+|[:=]\s*)\S+"
)


def cargar_vision_guardada():
    """Carga la capa entrenada desde la carpeta modelos del proyecto."""
    if not MODELO_VISUAL.is_file():
        raise FileNotFoundError("Falta modelos/capa_resnet50.pt. Coloca la carpeta modelos junto al archivo .py o configura SOPORTE_MODELOS.")
    import torch
    estado = torch.load(MODELO_VISUAL, map_location="cpu", weights_only=True)
    if (estado.get("version") != 1 or estado.get("clases") != CLASES
            or estado.get("pesos_base") != "IMAGENET1K_V2"):
        raise ValueError("El archivo de modelo no corresponde a esta versión del clasificador.")
    capa = torch.nn.Linear(2048, len(CLASES))
    capa.load_state_dict(estado["state_dict"])
    base, transformar = preparar_base_visual()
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
    from flask import Flask, g, jsonify, request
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
        if consultar:
            try:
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
    carpeta = CARPETA_CACHE / "evidencias"
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / "metricas_proyecto_final.json"
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Texto:", datos["texto"]["aciertos"], "/", datos["texto"]["n"])
    if "vision" in datos:
        print("Visión:", datos["vision"]["aciertos"], "/", datos["vision"]["n"])
    print("Métricas y predicciones guardadas en:", ruta)
    return ruta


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


# 11. Pruebas HTTP integradas: usan modelos/capa_resnet50.pt y no requieren pytest.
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
            imagen = BytesIO()
            Image.new("RGB", (32, 32), color="white").save(imagen, format="PNG")
            imagen.seek(0)
            r = servidor.test_client().post("/api/v1/consulta", data={"mensaje": "no abre outlook",
                    "imagen": (imagen, "prueba.png")}, headers=cabeceras)
            self.assertEqual(r.status_code, 503)

        def test_18_integracion_multimodal(self):
            self.assertTrue(api.config["VISION_LISTA"], "Instala PyTorch y permite descargar los pesos base para esta prueba.")
            # Una imagen sintética comprueba la carga; no mide exactitud visual.
            imagen = BytesIO()
            Image.new("RGB", (32, 32), color="white").save(imagen, format="PNG")
            imagen.seek(0)
            r = self.cliente.post("/api/v1/consulta", data={"mensaje": "No puedo abrir Outlook",
                    "imagen": (imagen, "prueba.png")}, headers=cabeceras)
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json["intencion"], "soporte_correo")
            self.assertIn(r.json["clase_visual"], NOMBRES)
            self.assertIn(r.json["clase_visual"], r.json["respuesta"])
            self.assertIn(r.json["accion"], ("orientar", "confirmar_equipo"))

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
    parser = argparse.ArgumentParser(description="Proyecto final de soporte técnico con modelo en carpeta separada.")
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
