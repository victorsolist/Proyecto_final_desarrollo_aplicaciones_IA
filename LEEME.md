# Proyecto de soporte técnico con modelo separado

El código de la aplicación permanece en un archivo Python. Los parámetros entrenados de la capa visual se guardan en un archivo aparte, sin cadenas Base64 dentro del código.

| Ruta dentro del repositorio | Contenido |
| --- | --- |
| `Proyecto_final_desarrollo_aplicaciones_IA.py` | Código de la aplicación, la API y el agente. |
| `requirements.txt` | Bibliotecas necesarias para ejecutar la aplicación. |
| `modelos/capa_resnet50.pt` | Capa visual entrenada; conserva los mismos parámetros que la versión anterior. |
| `LEEME.md` | Estas instrucciones. |

## Actualizar GitHub y Streamlit

1. Descomprime `Proyecto_IA_modelo_separado.zip` en tu computadora.
2. Abre la carpeta principal de tu repositorio de GitHub.
3. Selecciona **Add file → Upload files** y arrastra el archivo `.py`, `requirements.txt`, `LEEME.md` y la carpeta **modelos** desde el explorador de archivos.
4. Confirma que GitHub muestre la ruta `modelos/capa_resnet50.pt` y que el archivo Python esté en la carpeta principal.
5. Guarda con **Commit changes**. Streamlit recibirá los archivos del repositorio y actualizará la aplicación.
6. Conserva como archivo de entrada `Proyecto_final_desarrollo_aplicaciones_IA.py` y usa Python 3.12.
7. Para usar el servicio integrado, deja `SOPORTE_API_URL` sin configurar. La API Flask se inicia automáticamente en el servidor de Streamlit.
8. Abre la aplicación y pulsa **Verificar servicio**. Debe indicar que el texto y la visión están disponibles.

El ZIP es el paquete de descarga: los archivos y la carpeta que contiene son lo que debes subir a GitHub.

## Ejecutar en Windows

Desde la carpeta donde descomprimiste el proyecto:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 Proyecto_final_desarrollo_aplicaciones_IA.py
```

Conserva `modelos` junto al archivo `.py`. El código localiza el modelo respecto a ese archivo, aunque ejecutes Python desde otra carpeta.

## Modelo visual

`capa_resnet50.pt` contiene únicamente la capa final entrenada para las cuatro clases: cámara, teléfono, audífonos y laptop. Su tamaño es de aproximadamente 35 KB.

La base ResNet50 sigue descargando sus pesos oficiales de PyTorch la primera vez que se prepara la visión, aproximadamente 100 MB. Después se reutilizan desde la caché del servidor. La carpeta `modelos` contiene la parte entrenada para este proyecto.

Las consultas habituales reutilizan el modelo, sin reentrenarlo. Las opciones de evaluación visual y reentrenamiento conservan su descarga de Caltech-101.

La foto de ejemplo y su botón siguen eliminados. Puedes adjuntar tus propias imágenes JPG o PNG.

Si actualizas los parámetros del archivo de modelo, reinicia la aplicación en Streamlit para que se vuelvan a cargar.

## Verificación

```powershell
py -3.12 Proyecto_final_desarrollo_aplicaciones_IA.py --autopruebas
```

Se incluyen 20 pruebas de la API y del agente. Las pruebas de carga de imágenes usan una imagen sintética y no miden exactitud de clasificación.
