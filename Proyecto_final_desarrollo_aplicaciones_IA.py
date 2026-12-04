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
