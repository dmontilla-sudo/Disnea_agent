"""
    Interfaz gráfica: servidor local que ejecuta el agente real paso a paso.
    http://localhost:8765
    python gui.py
"""
import json
import os
import threading
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from agente import POLITICAS, REGLAS, Creencias, crear_politica, modelo_agente, percepcion, texto, violaciones
from entorno import CRITICO, DISPOSICION, DX, DX_NOMBRE, MOTIVOS, PRUEBA_NOMBRE, PRUEBAS, Parametros, Simulador, crear_episodio
from experimentos import SEMILLA, correr_episodio

P = Parametros()
SESIONES = {}
NOMBRES = {"AGENTE": "Agente (creencias + reglas + expectimax + límites)", "B0": "B0 · panel fijo",
           "B1": "B1 · reactiva (condición-acción)", "B2": "B2 · aleatoria con restricciones",
           "A1": "A1 · sin búsqueda", "A2": "A2 · sin límites duros", "A3": "A3 · sin base de reglas"}


def episodio(datos):
    """Episodio de la semilla maestra, con diagnóstico y motivo opcionalmente forzados."""
    ep_id = int(datos.get("episodio", 0))
    ep = crear_episodio(P, SEMILLA, ep_id)
    if datos.get("dx"):
        ep["dx"] = DX.index(datos["dx"])
        ep["fiebre"] = bool(np.random.default_rng([ep_id, 3]).random() < P.p_fiebre[ep["dx"]])
    if datos.get("motivo"):
        ep["motivo"] = MOTIVOS.index(datos["motivo"])
    return ep


def vista(obs):
    v = percepcion(obs)
    v.update(t=obs["t"], pasos_restantes=obs["pasos_restantes"], confirmacion_disponible=obs["conf_disponible"],
             pendientes={PRUEBAS[j]: e for j, e in obs["pendientes"].items()},
             confirmacion_pendiente=None if obs["conf_pendiente"] is None else
             {"hipotesis": DX[obs["conf_pendiente"][0]], "faltan": obs["conf_pendiente"][1]})
    return v


def info():
    return {"dx": [{"id": d, "nombre": DX_NOMBRE[i], "critico": bool(CRITICO[i]), "disposicion": DISPOSICION[d]} for i, d in enumerate(DX)],
            "pruebas": [{"id": t, "nombre": PRUEBA_NOMBRE[j], "costo": float(P.costo[j]), "latencia": int(P.latencia[j])} for j, t in enumerate(PRUEBAS)],
            "motivos": list(MOTIVOS), "politicas": [{"id": p, "nombre": NOMBRES[p]} for p in POLITICAS],
            "reglas": [{"id": r[0], "si": r[1], "entonces": r[2], "por": r[3]} for r in REGLAS], "horizonte": P.horizonte}


def proponer(s):
    """La política y el auditor perciben la observación vigente; la política propone su acción."""
    s["auditor"].actualizar(s["obs"])
    s["accion"], s["reg"] = s["pol"].actuar(s["obs"])


def nuevo(datos):
    manual = bool(datos.get("manual"))
    nombre = "AGENTE" if manual else datos.get("politica", "AGENTE")
    ep = episodio(datos)
    s = {"pol": crear_politica(nombre, SEMILLA), "sim": Simulador(P, ep), "auditor": Creencias(modelo_agente()), "manual": manual}
    s["pol"].reiniciar(ep["id"])
    s["obs"] = s["sim"].reiniciar()
    proponer(s)
    sid = uuid.uuid4().hex[:12]
    SESIONES[sid] = s
    return {"sesion": sid, "politica": nombre, "dx_real": DX[ep["dx"]], "observacion": vista(s["obs"]), "propuesta": s["reg"]}


def paso(datos):
    s = SESIONES.get(datos.get("sesion"))
    if s is None or s["sim"].terminado:
        return {"error": "La sesión no existe o el episodio ya terminó. Inicie un episodio nuevo."}
    accion = s["accion"]
    a = datos.get("accion")
    if s["manual"] and a:
        tipo = {"pedir": "order", "confirmar": "confirm", "decidir": "decide", "esperar": "wait"}[a["tipo"]]
        accion = (tipo,) if tipo == "wait" else (tipo, (PRUEBAS if tipo == "order" else DX).index(a["valor"]))
    reg = dict(s["reg"], accion_ejecutada=texto(accion), violaciones=violaciones(s["auditor"], accion))
    reg["siguio_recomendacion"] = reg["accion_ejecutada"] == reg["decision"]["accion"]
    s["obs"], fin, r = s["sim"].paso(accion)
    out = {"registro": reg, "observacion": vista(s["obs"]), "terminado": fin,
           "costo_acumulado": s["sim"].costo_pruebas + s["sim"].costo_conf}
    if fin:
        dec = r["decision"]
        out["resultado"] = {"dx_real": DX[r["dx"]], "dx_real_nombre": DX_NOMBRE[r["dx"]], "decision": DX[dec] if dec is not None else None,
                            "disposicion": DISPOSICION[DX[dec]] if dec is not None else None, "acierto": r["acierto"],
                            "error_critico": r["error_critico"], "desenlace": r["desenlace"], "pasos": r["pasos"],
                            "utilidad": r["utilidad"], "desglose": {"acierto": 100 * r["acierto"], "costo": -r["costo"],
                                                                    "tiempo": -r["pasos"], "error_critico": -500 * r["error_critico"]}}
    else:
        proponer(s)
        out["propuesta"] = s["reg"]
    return out


def comparar(datos):
    filas = []
    for nombre in POLITICAS:
        f = correr_episodio(crear_politica(nombre, SEMILLA), P, episodio(datos))
        filas.append({"nombre": NOMBRES[nombre], "decision": DX[f["decision"]] if f["decision"] is not None else None,
                      "acierto": bool(f["acierto"]), "error_critico": bool(f["error_critico"]), "costo": f["costo"],
                      "pasos": f["pasos"], "utilidad": f["utilidad"], "violaciones": f["violaciones"],
                      "acciones": [r["decision"]["accion"] for r in f["traza"]]})
    ep = episodio(datos)
    return {"episodio": ep["id"], "dx_real": DX[ep["dx"]], "motivo": MOTIVOS[ep["motivo"]], "filas": filas}


def a_json(o):
    return o.item() if isinstance(o, np.generic) else list(o)


class Manejador(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def responder(self, cuerpo, tipo="application/json; charset=utf-8"):
        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        if self.path == "/api/info":
            return self.responder(json.dumps(info(), ensure_ascii=False).encode())
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gui.html"), "rb") as f:
            self.responder(f.read(), "text/html; charset=utf-8")

    def do_POST(self):
        datos = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            r = {"/api/nuevo": nuevo, "/api/paso": paso, "/api/comparar": comparar}[self.path](datos)
        except Exception as e:  # el error se muestra en la interfaz
            r = {"error": f"{type(e).__name__}: {e}"}
        self.responder(json.dumps(r, ensure_ascii=False, default=a_json).encode())


if __name__ == "__main__":
    print("Interfaz del agente en http://localhost:8765  (Ctrl+C para salir)")
    threading.Timer(0.8, lambda: webbrowser.open("http://localhost:8765")).start()
    try:
        ThreadingHTTPServer(("127.0.0.1", 8765), Manejador).serve_forever()
    except KeyboardInterrupt:
        pass
