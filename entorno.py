"""
Entorno del agente (OE1): parámetros del problema y simulador del paciente.
"""

from dataclasses import dataclass, field, replace
import numpy as np

DX = ("TEP", "SCA", "ICA", "NEU", "EPOC", "ANS")
DX_NOMBRE = ("Embolia pulmonar", "Síndrome coronario agudo", "Insuficiencia cardíaca aguda", "Neumonía", "Exacerbación de asma/EPOC", "Hiperventilación por ansiedad")
CRITICO = np.array([True, True, True, False, False, False])
DISPOSICION = {
    "TEP": "derivar",
    "SCA": "derivar",
    "ICA": "tratar",
    "NEU": "tratar",
    "EPOC": "tratar",
    "ANS": "alta"
}
MOTIVOS = ("dolor_toracico", "tos_fiebre", "ortoapnea_edema", "sibilancias", "disnea_subita", "ansiedad_parestesias")
PRUEBAS = ("ECG", "RX", "TROP", "BNP", "DDIM", "GASO", "ECO", "ANGIO")
PRUEBAS_NOMBRE = ("ECG", "Radiografía de tórax", "Troponina", "Péptido natriurético", "Dímero D", "Gases arteriales", "Ecografía pulmonar", "Angio-TC")
EVENTOS = ("resultado_discordante", "deterioro", "prueba_tardia")
MAX_REP = 3

# Supuesto: P(prueba positiva | dx); filas = PRUEBAS, columnas = DX
P_POS = np.array([
    #  TEP, SCA, ICA, NEU, EPOC, ANS
    [0.30, 0.70, 0.25, 0.08, 0.10, 0.03],  # ECG: cambios isquémicos
    [0.15, 0.08, 0.70, 0.80, 0.25, 0.03],  # RX: infiltrado o congestión
    [0.35, 0.90, 0.40, 0.10, 0.08, 0.02],  # TROP: elevada
    [0.40, 0.30, 0.92, 0.20, 0.20, 0.05],  # BNP: sobre el umbral
    [0.95, 0.30, 0.45, 0.55, 0.25, 0.10],  # DDIM: elevado
    [0.65, 0.30, 0.55, 0.60, 0.80, 0.15],  # GASO: alterados
    [0.25, 0.10, 0.90, 0.90, 0.20, 0.03],  # ECO: líneas B o consolidación
    [0.88, 0.03, 0.04, 0.06, 0.03, 0.02],  # ANGIO: defecto de llenado
])
# Supuesto: P(motivo de consulta | dx); filas = DX, columnas = MOTIVOS
P_MOTIVO = np.array([
    [0.20, 0.05, 0.05, 0.05, 0.55, 0.10],
    [0.65, 0.03, 0.15, 0.02, 0.10, 0.05],
    [0.10, 0.07, 0.60, 0.13, 0.07, 0.03],
    [0.08, 0.70, 0.05, 0.07, 0.07, 0.03],
    [0.03, 0.20, 0.07, 0.62, 0.05, 0.03],
    [0.15, 0.02, 0.02, 0.06, 0.15, 0.60],
])

@dataclass(frozen=True)
class Parametros:
    prev: np.ndarray = field(default_factory=lambda: np.array([0.10, 0.12, 0.25, 0.20, 0.23, 0.10]))
    p_motivo: np.ndarray = field(default_factory=lambda: P_MOTIVO.copy())
    p_pos: np.ndarray = field(default_factory=lambda: P_POS.copy())
    costo: np.ndarray = field(default_factory=lambda: np.array([1, 3, 4, 4, 4, 6, 8, 20], float))  # propuesta
    latencia: np.ndarray = field(default_factory=lambda: np.array([1, 2, 2, 2, 2, 1, 1, 3]))  # propuesta
    conf_sens: float = 0.97
    conf_fp: float = 0.03
    conf_costo: float = 10.0
    conf_latencia: int = 2
    # gravedad g en [0, 1]: crece cada paso (deterioro) y empeora los signos vitales.
    g0: tuple = (0.05, 0.35)
    deterioro: np.ndarray = field(default_factory=lambda: np.array([0.06, 0.06, 0.05, 0.02, 0.02, 0.0]))
    p_fiebre: np.ndarray = field(default_factory=lambda: np.array([0.10, 0.05, 0.05, 0.75, 0.25, 0.05]))
    # eventos: uno forzado en el paso 1 y otros con probabilidad p_evento por paso
    paso_evento_forzado: int = 1
    p_evento: float = 0.05
    pesos_evento: tuple = (1 / 3, 1 / 3, 1 / 3)
    salto_deterioro: float = 0.25
    retraso: int = 2
    horizonte: int = 12

def utilidad(acierto, costo, pasos, error_critico):
    return 100.0 * acierto - costo - pasos - 500.0 * error_critico

def es_error_critico(dx, decision):
    return  bool(CRITICO[dx]) and (decision is None or not CRITICO[decision])

def perturbar(p, rel=0.15, semilla=15):
    """Modelo que cree el agente: cada probabilidad multiplicada por U(0.85, 1.15)."""
    rng = np.random.default_rng(semilla)
    f = lambda a: a * rng.uniform(1 - rel, 1 + rel, size=a.shape)
    prev, p_motivo = f(p.prev), f(p.p_motivo)
    return replace(p, prev=prev / prev.sum(), p_motivo=p_motivo / p_motivo.sum(1, keepdims=True), p_pos=np.clip(f(p.p_pos), 0.005, 0.995))

def crear_episodio(p, semilla, ep_id):
    """Sortea al azar todos los parámetros del episodio de una vez (números aleatorios comunes):
    dos políticas que piden la misma prueba en el mismo episodio ven el mismo resultado."""
    rng = np.random.default_rng(np.random.SeedSequence([semilla, ep_id]))
    n = p.horizonte + 4
    ep = {"id": ep_id}
    ep["dx"] = int(rng.choice(6, p=p.prev))
    ep["motivo"] = int(rng.choice(6, p=p.p_motivo[ep["dx"]]))
    ep["g0"] = float(rng.uniform(*p.g0))
    ep["fiebre"] = bool(rng.random() < p.p_fiebre[ep["dx"]])
    ep["u_prueba"] = rng.random((8, MAX_REP))
    ep["u_conf"] = float(rng.random())
    ep["ritmo"] = rng.uniform(0.5, 1.5, size=n)
    ep["ruido"] = rng.normal(0.0, 1.0, size=(n, 4))
    tipo = rng.choice(3, p=np.asarray(p.pesos_evento), size=n)
    ep["evento"] = np.where(rng.random(n) < p.p_evento, tipo, -1)
    if 0 <= p.paso_evento_forzado < n:
        ep["evento"][p.paso_evento_forzado] = tipo[p.paso_evento_forzado]
    ep["u_evento"] = rng.random(n)
    return ep

SAT_DX = np.array([4.0, 1.0, 3.0, 3.0, 3.0, -1.0])
FC_DX = np.array([15.0, 10.0, 10.0, 8.0, 5.0, 12.0])

class Simulador:
    """Acciones: ("order", j), ("wait",), ("confirm", k), ("decide", k).
        Todas consumen un paso salvo "decide", que cierra el episodio.
        Eventos: resultado discordante (el próximo resultado se invierte sin aviso),
        deterioro (salto de gravedad, con alerta) y prueba tardía (con alerta)."""

    def __init__(self, p, ep):
        self.p = p
        self.ep = ep

    def reiniciar(self):
        self.t, self.g = 0, self.ep["g0"]
        self.costo_pruebas = self.costo_conf = 0.0
        self.pendientes = []  # [{"j", "llega", "rep"}]
        self.veces = [0] * 8
        self.conf, self.conf_usada = None, False
        self.invertir_siguiente = False
        self.eventos, self.invalidas, self.terminado = [], 0, False
        return self._obs([], None, [])

    def _signos(self):
        ep, g, z = self.ep, self.g, self.ep["ruido"][min(self.t, len(self.ep["ruido"]) - 1)]
        return {"FC": round(80 + FC_DX[ep["dx"]] + 45 * g + 4 * z[0], 1),
                "FR": round(18 + 18 * g + 2 * z[1], 1),
                "SatO2": round(min(100.0, 97 - SAT_DX[ep["dx"]] - 14 * g + z[2]), 1),
                "PAS": round(130 - 50 * g + 6 * z[3], 1),
                "Temp": 38.6 if ep["fiebre"] else 36.8}

    def _obs(self, llegadas, conf, alertas, rechazo=None):
        return {"t": self.t, "motivo": self.ep["motivo"], "signos": self._signos(), "llegadas": llegadas,
                "conf_resultado": conf, "pendientes": {q["j"]: q["llega"] - self.t for q in self.pendientes},
                "conf_pendiente": (self.conf["k"], self.conf["llega"] - self.t) if self.conf else None,
                "conf_disponible": not self.conf_usada, "alertas": alertas,
                "pasos_restantes": self.p.horizonte - self.t, "rechazo": rechazo}

    def _fin(self, decision):
        dx = self.ep["dx"]
        acierto = decision is not None and decision == dx
        critico = es_error_critico(dx, decision)
        costo = self.costo_pruebas + self.costo_conf
        self.terminado = True
        return {"desenlace": "decidido" if decision is not None else "horizonte", "decision": decision,
                "dx": dx, "acierto": acierto, "error_critico": critico, "costo_pruebas": self.costo_pruebas,
                "costo_conf": self.costo_conf, "costo": costo, "pasos": self.t,
                "utilidad": utilidad(acierto, costo, self.t, critico), "eventos": self.eventos,
                "invalidas": self.invalidas}

    def paso(self, accion):
        p, ep, tipo, rechazo = self.p, self.ep, accion[0], None
        if tipo == "decide":
            return self._obs([], None, []), True, self._fin(int(accion[1]))
        if tipo == "order":
            j = int(accion[1])
            if self.veces[j] >= MAX_REP:
                rechazo = "repeticiones_agotadas"
            else:
                self.costo_pruebas += float(p.costo[j])
                self.pendientes.append({"j": j, "llega": self.t + int(p.latencia[j]), "rep": self.veces[j]})
                self.veces[j] += 1
        elif tipo == "confirm":
            if self.conf_usada:
                rechazo = "confirmacion_no_disponible"
            else:
                self.conf_usada, self.costo_conf = True, self.costo_conf + p.conf_costo
                self.conf = {"k": int(accion[1]), "llega": self.t + p.conf_latencia}
        elif not self.pendientes and self.conf is None:  # "wait" sin nada que esperar
            rechazo = "espera_sin_pendientes"
        if rechazo:
            self.invalidas += 1

        # avanza el tiempo: deterioro y eventos
        self.t += 1
        t = self.t
        self.g = min(1.0, self.g + p.deterioro[ep["dx"]] * ep["ritmo"][t])
        alertas = []
        ev = int(ep["evento"][t]) if t < len(ep["evento"]) else -1
        if ev == 0:
            self.invertir_siguiente = True
            self.eventos.append({"t": t, "tipo": EVENTOS[0]})
        elif ev == 1:
            self.g = min(1.0, self.g + p.salto_deterioro)
            alertas.append("deterioro")
            self.eventos.append({"t": t, "tipo": EVENTOS[1]})
        elif ev == 2:
            if self.pendientes:
                q = self.pendientes[int(ep["u_evento"][t] * len(self.pendientes))]
                q["llega"] += p.retraso
                alertas.append(f"prueba_tardia:{q['j']}")
                self.eventos.append({"t": t, "tipo": EVENTOS[2], "prueba": q["j"]})
            elif self.conf:  # sin pruebas pendientes, se retrasa la confirmación
                self.conf["llega"] += p.retraso
                alertas.append("confirmacion_tardia")
                self.eventos.append({"t": t, "tipo": EVENTOS[2], "prueba": "confirmacion"})
            else:
                self.eventos.append({"t": t, "tipo": EVENTOS[2], "prueba": None})

        llegadas, siguen = [], []
        for q in self.pendientes:
            if q["llega"] > t:
                siguen.append(q)
                continue
            res = int(ep["u_prueba"][q["j"], q["rep"]] < p.p_pos[q["j"], ep["dx"]])
            if self.invertir_siguiente:
                res, self.invertir_siguiente = 1 - res, False
                self.eventos.append({"t": t, "tipo": "discordante_aplicado", "prueba": q["j"]})
            llegadas.append((q["j"], res))
        self.pendientes = siguen
        conf = None
        if self.conf and self.conf["llega"] <= t:
            k = self.conf["k"]
            conf = (k, int(ep["u_conf"] < (p.conf_sens if k == ep["dx"] else p.conf_fp)))
            self.conf = None
        obs = self._obs(llegadas, conf, alertas, rechazo)
        if t >= p.horizonte:
            return obs, True, self._fin(None)
        return obs, False, {}