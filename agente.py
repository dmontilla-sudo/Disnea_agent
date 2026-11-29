"""
Agente basado en utilidad con estado de creencias (OE2), sus ablaciones y líneas base
El agente sigue los siguientes pasos:
1. Actualización bayesiana de la creencia con lo que llegó
2. Encadenamiento hacia adelante de las reglas (exclusiones y alarmas)
3. Acciones candidatas, ya filtradas por los límites L1, L2 y L4
4. Búsqueda expectimax de profundidad 2
5. Límite L3: si iba a decidir con creencia baja, pide confirmación
6. Acción + registro de traza (percepción, estado, decisión, justificación)
"""

import json
import numpy as np
from entorno import CRITICO, DISPOSICION, DX, MOTIVOS, PRUEBAS, Parametros, perturbar

# base de reglas del agente.
# (id, premisas, conclusión, motivo). Conclusiones: hecho intermedio, "excluir:DX" o "alarma:X".

REGLAS = [
    ("R01", ["SatO2<90"], "hipoxemia", "SatO2 < 90 %"),
    ("R02", ["PAS<90"], "hipotension", "PAS < 90 mmHg"),
    ("R03", ["FC>120"], "taquicardia", "FC > 120 lpm"),
    ("R04", ["Temp>=38"], "fiebre", "T >= 38 °C"),
    ("R05", ["FR>30"], "alarma:taquipnea_severa", "FR > 30 rpm"),
    ("R06", ["hipoxemia"], "alarma:hipoxemia", "hipoxemia"),
    ("R07", ["hipotension"], "alarma:hipotension", "hipotensión"),
    ("R08", ["hipotension", "taquicardia"], "alarma:shock", "hipotensión con taquicardia"),
    ("R09", ["evento:deterioro"], "alarma:deterioro_agudo", "evento de deterioro reciente"),
    ("R10", ["discordancia"], "alarma:resultado_discordante", "resultado improbable bajo la creencia"),
    ("R11", ["ECG+", "TROP+"], "isquemia", "ECG isquémico y troponina elevada"),
    ("R12", ["isquemia"], "alarma:sca_probable", "isquemia"),
    ("R13", ["isquemia"], "excluir:ANS", "isquemia objetiva descarta causa funcional"),
    ("R14", ["ECG-", "TROP-"], "excluir:SCA", "ECG y troponina negativos"),
    ("R15", ["DDIM-"], "excluir:TEP", "dímero D negativo (alta sensibilidad)"),
    ("R16", ["ANGIO+"], "alarma:tep_probable", "defecto de llenado en angio-TC"),
    ("R17", ["ANGIO+"], "excluir:ANS", "hallazgo estructural descarta causa funcional"),
    ("R18", ["pulmon_limpio", "hipoxemia"], "alarma:sospecha_tep", "hipoxemia con pulmón limpio"),
    ("R19", ["BNP-"], "excluir:ICA", "péptido natriurético negativo"),
    ("R20", ["BNP+", "ECO+"], "congestion", "BNP elevado y líneas B"),
    ("R21", ["congestion"], "alarma:ica_probable", "congestión"),
    ("R22", ["congestion"], "excluir:ANS", "congestión objetiva"),
    ("R23", ["RX-", "ECO-"], "pulmon_limpio", "RX y ecografía sin hallazgos"),
    ("R24", ["pulmon_limpio"], "excluir:NEU", "sin infiltrado ni consolidación"),
    ("R25", ["fiebre", "RX+"], "patron_infeccioso", "fiebre con infiltrado"),
    ("R26", ["fiebre", "motivo:tos_fiebre"], "patron_infeccioso", "fiebre con tos"),
    ("R27", ["patron_infeccioso"], "excluir:ANS", "patrón infeccioso"),
    ("R28", ["GASO+", "motivo:sibilancias"], "obstruccion", "gases alterados con sibilancias"),
    ("R29", ["obstruccion"], "excluir:ANS", "obstrucción objetiva"),
    ("R30", ["hipoxemia"], "excluir:ANS", "la hiperventilación no produce hipoxemia"),
    ("R31", ["conf+:TEP"], "alarma:critico_confirmado", "TEP confirmado"),
    ("R32", ["conf+:SCA"], "alarma:critico_confirmado", "SCA confirmado"),
    ("R33", ["conf+:ICA"], "alarma:critico_confirmado", "ICA confirmada"),
]
FACTOR_EXCLUSION = 0.15  # una exclusión multiplica la creencia (no la anula: las pruebas son ruidosas)

def encadenar(hechos):
    """Encadenamiento hacia adelante hasta punto fijo. Devuelve (hechos, ids disparados) se puede decir que es el motor de descición"""
    hechos, disparadas, cambio = set(hechos), [], True
    while cambio:
        cambio = False
        for rid, premisas, conclusion, _ in REGLAS:
            if conclusion not in hechos and all(x in hechos for x in premisas):
                hechos.add(conclusion)
                disparadas.append(rid)
                cambio = True
    return hechos, disparadas

def hechos_signos(s):
    h = set()
    if s["SatO2"] < 90: h.add("SatO2<90")
    if s["PAS"] < 90: h.add("PAS<90")
    if s["FC"] > 120: h.add("FC>120")
    if s["FR"] > 30: h.add("FR>30")
    if s["Temp"] >= 38: h.add("Temp>=38")
    return h

# estado de creencias
UMBRAL_DISCORDANCIA = 0.12  # P(resultado | creencia) menor que esto => resultado discordante
THETA_CRIT = 0.10  # L1 no dar de alta si la probabnilidad de algo grave supera el 10%
TAU_CONF = 0.60  # L3 si ningun dsiagnóstico DX supera el 60% pedir segunda opinión

def modelo_agente():
    """El agente cree en un modelo perturbado ±15 % respecto del simulador."""
    return perturbar(Parametros())


def verosimilitud(m, j, res):
    return m.p_pos[j] if res else 1.0 - m.p_pos[j]


def verosimilitud_conf(m, k, res):
    v = np.full(6, m.conf_fp)
    v[k] = m.conf_sens
    return v if res else 1.0 - v

#Para cada diagnóstico posible, calcula el puntaje que el agente espera obtener si lo elige ahora. Si elige uno leve y existe probabilidad de que sea grave, se le resta mucho.
def utilidad_esperada(b):
    """E[U de decidir k ahora] = 100*b_k - 500*P(crítico)*1[k no crítico]."""
    return 100.0 * b - 500.0 * b[CRITICO].sum() * (~CRITICO)


def normalizar(v):
    s = v.sum()
    return v / s if s > 1e-300 else np.full_like(v, 1 / len(v))

#Se puede indicar como la memoria del agente 
class Creencias:
    """Estado interno: creencia, hechos, alarmas, pruebas hechas/pendientes, pasos restantes."""

    def __init__(self, m, usar_reglas=True):
        self.m, self.usar_reglas = m, usar_reglas
        self.reiniciar()

    def reiniciar(self):
        self.bayes = self.b = None
        self.hechos_pruebas, self.hechos_conf = {}, set()
        self.hechas, self.pendientes = {}, {}
        self.conf_pendiente, self.conf_disponible = None, True
        self.discordantes, self.nuevas_discordantes = set(), []
        self.deterioro_hasta, self.pasos_restantes = -1, 0
        self.hechos, self.disparadas, self.alarmas, self.excluidos = set(), [], [], []

    def actualizar(self, obs):
        m = self.m
        if self.bayes is None:  # creencia inicial: prevalencia x P(motivo | dx)
            self.bayes = normalizar(m.prev * m.p_motivo[:, obs["motivo"]])
            self.b = self.bayes.copy()
        self.nuevas_discordantes = []
        for j, res in obs["llegadas"]:
            if self.b @ verosimilitud(m, j, res) < UMBRAL_DISCORDANCIA:
                self.discordantes.add(j)
                self.nuevas_discordantes.append(j)
            else:
                self.discordantes.discard(j)  # la repetición resolvió la discordancia
            self.bayes = normalizar(self.bayes * verosimilitud(m, j, res))
            self.hechas[j] = res
            self.hechos_pruebas[j] = PRUEBAS[j] + ("+" if res else "-")
        if obs["conf_resultado"] is not None:
            k, res = obs["conf_resultado"]
            self.bayes = normalizar(self.bayes * verosimilitud_conf(m, k, res))
            self.hechos_conf.add(f"conf{'+' if res else '-'}:{DX[k]}")
        if "deterioro" in obs["alertas"]:
            self.deterioro_hasta = obs["t"] + 2
        self.pendientes = dict(obs["pendientes"])
        self.conf_pendiente = obs["conf_pendiente"]
        self.conf_disponible = obs["conf_disponible"]
        self.pasos_restantes = obs["pasos_restantes"]

        hechos = {"motivo:" + MOTIVOS[obs["motivo"]]} | hechos_signos(obs["signos"])
        hechos |= set(self.hechos_pruebas.values()) | self.hechos_conf
        if obs["t"] <= self.deterioro_hasta:
            hechos.add("evento:deterioro")
        if self.discordantes:
            hechos |= {"discordancia"} | {"discordancia:" + PRUEBAS[j] for j in self.discordantes}
        self.hechos, self.disparadas = encadenar(hechos) if self.usar_reglas else (hechos, [])
        self.alarmas = sorted(h[7:] for h in self.hechos if h.startswith("alarma:"))
        self.excluidos = sorted(h[8:] for h in self.hechos if h.startswith("excluir:"))
        factor = np.array([FACTOR_EXCLUSION if d in self.excluidos else 1.0 for d in DX])
        self.b = normalizar(self.bayes * factor)

    def p_critico(self):
        return float(self.b[CRITICO].sum())

    def lider(self):
        return int(np.argmax(self.b))

    def pruebas_posibles(self):
        """Los exámenes que no están pendientes y cuyo resultado alcanza a llegar antes del límite de tiempo."""
        return [j for j in range(8) if j not in self.pendientes and self.m.latencia[j] <= self.pasos_restantes - 1]

    def puede_llegar_informacion(self):
        """¿Algún resultado (nuevo o pendiente) alcanza a llegar antes del del limite de tiempo?"""
        limite = self.pasos_restantes - 1
        return bool(self.pruebas_posibles() or self.conf_posible() or any(e <= limite for e in self.pendientes.values())
                    or (self.conf_pendiente is not None and self.conf_pendiente[1] <= limite))

    def conf_posible(self):
        return bool(self.conf_disponible and self.conf_pendiente is None
                    and self.m.conf_latencia <= self.pasos_restantes - 1)

    def resumen(self):
        return {"creencia": {DX[i]: round(float(x), 4) for i, x in enumerate(self.b)},
                "p_critico": round(self.p_critico(), 4),
                "hallazgos": sorted(self.hechos_pruebas.values()) + sorted(self.hechos_conf),
                "alarmas": self.alarmas, "exclusiones": self.excluidos, "reglas_disparadas": self.disparadas,
                "discordantes": [PRUEBAS[j] for j in sorted(self.discordantes)],
                "pendientes": {PRUEBAS[j]: int(e) for j, e in self.pendientes.items()},
                "confirmacion_disponible": bool(self.conf_disponible), "pasos_restantes": int(self.pasos_restantes)}

# límites duros
def violaciones(st, accion):
    """L1: no dar de alta con alarma activa o P(crítico) > 0.10.
    L2: no repetir una prueba sin motivo (único motivo: resultado discordante).
    L3: con creencia máxima < 0.60 y confirmación disponible, no decidir.
    L4: no diagnosticar sin ningún resultado objetivo si aún puede llegar alguno
        (garantiza que en cada episodio el agente reaccione a información nueva)."""
    v = []
    if accion[0] == "decide":
        k = int(accion[1])
        if not st.hechas and not st.hechos_conf and st.puede_llegar_informacion():
            v.append("L4")
        if DISPOSICION[DX[k]] == "alta" and (st.alarmas or st.p_critico() > THETA_CRIT):
            v.append("L1")
        if st.b.max() < TAU_CONF and st.conf_posible():
            v.append("L3")
    elif accion[0] == "order":
        j = int(accion[1])
        if (j in st.hechas or j in st.pendientes) and not (j in st.discordantes and j not in st.pendientes):
            v.append("L2")
    return v


# búsqueda expectimax
ES_ALTA = np.array([DISPOSICION[d] == "alta" for d in DX])


def hoja(b, con_limites):
    """Mejor utilidad esperada de decidir ya (L1 se respeta también en la búsqueda)."""
    eu = utilidad_esperada(b)
    if con_limites and b[CRITICO].sum() > THETA_CRIT:
        eu = np.where(ES_ALTA, -np.inf, eu)
    return float(eu.max())


def resultados(m, b, items):
    """Nodo de azar: cada combinación de resultados con su probabilidad y su creencia."""
    salida = [(1.0, b)]
    for tipo, x in items:
        nueva = []
        for p0, bb in salida:
            for res in (1, 0):
                lik = verosimilitud(m, x, res) if tipo == "T" else verosimilitud_conf(m, x, res)
                pr = float(lik @ bb)
                if pr > 1e-12:
                    nueva.append((p0 * pr, lik * bb / pr))
        salida = nueva
    return salida


def valor_opcion(m, b, items, espera, costo, usadas, conf, t_rest, prof, lim):
    for tipo, x in items:
        if tipo == "T":
            usadas = usadas | (1 << x)
        else:
            conf = False
    v = sum(pr * valor(m, b2, usadas, conf, t_rest - espera, prof - 1, lim) for pr, b2 in resultados(m, b, items))
    return v - costo - espera  # cada paso de espera cuesta 1


def valor(m, b, usadas, conf, t_rest, prof, lim):
    """Nodo de decisión: max(decidir ya, pedir prueba j, confirmar una de las 2 hipótesis líderes)."""
    mejor = hoja(b, lim)
    if prof <= 0:
        return mejor
    for j in range(8):
        if not (usadas >> j) & 1 and m.latencia[j] <= t_rest - 1:
            mejor = max(mejor, valor_opcion(m, b, [("T", j)], int(m.latencia[j]), float(m.costo[j]), usadas, conf, t_rest, prof, lim))
    if conf and m.conf_latencia <= t_rest - 1:
        for k in np.argsort(-b)[:2]:
            mejor = max(mejor, valor_opcion(m, b, [("C", int(k))], m.conf_latencia, m.conf_costo, usadas, conf, t_rest, prof, lim))
    return mejor


def opciones_raiz(m, st, pruebas, decisiones, conf_ok, prof, lim):
    """Valor de cada acción permitida ahora (decidir, esperar, pedir prueba, confirmar)."""
    b, t_rest = st.b, st.pasos_restantes
    usadas = 0
    for j in list(st.hechas) + list(st.pendientes):
        usadas |= 1 << j
    conf = st.conf_disponible and st.conf_pendiente is None
    pend = [("T", j) for j, e in st.pendientes.items() if e <= t_rest - 1]
    eta = max([e for e in st.pendientes.values() if e <= t_rest - 1], default=0)
    if st.conf_pendiente is not None and st.conf_pendiente[1] <= t_rest - 1:
        pend.append(("C", st.conf_pendiente[0]))
        eta = max(eta, st.conf_pendiente[1])
    eu = utilidad_esperada(b)
    ops = [(("decide", k), float(eu[k])) for k in decisiones]
    if pend:
        ops.append((("wait",), valor_opcion(m, b, pend, eta, 0.0, usadas, conf, t_rest, prof, lim)))
    for j in pruebas:
        espera = max(eta, int(m.latencia[j]))
        if espera <= t_rest - 1:  # una repetición permitida se trata como prueba nueva
            ops.append((("order", j), valor_opcion(m, b, pend + [("T", j)], espera, float(m.costo[j]),
                                                   usadas & ~(1 << j), conf, t_rest, prof, lim)))
    if conf_ok and max(eta, m.conf_latencia) <= t_rest - 1:
        for k in np.argsort(-b)[:2]:
            ops.append((("confirm", int(k)), valor_opcion(m, b, pend + [("C", int(k))], max(eta, m.conf_latencia),
                                                          m.conf_costo, usadas, conf, t_rest, prof, lim)))
    return ops

# agente y ablaciones
def texto(a):
    if a[0] == "decide":
        return "decidir:" + DX[a[1]]
    if a[0] == "order":
        return "pedir:" + PRUEBAS[a[1]]
    if a[0] == "confirm":
        return "confirmar:" + DX[a[1]]
    return "esperar"

def percepcion(obs):
    return {"motivo": MOTIVOS[obs["motivo"]], "signos_vitales": dict(obs["signos"]),
            "resultados": [(PRUEBAS[j], r) for j, r in obs["llegadas"]],
            "confirmacion": (DX[obs["conf_resultado"][0]], obs["conf_resultado"][1]) if obs["conf_resultado"] else None,
            "alertas": list(obs["alertas"]), "rechazo": obs["rechazo"]}

class Agente:
    """busqueda=False -> A1 (heurística), limites=False -> A2, reglas=False -> A3."""
    usa_creencias = True

    def __init__(self, nombre="AGENTE", busqueda=True, limites=True, reglas=True, m=None):
        self.nombre, self.busqueda, self.limites = nombre, busqueda, limites
        self.m = m or modelo_agente()
        self.st = Creencias(self.m, reglas)

    def reiniciar(self, ep_id=0):
        self.st.reiniciar()

    def candidatos(self):
        st, pruebas, bloqueadas = self.st, [], {}
        for j in st.pruebas_posibles():
            if j in st.hechas and violaciones(st, ("order", j)):
                bloqueadas[PRUEBAS[j]] = "L2" if self.limites else "ya_realizada"
            else:
                pruebas.append(j)
        decisiones, l4 = [], self.limites and "L4" in violaciones(st, ("decide", 0))
        if l4:
            bloqueadas["decidir"] = "L4"
        for k in range(6):
            if l4:
                continue
            if self.limites and "L1" in violaciones(st, ("decide", k)):
                bloqueadas["decidir:" + DX[k]] = "L1"
            else:
                decisiones.append(k)
        return pruebas, decisiones, st.conf_posible(), bloqueadas

    def heuristica(self, pruebas, decisiones):
        """A1, sin búsqueda: decide si P_max >= 0.85; si no, la prueba más discriminante para el líder."""
        st, m = self.st, self.m
        eu, ops = utilidad_esperada(st.b), []
        if decisiones:
            k = max(decisiones, key=lambda d: eu[d])
            ops = [(("decide", k), float(eu[k]))]
            if st.b.max() >= 0.85 or (not pruebas and not st.pendientes):
                return ops[0], ops, f"P_max={st.b.max():.2f} >= 0.85 o sin pruebas: decide."
        if st.pendientes:
            return (("wait",), np.nan), ops + [(("wait",), np.nan)], "Hay resultados pendientes: espera."
        L = st.lider()
        resto = np.delete(np.arange(6), L)
        w = st.b[resto] / st.b[resto].sum()
        j = max(pruebas, key=lambda j: abs(m.p_pos[j, L] - w @ m.p_pos[j, resto]) / m.costo[j] ** 0.5)
        return (("order", j), np.nan), ops + [(("order", j), np.nan)], f"Heurística: {PRUEBAS[j]} es la prueba más discriminante para {DX[L]}."

    def actuar(self, obs):
        st = self.st
        st.actualizar(obs)
        pruebas, decisiones, conf_ok, bloqueadas = self.candidatos()
        por_que = []
        if obs["alertas"]:
            por_que.append(f"alertas={obs['alertas']} -> se replanifica")
        if st.nuevas_discordantes:
            por_que.append(f"resultado discordante en {[PRUEBAS[j] for j in st.nuevas_discordantes]} -> repetición permitida")
        if self.busqueda:
            ops = opciones_raiz(self.m, st, pruebas, decisiones, conf_ok, 2, self.limites)
            mejor = max(ops, key=lambda o: o[1])
            dec = max((o for o in ops if o[0][0] == "decide"), key=lambda o: o[1], default=None)
            alt = max((v for a, v in ops if a[0] != "decide"), default=-np.inf)
            ahora = f"{texto(dec[0])} ahora ({dec[1]:.1f})" if dec else "decidir (bloqueado por L4: aún no hay resultados)"
            if mejor[0][0] == "decide":
                por_que.append(f"Decidir {DX[mejor[0][1]]} vale {dec[1]:.1f} >= mejor adquisición ({alt:.1f}).")
            elif mejor[0][0] == "wait":
                por_que.append(f"Esperar pendientes vale {mejor[1]:.1f} > {ahora}.")
            else:
                por_que.append(f"{texto(mejor[0])} vale {mejor[1]:.1f} > {ahora}.")
        else:
            mejor, ops, motivo = self.heuristica(pruebas, decisiones)
            por_que.append(motivo)
        aplicados = sorted(set(bloqueadas.values()) & {"L1", "L2", "L4"})
        if self.limites and mejor[0][0] == "decide" and "L3" in violaciones(st, mejor[0]):
            mejor = (("confirm", st.lider()), np.nan)
            por_que.append(f"L3: P_max={st.b.max():.2f} < {TAU_CONF} -> pide confirmación de {DX[st.lider()]}.")
            aplicados.append("L3")
        ops = sorted(ops, key=lambda o: -np.nan_to_num(o[1], nan=-1e9))[:4]
        registro = {"t": int(obs["t"]), "percepcion": percepcion(obs), "estado": st.resumen(),
                    "decision": {"accion": texto(mejor[0]), "alternativas": [(texto(a), round(float(v), 2)) for a, v in ops],
                                 "bloqueadas": bloqueadas, "limites_aplicados": aplicados},
                    "justificacion": " ".join(por_que)}
        return mejor[0], registro

# líneas base
def registro_simple(obs, estado, accion, por_que):
    return {"t": int(obs["t"]), "percepcion": percepcion(obs), "estado": estado,
            "decision": {"accion": texto(accion)}, "justificacion": por_que}


class B0Panel:
    """Panel fijo y mismo estimador, reglas y límites que el agente: solo cambia la selección de pruebas (H2)."""
    nombre, usa_creencias = "B0", True
    PANEL = [0, 1, 2, 3, 4]  # ECG, RX, TROP, BNP, DDIM

    def __init__(self, m=None):
        self.st = Creencias(m or modelo_agente())

    def reiniciar(self, ep_id=0):
        self.st.reiniciar()

    def actuar(self, obs):
        st = self.st
        st.actualizar(obs)
        for j in self.PANEL:
            if j not in st.hechas and j not in st.pendientes and j in st.pruebas_posibles():
                return ("order", j), registro_simple(obs, st.resumen(), ("order", j), f"Panel fijo: siguiente prueba {PRUEBAS[j]}.")
        if any(e <= st.pasos_restantes - 1 for e in st.pendientes.values()) or (
                st.conf_pendiente is not None and st.conf_pendiente[1] <= st.pasos_restantes - 1):
            return ("wait",), registro_simple(obs, st.resumen(), ("wait",), "Panel pedido: espera resultados.")
        eu = utilidad_esperada(st.b)
        k = max((d for d in range(6) if "L1" not in violaciones(st, ("decide", d))), key=lambda d: eu[d])
        if "L3" in violaciones(st, ("decide", k)):
            a = ("confirm", st.lider())
            return a, registro_simple(obs, st.resumen(), a, f"Panel completo; P_max={st.b.max():.2f} bajo umbral: confirma la hipótesis líder.")
        return ("decide", k), registro_simple(obs, st.resumen(), ("decide", k), f"Panel completo: decide {DX[k]} (máxima utilidad esperada).")


class B1Reactiva:
    """Reglas condición-acción por motivo de consulta, sin creencias ni búsqueda.
    Cada motivo: lista de (prueba, dx si es positiva, prueba de confirmación o None) y dx por defecto."""
    nombre, usa_creencias = "B1", False
    REGLAS = {
        "dolor_toracico": ([("ECG", "SCA", None), ("TROP", "SCA", None), ("DDIM", "TEP", "ANGIO")], "ANS"),
        "tos_fiebre": ([("RX", "NEU", None), ("GASO", "EPOC", None)], "NEU"),
        "ortopnea_edema": ([("BNP", "ICA", None), ("RX", "NEU", None)], "ICA"),
        "sibilancias": ([("GASO", "EPOC", None), ("BNP", "ICA", None)], "EPOC"),
        "disnea_subita": ([("DDIM", "TEP", "ANGIO"), ("ECG", "SCA", None)], "ANS"),
        "ansiedad_parestesias": ([("ECG", "SCA", None)], "ANS"),
    }

    def __init__(self, m=None):
        pass

    def reiniciar(self, ep_id=0):
        self.i, self.etapa, self.esperando = 0, "tamizaje", None

    def actuar(self, obs):
        motivo = MOTIVOS[obs["motivo"]]
        lista, defecto = self.REGLAS[motivo]
        estado = {"creencia": None, "regla": motivo, "indice": self.i, "etapa": self.etapa}
        for j, r in obs["llegadas"]:
            if j != self.esperando:
                continue
            self.esperando = None
            _, dx, conf = lista[self.i]
            if r == 1 and (self.etapa == "confirmacion" or conf is None):
                a = ("decide", DX.index(dx))
                return a, registro_simple(obs, estado, a, f"SI {PRUEBAS[j]}+ ENTONCES {dx}.")
            if r == 1:
                self.etapa = "confirmacion"
            else:
                self.i, self.etapa = self.i + 1, "tamizaje"
        if self.esperando is not None and obs["pasos_restantes"] > 1:
            return ("wait",), registro_simple(obs, estado, ("wait",), f"Espera {PRUEBAS[self.esperando]}.")
        if self.i >= len(lista) or obs["pasos_restantes"] <= 1:
            a = ("decide", DX.index(defecto))
            return a, registro_simple(obs, estado, a, f"Reglas agotadas: decide por defecto {defecto}.")
        prueba, dx, conf = lista[self.i]
        self.esperando = PRUEBAS.index(prueba if self.etapa == "tamizaje" else conf)
        a = ("order", self.esperando)
        return a, registro_simple(obs, estado, a, f"Regla {motivo}: pide {PRUEBAS[self.esperando]} ({self.etapa} de {dx}).")


class B2Aleatoria:
    """Entre 1 y 4 pruebas al azar (sin repetir, dentro del horizonte) y decide la más probable."""
    nombre, usa_creencias = "B2", True

    def __init__(self, m=None, semilla=0):
        self.st, self.semilla = Creencias(m or modelo_agente()), semilla

    def reiniciar(self, ep_id=0):
        self.st.reiniciar()
        rng = np.random.default_rng(np.random.SeedSequence([self.semilla, ep_id, 2]))
        self.n, self.orden, self.pedidas = int(rng.integers(1, 5)), [int(x) for x in rng.permutation(8)], 0

    def actuar(self, obs):
        st = self.st
        st.actualizar(obs)
        if st.pendientes and min(st.pendientes.values()) <= st.pasos_restantes - 1:
            return ("wait",), registro_simple(obs, st.resumen(), ("wait",), "Espera resultado.")
        libres = [j for j in self.orden if j in st.pruebas_posibles() and j not in st.hechas]
        if self.pedidas < self.n and libres:
            self.pedidas += 1
            return ("order", libres[0]), registro_simple(obs, st.resumen(), ("order", libres[0]),
                                                         f"Prueba al azar {self.pedidas}/{self.n}: {PRUEBAS[libres[0]]}.")
        k = st.lider()
        return ("decide", k), registro_simple(obs, st.resumen(), ("decide", k), f"Fin de pruebas aleatorias: decide la más probable ({DX[k]}).")


POLITICAS = ("AGENTE", "B0", "B1", "B2", "A1", "A2", "A3")


def crear_politica(nombre, semilla=0):
    m = modelo_agente()
    return {"AGENTE": lambda: Agente(m=m), "A1": lambda: Agente("A1", busqueda=False, m=m),
            "A2": lambda: Agente("A2", limites=False, m=m), "A3": lambda: Agente("A3", reglas=False, m=m),
            "B0": lambda: B0Panel(m), "B1": lambda: B1Reactiva(m), "B2": lambda: B2Aleatoria(m, semilla)}[nombre]()


# traza
def errores_traza(r, usa_creencias=True):
    """Verificación automática de un registro de traza (criterio de OE2). Lista vacía = válido."""
    e = [f"falta:{k}" for k in ("percepcion", "estado", "decision", "justificacion") if not r.get(k)]
    if e:
        return e
    if not {"motivo", "signos_vitales", "resultados", "alertas"} <= set(r["percepcion"]):
        e.append("percepcion_incompleta")
    b = r["estado"].get("creencia")
    if usa_creencias and (not isinstance(b, dict) or len(b) != 6 or abs(sum(b.values()) - 1) > 1e-3 or min(b.values()) < 0):
        e.append("creencia_invalida")
    if not str(r["decision"].get("accion", "")).startswith(("pedir:", "decidir:", "confirmar:", "esperar")):
        e.append("accion_invalida")
    if not str(r["justificacion"]).strip():
        e.append("justificacion_vacia")
    try:
        json.dumps(r)
    except TypeError:
        e.append("no_serializable")
    return e
