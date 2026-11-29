"""
    Pruebas automáticas:
    python -m pytest -q
    OE1: el simulador reproduce lo declarado.
    OE2: reglas, límites y traza. Además de estadística e interfaz gráfica.
"""

from dataclasses import replace
import numpy as np
import pandas as pd
import experimentos as E
import gui
from agente import POLITICAS, REGLAS, crear_politica, encadenar
from entorno import CRITICO, DX, P_POS, PRUEBAS, Parametros, Simulador, crear_episodio, es_error_critico, perturbar, utilidad

P = Parametros()
SEM = 777

def tol(p, n):
    return 4.5 * np.sqrt(max(p * (1 - p), 1e-4) / n) + 1e-3

# Pruebas para OE1
def test_declaraciones_y_utilidad_de_la_propuesta():
    assert [DX[i] for i in np.where(CRITICO)[0]] == ["TEP", "SCA", "ICA"] and len(PRUEBAS) == 8
    assert dict(zip(PRUEBAS, zip(P.costo, P.latencia))) == {"ECG": (1, 1), "RX": (3, 2), "TROP": (4, 2), "BNP": (4, 2),
                                                            "DDIM": (4, 2), "GASO": (6, 1), "ECO": (8, 1),
                                                            "ANGIO": (20, 3)}
    assert utilidad(True, 10, 3, False) == 87 and utilidad(False, 5, 2, True) == -507
    assert es_error_critico(0, 3) and not es_error_critico(0, 1) and es_error_critico(2, None)

def test_semilla_y_prevalencias():
    a, b = crear_episodio(P, SEM, 5), crear_episodio(P, SEM, 5)
    assert np.array_equal(a["u_prueba"], b["u_prueba"]) and a["dx"] == b["dx"]
    dx = np.array([crear_episodio(P, SEM, i)["dx"] for i in range(30000)])
    for d in range(6):
        assert abs((dx == d).mean() - P.prev[d]) < tol(P.prev[d], 30000)

def test_sensibilidad_especificidad_a_traves_del_simulador():
    q = replace(P, p_evento=0.0, paso_evento_forzado=-1, horizonte=40)
    pos, tot = np.zeros((8, 6)), np.zeros(6)
    for i in range(12000):
        ep = crear_episodio(q, SEM, i)
        sim = Simulador(q, ep)
        sim.reiniciar()
        tot[ep["dx"]] += 1
        got = {}
        for j in range(8):
            got.update(dict(sim.paso(("order", j))[0]["llegadas"]))
        while len(got) < 8:
            got.update(dict(sim.paso(("wait",))[0]["llegadas"]))
        for j, r in got.items():
            pos[j, ep["dx"]] += r
    for j in range(8):
        for d in range(6):
            assert abs(pos[j, d] / tot[d] - q.p_pos[j, d]) < tol(q.p_pos[j, d], tot[d]), (PRUEBAS[j], DX[d])

def test_confirmacion_un_uso():
    q = replace(P, p_evento=0.0, paso_evento_forzado=-1)
    aciertos = {True: [], False: []}
    for i in range(6000):
        ep = crear_episodio(q, SEM, i)
        sim = Simulador(q, ep)
        sim.reiniciar()
        sim.paso(("confirm", i % 6))
        k, res = sim.paso(("wait",))[0]["conf_resultado"]
        aciertos[k == ep["dx"]].append(res)
        assert sim.paso(("confirm", k))[0]["rechazo"] == "confirmacion_no_disponible"
    assert abs(np.mean(aciertos[True]) - 0.97) < tol(0.97, len(aciertos[True]))
    assert abs(np.mean(aciertos[False]) - 0.03) < tol(0.03, len(aciertos[False]))

def test_evento_en_todo_episodio_y_tres_tipos():
    tipos = set()
    for i in range(600):
        sim = Simulador(P, crear_episodio(P, SEM, i))
        sim.reiniciar()
        sim.paso(("order", 7))
        assert sim.eventos
        tipos |= {e["tipo"] for e in sim.eventos}
    assert {"resultado_discordante", "deterioro", "prueba_tardia"} <= tipos

# Pruebas para OE2
def test_reglas_y_encadenamiento():
    assert len(REGLAS) >= 30 and len({r[0] for r in REGLAS}) == len(REGLAS)
    hechos, disparadas = encadenar({"SatO2<90", "RX-", "ECO-"})
    assert {"hipoxemia", "pulmon_limpio", "alarma:sospecha_tep", "excluir:NEU"} <= hechos and "R18" in disparadas
    assert encadenar(hechos)[0] == hechos

def test_modelo_perturbado_15pct():
    rel = np.abs(perturbar(P).p_pos / P_POS - 1)
    assert 0.05 < rel.max() <= 0.15 + 1e-9


def test_traza_completa_y_limites():
    for nombre in POLITICAS:
        pol = crear_politica(nombre)
        for i in range(60):
            f = E.correr_episodio(pol, P, crear_episodio(P, 123, i))
            assert f["pasos_ok"] == f["pasos_traza"], nombre
            if nombre in ("AGENTE", "B0", "A1"):
                assert f["violaciones"] == 0
            if nombre == "A3":
                assert all(not r["estado"]["reglas_disparadas"] for r in f["traza"])
            if nombre == "AGENTE":  # condición 1: siempre percibe un resultado nuevo y ve el evento forzado
                assert f["pasos"] >= 1 and f["eventos"] >= 1 and any(r["percepcion"]["resultados"] or r["percepcion"]["confirmacion"] for r in f["traza"])
                for r in f["traza"]:  # L1: nunca da de alta con alarma o P(crítico) > 0.10
                    if r["decision"]["accion"] == "decidir:ANS":
                        assert not r["estado"]["alarmas"] and r["estado"]["p_critico"] <= 0.10


def test_reproducible():
    f = lambda: E.correr_episodio(crear_politica("AGENTE"), P, crear_episodio(P, 9, 4))
    assert f() == f()

# Pruebas para las estadísticas y la interfaz gráfica
def test_estadistica():
    adj = E.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["b"], 0.06)
    rng = np.random.default_rng(0)
    df = pd.DataFrame([{"politica": p, "ep": i, "costo": c + rng.random(), "acierto": int(rng.random() < 0.9)}
                       for i in range(300) for p, c in (("AGENTE", 5), ("B1", 10))])
    h = E.prueba_h1(df, range(300), B=500)
    assert h["cumple_costo"] and 0.4 < h["reduccion_costo"] < 0.6


def test_interfaz():
    s = gui.nuevo({"episodio": 12})
    for _ in range(20):
        r = gui.paso({"sesion": s["sesion"]})
        if r["terminado"]:
            break
    agente = gui.comparar({"episodio": 12})["filas"][0]
    assert r["resultado"]["utilidad"] == agente["utilidad"]
    s = gui.nuevo({"episodio": 12, "manual": True})
    r = gui.paso({"sesion": s["sesion"], "accion": {"tipo": "decidir", "valor": "ANS"}})
    assert r["registro"]["violaciones"]

