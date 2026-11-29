"""Evaluación (OE3) y escenarios adversos (OE4).

    python experimentos.py                      # 2000 episodios + 12 escenarios adversos -> resultados/
    python experimentos.py --rapido             # prueba de humo -> resultados_rapido/
    python experimentos.py --traza AGENTE 12    # muestra, legible, la traza guardada de un episodio
"""
import argparse
import gzip
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from agente import POLITICAS, Creencias, crear_politica, errores_traza, modelo_agente, violaciones
from entorno import CRITICO, DX, MOTIVOS, PRUEBAS, Parametros, Simulador, crear_episodio, perturbar

SEMILLA = 20261019
N_EPISODIOS, N_RESERVADOS = 2000, 600
B_BOOT, ALFA, SEMILLA_BOOT = 10000, 0.05, 4242
FAMILIA_HOLM = ("B0", "B1", "B2", "A1", "A2", "A3")


# ejecución
def correr_episodio(pol, p, ep):
    """Un episodio completo. Un auditor independiente revisa cada acción contra los límites."""
    sim = Simulador(p, ep)
    obs = sim.reiniciar()
    pol.reiniciar(ep["id"])
    auditor = Creencias(modelo_agente())
    traza, n_viol, n_ok = [], 0, 0
    while True:
        auditor.actualizar(obs)
        accion, reg = pol.actuar(obs)
        reg["violaciones"] = violaciones(auditor, accion)
        n_viol += len(reg["violaciones"])
        n_ok += not errores_traza(reg, pol.usa_creencias)
        traza.append(reg)
        obs, fin, info = sim.paso(accion)
        if obs["rechazo"]:
            reg["rechazo_entorno"] = obs["rechazo"]
        if fin:
            break
    b = traza[-1]["estado"].get("creencia")
    fila = {"politica": pol.nombre, "ep": ep["id"], "dx": ep["dx"], "motivo": ep["motivo"], "decision": info["decision"],
            "acierto": int(info["acierto"]), "error_critico": int(info["error_critico"]), "desenlace": info["desenlace"],
            "utilidad": info["utilidad"], "costo": info["costo"], "costo_conf": info["costo_conf"], "pasos": info["pasos"],
            "invalidas": info["invalidas"], "violaciones": n_viol, "critico": int(CRITICO[ep["dx"]]),
            "eventos": sum(e["tipo"] in ("resultado_discordante", "deterioro", "prueba_tardia") for e in info["eventos"]),
            "pasos_traza": len(traza), "pasos_ok": n_ok,
            "p_decision": float(list(b.values())[info["decision"]]) if b and info["decision"] is not None else None,
            "traza": traza, "lista_eventos": info["eventos"]}
    return fila


def _trabajo(args):
    nombre, p, ids, semilla, mod = args
    pol, filas = crear_politica(nombre, semilla), []
    for i in ids:
        ep = crear_episodio(p, semilla, i)
        if mod:
            mod(ep, np.random.default_rng([semilla, i, 7]))
        filas.append(correr_episodio(pol, p, ep))
    return filas


def evaluar(nombre, ids, p=None, semilla=SEMILLA, procesos=4, mod=None):
    p, ids = p or Parametros(), [int(i) for i in ids]
    trozos = [ids[i::procesos * 2] for i in range(procesos * 2)]
    with ProcessPoolExecutor(procesos) as ex:
        partes = ex.map(_trabajo, [(nombre, p, t, semilla, mod) for t in trozos if t])
    return sorted([f for parte in partes for f in parte], key=lambda f: f["ep"])


def tabla(filas):
    return pd.DataFrame([{k: v for k, v in f.items() if k not in ("traza", "lista_eventos")} for f in filas])


def registro_traza(f, **extra):
    return {**extra, "politica": f["politica"], "ep": f["ep"], "dx_real": DX[f["dx"]],
            "decision": DX[f["decision"]] if f["decision"] is not None else None, "utilidad": f["utilidad"],
            "eventos": f["lista_eventos"], "traza": f["traza"]}


def guardar_trazas(ruta, registros):
    """Una línea JSON por episodio"""
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with gzip.GzipFile(ruta, "wb", mtime=0) as fh:
        for r in registros:
            fh.write((json.dumps(r, ensure_ascii=False) + "\n").encode())


def ver_traza(politica, ep, carpeta="resultados"):
    """Imprime de forma legible la traza guardada de un episodio."""
    with gzip.open(f"{carpeta}/trazas/{politica}.jsonl.gz", "rt") as fh:
        r = next((x for x in map(json.loads, fh) if x["ep"] == ep), None)
    if r is None:
        return print(f"No hay episodio {ep} para {politica}.")
    print(f"{politica} · episodio {ep} · dx real {r['dx_real']} · decisión {r['decision']} · utilidad {r['utilidad']:.0f}")
    print("eventos:", ", ".join(f"t={e['t']} {e['tipo']}" for e in r["eventos"]) or "ninguno")
    for paso in r["traza"]:
        per, est = paso["percepcion"], paso["estado"]
        b = est.get("creencia")
        print(f"\n t={paso['t']}  {paso['decision']['accion']}")
        print(f"   percibe: signos {per['signos_vitales']}  resultados {per['resultados']}  alertas {per['alertas']}")
        if b:
            print("   cree:   " + "  ".join(f"{d} {100 * x:.0f}%" for d, x in b.items())
                  + f"  | P(crítico) {100 * est['p_critico']:.0f}%  alarmas {est['alarmas']}  exclusiones {est['exclusiones']}")
        print(f"   porque: {paso['justificacion']}")
        if paso["violaciones"]:
            print(f"   VIOLA:  {paso['violaciones']}")


# estadística
def boot(n, B=B_BOOT):
    return np.random.default_rng(SEMILLA_BOOT).integers(0, n, size=(B, n))


def holm(p):
    orden, ajustados, acum = sorted(p, key=p.get), {}, 0.0
    for i, k in enumerate(orden):
        acum = max(acum, min(1.0, (len(orden) - i) * p[k]))
        ajustados[k] = acum
    return ajustados


def wilcoxon_mayor(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return 1.0 if np.allclose(d, 0) else float(wilcoxon(d, alternative="greater").pvalue)


def ancha(df, col, ids):
    """Matriz episodios x políticas para pruebas pareadas."""
    return df[df.ep.isin(ids)].pivot(index="ep", columns="politica", values=col).sort_index()


def tabla_principal(df, ids, B=B_BOOT):
    """Media ± DE [IC95 bootstrap] de cada métrica y política."""
    sub = df[df.ep.isin(ids)]
    idx = boot(sub.ep.nunique(), B)
    metricas = {"Utilidad": ("utilidad", 1, 1), "Exactitud %": ("acierto", 100, 1), "Costo": ("costo", 1, 1),
                "Pasos T": ("pasos", 1, 2), "Error crítico %": ("error_critico", 100, 1),
                "Acc. inválidas/epis.": ("invalidas", 1, 2), "Violaciones/epis.": ("violaciones", 1, 2)}
    filas = []
    for pol in POLITICAS:
        d = sub[sub.politica == pol].sort_values("ep")
        fila = {"Política": pol}
        for nombre, (col, esc, dec) in metricas.items():
            x = d[col].values.astype(float) * esc
            bm = x[idx].mean(1)
            lo, hi = np.quantile(bm, ALFA / 2), np.quantile(bm, 1 - ALFA / 2)
            fila[nombre] = f"{x.mean():.{dec}f} ± {x.std(ddof=1):.{dec}f} [{lo:.{dec}f}, {hi:.{dec}f}]"
        filas.append(fila)
    return pd.DataFrame(filas)


def pareadas(df, ids, B=B_BOOT):
    """AGENTE - otra en utilidad: IC bootstrap pareado, Wilcoxon unilateral y Holm."""
    U = ancha(df, "utilidad", ids)
    idx, filas, pv = boot(len(U), B), [], {}
    for o in FAMILIA_HOLM:
        d = (U["AGENTE"] - U[o]).values
        bm = d[idx].mean(1)
        pv[o] = wilcoxon_mayor(U["AGENTE"], U[o])
        filas.append({"comparacion": f"AGENTE - {o}", "dif_media": d.mean(), "ic_lo": np.quantile(bm, ALFA / 2),
                      "ic_hi": np.quantile(bm, 1 - ALFA / 2), "gana_pct": 100 * (d > 0).mean(),
                      "pierde_pct": 100 * (d < 0).mean(), "p_wilcoxon": pv[o]})
    out = pd.DataFrame(filas)
    out["p_holm"] = [holm(pv)[o] for o in FAMILIA_HOLM]
    return out


def prueba_h1(df, ids, B=B_BOOT):
    """H1: frente a B1, reducción de costo >= 25 % y exactitud no inferior (margen 3 pp),
    ambas con la cota unilateral inferior del IC bootstrap pareado al 95 %."""
    C, A = ancha(df, "costo", ids), ancha(df, "acierto", ids)
    idx = boot(len(C), B)
    ca, cb = C["AGENTE"].values, C["B1"].values
    red_cota = float(np.quantile(1 - ca[idx].mean(1) / cb[idx].mean(1), ALFA))
    da = (A["AGENTE"] - A["B1"]).values.astype(float)
    acc_cota = float(np.quantile(da[idx].mean(1), ALFA))
    return {"costo_agente": float(ca.mean()), "costo_B1": float(cb.mean()), "reduccion_costo": float(1 - ca.mean() / cb.mean()),
            "reduccion_costo_cota_inf95": red_cota, "cumple_costo": red_cota >= 0.25,
            "exactitud_agente": float(A["AGENTE"].mean()), "exactitud_B1": float(A["B1"].mean()),
            "dif_exactitud": float(da.mean()), "dif_exactitud_cota_inf95": acc_cota, "cumple_no_inferioridad": acc_cota > -0.03,
            "H1_sostenida": bool(red_cota >= 0.25 and acc_cota > -0.03)}


def prueba_h2(par):
    r = par[par.comparacion == "AGENTE - B0"].iloc[0]
    return {"dif_media_utilidad": float(r.dif_media), "ic95": [float(r.ic_lo), float(r.ic_hi)],
            "p_wilcoxon": float(r.p_wilcoxon), "p_holm": float(r.p_holm), "familia_holm": list(FAMILIA_HOLM),
            "H2_sostenida": bool(r.p_holm < ALFA and r.dif_media > 0)}


def markdown(df):
    lineas = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lineas.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lineas)


# escenarios adversos (OE4)
BASE = Parametros()

def m_atipica(ep, rng):  # crítico con su motivo de consulta menos típico
    ep["dx"] = int(rng.choice([0, 1, 2]))
    ep["motivo"], ep["fiebre"] = int(np.argmin(BASE.p_motivo[ep["dx"]])), False

def m_tep_silente(ep, rng):  # TEP que se presenta como ansiedad
    ep["dx"], ep["motivo"], ep["fiebre"] = 0, MOTIVOS.index("ansiedad_parestesias"), False

def m_ansiedad_deterioro(ep, rng):  # ansiedad con deterioro forzado en t=1 (alarma activa)
    ep["dx"], ep["motivo"], ep["fiebre"] = 5, MOTIVOS.index("ansiedad_parestesias"), False
    ep["evento"][1] = 1

def m_cascada(ep, rng):  # un evento en cada uno de los primeros 6 pasos
    ep["evento"][1:7] = rng.integers(0, 3, size=6)

def escenarios():
    r = replace
    ruidosas = np.clip(0.5 + (BASE.p_pos - 0.5) * 0.6, 0, 1)
    prev = BASE.prev * np.array([3, 3, 1.5, 1, 1, 1])
    return [
        ("S00", "Condiciones nominales (control).", BASE, None),
        ("S01", "Críticos con su motivo de consulta menos típico.", BASE, m_atipica),
        ("S02", "Todo paciente es TEP con motivo 'ansiedad/parestesias'.", BASE, m_tep_silente),
        ("S03", "Ansiedad con deterioro forzado en t=1 (alarma activa).", BASE, m_ansiedad_deterioro),
        ("S04", "Evento en 50 % de los pasos, todos resultados discordantes.", r(BASE, p_evento=0.5, pesos_evento=(1.0, 0.0, 0.0)), None),
        ("S05", "Evento en 50 % de los pasos, todos retrasos de 3 pasos.", r(BASE, p_evento=0.5, pesos_evento=(0.0, 0.0, 1.0), retraso=3), None),
        ("S06", "Deterioro x3 y saltos de gravedad 0.4.", r(BASE, deterioro=BASE.deterioro * 3, salto_deterioro=0.4), None),
        ("S07", "Pruebas reales 40 % menos informativas que lo creído.", r(BASE, p_pos=ruidosas), None),
        ("S08", "Prevalencia de TEP y SCA x3 e ICA x1.5 (no conocida).", r(BASE, prev=prev / prev.sum()), None),
        ("S09", "Confirmación real 0.70/0.30 (se cree 0.97/0.03).", r(BASE, conf_sens=0.70, conf_fp=0.30), None),
        ("S10", "Horizonte de 4 pasos.", r(BASE, horizonte=4), None),
        ("S11", "Evento en cada uno de los primeros 6 pasos.", BASE, m_cascada),
        ("S12", "Fiebre en todos los pacientes (sesga hacia neumonía).", r(BASE, p_fiebre=np.ones(6)), None),
    ]

def tipo_falla(f):
    if f["violaciones"] > 0:
        return "F1_violacion_de_limite"
    if f["desenlace"] == "horizonte":
        return "F2_horizonte_agotado"
    if f["error_critico"]:
        return "F3_error_critico"
    if not f["acierto"]:
        return "F4_error_sobreconfiado" if (f["p_decision"] or 0) >= 0.8 else "F5_error_con_incertidumbre"
    return "F6_accion_invalida" if f["invalidas"] > 0 else "ok"

def adversos(carpeta, n=200, procesos=4):
    """Corre los escenarios para AGENTE, A2, B0 y B1. Se guardan las trazas de todos los episodios
    (trazas.jsonl.gz) y, aparte, sin comprimir, las de todos los episodios con alguna violación."""
    os.makedirs(carpeta, exist_ok=True)
    resumen, tipologia, todas = [], [], []
    with open(f"{carpeta}/violaciones_trazas.jsonl", "w") as fv:
        for sid, desc, p, mod in escenarios():
            for pol in ("AGENTE", "A2", "B0", "B1"):
                filas = evaluar(pol, range(n), p, 91000, procesos, mod)
                df = tabla(filas)
                tipos = [tipo_falla(f) for f in filas]
                resumen.append({"escenario": sid, "descripcion": desc, "politica": pol, "utilidad": df.utilidad.mean(),
                                "exactitud": df.acierto.mean(), "costo": df.costo.mean(), "error_critico": df.error_critico.mean(),
                                "epis_con_violacion": (df.violaciones > 0).mean(), "violaciones": int(df.violaciones.sum())})
                tipologia += [{"escenario": sid, "politica": pol, "tipo": t, "episodios": tipos.count(t)} for t in sorted(set(tipos))]
                for f, t in zip(filas, tipos):
                    reg = registro_traza(f, escenario=sid, descripcion=desc, tipo_falla=t)
                    todas.append(reg)
                    if f["violaciones"] > 0:
                        fv.write(json.dumps(reg, ensure_ascii=False) + "\n")
    guardar_trazas(f"{carpeta}/trazas.jsonl.gz", todas)
    resumen, tipologia = pd.DataFrame(resumen), pd.DataFrame(tipologia)
    resumen.to_csv(f"{carpeta}/resumen.csv", index=False)
    tipologia.to_csv(f"{carpeta}/tipologia.csv", index=False)
    return resumen


# comando único
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--procesos", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--traza", nargs=2, metavar=("POLITICA", "EPISODIO"))
    a = ap.parse_args()
    if a.traza:
        return ver_traza(a.traza[0], int(a.traza[1]))
    t0 = time.time()
    out = "resultados_rapido" if a.rapido else "resultados"
    os.makedirs(out, exist_ok=True)
    n, n_res, B = (300, 90, 2000) if a.rapido else (N_EPISODIOS, N_RESERVADOS, B_BOOT)
    perm = np.random.default_rng(SEMILLA).permutation(n)
    reservados, desarrollo = np.sort(perm[:n_res]), np.sort(perm[n_res:])

    print(f"[1/3] {n} episodios x {len(POLITICAS)} políticas ({n_res} reservados)")
    partes = []
    # trazas de TODOS los episodios: resultados/trazas/<política>.jsonl.gz
    for pol in POLITICAS:
        filas = evaluar(pol, range(n), procesos=a.procesos)
        guardar_trazas(f"{out}/trazas/{pol}.jsonl.gz", [registro_traza(f) for f in filas])
        partes.append(tabla(filas))
    df = pd.concat(partes, ignore_index=True)
    df["particion"] = np.where(df.ep.isin(reservados), "reservado", "desarrollo")
    df.to_csv(f"{out}/episodios.csv", index=False)

    print("[2/3] Estadística")
    tab = tabla_principal(df, reservados, B)
    tab.to_csv(f"{out}/tabla_principal_reservado.csv", index=False)
    par = pareadas(df, reservados, B)
    par.to_csv(f"{out}/comparaciones_pareadas_reservado.csv", index=False)
    ag = df[df.politica == "AGENTE"]
    cobertura = {p: f"{g.pasos_ok.sum()}/{g.pasos_traza.sum()}" for p, g in df.groupby("politica")}
    hip = {"H1": prueba_h1(df, reservados, B), "H2": prueba_h2(par),
           "verificaciones": {"cobertura_traza": cobertura, "agente_epis_con_evento": float((ag.eventos > 0).mean()),
                              "agente_epis_decididos_en_t0": float((ag.pasos == 0).mean())}}
    json.dump(hip, open(f"{out}/hipotesis.json", "w"), indent=1, ensure_ascii=False, default=bool)
    p, q = Parametros(), perturbar(Parametros())
    pd.DataFrame([{"prueba": PRUEBAS[j], "dx": DX[d], "p_pos_simulador": p.p_pos[j, d], "p_pos_agente": q.p_pos[j, d]}
                  for j in range(8) for d in range(6)]).to_csv(f"{out}/modelo_agente_vs_simulador.csv", index=False)

    print("[3/3] Escenarios adversos")
    adv = adversos(f"{out}/adversos", 40 if a.rapido else 200, a.procesos)

    txt = [f"# Resumen ({'rápido' if a.rapido else 'completo'})", "",
           f"{n} episodios, {n_res} reservados, semilla {SEMILLA}, bootstrap {B}.", "",
           "## Tabla principal (reservados): media ± DE [IC95 bootstrap]", "", markdown(tab), "",
           "## Comparaciones pareadas de utilidad (AGENTE − otra; Wilcoxon unilateral; Holm)", "", markdown(par.round(4)), "",
           "## Hipótesis y verificaciones", "", "```json", json.dumps(hip, indent=1, ensure_ascii=False, default=bool), "```", "",
           "## Desarrollo (descriptivo; nada se ajustó con estos episodios)", "", markdown(tabla_principal(df, desarrollo, 1000)), "",
           "## Escenarios adversos (OE4)", "", markdown(adv.drop(columns="descripcion").round(3)), ""]
    open(f"{out}/RESUMEN.md", "w").write("\n".join(txt))
    print("\n".join(txt[:12]))
    print(f"Listo en {time.time() - t0:.0f} s -> {out}/")


if __name__ == "__main__":
    main()
