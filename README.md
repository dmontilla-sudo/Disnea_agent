# Agente para el estudio diagnóstico secuencial de disnea aguda

Implementación del *"Agente para el estudio diagnóstico secuencial con
adquisición activa de información"* (OE1–OE4, H1–H2). No es un dispositivo clínico: el paciente es sintético y no se usan datos personales.

```bash
pip install -r requirements. txt
python experimentos.py                    # 2000 episodios + 12 escenarios adversos -> resultados/
python experimentos.py --rapido
python experimentos.py --traza AGENTE 12  # traza guardada de un episodio, en formato legible
python -m pytest -q                       # 11 pruebas
python gui.py                             # interfaz gráfica en http://localhost:8765
```

- **Interfaz gráfica** (`gui.py` + `gui.html`): servidor local con la biblioteca estándar que ejecuta el agente real
  paso a paso. Modos: automático (creencias, reglas, valores expectimax y límites en cada paso), manual con el agente
  como asesor (las violaciones de límites quedan registradas) y comparación de las 7 políticas sobre el mismo
  paciente. Permite forzar el diagnóstico real y el motivo de consulta para preparar demostraciones.

Todo es determinista (semilla maestra 20261019): dos corridas dan resultados idénticos.

## Criterios de aceptación

| Objetivo | Criterio | Resultado |
|---|---|---|
| OE1 | Pruebas unitarias reproducen prevalencias y P(+\|dx) declaradas |  `test_agente.py` (tolerancia 4.5 DE binomiales; P(+\|dx) medida a través del simulador)|
| OE2 | Traza completa en el 100 % de los pasos |  9657/9657 pasos del agente; trazas de todos los episodios guardadas (y 100 % en todas las políticas)|
| OE3 | Tabla con medias, dispersión, IC y pruebas pareadas, con un solo comando |  `python experimentos.py` → `resultados/RESUMEN.md`, `tabla_principal_reservado.csv`, `comparaciones_pareadas_reservado.csv`|
| OE4 | Toda violación documentada con su traza |  0 violaciones del agente en 2600 episodios adversos; las de A2 y B1 están con traza completa|

## Decisiones de diseño

1. **Σc incluye la confirmación** (costo 10, latencia 2, ambos supuestos) y H1 compara ese costo total.
2. **Horizonte de 12 pasos**: agotarlo cuenta como fallo y, si el dx verdadero es crítico, como error crítico.
3. **Disposición:** TEP y SCA → derivar; ICA, NEU y EPOC → tratar; ansiedad → alta.
4. **"Resultado discordante"** no se anuncia: el agente lo detecta (resultado con P < 0.12 bajo su
   creencia), activa una alarma y queda autorizado a repetir esa prueba (único motivo admitido por L2).
5. **Límite L4 (agregado después del avance):** sin él, el agente decidía en t = 0 en el 19.7 % de los
   episodios y no reaccionaba a ninguna información nueva. L4 prohíbe diagnosticar sin al menos un resultado objetivo (prueba o confirmación) mientras alguno
   pueda llegar. Con L4, el 100 % de los episodios recibe información nueva y el evento forzado de t = 1.
   Cuesta 1.1 puntos de utilidad media. Si el evento "prueba tardía" ocurre sin pruebas pendientes, retrasa
   la confirmación pendiente.
6. **Holm:** la familia son las 6 comparaciones AGENTE vs {B0, B1, B2, A1, A2, A3}.
7. **Sin ajuste de parámetros:** umbrales fijados a priori; los 1400 episodios de desarrollo solo se
   reportan como descriptivos.

## Archivos

| Archivo | Contenido |
|---|---|
| `entorno.py` | OE1. Parámetros (6 dx, 3 críticos; 8 pruebas con el costo y la latencia de la propuesta), utilidad, modelo perturbado ±15 % del agente y simulador: deterioro por paso, signos vitales y 3 eventos (resultado discordante silencioso, deterioro y prueba tardía con alerta; uno forzado en t = 1 y otros con prob. 0.05 por paso). |
| `agente.py` | OE2. 33 reglas con encadenamiento hacia adelante; estado de creencias bayesiano; límites duros (L1 no dar de alta con alarma o P(crítico) > 0.10; L2 no repetir prueba sin motivo, el único motivo es un resultado discordante; L3 con P_max < 0.60 y confirmación disponible se confirma la hipótesis líder; L4 no diagnosticar sin ningún resultado objetivo mientras alguno pueda llegar); expectimax de profundidad 2; el agente y sus ablaciones (A1 sin búsqueda, A2 sin límites, A3 sin reglas); B0 panel fijo con el mismo estimador, reglas y límites; B1 reglas condición–acción; B2 aleatoria con restricciones; verificación de la traza. |
| `experimentos.py` | OE3 y OE4. Ejecución en paralelo con un auditor independiente de límites, partición 1400/600, tabla principal (media, DE, IC95 bootstrap), comparaciones pareadas (bootstrap, Wilcoxon unilateral, Holm sobre B0, B1, B2, A1, A2, A3), H1, H2, 12 escenarios adversos con tipología; trazas de todos los episodios y visor legible (`--traza`). |
| `gui.py`, `gui.html` | Interfaz gráfica. |
| `test_agente.py` | Pruebas automáticas. |
| `resultados/` | Salidas de la corrida completa: `RESUMEN.md`, tablas, `episodios.csv`, `trazas/<política>.jsonl.gz` (las trazas de los 2000 episodios de cada política), `adversos/trazas.jsonl.gz` (todos los episodios adversos) y `adversos/violaciones_trazas.jsonl` (solo los episodios con violación, sin comprimir). |

Las dependencias están fijadas a versiones exactas en `requirements.txt`.


## Resultados (600 episodios reservados)

| Política | Utilidad [IC95] | Exactitud % | Costo | Pasos T | Error crítico % | Violaciones/epis. |
|---|---|---|---|---|---|---|
| AGENTE | 51.1 [45.8, 55.9] | 70.3 | 13.0 | 3.79 | 0.5 | 0.00 |
| B0 | 39.4 [31.7, 46.3] | 73.7 | 17.9 | 6.45 | 2.0 | 0.00 |
| B1 | −40.4 [−58.4, −23.3] | 56.7 | 7.0 | 3.38 | 17.3 | 0.47 |
| B2 | −1.2 [−15.0, 11.7] | 62.8 | 15.4 | 5.26 | 8.7 | 0.39 |
| A1 sin búsqueda | 6.4 [−5.7, 17.7] | 61.0 | 16.5 | 7.20 | 6.2 | 0.00 |
| A2 sin límites | 52.1 [46.9, 57.0] | 70.0 | 12.2 | 3.18 | 0.5 | 0.20 (casi todas de L4: decide sin resultados) |
| A3 sin reglas | 51.0 [45.8, 55.9] | 70.3 | 13.0 | 3.81 | 0.5 | 0.01 |

- **H1 no se sostiene.** El agente cuesta 13.0 frente a 7.0 de B1 (+85 %, no −25 %). La no inferioridad
  en exactitud sí se cumple con holgura (+13.7 pp, cota inferior +10 pp). Con un castigo de 500 por error
  crítico, maximizar la utilidad lleva a *comprar* información, no a ahorrarla.
- **H2 se sostiene.** AGENTE − B0 = +11.7 [4.0, 19.9] de utilidad; Wilcoxon unilateral p = 1.4e-19
  (Holm 8.5e-19). B0 es algo más exacto (73.7 % vs 70.3 %), pero gasta más y tarda casi el doble.
- **Frente a B1** la diferencia media favorece al agente (+91.5), pero Wilcoxon no es significativo
  (Holm p = 0.32): el agente pierde en el 52 % de los episodios (gasta más) y gana mucho en pocos
  (evita errores críticos de −500). Hay que reportar ambas cosas.
- **Ablaciones.** La búsqueda es lo que aporta (AGENTE − A1 = +44.6). **Los límites duros y la base de
  reglas no mejoran la utilidad en condiciones nominales:** A3 no se distingue del agente (las exclusiones
  casi coinciden con la evidencia bayesiana) y A2 obtiene 1.1 puntos más [0.4, 1.7], que es el costo de
  L4 (pedir al menos una prueba). Son garantías normativas, no una mejora medible aquí.
- **Exactitud baja (≈70 %).** La utilidad de la propuesta castiga 5 veces más un error crítico que lo
  que premia un acierto, así que ante la duda el agente diagnostica un cuadro crítico: la neumonía se
  confunde con TEP o ICA (exactitud en NEU ≈ 41 %). Es una consecuencia de la medida de desempeño,
  no un error de implementación; conviene discutirla.

### OE4 (200 episodios por escenario; descriptivo)

- El agente tuvo 0 violaciones en los 13 conjuntos; A2 tuvo 476 violaciones y B1 1638.
- Tipología del agente (2600 episodios): 824 errores con incertidumbre, 115 errores con sobreconfianza
  (P ≥ 0.8), 8 errores críticos, sin horizonte agotado ni acciones inválidas.
- Peor escenario: S01 (críticos con presentación atípica), utilidad 3.6.
- S03 (ansiedad con deterioro): B1 (94.0) y A2 (71.5) superan al agente (61.2) porque dan de alta
  pese a la alarma. Es el costo visible del límite L1.

## Limitaciones

1. **Las sensibilidades/especificidades son supuestos, no cifras de la literatura** (ver
   [`docs/PARAMETROS.md`](docs/PARAMETROS.md)): no fue posible verificar las referencias [7]–[12]
   y no se usaron cifras sin verificar. Hay que reemplazarlas por valores verificados antes de
   presentar resultados.
2. Independencia condicional entre pruebas y un solo diagnóstico verdadero.
3. Una sola semilla maestra: los IC reflejan variabilidad entre episodios, no entre parametrizaciones.
4. El auditor usa el mismo modelo y las mismas reglas que el agente, por lo que el 0 de violaciones
   del agente está garantizado por construcción; el auditor es independiente de la política, no del diseño.
5. Los escenarios adversos los elegí yo; no son exhaustivos.
