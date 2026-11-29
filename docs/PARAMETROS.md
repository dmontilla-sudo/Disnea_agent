# Parámetros y supuestos

Estado de cada cifra: **[PROP]** fijada en la propuesta; **[SUP]** supuesto ilustrativo, sin fuente.

| Elemento | Valor | Estado |
|---|---|---|
| Diagnósticos y cuáles son críticos (TEP, SCA, ICA) | `DX`, `CRITICO` | [PROP] |
| Costo y latencia de las 8 pruebas | ECG (1,1), RX (3,2), TROP (4,2), BNP (4,2), DDIM (4,2), GASO (6,1), ECO (8,1), ANGIO (20,3) | [PROP] |
| Utilidad | `U = 100·1[acierto] − Σc − T − 500·1[error crítico]` | [PROP] |
| Confirmación: P(+ \| hipótesis verdadera) / P(+ \| falsa); un uso | 0.97 / 0.03 | [PROP] (la propuesta los llama ilustrativos) |
| Confirmación: costo / latencia | 10 / 2 pasos | [SUP] |
| Perturbación del modelo del agente | ±15 % relativo, semilla 15 | [PROP] |
| P(prueba + \| dx) (`P_POS`) | ver `entorno.py` | **[SUP]** (ver abajo) |
| Prevalencias, P(motivo \| dx), signos vitales, deterioro, fiebre | ver `entorno.py` | [SUP] |
| Eventos: 1 forzado en t = 1 + prob. 0.05 por paso; salto de deterioro 0.25; retraso 2 pasos | `Parametros` | [SUP] |
| Horizonte | 12 pasos | [SUP] |
| Umbrales de los límites: θ_crit = 0.10, τ_conf = 0.60 | `THETA_CRIT`, `TAU_CONF` en `agente.py` | [SUP], fijados a priori |
| Factor de exclusión blanda de las reglas | 0.15 | [SUP] |
| Umbral de discordancia: P(resultado \| creencia) < 0.12 | `UMBRAL_DISCORDANCIA` en `agente.py` | [SUP] |

## Sensibilidad y especificidad de las pruebas

La propuesta dice que estos valores se toman de la literatura cuando existe (refs. [7]–[12]).
**En esta versión no se usan cifras de esas referencias**: no se pudieron consultar los artículos
(la red de la sesión de desarrollo bloqueaba PubMed, Europe PMC, Crossref y las editoriales), y
una cifra que no se ha verificado no se debe citar. La matriz `P_POS` es un supuesto ilustrativo
con una forma clínicamente razonable (p. ej. dímero D muy sensible y poco específico para TEP,
angio-TC específica), pero sus valores no provienen de ninguna publicación.

**Para incorporar la literatura:** reemplace en `entorno.py` las celdas de `P_POS` para las
que tenga la cifra verificada en el artículo original (la sensibilidad va en la celda prueba ×
diagnóstico objetivo; la especificidad publicada es 1 − P(+) promediada sobre los diagnósticos no
objetivo, ponderada por su prevalencia) y anote aquí la fuente, la página y el contexto (población,
punto de corte). Las pruebas `test_agente.py` verifican automáticamente que el simulador
reproduce lo declarado.

## Supuesto de independencia condicional

Dado el diagnóstico, los resultados de las pruebas son independientes: el simulador los sortea por
separado y el estimador multiplica verosimilitudes. Es una simplificación (troponina y péptido
natriurético pueden elevarse juntos) y se declara como supuesto, como indica la propuesta.
