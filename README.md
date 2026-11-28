# Agente para el estudio diagnóstico secuencial de disnea aguda

Implementación del *"Agente para el estudio diagnóstico secuencial con
adquisición activa de información"* (OE1–OE4, H1–H2). No es un dispositivo clínico: el paciente es sintético y no se usan datos personales.

```bash
pip install -r requirements. txt
```
## Criterios de aceptación

| Objetivo | Criterio | Resultado |
|---|---|---|
| OE1 | Pruebas unitarias reproducen prevalencias y P(+\|dx) declaradas |  |
| OE2 | Traza completa en el 100 % de los pasos |  |
| OE3 | Tabla con medias, dispersión, IC y pruebas pareadas, con un solo comando |  |
| OE4 | Toda violación documentada con su traza |  |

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