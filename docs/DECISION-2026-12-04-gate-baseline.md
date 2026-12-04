# Decisión — re-baseline de los gates numéricos contra el oráculo

Fecha: 2026-12-04. Decidido por Alan. Evidencia de la lane de Qwen4.

## Qué pasó

Los gates 4, 5 y 6 fijaron sus baselines numéricos como `sha256` de los ids generados y de
los logits, medidos sobre el binario `9da8305d` (commit `87ac469`, gate 6, 2026-11-28).

Al portar Qwen4 se hizo la regresión sobre el modelo viejo (Flash-Next Q4_K_XL, greedy, semilla
42) y los ids coincidieron en cinco tokens y divergieron en el sexto. Los logits de las
posiciones 0-4 eran idénticos; desde la 5 aparecía una diferencia de ~1e-3 relativo.

## Qué se descartó, con qué evidencia

| Hipótesis | Prueba | Resultado |
|---|---|---|
| Los cambios del port (6 commits) alteraron la numérica | Build del commit base `4d049f5` sin cambios, mismos flags, y comparación de logits | `max abs diff = 0.0`, bit-idénticos: el port es inerte |
| Los flags de build explican la diferencia | Build del commit base con `GPU_TARGETS=gfx1201` (las del binario g8) en vez de `gfx1201;gfx1036` | Mismos ids que el otro build propio; ninguno reproduce a `9da8305d` |
| El binario desplegado y la fuente difieren en knobs | Conjunto de variables `Q4X_*` embebidas en ambos binarios | 63 en los dos, idénticas |
| La diferencia de PLE (`496` filas con 8 hits vs `80` con 0) venía del binario | Mover el perfil de expertos aprendido y repetir con el binario desplegado | Pasó a `80` con 0 hits: era el perfil caliente, no el binario |

## Estado

`9da8305d` no es reproducible desde el árbol versionado: su directorio de build fue
reconfigurado (hoy `build-hip` corre con `GGML_HIP=OFF`) y ningún `build*/ntransformer` en
disco hashea a él. Dos builds independientes de la fuente coinciden bit a bit entre sí y
discrepan del desplegado desde la quinta posición de decode.

## Decisión

1. Los gates numéricos se re-baselinan **contra el oráculo de llama.cpp** (dumps `s1`, `s2`,
   `p512`), que es una referencia externa y reproducible. El criterio pasa a ser KL y
   correlación de logits contra el oráculo, no el `sha256` de ids de un binario propio.
2. `9da8305d` queda como caja negra hasta recuperar su procedencia. No se usa como fuente de
   verdad numérica.
3. Se conservan los gates que no dependen de bits: determinismo del mismo binario entre
   corridas y entre sesiones, invariancia por tier de residencia, y el AC (acceptance) de que
   cada prompt dé un único output distinto a través de todos los tiers.
4. Cualquier gate que hoy cite `sha256` de ids o logits queda superado por esta nota.

## Consecuencia abierta

Si un `hit` y un `miss` del PLE tuvieran que dar los mismos bits y no lo hicieran, sería un bug
aparte. Con el perfil frío ambos caminos dieron los mismos ids en el binario desplegado, así que
no hay evidencia de eso; queda como sospecha sin cerrar.
