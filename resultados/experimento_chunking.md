# Experimento de chunking

Top-k = 5. Latencia: mediana de 3 ejecuciones por consulta.

## Promedio por estrategia y modo

| estrategia | modo | consultas | hit | mrr | precision | recall | evidencia | latencia_ms |
|---|---|---|---|---|---|---|---|---|
| fixed-size | hibrida | 10 | 1.000 | 0.795 | 0.500 | 0.950 | 0.900 | 374.860 |
| fixed-size | vectorial | 10 | 0.900 | 0.583 | 0.460 | 0.850 | 0.817 | 263.600 |
| sentence-aware | hibrida | 10 | 1.000 | 0.870 | 0.600 | 0.950 | 0.800 | 381.130 |
| sentence-aware | vectorial | 10 | 1.000 | 0.783 | 0.420 | 0.950 | 0.850 | 272.440 |

## Por tipo de pregunta

| tipo_pregunta | estrategia | modo | consultas | hit | precision | evidencia |
|---|---|---|---|---|---|---|
| dato_puntual | fixed-size | hibrida | 5 | 1.000 | 0.560 | 1.000 |
| dato_puntual | fixed-size | vectorial | 5 | 1.000 | 0.520 | 1.000 |
| dato_puntual | sentence-aware | hibrida | 5 | 1.000 | 0.600 | 0.900 |
| dato_puntual | sentence-aware | vectorial | 5 | 1.000 | 0.400 | 0.900 |
| explicacion | fixed-size | hibrida | 3 | 1.000 | 0.533 | 0.667 |
| explicacion | fixed-size | vectorial | 3 | 1.000 | 0.533 | 0.500 |
| explicacion | sentence-aware | hibrida | 3 | 1.000 | 0.667 | 0.500 |
| explicacion | sentence-aware | vectorial | 3 | 1.000 | 0.467 | 0.667 |
| sintesis | fixed-size | hibrida | 2 | 1.000 | 0.300 | 1.000 |
| sintesis | fixed-size | vectorial | 2 | 0.500 | 0.200 | 0.833 |
| sintesis | sentence-aware | hibrida | 2 | 1.000 | 0.500 | 1.000 |
| sintesis | sentence-aware | vectorial | 2 | 1.000 | 0.400 | 1.000 |

## Detalle por consulta (modo híbrido)

| id | estrategia | hit | mrr | precision | recall | evidencia | latencia_ms |
|---|---|---|---|---|---|---|---|
| Q01 | fixed-size | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 362.800 |
| Q01 | sentence-aware | 1.000 | 1.000 | 0.800 | 1.000 | 1.000 | 414.800 |
| Q02 | fixed-size | 1.000 | 0.500 | 0.400 | 1.000 | 0.500 | 419.800 |
| Q02 | sentence-aware | 1.000 | 0.500 | 0.600 | 1.000 | 0.000 | 359.500 |
| Q03 | fixed-size | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 359.200 |
| Q03 | sentence-aware | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 454.500 |
| Q04 | fixed-size | 1.000 | 1.000 | 0.400 | 1.000 | 1.000 | 381.700 |
| Q04 | sentence-aware | 1.000 | 1.000 | 0.400 | 1.000 | 1.000 | 363.700 |
| Q05 | fixed-size | 1.000 | 1.000 | 0.600 | 1.000 | 1.000 | 355.000 |
| Q05 | sentence-aware | 1.000 | 1.000 | 0.800 | 1.000 | 1.000 | 385.800 |
| Q06 | fixed-size | 1.000 | 0.200 | 0.200 | 1.000 | 0.500 | 371.700 |
| Q06 | sentence-aware | 1.000 | 1.000 | 0.400 | 1.000 | 0.500 | 332.400 |
| Q07 | fixed-size | 1.000 | 1.000 | 0.200 | 1.000 | 1.000 | 335.200 |
| Q07 | sentence-aware | 1.000 | 1.000 | 0.400 | 1.000 | 1.000 | 365.800 |
| Q08 | fixed-size | 1.000 | 1.000 | 0.600 | 1.000 | 1.000 | 383.200 |
| Q08 | sentence-aware | 1.000 | 1.000 | 0.600 | 1.000 | 0.500 | 330.500 |
| Q09 | fixed-size | 1.000 | 0.250 | 0.200 | 1.000 | 1.000 | 343.600 |
| Q09 | sentence-aware | 1.000 | 0.200 | 0.200 | 1.000 | 1.000 | 373.500 |
| Q10 | fixed-size | 1.000 | 1.000 | 0.400 | 0.500 | 1.000 | 436.400 |
| Q10 | sentence-aware | 1.000 | 1.000 | 0.800 | 0.500 | 1.000 | 430.800 |

## Chunks generados por estrategia

| estrategia | chunks | tokens_promedio | caracteres_promedio |
|---|---|---|---|
| fixed-size | 2350 | 242.500 | 893.400 |
| sentence-aware | 3715 | 174.500 | 638.700 |

(Cifras de la colección `chunks` con los 286 documentos, tomadas de la salida del notebook, sección 11.)
