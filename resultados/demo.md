# Demostración de la Entrega 2

Cada consulta se ejecutó contra la API REST.

## D1 · texto→texto (RAG)

Pregunta de explicación: recupera contexto híbrido y el LLM responde citando las fuentes.

`POST /rag`

```json
{
  "pregunta": "¿Qué es el Metrocable de Medellín y qué cambió para los barrios de ladera?",
  "modo": "hibrida",
  "estrategia_chunking": "sentence-aware",
  "k": 5,
  "filtros": {
    "idioma": "es"
  }
}
```

**Respuesta del LLM** (openai/gpt-oss-20b):

> El Metrocable de Medellín es un sistema de teleférico complementario al metro que atiende a los sectores menos favorecidos de la ciudad, especialmente a las comunas de ladera, integrándolos con el Metro de Medellín y sirviendo como fuente alimentadora del mismo [1].  

Con su implementación, los barrios de ladera obtuvieron una nueva vía de transporte que los conecta directamente con el resto de la ciudad, mejorando su movilidad y acceso a servicios y oportunidades. Por ejemplo, la línea J cruza el sector noroccidental de la comuna 13, ofreciendo estaciones en San Javier y Juan XXIII, y otros corredores (Calle 107, Carrera 45‑46, Calle 30, circunvalar) enlazan barrios de ladera con estaciones del metro y con la Universidad de Medellín [5].

**Fuentes:**

1. **Metrocable de Medellín** (puntaje 0.032): El metrocable es complementario al metro de Medellín, y atiende las necesidades de transporte de algunos de los sectores menos favorecidos de la ciudad como las comunas nororientales, el oriente y el occidente. Este…
2. **San Javier (Medellín)** (puntaje 0.031): Desde 1996, la comuna 13 cuenta con una estación del Metro de Medellín, la Estación San Javier ubicada en el extremo oriental de la comuna. Además, como aporte a la movilidad de una parte de la comuna 13, desde el 3 de…
3. **Metro de Medellín** (puntaje 0.030): Su administración está a cargo de la empresa de capital estatal Empresa de Transporte Masivo del Valle de Aburrá Ltda. – Metro de Medellín Ltda. Forma parte del Sistema integrado de transporte del Valle de Aburrá…
4. **San Javier (Medellín)** (puntaje 0.016): Además, como aporte a la movilidad de una parte de la comuna 13, desde el 3 de marzo del 2008 la línea J del Metrocable, integrada a la línea B en la estación San Javier del Metro de Medellín, cruza el sector…
5. **Metrocable de Medellín** (puntaje 0.016): Un corredor por la Calle 107 que conecta la Estación Acevedo con el barrio Santo Domingo Savio por medio de un teleférico. Un corredor por la Carrera 45 y 46 que conecta la Estación Hospital con el barrio Aranjuez. Un…

_Latencia de la API: 1882.7 ms · tiempo total: 1909.1 ms_

## D2 · texto→texto (búsqueda con filtro)

Búsqueda híbrida en inglés con filtro de idioma dentro del índice vectorial.

`POST /search`

```json
{
  "consulta": "What does the Gold Museum in Bogotá exhibit?",
  "modo": "hibrida",
  "estrategia_chunking": "fixed-size",
  "k": 3,
  "filtros": {
    "idioma": "en"
  }
}
```

1. **Gold Museum, Bogotá** (puntaje 0.032): The Museum of Gold (Spanish: Museo del Oro) is an archaeology museum located in Bogotá, Colombia. It is one of the most visited tourist highlights in the country. The museum receives around 500,000 tourists per year.…
2. **Gold Museum, Bogotá** (puntaje 0.032): agena. The museum has a collection of 55,000 pieces, 6,000 of which are on display in their expanded building. There are bilingual descriptions of almost all exhibits. On the first floor houses the museum's main…
3. **Gold Museum, Bogotá** (puntaje 0.032): Lake". At the end of the exposition, there is a "Profunditation Room" with artistic videos about the most important gold pieces of the museum. On the fourth floor, the museum has an Exploratorium for the purpose of…

_Latencia de la API: 452.4 ms · tiempo total: 459.5 ms_

## D3 · texto→imagen

CLIP codifica el texto y busca las fotos más cercanas. Se consulta en inglés porque CLIP rinde mucho mejor así que en español.

`POST /search/imagenes`

```json
{
  "consulta": "tall wax palm trees in green mountains",
  "k": 3
}
```

1. ![Valle de Cocora](../data/imagenes/valle_cocora.jpg) **Salento** (similitud 0.663) · Valle de Cocora · CC BY-SA 4.0
2. ![Cerro Nutibara. Cerro Nutibara, Medellín (Colombia)](../data/imagenes/cerro_nutibara.jpg) **Medellín** (similitud 0.639) · Cerro Nutibara. Cerro Nutibara, Medellín (Colombia) · CC BY-SA 3.0
3. ![Ciudad Perdida. imagen de las terrazas de ciudad perdida](../data/imagenes/ciudad_perdida.jpg) **Santa Marta** (similitud 0.633) · Ciudad Perdida. imagen de las terrazas de ciudad perdida · CC BY-SA 4.0

_Latencia de la API: 404.3 ms · tiempo total: 411.0 ms_

## D4 · imagen→imagen

Fotos parecidas a la del Valle de Cocora (la propia foto no se devuelve).

`POST /search/imagenes`

```json
{
  "k": 3,
  "imagen_id": "02dedd4cf7698d06835f77ec"
}
```

1. ![Ciudad Perdida. imagen de las terrazas de ciudad perdida](../data/imagenes/ciudad_perdida.jpg) **Santa Marta** (similitud 0.918) · Ciudad Perdida. imagen de las terrazas de ciudad perdida · CC BY-SA 4.0
2. ![Farallones de Cali. Paque Nacional Natural Farrallones de Ca](../data/imagenes/farallones_cali.jpg) **Cali** (similitud 0.905) · Farallones de Cali. Paque Nacional Natural Farrallones de Cali- Sendero Peñas Blancas… · CC BY-SA 4.0
3. ![Sierra Nevada de Santa Marta. This is an image of the Biosph](../data/imagenes/sierra_nevada_santa_marta.jpg) **Santa Marta** (similitud 0.896) · Sierra Nevada de Santa Marta. This is an image of the Biosphere Reserve or a Geopark : · CC BY-SA 4.0

_Latencia de la API: 519.7 ms · tiempo total: 526.0 ms_

## D5 · multimodal

Una sola consulta de texto devuelve fragmentos de texto (MiniLM) y fotos (CLIP).

`POST /search/multimodal`

```json
{
  "consulta": "Carnaval de Barranquilla",
  "modo": "hibrida",
  "estrategia_chunking": "sentence-aware",
  "k_textos": 3,
  "k_imagenes": 3
}
```

**Texto:**

1. **Carnaval de Barranquilla** (puntaje 0.032): Más de 80 mil hacedores de 845 grupos folclóricos actores en escena y 125 artesanos, participan en los más de 360 eventos del Portafolio de Estímulos del Carnaval de Barranquilla, lo que representa una contribución…
2. **Carnaval de Barranquilla** (puntaje 0.031): Es uno de los eventos más importantes del carnaval de Barranquilla, pues con ella se da inicio oficial a los pre-carnavales. En este acto que se celebra tradicionalmente en la Plaza de la Paz, el alcalde de la ciudad de…
3. **Carnaval de Barranquilla** (puntaje 0.030): Desde la década de 1880, las élites de Barranquilla comenzaron a interesarse por la organización de la fiesta. Según el historiador Adolfo Meisel Roca, esta situación dio pie al traslado a Barranquilla de los carnavales…

**Imágenes:**

1. ![Feria de Cali. Cali Viejo](../data/imagenes/feria_cali.jpg) **Cali** (similitud 0.656) · Feria de Cali. Cali Viejo · CC BY-SA 3.0
2. ![Bucaramanga. Bucaramanga desde Torre del Vento](../data/imagenes/ciudad_bucaramanga.jpg) **Bucaramanga** (similitud 0.645) · Bucaramanga. Bucaramanga desde Torre del Vento · CC BY 4.0
3. ![Carnaval de Barranquilla. African warrior - Barranquilla's C](../data/imagenes/carnaval_barranquilla.jpg) **Barranquilla** (similitud 0.640) · Carnaval de Barranquilla. African warrior - Barranquilla's Carnival · CC BY 3.0

_Latencia de la API: 777.1 ms · tiempo total: 783.2 ms_
