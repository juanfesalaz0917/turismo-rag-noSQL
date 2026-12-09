# Evaluación de las respuestas del LLM por estrategia de chunking

Corrida 2026-12-08T19:50:44Z · generador `openai/gpt-oss-20b` · juez `openai/gpt-oss-120b` · modo hibrida · top-k = 5

## Promedio por estrategia

| estrategia | consultas | faithfulness | answer_relevancy | context_recall | exactitud | latencia_ms |
|---|---|---|---|---|---|---|
| fixed-size | 10 | 0.855 | 0.825 | 0.758 | 0.550 | 1321.590 |
| sentence-aware | 10 | 0.993 | 0.875 | 0.875 | 0.658 | 1176.910 |

## Por tipo de pregunta

| tipo_pregunta | estrategia | consultas | faithfulness | answer_relevancy | context_recall | exactitud | latencia_ms |
|---|---|---|---|---|---|---|---|
| dato_puntual | fixed-size | 5 | 1.000 | 1.000 | 1.000 | 0.700 | 1677.960 |
| dato_puntual | sentence-aware | 5 | 1.000 | 0.950 | 1.000 | 0.700 | 1004.500 |
| explicacion | fixed-size | 3 | 0.583 | 0.667 | 0.472 | 0.333 | 914.267 |
| explicacion | sentence-aware | 3 | 1.000 | 0.833 | 0.750 | 0.583 | 1392.367 |
| sintesis | fixed-size | 2 | 0.898 | 0.625 | 0.583 | 0.500 | 1041.650 |
| sintesis | sentence-aware | 2 | 0.965 | 0.750 | 0.750 | 0.666 | 1284.750 |

## Detalle por consulta

| id | estrategia | faithfulness | answer_relevancy | context_recall | exactitud | latencia_ms |
|---|---|---|---|---|---|---|
| Q01 | fixed-size | 1.000 | 1.000 | 1.000 | 1.000 | 4378.500 |
| Q01 | sentence-aware | 1.000 | 1.000 | 1.000 | 1.000 | 843.000 |
| Q02 | fixed-size | 0.000 | 0.250 | 0.667 | 0.000 | 617.100 |
| Q02 | sentence-aware | 1.000 | 1.000 | 1.000 | 1.000 | 1136.200 |
| Q03 | fixed-size | 0.750 | 1.000 | 0.250 | 0.500 | 1172.100 |
| Q03 | sentence-aware | 1.000 | 0.750 | 0.500 | 0.250 | 1396.800 |
| Q04 | fixed-size | 1.000 | 1.000 | 1.000 | 1.000 | 935.000 |
| Q04 | sentence-aware | 1.000 | 1.000 | 1.000 | 1.000 | 1241.800 |
| Q05 | fixed-size | 1.000 | 1.000 | 1.000 | 0.500 | 747.600 |
| Q05 | sentence-aware | 1.000 | 1.000 | 1.000 | 1.000 | 813.200 |
| Q06 | fixed-size | 1.000 | 0.750 | 0.500 | 0.500 | 953.600 |
| Q06 | sentence-aware | 1.000 | 0.750 | 0.750 | 0.500 | 1644.100 |
| Q07 | fixed-size | 1.000 | 1.000 | 1.000 | 1.000 | 719.200 |
| Q07 | sentence-aware | 1.000 | 1.000 | 1.000 | 0.500 | 1101.800 |
| Q08 | fixed-size | 1.000 | 1.000 | 1.000 | 0.000 | 1609.500 |
| Q08 | sentence-aware | 1.000 | 0.750 | 1.000 | 0.000 | 1022.700 |
| Q09 | fixed-size | 0.964 | 0.750 | 0.833 | 0.667 | 1202.400 |
| Q09 | sentence-aware | 0.929 | 1.000 | 1.000 | 1.000 | 1077.100 |
| Q10 | fixed-size | 0.833 | 0.500 | 0.333 | 0.333 | 880.900 |
| Q10 | sentence-aware | 1.000 | 0.500 | 0.500 | 0.333 | 1492.400 |

## Respuestas

### Q01 · fixed-size

**Pregunta:** ¿En qué año y por quién fue fundada Cartagena de Indias?

**Esperada:** Fue fundada en 1533 por Pedro de Heredia.

**Generada:** Cartagena de Indias fue fundada el 1 de junio de 1533 por Pedro de Heredia. [1]

### Q01 · sentence-aware

**Pregunta:** ¿En qué año y por quién fue fundada Cartagena de Indias?

**Esperada:** Fue fundada en 1533 por Pedro de Heredia.

**Generada:** Cartagena de Indias fue fundada en 1533 por Pedro de Heredia. [1][2]

### Q02 · fixed-size

**Pregunta:** ¿Por qué se construyeron las murallas de Cartagena?

**Esperada:** Para defender la ciudad y su puerto de los ataques de piratas, corsarios y potencias enemigas, porque Cartagena era un puerto clave del comercio colonial español.

**Generada:** No se menciona en los fragmentos el motivo por el cual se construyeron las murallas de Cartagena.

### Q02 · sentence-aware

**Pregunta:** ¿Por qué se construyeron las murallas de Cartagena?

**Esperada:** Para defender la ciudad y su puerto de los ataques de piratas, corsarios y potencias enemigas, porque Cartagena era un puerto clave del comercio colonial español.

**Generada:** Se construyeron las murallas de Cartagena como medio de defensa de la ciudad, ya que era un puerto estratégico y se necesitaba proteger el comercio de oro y plata que llegaba a Europa. En particular, el Castillo de San Felipe y las murallas fueron erigidos para protegerse contra los piratas que amenazaban la zona mientras los barcos transportaban el oro a Europa [3][5].

### Q03 · fixed-size

**Pregunta:** ¿En qué consiste el Desfile de Silleteros de la Feria de las Flores?

**Esperada:** Es el acto central de la Feria de las Flores de Medellín: campesinos del corregimiento de Santa Elena recorren la ciudad cargando a la espalda silletas decoradas con flores.

**Generada:** El Desfile de Silleteros es la marcha que realizan los campesinos que llevan las silletas (cestas de flores) sobre la espalda para presentar sus flores en Medellín. En la primera edición solo participaron 40 campesinos del corregimiento de Santa Elena, que se agruparon en el Parque de Bolívar [3]. Este desfile forma parte de la Feria de las Flores y destaca el icono de los silleteros, quienes utilizan silletas tradicionales para transportar sus arreglos florales [1][2].

### Q03 · sentence-aware

**Pregunta:** ¿En qué consiste el Desfile de Silleteros de la Feria de las Flores?

**Esperada:** Es el acto central de la Feria de las Flores de Medellín: campesinos del corregimiento de Santa Elena recorren la ciudad cargando a la espalda silletas decoradas con flores.

**Generada:** El Desfile de Silleteros es el evento central de la Feria de las Flores, donde más de 500 silleteros muestran sus creaciones florales en diferentes categorías. Se lleva a cabo en la Avenida Guayabal. [5]

### Q04 · fixed-size

**Pregunta:** ¿Qué departamentos forman el Paisaje Cultural Cafetero y desde cuándo es Patrimonio de la Humanidad?

**Esperada:** Caldas, Quindío, Risaralda y Valle del Cauca; la UNESCO lo inscribió en 2011.

**Generada:** Los departamentos que conforman el Paisaje Cultural Cafetero son Caldas, Quindío, Risaralda y Valle del Cauca [5].  
Fue declarado Patrimonio de la Humanidad por la UNESCO el 25 de junio de 2011 [1].

### Q04 · sentence-aware

**Pregunta:** ¿Qué departamentos forman el Paisaje Cultural Cafetero y desde cuándo es Patrimonio de la Humanidad?

**Esperada:** Caldas, Quindío, Risaralda y Valle del Cauca; la UNESCO lo inscribió en 2011.

**Generada:** El Paisaje Cultural Cafetero está compuesto por los departamentos de Caldas, Quindío, Risaralda y Valle del Cauca [4], y fue declarado Patrimonio de la Humanidad el 25 de junio de 2011 [1].

### Q05 · fixed-size

**Pregunta:** ¿Dónde queda el Valle de Cocora y qué árbol lo caracteriza?

**Esperada:** En Salento, Quindío; lo caracteriza la palma de cera del Quindío, árbol nacional de Colombia.

**Generada:** El Valle de Cocora se encuentra en la cordillera central de los Andes colombianos, dentro del departamento del Quindío y en el área de influencia del Parque Nacional Natural Los Nevados [1]. El árbol que lo caracteriza es la palma de cera del Quindío (Ceroxylon quindiuense) [1][4].

### Q05 · sentence-aware

**Pregunta:** ¿Dónde queda el Valle de Cocora y qué árbol lo caracteriza?

**Esperada:** En Salento, Quindío; lo caracteriza la palma de cera del Quindío, árbol nacional de Colombia.

**Generada:** El Valle de Cocora se encuentra en el departamento del Quindío, en la cordillera central de los Andes colombianos, a una altura entre 1 800 y 2 400 m sobre el nivel del mar, a unos 24 km al noreste de Armenia y dentro del municipio de Salento [5]. El árbol que lo caracteriza es la palma de cera del Quindío (Ceroxylon quindiuense) [1].

### Q06 · fixed-size

**Pregunta:** ¿Qué es el Metrocable de Medellín y qué cambió para los barrios de ladera?

**Esperada:** Es un sistema de teleféricos integrado al metro (la primera línea se inauguró en 2004) que conecta barrios de ladera con el valle y redujo sus tiempos de viaje.

**Generada:** El Metrocable de Medellín es un sistema de teleférico público que complementa al metro de la ciudad. Fue la primera ciudad del mundo en implementar un teleférico de tiempo completo como medio de transporte público y se utiliza con proyección social, atendiendo a sectores menos favorecidos como las comunas nororientales, el oriente y el occidente [5].  

Para los barrios de ladera, el Metrocable ha cambiado la movilidad al integrar zonas de difícil acceso con el resto de la ciudad, ofreciendo una conexión directa con el metro y mejorando el acceso a servicios y oportunidades para los residentes de esas áreas [5][1].

### Q06 · sentence-aware

**Pregunta:** ¿Qué es el Metrocable de Medellín y qué cambió para los barrios de ladera?

**Esperada:** Es un sistema de teleféricos integrado al metro (la primera línea se inauguró en 2004) que conecta barrios de ladera con el valle y redujo sus tiempos de viaje.

**Generada:** El Metrocable de Medellín es un sistema de transporte complementario al metro, compuesto por seis líneas (H, J, K, L, M y P) que se enlazan con las líneas férreas A y B y sirven para integrar comunas de difícil acceso con el Metro de Medellín [1].  

Para los barrios de ladera, el Metrocable cambió la movilidad al conectar estos sectores con el metro; por ejemplo, la línea J cruza el sector noroccidental de la comuna 13 y llega a estaciones como San Javier y Juan XXIII, mejorando el acceso a la ciudad [2].

### Q07 · fixed-size

**Pregunta:** ¿Qué reconocimiento de la UNESCO tiene el Carnaval de Barranquilla?

**Esperada:** En 2003 fue proclamado Obra Maestra del Patrimonio Oral e Inmaterial de la Humanidad.

**Generada:** El Carnaval de Barranquilla ha sido declarado **«Obra Maestra del Patrimonio Oral e Intangible de la Humanidad»** por la UNESCO (2003) [1][2].

### Q07 · sentence-aware

**Pregunta:** ¿Qué reconocimiento de la UNESCO tiene el Carnaval de Barranquilla?

**Esperada:** En 2003 fue proclamado Obra Maestra del Patrimonio Oral e Inmaterial de la Humanidad.

**Generada:** El Carnaval de Barranquilla ha sido declarado por la UNESCO como una **Obra Maestra del Patrimonio Oral e Intangible de la Humanidad** [1][2][5].

### Q08 · fixed-size

**Pregunta:** What does the Gold Museum in Bogotá exhibit?

**Esperada:** One of the largest collections of pre-Hispanic gold metalwork in the world; it is run by Colombia's central bank (Banco de la República).

**Generada:** El Museo del Oro de Bogotá exhibe una amplia colección de artefactos precolombinos, principalmente de oro y aleaciones como el tumbaga, junto con objetos de cerámica, piedra, concha, madera y textiles que pertenecían a las culturas indígenas de Colombia antes de la conquista española. La exposición permanente está organizada en salas dedicadas a cada cultura (Calima, Quimbaya, Muisca, Zenú, Tierradentro, San Agustín, Tolima, Tairona y Urabá) y cuenta con una sala especial “Después de Colón” [2]. En los pisos superiores se presentan temas como la ceremonia chamánica (“The Flying Chamanic”) y la “Ofrenda” con sus distintas secciones, además de videos artísticos sobre los piezas más importantes del museo. El museo alberga más de 55 000 piezas, de las cuales unas 6 000 están en exhibición, y su colección incluye más de 36 000 objetos de oro, madera, concha y piedra [1][4].

### Q08 · sentence-aware

**Pregunta:** What does the Gold Museum in Bogotá exhibit?

**Esperada:** One of the largest collections of pre-Hispanic gold metalwork in the world; it is run by Colombia's central bank (Banco de la República).

**Generada:** El Museo del Oro de Bogotá exhibe una extensa colección de artefactos precolombinos, principalmente de oro y aleaciones como el tumbaga, junto con objetos de cerámica, piedra, concha, madera y textiles que representan las distintas culturas indígenas de Colombia. La exposición está organizada en salas dedicadas a cada cultura (Calima, Quimbaya, Muisca, Zenú, Tierradentro, San Agustín, Tolima, Tairona y Urabá) y cuenta con una sala especial “Después de Colón” [1][5].

### Q09 · fixed-size

**Pregunta:** ¿Qué platos típicos se recomiendan probar en la gastronomía colombiana?

**Esperada:** La arepa y el tamal, el sancocho en sus variantes, el ajiaco santafereño, la bandeja paisa y la lechona tolimense, entre otros.

**Generada:** En la gastronomía colombiana se recomienda probar una variedad de platos típicos, entre ellos:

- **Sancocho**  
- **Carne oreada**  
- **Mute**  
- **Caldo de huevo**  
- **Arepa amarilla**  
- **Masato**  
- **Guarapo**  
- **Aguapanela**  
- **Tamal**  
- **Hormigas culonas** (exóticas)  

Además, en distintas regiones se destacan:

- **Pastel de garbanzo**  
- **Arroz con** (varios acompañamientos)  
- **Mute santafereño**  
- **Mazamorra chiquita**  
- **Tamales**  
- **Ajiaco**  
- **Chocolate con queso y mogolla**  
- **Changua**  
- **Sobrebarriga**  
- **Fresas con crema**  
- **Arroz con leche**  
- **Brevas con arequipe**  
- **Almojábanas**  
- **Sopa de guandú con carne salada**  
- **Bollo de yuca**  
- **Arroz de lisa**  
- **Butifarra**  
- **Arepa de huevo**  

Estas opciones reflejan la diversidad culinaria de Colombia y son recomendadas para experimentar la riqueza gastronómica del país. [4][5]

### Q09 · sentence-aware

**Pregunta:** ¿Qué platos típicos se recomiendan probar en la gastronomía colombiana?

**Esperada:** La arepa y el tamal, el sancocho en sus variantes, el ajiaco santafereño, la bandeja paisa y la lechona tolimense, entre otros.

**Generada:** Los platos típicos que suelen recomendarse para conocer la gastronomía colombiana son:

- Arepa y tamal (comida ancestral indígena)  
- Sancocho (varias variantes regionales)  
- Ajiaco santafereño  
- Bandeja paisa  
- Lechona tolimense  
- Ternera a la llanera (mamona)  
- Changua  
- Mote de queso  
- Mute santandereano  
- Caldo de pajarilla  
- Cholado  
- Pandebono  
- Pescados de la costa y ribereña  

[5]

### Q10 · fixed-size

**Pregunta:** Según los documentos, ¿qué puede hacer un turista en el Eje Cafetero?

**Esperada:** Visitar fincas cafeteras y conocer el proceso del café, recorrer el Valle de Cocora y Salento, ir al Parque del Café y a termales como los de Santa Rosa de Cabal, dentro del Paisaje Cultural Cafetero.

**Generada:** Un turista puede visitar el Eje Cafetero como una de las zonas turísticas más visitadas de Colombia, considerada casi obligatoria en cualquier viaje al país del café por excelencia [1]. En particular, puede recorrer lugares como Salento, donde el centro histórico, con su arquitectura colonial y construcciones de bahareque, está incluido como sitio del patrimonio mundial y forma parte del “Paisaje Cultural Cafetero” [4].

### Q10 · sentence-aware

**Pregunta:** Según los documentos, ¿qué puede hacer un turista en el Eje Cafetero?

**Esperada:** Visitar fincas cafeteras y conocer el proceso del café, recorrer el Valle de Cocora y Salento, ir al Parque del Café y a termales como los de Santa Rosa de Cabal, dentro del Paisaje Cultural Cafetero.

**Generada:** Un turista en el Eje Cafetero puede:

- Tomar distintas rutas turísticas que parten de Manizales y visitar la finca cafetera **RECUCA** en Calarcá, donde se muestra la producción cafetera y se sirve café caliente hecho con agua de panela [2].
- Recorrer el centro histórico de **Salento**, incluido como sitio del Patrimonio Mundial dentro del “Paisaje Cultural Cafetero” [3].
- Alojarse en hoteles autóctonos de la región, que ofrecen identidad propia de los cafeteros del Eje [5].
