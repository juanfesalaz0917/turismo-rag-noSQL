# Dataset de TurismoRAG

Generado el 2026-12-08 con `scripts/construir_dataset.py`. No se edita a mano:
para cambiar su contenido se edita `src/turismorag/dataset/catalogo.py` y se vuelve a generar.

## Contenido
- Documentos: **286** (182 de Colombia, 104 del mundo)
- Por tipo: {'articulo': 250, 'guia': 36}
- Por idioma: {'es': 149, 'en': 137}
- Longitud del texto: promedio 6493 caracteres, máximo 8000
- Ciudades: **34** | Lugares: **64** | Imágenes: **110**
- Año de la última edición de cada artículo: {2024: 4, 2025: 18, 2026: 264}

| Archivo | Colección | Notas |
|---|---|---|
| `ciudades.json` | `ciudades` | Ciudad, departamento o región, país, descripción y coordenadas |
| `lugares.json` | `lugares` | Atracciones (museos, parques, miradores...) enlazadas a su ciudad |
| `documentos.json` | `documentos` | Corpus del RAG: artículos de Wikipedia y guías de Wikivoyage |
| `imagenes_meta.json` | `imagenes` | Metadatos de las fotos. **Sin `embedding` ni `modelo`**: los agrega el paso de CLIP |
| `imagenes/*.jpg` | (disco) | Las fotos (no se suben al repositorio, ver `.gitignore`) |

Los `_id` son estables (derivados de una clave), por eso la carga se puede repetir sin duplicar.

## Fuentes y licencias
- **Texto**: Wikipedia y Wikivoyage, licencia **CC BY-SA 4.0**. Cada documento trae su URL en `fuente.url`
  y el campo `fecha` es la fecha de la última edición del artículo.
  Los textos se recortaron a unos 8000 caracteres (la introducción y las secciones más útiles para turismo).
- **Imágenes**: Wikimedia Commons, licencias libres. Cada registro de `imagenes_meta.json` incluye
  `autor`, `licencia` y `url_origen` (página de la foto), que hay que citar al usarlas. Licencias:
  - CC BY-SA 4.0: 35
  - CC BY-SA 3.0: 30
  - CC BY-SA 2.0: 10
  - Public domain: 10
  - CC BY 2.0: 8
  - CC BY-SA 2.5: 5
  - CC0: 5
  - CC BY 4.0: 2
  - CC BY-SA 3.0 de: 2
  - GFDL 1.2: 1
  - CC BY 3.0: 1
  - Attribution: 1
- Cobertura: mayoría de Colombia (ciudades, atracciones, eventos y gastronomía) y una selección del mundo.

## Cómo cargarlo
```bash
docker compose run --rm jupyter python scripts/cargar_datos.py ciudades data/ciudades.json
docker compose run --rm jupyter python scripts/cargar_datos.py lugares data/lugares.json
docker compose run --rm jupyter python scripts/cargar_datos.py documentos data/documentos.json
```
Las imágenes se cargan después de calcular sus embeddings con CLIP (paso siguiente).

## Títulos del catálogo que no se encontraron
- wikipedia/es: Santa Marta  [santa_marta]
- wikivoyage/es: Villa de Leyva  [guía de villa_de_leyva]
- wikivoyage/es: Salento  [guía de salento]
- wikipedia/en: Jardín, Antioquia  [jardin]
- wikipedia/en: Ibero-American Theatre Festival of Bogotá  [festival_teatro_bogota]
- wikipedia/es: Catedral de Sal de Zipaquirá  [catedral_sal]
- wikipedia/es: Murallas de Cartagena de Indias  [murallas_cartagena]
- wikipedia/en: Walls of Cartagena de Indias  [murallas_cartagena]
- wikipedia/es: Castillo de San Felipe de Barajas  [castillo_san_felipe]
- wikipedia/en: Corales del Rosario and San Bernardo National Natural Park  [islas_rosario]
- wikipedia/es: Gastronomía de Cartagena de Indias  [gastronomia_cartagena]
- wikipedia/es: Gran Malecón del Río  [gran_malecon]
- wikipedia/en: Manizales Fair  [feria_manizales]
- wikipedia/es: Cristo Rey (Cali)  [cristo_rey_cali]
- wikipedia/en: Cristo Rey, Cali  [cristo_rey_cali]
- wikipedia/es: Iglesia de La Ermita (Cali)  [iglesia_ermita]
- wikipedia/en: Petronio Álvarez Pacific Music Festival  [petronio_alvarez]
- wikipedia/en: Los Farallones de Cali National Natural Park  [farallones_cali]
- wikipedia/en: Gorgona Island  [gorgona]
- wikipedia/en: El Cocuy National Natural Park  [cocuy]
- wikipedia/es: Parque nacional natural Serranía de Chiribiquete  [chiribiquete]
- wikipedia/es: Ajiaco  [ajiaco]

## Advertencias
- (ninguna)
