"""Catálogo curado de lo que entra al dataset: ciudades y atracciones.

El catálogo solo dice QUÉ se descarga (títulos de artículos); el texto, las
coordenadas, las fechas y las imágenes se leen de las APIs de Wikimedia, con su
licencia. Los títulos pueden fallar (una página se renombra o no existe en un
idioma): el script lo reporta en data/REPORTE_DATASET.md y sigue. Para corregir
un título basta cambiarlo aquí o agregarlo a `es_alt` / `en_alt`.

Composición: mayoría Colombia (ciudades, atracciones, eventos y gastronomía),
más una selección de ciudades y sitios del mundo.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Ciudad:
    clave: str
    nombre: str
    departamento: str          # departamento, estado o región
    pais: str
    es: str                    # título del artículo en Wikipedia (es)
    en: str | None = None      # título en Wikipedia (en)
    guia_es: str | None = None  # título de la guía en Wikivoyage (es)
    guia_en: str | None = None  # título de la guía en Wikivoyage (en)
    es_alt: tuple[str, ...] = ()
    en_alt: tuple[str, ...] = ()


@dataclass(frozen=True)
class Entrada:
    clave: str
    es: str
    en: str | None = None
    ciudad: str | None = None   # clave de la ciudad más cercana (obligatoria para tener imagen)
    tipo: str | None = None     # tipo de lugar (museo, parque, mirador, iglesia, plaza,
                                # reserva_natural, otro); si lo tiene, entra a `lugares`
    categoria: str = "atraccion"  # atraccion | evento | region | gastronomia | tema
    pais: str | None = None     # solo si no tiene ciudad
    region: str | None = None   # solo si no tiene ciudad
    es_alt: tuple[str, ...] = ()
    en_alt: tuple[str, ...] = ()


C, E = Ciudad, Entrada

# --------------------------------------------------------------------------
# CIUDADES
# --------------------------------------------------------------------------
CIUDADES_COLOMBIA = [
    C("bogota", "Bogotá", "Bogotá D.C.", "Colombia", "Bogotá", "Bogotá", "Bogotá", "Bogotá"),
    C("medellin", "Medellín", "Antioquia", "Colombia", "Medellín", "Medellín", "Medellín", "Medellín"),
    C("cartagena", "Cartagena de Indias", "Bolívar", "Colombia", "Cartagena de Indias",
      "Cartagena, Colombia", "Cartagena de Indias", "Cartagena (Colombia)",
      en_alt=("Cartagena de Indias",)),
    C("cali", "Cali", "Valle del Cauca", "Colombia", "Cali", "Cali", "Cali", "Cali"),
    C("barranquilla", "Barranquilla", "Atlántico", "Colombia", "Barranquilla", "Barranquilla",
      "Barranquilla", "Barranquilla"),
    C("santa_marta", "Santa Marta", "Magdalena", "Colombia", "Santa Marta",
      "Santa Marta, Colombia", "Santa Marta", "Santa Marta", en_alt=("Santa Marta",)),
    C("bucaramanga", "Bucaramanga", "Santander", "Colombia", "Bucaramanga", "Bucaramanga"),
    C("pereira", "Pereira", "Risaralda", "Colombia", "Pereira", "Pereira, Colombia",
      en_alt=("Pereira",)),
    C("manizales", "Manizales", "Caldas", "Colombia", "Manizales", "Manizales", "Manizales"),
    C("armenia", "Armenia", "Quindío", "Colombia", "Armenia (Colombia)", "Armenia, Colombia",
      es_alt=("Armenia (Quindío)",)),
    C("san_andres", "San Andrés", "San Andrés y Providencia", "Colombia", "San Andrés (Colombia)",
      "San Andrés, Colombia", es_alt=("San Andrés (San Andrés y Providencia)", "San Andrés"),
      en_alt=("San Andrés Island",)),
    C("villa_de_leyva", "Villa de Leyva", "Boyacá", "Colombia", "Villa de Leyva", "Villa de Leyva",
      "Villa de Leyva"),
    C("popayan", "Popayán", "Cauca", "Colombia", "Popayán", "Popayán", "Popayán"),
    C("mompox", "Santa Cruz de Mompox", "Bolívar", "Colombia", "Santa Cruz de Mompox", "Mompox",
      es_alt=("Mompox",), en_alt=("Santa Cruz de Mompox",)),
    C("leticia", "Leticia", "Amazonas", "Colombia", "Leticia (Colombia)", "Leticia, Amazonas",
      "Leticia", es_alt=("Leticia (Amazonas)", "Leticia"), en_alt=("Leticia, Colombia",)),
    C("pasto", "Pasto", "Nariño", "Colombia", "San Juan de Pasto", "Pasto, Colombia",
      es_alt=("Pasto",), en_alt=("Pasto",)),
    C("salento", "Salento", "Quindío", "Colombia", "Salento (Quindío)", "Salento, Quindío",
      "Salento", es_alt=("Salento (Colombia)",), en_alt=("Salento, Colombia",)),
    C("barichara", "Barichara", "Santander", "Colombia", "Barichara", "Barichara", "Barichara"),
    C("tunja", "Tunja", "Boyacá", "Colombia", "Tunja", "Tunja"),
    C("guatape", "Guatapé", "Antioquia", "Colombia", "Guatapé", "Guatapé"),
    C("zipaquira", "Zipaquirá", "Cundinamarca", "Colombia", "Zipaquirá", "Zipaquirá"),
    C("santa_rosa_de_cabal", "Santa Rosa de Cabal", "Risaralda", "Colombia",
      "Santa Rosa de Cabal", "Santa Rosa de Cabal"),
    C("jardin", "Jardín", "Antioquia", "Colombia", "Jardín (Antioquia)", "Jardín, Antioquia",
      es_alt=("Jardín (Colombia)",), en_alt=("Jardín, Colombia",)),
    C("san_agustin", "San Agustín", "Huila", "Colombia", "San Agustín (Huila)",
      "San Agustín, Huila", es_alt=("San Agustín (Colombia)",), en_alt=("San Agustín, Colombia",)),
]

CIUDADES_MUNDO = [
    C("paris", "París", "Isla de Francia", "Francia", "París", "Paris", "París", "Paris"),
    C("roma", "Roma", "Lacio", "Italia", "Roma", "Rome", "Roma", "Rome"),
    C("nueva_york", "Nueva York", "Nueva York", "Estados Unidos", "Nueva York",
      "New York City", "Nueva York", "New York City"),
    C("tokio", "Tokio", "Región de Kantō", "Japón", "Tokio", "Tokyo", "Tokio", "Tokyo"),
    C("ciudad_de_mexico", "Ciudad de México", "Ciudad de México", "México", "Ciudad de México",
      "Mexico City", "Ciudad de México", "Mexico City"),
    C("cusco", "Cusco", "Cusco", "Perú", "Cusco", "Cusco", "Cusco", "Cusco"),
    C("rio_de_janeiro", "Río de Janeiro", "Río de Janeiro", "Brasil", "Río de Janeiro",
      "Rio de Janeiro", "Río de Janeiro", "Rio de Janeiro"),
    C("barcelona", "Barcelona", "Cataluña", "España", "Barcelona", "Barcelona", "Barcelona",
      "Barcelona"),
    C("estambul", "Estambul", "Provincia de Estambul", "Turquía", "Estambul", "Istanbul",
      "Estambul", "Istanbul"),
    C("el_cairo", "El Cairo", "Gobernación de El Cairo", "Egipto", "El Cairo", "Cairo",
      "El Cairo", "Cairo"),
]

CIUDADES = CIUDADES_COLOMBIA + CIUDADES_MUNDO

# --------------------------------------------------------------------------
# ATRACCIONES, EVENTOS, REGIONES Y GASTRONOMÍA
# --------------------------------------------------------------------------
ENTRADAS_COLOMBIA = [
    # --- Bogotá y Cundinamarca
    E("museo_del_oro", "Museo del Oro (Bogotá)", "Gold Museum, Bogotá", "bogota", "museo",
      es_alt=("Museo del Oro (Colombia)", "Museo del Oro"), en_alt=("Museo del Oro",)),
    E("monserrate", "Cerro de Monserrate", "Monserrate", "bogota", "mirador",
      es_alt=("Monserrate (Bogotá)", "Cerro Monserrate")),
    E("plaza_bolivar_bogota", "Plaza de Bolívar (Bogotá)", "Plaza de Bolívar, Bogotá", "bogota",
      "plaza", es_alt=("Plaza de Bolívar de Bogotá",)),
    E("museo_botero", "Museo Botero", "Botero Museum", "bogota", "museo",
      en_alt=("Museo Botero",)),
    E("museo_nacional_colombia", "Museo Nacional de Colombia", "National Museum of Colombia",
      "bogota", "museo"),
    E("catedral_primada", "Catedral Primada de Colombia", "Primatial Cathedral of Bogotá",
      "bogota", "iglesia", es_alt=("Catedral Primada de Bogotá",)),
    E("la_candelaria", "La Candelaria (Bogotá)", "La Candelaria, Bogotá", "bogota", "otro",
      es_alt=("La Candelaria",)),
    E("jardin_botanico_bogota", "Jardín Botánico de Bogotá José Celestino Mutis", None, "bogota",
      "parque", es_alt=("Jardín Botánico José Celestino Mutis",)),
    E("festival_teatro_bogota", "Festival Iberoamericano de Teatro de Bogotá",
      "Ibero-American Theatre Festival of Bogotá", "bogota", None, "evento",
      en_alt=("Festival Iberoamericano de Teatro de Bogotá",)),
    E("catedral_sal", "Catedral de Sal de Zipaquirá", "Salt Cathedral of Zipaquirá", "zipaquira",
      "iglesia"),
    E("laguna_guatavita", "Laguna de Guatavita", "Lake Guatavita", "bogota", "reserva_natural"),
    E("chingaza", "Parque nacional natural Chingaza", "Chingaza National Natural Park", "bogota",
      "reserva_natural"),
    # --- Medellín y Antioquia
    E("museo_antioquia", "Museo de Antioquia", "Museo de Antioquia", "medellin", "museo"),
    E("plaza_botero", "Plaza Botero", "Plaza Botero", "medellin", "plaza", en_alt=("Botero Plaza",)),
    E("metrocable", "Metrocable de Medellín", "Metrocable (Medellín)", "medellin", None, "tema",
      es_alt=("Metrocable (Medellín)", "Metrocable"), en_alt=("Metrocable, Medellín",)),
    E("metro_medellin", "Metro de Medellín", "Medellín Metro", "medellin", None, "tema"),
    E("feria_flores", "Feria de las Flores", "Flower Festival", "medellin", None, "evento",
      en_alt=("Feria de las Flores", "Festival of the Flowers")),
    E("comuna_13", "Comuna 13 (Medellín)", "Comuna 13", "medellin", "otro", es_alt=("Comuna 13",),
      en_alt=("Comuna 13, Medellín",)),
    E("parque_arvi", "Parque Arví", "Parque Arví", "medellin", "parque", en_alt=("Arví Park",)),
    E("parque_explora", "Parque Explora", "Parque Explora", "medellin", "museo"),
    E("cerro_nutibara", "Cerro Nutibara", "Nutibara Hill", "medellin", "mirador"),
    E("jardin_botanico_medellin", "Jardín Botánico de Medellín", "Medellín Botanical Garden",
      "medellin", "parque", es_alt=("Jardín Botánico Joaquín Antonio Uribe",)),
    E("piedra_penol", "Piedra del Peñol", "Piedra del Peñol", "guatape", "mirador",
      es_alt=("El Peñol (Antioquia)", "Peñón de Guatapé"), en_alt=("El Peñón de Guatapé",)),
    # --- Caribe
    E("murallas_cartagena", "Murallas de Cartagena de Indias", "Walls of Cartagena de Indias",
      "cartagena", "otro", es_alt=("Murallas de Cartagena", "Ciudad amurallada de Cartagena"),
      en_alt=("Walled City of Cartagena", "Cartagena de Indias walls")),
    E("castillo_san_felipe", "Castillo de San Felipe de Barajas", "Castillo San Felipe de Barajas",
      "cartagena", "otro", en_alt=("Castle of San Felipe de Barajas",)),
    E("islas_rosario", "Parque nacional natural Corales del Rosario y de San Bernardo",
      "Corales del Rosario and San Bernardo National Natural Park", "cartagena",
      "reserva_natural", es_alt=("Islas del Rosario",)),
    E("palacio_inquisicion", "Palacio de la Inquisición (Cartagena de Indias)", None, "cartagena",
      "museo", es_alt=("Palacio de la Inquisición",)),
    E("gastronomia_cartagena", "Gastronomía de Cartagena de Indias", None, "cartagena", None,
      "gastronomia", es_alt=("Gastronomía de Cartagena", "Gastronomía cartagenera")),
    E("arroz_con_coco", "Arroz con coco", "Coconut rice", "cartagena", None, "gastronomia",
      en_alt=("Arroz con coco",)),
    E("carnaval_barranquilla", "Carnaval de Barranquilla", "Barranquilla Carnival", "barranquilla",
      None, "evento", en_alt=("Carnaval de Barranquilla",)),
    E("gran_malecon", "Gran Malecón del Río", None, "barranquilla", "otro",
      es_alt=("Malecón del Río (Barranquilla)",)),
    E("tayrona", "Parque nacional natural Tayrona", "Tayrona National Natural Park", "santa_marta",
      "reserva_natural", es_alt=("Parque Tayrona",), en_alt=("Tayrona National Park",)),
    E("ciudad_perdida", "Ciudad Perdida (Colombia)", "Ciudad Perdida", "santa_marta", "otro",
      es_alt=("Ciudad Perdida", "Teyuna")),
    E("sierra_nevada_santa_marta", "Sierra Nevada de Santa Marta", "Sierra Nevada de Santa Marta",
      "santa_marta", "reserva_natural"),
    E("quinta_san_pedro", "Quinta de San Pedro Alejandrino", None, "santa_marta", "museo"),
    E("cabo_de_la_vela", "Cabo de la Vela", "Cabo de la Vela", None, "otro", region="La Guajira",
      pais="Colombia"),
    E("archipielago_san_andres", "Archipiélago de San Andrés, Providencia y Santa Catalina",
      "San Andrés, Providencia and Santa Catalina Archipelago", "san_andres", None, "region",
      es_alt=("Archipiélago de San Andrés y Providencia",), en_alt=("San Andrés and Providencia",)),
    # --- Eje Cafetero
    E("paisaje_cafetero", "Paisaje Cultural Cafetero", "Coffee Cultural Landscape of Colombia",
      None, None, "region", region="Eje Cafetero", pais="Colombia",
      es_alt=("Paisaje cultural cafetero", "Paisaje Cultural Cafetero de Colombia"),
      en_alt=("Coffee Cultural Landscape",)),
    E("eje_cafetero", "Eje Cafetero", "Coffee Triangle (Colombia)", None, None, "region",
      region="Eje Cafetero", pais="Colombia", es_alt=("Región cafetera de Colombia",),
      en_alt=("Coffee Axis", "Colombian coffee growing axis")),
    E("valle_cocora", "Valle de Cocora", "Cocora Valley", "salento", "reserva_natural",
      es_alt=("Valle del Cocora",)),
    E("parque_cafe", "Parque Nacional del Café", "National Coffee Park", "armenia", "parque",
      es_alt=("Parque del Café",)),
    E("los_nevados", "Parque nacional natural Los Nevados", "Los Nevados National Natural Park",
      "manizales", "reserva_natural"),
    E("nevado_ruiz", "Nevado del Ruiz", "Nevado del Ruiz", "manizales", "otro"),
    E("feria_manizales", "Feria de Manizales", "Manizales Fair", "manizales", None, "evento",
      en_alt=("Feria de Manizales",)),
    E("catedral_manizales", "Catedral Basílica Metropolitana de Manizales", None, "manizales",
      "iglesia", es_alt=("Catedral de Manizales",)),
    E("cafe_colombia", "Café de Colombia", "Colombian coffee", None, None, "tema",
      region="Colombia", pais="Colombia",
      es_alt=("Café de Colombia (denominación)", "Cultura cafetera de Colombia"),
      en_alt=("Coffee production in Colombia",)),
    # --- Pacífico y suroccidente
    E("cristo_rey_cali", "Cristo Rey (Cali)", "Cristo Rey, Cali", "cali", "mirador"),
    E("iglesia_ermita", "Iglesia de La Ermita (Cali)", None, "cali", "iglesia",
      es_alt=("La Ermita (Cali)", "Ermita de Cali")),
    E("zoologico_cali", "Zoológico de Cali", "Cali Zoo", "cali", "parque"),
    E("petronio_alvarez", "Festival de Música del Pacífico Petronio Álvarez",
      "Petronio Álvarez Pacific Music Festival", "cali", None, "evento",
      es_alt=("Festival Petronio Álvarez",), en_alt=("Petronio Álvarez Festival",)),
    E("feria_cali", "Feria de Cali", "Feria de Cali", "cali", None, "evento"),
    E("farallones_cali", "Parque nacional natural Los Farallones de Cali",
      "Los Farallones de Cali National Natural Park", "cali", "reserva_natural",
      es_alt=("Farallones de Cali",)),
    E("semana_santa_popayan", "Semana Santa en Popayán", "Holy Week in Popayán", "popayan", None,
      "evento", es_alt=("Procesiones de Semana Santa de Popayán",),
      en_alt=("Holy Week processions in Popayán",)),
    E("tierradentro", "Parque arqueológico nacional de Tierradentro", "Tierradentro", "popayan",
      "otro", es_alt=("Parque Arqueológico Nacional de Tierradentro", "Tierradentro")),
    E("san_agustin_parque", "Parque arqueológico de San Agustín",
      "San Agustín Archaeological Park", "san_agustin", "otro",
      es_alt=("Parque Arqueológico de San Agustín",)),
    E("las_lajas", "Santuario de Las Lajas", "Las Lajas Sanctuary", "pasto", "iglesia",
      es_alt=("Santuario de Nuestra Señora del Rosario de Las Lajas",)),
    E("tatacoa", "Desierto de la Tatacoa", "Tatacoa Desert", None, "reserva_natural",
      region="Huila", pais="Colombia"),
    E("gorgona", "Parque nacional natural Gorgona", "Gorgona Island", None, "reserva_natural",
      region="Pacífico colombiano", pais="Colombia", es_alt=("Isla Gorgona",)),
    # --- Santander, Boyacá y oriente
    E("chicamocha", "Parque nacional del Chicamocha", "Chicamocha National Park", "bucaramanga",
      "parque", es_alt=("Parque Nacional del Chicamocha",)),
    E("canon_chicamocha", "Cañón del Chicamocha", "Chicamocha Canyon", "bucaramanga", "mirador"),
    E("lago_tota", "Lago de Tota", "Lake Tota", "tunja", "otro"),
    E("puente_boyaca", "Puente de Boyacá", "Bridge of Boyacá", "tunja", "otro",
      es_alt=("Monumento Puente de Boyacá",)),
    E("cocuy", "Parque nacional natural El Cocuy", "El Cocuy National Natural Park", "tunja",
      "reserva_natural", es_alt=("Sierra Nevada del Cocuy", "Parque nacional natural Sierra Nevada del Cocuy")),
    # --- Amazonía y Orinoquía
    E("cano_cristales", "Caño Cristales", "Caño Cristales", None, "otro", region="Meta",
      pais="Colombia", es_alt=("Caño Cristales (Meta)",)),
    E("chiribiquete", "Parque nacional natural Serranía de Chiribiquete",
      "Chiribiquete National Park", None, "reserva_natural", region="Amazonía colombiana",
      pais="Colombia", es_alt=("Parque nacional natural Chiribiquete",)),
    E("amacayacu", "Parque nacional natural Amacayacu", "Amacayacu National Park", "leticia",
      "reserva_natural"),
    # --- Cultura y temas nacionales
    E("turismo_colombia", "Turismo en Colombia", "Tourism in Colombia", None, None, "tema",
      region="Colombia", pais="Colombia"),
    E("geografia_colombia", "Geografía de Colombia", "Geography of Colombia", None, None, "tema",
      region="Colombia", pais="Colombia"),
    E("cultura_colombia", "Cultura de Colombia", "Culture of Colombia", None, None, "tema",
      region="Colombia", pais="Colombia"),
    E("gastronomia_colombia", "Gastronomía de Colombia", "Colombian cuisine", None, None,
      "gastronomia", region="Colombia", pais="Colombia", es_alt=("Cocina colombiana",)),
    E("bandeja_paisa", "Bandeja paisa", "Bandeja paisa", "medellin", None, "gastronomia"),
    E("ajiaco", "Ajiaco", "Ajiaco", "bogota", None, "gastronomia",
      es_alt=("Ajiaco santafereño",)),
    E("festival_vallenato", "Festival de la Leyenda Vallenata", "Vallenato Legend Festival", None,
      None, "evento", region="Cesar", pais="Colombia"),
]

ENTRADAS_MUNDO = [
    E("torre_eiffel", "Torre Eiffel", "Eiffel Tower", "paris", "otro"),
    E("louvre", "Museo del Louvre", "Louvre", "paris", "museo"),
    E("notre_dame", "Catedral de Notre Dame de París", "Notre-Dame de Paris", "paris", "iglesia",
      es_alt=("Notre Dame de París", "Catedral de Notre-Dame de París")),
    E("coliseo", "Coliseo de Roma", "Colosseum", "roma", "otro", es_alt=("Coliseo",)),
    E("fontana_trevi", "Fontana de Trevi", "Trevi Fountain", "roma", "otro"),
    E("basilica_san_pedro", "Basílica de San Pedro (Vaticano)", "St. Peter's Basilica", "roma",
      "iglesia", es_alt=("Basílica de San Pedro", "Basílica de San Pedro del Vaticano")),
    E("estatua_libertad", "Estatua de la Libertad", "Statue of Liberty", "nueva_york", "otro"),
    E("central_park", "Central Park", "Central Park", "nueva_york", "parque"),
    E("museo_met", "Museo Metropolitano de Arte", "Metropolitan Museum of Art", "nueva_york",
      "museo"),
    E("sensoji", "Sensō-ji", "Sensō-ji", "tokio", "otro",
      es_alt=("Senso-ji", "Templo Sensō-ji", "Templo Senso-ji")),
    E("zocalo", "Zócalo de la Ciudad de México", "Zócalo", "ciudad_de_mexico", "plaza",
      es_alt=("Plaza de la Constitución (Ciudad de México)", "Zócalo (Ciudad de México)")),
    E("museo_antropologia", "Museo Nacional de Antropología (México)",
      "National Museum of Anthropology (Mexico)", "ciudad_de_mexico", "museo",
      es_alt=("Museo Nacional de Antropología",)),
    E("teotihuacan", "Teotihuacán", "Teotihuacan", "ciudad_de_mexico", "otro"),
    E("machu_picchu", "Machu Picchu", "Machu Picchu", "cusco", "otro"),
    E("sacsayhuaman", "Sacsayhuamán", "Sacsayhuamán", "cusco", "otro"),
    E("cristo_redentor", "Cristo Redentor (Río de Janeiro)", "Christ the Redeemer (statue)",
      "rio_de_janeiro", "mirador", es_alt=("Cristo Redentor",)),
    E("pan_de_azucar", "Pan de Azúcar (Río de Janeiro)", "Sugarloaf Mountain", "rio_de_janeiro",
      "mirador", es_alt=("Pan de Azúcar",)),
    E("sagrada_familia", "Templo Expiatorio de la Sagrada Familia", "Sagrada Família",
      "barcelona", "iglesia", es_alt=("Sagrada Familia", "Basílica de la Sagrada Familia")),
    E("park_guell", "Parque Güell", "Park Güell", "barcelona", "parque"),
    E("santa_sofia", "Santa Sofía", "Hagia Sophia", "estambul", "iglesia",
      es_alt=("Hagia Sophia",)),
    E("mezquita_azul", "Mezquita Azul", "Blue Mosque", "estambul", "otro",
      en_alt=("Sultan Ahmed Mosque",)),
    E("piramides_giza", "Necrópolis de Guiza", "Giza pyramid complex", "el_cairo", "otro",
      es_alt=("Pirámides de Guiza", "Complejo piramidal de Guiza", "Pirámide de Keops")),
    # --- sitios sin ciudad del catálogo
    E("monte_fuji", "Monte Fuji", "Mount Fuji", None, "reserva_natural", region="Japón", pais="Japón"),
    E("chichen_itza", "Chichén Itzá", "Chichen Itza", None, "otro", region="Yucatán", pais="México"),
    E("cataratas_iguazu", "Cataratas del Iguazú", "Iguazu Falls", None, "reserva_natural",
      region="Argentina y Brasil", pais="Argentina"),
    E("galapagos", "Islas Galápagos", "Galápagos Islands", None, "reserva_natural",
      region="Galápagos", pais="Ecuador"),
    E("salar_uyuni", "Salar de Uyuni", "Salar de Uyuni", None, "reserva_natural",
      region="Potosí", pais="Bolivia"),
    E("gran_barrera_coral", "Gran Barrera de Coral", "Great Barrier Reef", None, "reserva_natural",
      region="Queensland", pais="Australia"),
    E("taj_mahal", "Taj Mahal", "Taj Mahal", None, "otro", region="Agra", pais="India"),
    E("gran_muralla", "Gran Muralla China", "Great Wall of China", None, "otro", region="China",
      pais="China", es_alt=("Gran Muralla",)),
    E("petra", "Petra", "Petra", None, "otro", region="Ma'an", pais="Jordania"),
    E("alhambra", "Alhambra", "Alhambra", None, "otro", region="Granada", pais="España"),
]

ENTRADAS = ENTRADAS_COLOMBIA + ENTRADAS_MUNDO

ENTRADAS_POR_CLAVE = {e.clave: e for e in ENTRADAS}
CIUDADES_POR_CLAVE = {c.clave: c for c in CIUDADES}


def validar_catalogo() -> list[str]:
    """Errores de consistencia del catálogo (claves repetidas, ciudades inexistentes...)."""
    from ..schemas import TIPOS_LUGAR_ATRACCION

    errores = []
    claves = [c.clave for c in CIUDADES] + [e.clave for e in ENTRADAS]
    errores += [f"clave repetida: {k}" for k in sorted(set(k for k in claves if claves.count(k) > 1))]
    for e in ENTRADAS:
        if e.ciudad and e.ciudad not in CIUDADES_POR_CLAVE:
            errores.append(f"{e.clave}: ciudad desconocida {e.ciudad!r}")
        if e.tipo and e.tipo not in TIPOS_LUGAR_ATRACCION:
            errores.append(f"{e.clave}: tipo de lugar inválido {e.tipo!r}")
        if e.tipo and not e.ciudad:
            pass  # permitido: tiene documento pero no entra a `lugares` (requiere ciudad)
        if not e.ciudad and not (e.region and e.pais):
            errores.append(f"{e.clave}: sin ciudad necesita region y pais")
    return errores
