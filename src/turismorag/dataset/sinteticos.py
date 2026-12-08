"""Datos sintéticos de apoyo: hoteles, restaurantes y eventos.

Wikipedia y Wikivoyage no traen precios ni estrellas, así que estos registros se
inventan (nombres ficticios) para poder ejercitar la colección POLIMÓRFICA
`lugares` (hotel y restaurante exigen campos distintos a un museo) y la colección
`eventos`. Todos llevan `origen: "sintetico"`. Los eventos son festivales reales
con fechas aproximadas del próximo año.

Los `_id` son estables (derivados del nombre): cargar dos veces no duplica.
"""
from __future__ import annotations

from datetime import datetime, timezone

from bson import ObjectId

from .construir import oid_estable

ORIGEN = "sintetico"

# nombre de ciudad -> (lon, lat) aproximadas del centro
CENTROS = {
    "Medellín": (-75.5636, 6.2442), "Bogotá": (-74.0721, 4.7110),
    "Cartagena de Indias": (-75.5144, 10.3910), "Cali": (-76.5320, 3.4516),
    "Barranquilla": (-74.7813, 10.9685), "Santa Marta": (-74.1990, 11.2408),
    "Pereira": (-75.6961, 4.8133), "Manizales": (-75.5138, 5.0703),
    "Popayán": (-76.6061, 2.4448), "San Andrés": (-81.7006, 12.5847),
}

# (nombre, ciudad, estrellas, precio por noche COP, servicios)
HOTELES = [
    ("Hotel Mirador del Parque", "Medellín", 5, 420000, ["spa", "piscina", "gimnasio", "desayuno"]),
    ("Hotel Casa Botánica", "Medellín", 3, 180000, ["wifi", "desayuno"]),
    ("Hotel Torre Andina", "Bogotá", 4, 310000, ["gimnasio", "salones de eventos", "wifi"]),
    ("Hostal La Candelaria Viva", "Bogotá", 2, 95000, ["wifi", "cocina compartida"]),
    ("Hotel Murallas del Caribe", "Cartagena de Indias", 5, 650000, ["piscina", "spa", "restaurante", "playa privada"]),
    ("Hotel Plaza Colonial", "Cartagena de Indias", 3, 240000, ["aire acondicionado", "desayuno"]),
    ("Hotel Valle del Cauca Centro", "Cali", 4, 275000, ["piscina", "gimnasio", "wifi"]),
    ("Hotel Malecón Río", "Barranquilla", 3, 200000, ["piscina", "wifi"]),
    ("Hotel Brisa de la Sierra", "Santa Marta", 4, 330000, ["piscina", "playa cercana", "desayuno"]),
    ("Posada Cafetal", "Pereira", 2, 120000, ["wifi", "desayuno típico"]),
    ("Hotel Cumbres de Caldas", "Manizales", 3, 190000, ["calefacción", "desayuno"]),
    ("Hotel Isla Coral", "San Andrés", 4, 480000, ["playa privada", "buceo", "piscina"]),
]

# (nombre, ciudad, tipo de comida, precio promedio por persona, platos típicos)
RESTAURANTES = [
    ("Sabor Paisa", "Medellín", "colombiana regional", 45000, ["bandeja paisa", "mondongo"]),
    ("La Huerta del Chef", "Medellín", "vegetariana", 38000, ["bowl de quinoa", "arepa de choclo"]),
    ("Fogón Santafereño", "Bogotá", "colombiana tradicional", 52000, ["ajiaco santafereño", "tamal tolimense"]),
    ("Casa del Mar", "Cartagena de Indias", "mariscos", 85000, ["cazuela de mariscos", "arroz con coco"]),
    ("Plaza Fritanga", "Cartagena de Indias", "comida callejera", 25000, ["patacones", "pescado frito"]),
    ("Sazón Vallecaucana", "Cali", "colombiana regional", 42000, ["sancocho de gallina", "marranitas"]),
    ("La Butifarra Dorada", "Barranquilla", "caribeña", 30000, ["butifarra", "arepa de huevo"]),
    ("Brasas del Tayrona", "Santa Marta", "parrilla", 70000, ["pescado a la brasa", "cayeye"]),
    ("Café y Fogón", "Pereira", "colombiana regional", 40000, ["trucha al ajillo", "frijoles con garra"]),
    ("Rondón del Caribe", "San Andrés", "isleña", 68000, ["rondón", "cangrejo negro"]),
]

# (nombre, ciudad, tipo, inicio, fin, precio entrada, descripción). Fechas aproximadas.
EVENTOS = [
    ("Feria de las Flores", "Medellín", "festival cultural", (2027, 8, 1), (2027, 8, 10), 0,
     "Fiesta anual de Medellín cuyo acto central es el Desfile de Silleteros, con silletas de flores."),
    ("Carnaval de Barranquilla", "Barranquilla", "carnaval", (2027, 2, 6), (2027, 2, 9), 0,
     "Carnaval del Caribe colombiano con la Batalla de Flores, comparsas, danzas y música folclórica."),
    ("Feria de Cali", "Cali", "feria", (2026, 12, 25), (2026, 12, 30), 0,
     "Feria de fin de año con salsa, el Salsódromo y desfiles de cabalgata."),
    ("Feria de Manizales", "Manizales", "feria", (2027, 1, 2), (2027, 1, 10), 0,
     "Feria de enero con corridas, desfiles, conciertos y la elección de la reina."),
    ("Semana Santa en Popayán", "Popayán", "religioso", (2027, 3, 21), (2027, 3, 28), 0,
     "Procesiones declaradas Patrimonio Inmaterial de la Humanidad, con pasos que recorren el centro histórico."),
    ("Hay Festival Cartagena", "Cartagena de Indias", "festival literario", (2027, 1, 28), (2027, 1, 31), 60000,
     "Encuentro de escritores, periodistas y artistas con charlas y conciertos en la ciudad amurallada."),
    ("Festival Internacional de Cine de Cartagena", "Cartagena de Indias", "festival de cine", (2027, 3, 3), (2027, 3, 8), 20000,
     "Muestra de cine iberoamericano con proyecciones y encuentros con directores."),
    ("Festival de Música del Pacífico Petronio Álvarez", "Cali", "festival de música", (2027, 8, 11), (2027, 8, 16), 30000,
     "Festival de músicas del Pacífico colombiano, con gastronomía y artesanías de la región."),
    ("Fiesta del Mar", "Santa Marta", "festival cultural", (2027, 7, 24), (2027, 7, 31), 0,
     "Fiestas de la ciudad con desfiles, música y deportes acuáticos frente a la bahía."),
    ("Rock al Parque", "Bogotá", "festival de música", (2027, 10, 9), (2027, 10, 11), 0,
     "Festival gratuito de rock al aire libre con bandas locales e internacionales."),
]


def _oid_ciudades(ciudades: list[dict]) -> dict[str, ObjectId]:
    return {c["nombre"]: c["_id"] for c in ciudades}


def _punto(ciudad: str, indice: int) -> dict:
    """Punto cercano al centro de la ciudad (desplazamiento determinista pequeño)."""
    lon, lat = CENTROS[ciudad]
    return {"type": "Point", "coordinates": [round(lon + 0.004 * ((indice % 5) - 2), 5),
                                              round(lat + 0.003 * ((indice % 3) - 1), 5)]}


def _fecha(t: tuple[int, int, int]) -> datetime:
    return datetime(*t, tzinfo=timezone.utc)


def construir(ciudades: list[dict]) -> tuple[list[dict], list[dict]]:
    """Devuelve (lugares, eventos) sintéticos. `ciudades` trae `_id` y `nombre`."""
    ids = _oid_ciudades(ciudades)
    lugares = []
    for i, (nombre, ciudad, estrellas, precio, servicios) in enumerate(HOTELES):
        lugares.append({
            "_id": oid_estable(f"sint:hotel:{nombre}"), "nombre": nombre, "tipo": "hotel",
            "descripcion": f"Hotel de {estrellas} estrellas en {ciudad} (dato sintético).",
            "id_ciudad": ids[ciudad], "ubicacion": _punto(ciudad, i),
            "precio_promedio": precio, "estrellas": estrellas, "servicios": servicios,
            "imagenes": [], "origen": ORIGEN,
        })
    for i, (nombre, ciudad, comida, precio, platos) in enumerate(RESTAURANTES):
        lugares.append({
            "_id": oid_estable(f"sint:restaurante:{nombre}"), "nombre": nombre, "tipo": "restaurante",
            "descripcion": f"Restaurante de cocina {comida} en {ciudad} (dato sintético).",
            "id_ciudad": ids[ciudad], "ubicacion": _punto(ciudad, i + 2),
            "precio_promedio": precio, "tipo_comida": comida, "platos_tipicos": platos,
            "imagenes": [], "origen": ORIGEN,
        })
    eventos = []
    for nombre, ciudad, tipo, ini, fin, precio, desc in EVENTOS:
        eventos.append({
            "_id": oid_estable(f"sint:evento:{nombre}"), "nombre": nombre, "tipo_evento": tipo,
            "fecha_inicio": _fecha(ini), "fecha_fin": _fecha(fin), "descripcion": desc,
            "id_ciudad": ids[ciudad], "id_lugar": None, "precio_entrada": precio,
            "imagenes": [], "origen": ORIGEN,
        })
    return lugares, eventos
