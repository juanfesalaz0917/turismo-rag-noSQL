"""Los pipelines de agregación se arman sin MongoDB; aquí se revisa su estructura."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bson import ObjectId  # noqa: E402

from turismorag import agregaciones  # noqa: E402


def etapas(pipeline):
    return [next(iter(e)) for e in pipeline]


def test_resumen_de_ciudad_usa_match_lookup_group_y_project():
    p = agregaciones.pipeline_resumen_ciudad(ObjectId())
    assert etapas(p)[0] == "$match" and etapas(p)[-1] == "$project"
    assert etapas(p).count("$lookup") == 3
    colecciones = {e["$lookup"]["from"] for e in p if "$lookup" in e}
    assert colecciones == {"lugares", "documentos", "eventos"}
    lookup_lugares = next(e["$lookup"] for e in p if e.get("$lookup", {}).get("from") == "lugares")
    assert "$group" in etapas(lookup_lugares["pipeline"])


def test_precios_agrupa_por_ciudad_y_tipo_y_une_con_ciudades():
    p = agregaciones.pipeline_precios()
    assert etapas(p) == ["$match", "$group", "$lookup", "$unwind", "$project", "$sort"]
    assert p[0]["$match"]["tipo"] == {"$in": ["hotel", "restaurante"]}
    assert p[1]["$group"]["_id"] == {"id_ciudad": "$id_ciudad", "tipo": "$tipo"}


def test_precios_aplica_filtros_opcionales():
    ciudad = ObjectId()
    p = agregaciones.pipeline_precios("hotel", ciudad)
    assert p[0]["$match"]["tipo"] == "hotel" and p[0]["$match"]["id_ciudad"] == ciudad


def test_eventos_filtra_por_rango_ordena_y_limita():
    ini = datetime(2027, 1, 1, tzinfo=timezone.utc)
    fin = datetime(2027, 3, 1, tzinfo=timezone.utc)
    p = agregaciones.pipeline_eventos(ini, fin, limite=5)
    assert etapas(p) == ["$match", "$sort", "$limit", "$lookup", "$unwind", "$project"]
    assert p[0]["$match"]["fecha_inicio"] == {"$gte": ini, "$lte": fin}
    assert p[2]["$limit"] == 5


def test_eventos_sin_fecha_final_no_pone_tope_superior():
    p = agregaciones.pipeline_eventos(datetime(2027, 1, 1, tzinfo=timezone.utc))
    assert "$lte" not in p[0]["$match"]["fecha_inicio"]
