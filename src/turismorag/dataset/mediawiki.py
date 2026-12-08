"""Cliente mínimo de las APIs de Wikimedia (Wikipedia, Wikivoyage y Commons).

Solo usa la biblioteca estándar. Respeta las normas de Wikimedia: se identifica
con un User-Agent, hace una pausa entre peticiones y reintenta con espera cuando
el servidor responde 429 o 5xx. Las respuestas JSON se guardan en una caché en
disco, así repetir el script no vuelve a pedir lo mismo.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = (
    "TurismoRAG-UCaldas/1.0 (proyecto academico de bases de datos NoSQL; "
    "https://github.com/juanfesalaz0917/turismo-rag-noSQL)"
)

DOMINIOS = {"wikipedia": "{idioma}.wikipedia.org", "wikivoyage": "{idioma}.wikivoyage.org"}
API_COMMONS = "https://commons.wikimedia.org/w/api.php"


def url_api(proyecto: str, idioma: str) -> str:
    return "https://" + DOMINIOS[proyecto].format(idioma=idioma) + "/w/api.php"


class ErrorWikimedia(RuntimeError):
    pass


class ClienteMediaWiki:
    def __init__(
        self,
        cache_dir: Path | None = None,
        pausa: float = 0.25,
        reintentos: int = 4,
        timeout: int = 40,
        abrir=urllib.request.urlopen,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.pausa, self.reintentos, self.timeout, self._abrir = pausa, reintentos, timeout, abrir
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _peticion(self, url: str) -> bytes:
        ultimo: Exception | None = None
        for intento in range(self.reintentos):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with self._abrir(req, timeout=self.timeout) as r:
                    datos = r.read()
                time.sleep(self.pausa)
                return datos
            except urllib.error.HTTPError as e:
                ultimo = e
                if e.code not in (429, 500, 502, 503, 504):
                    break  # 403, 404...: reintentar no sirve
                espera = float(e.headers.get("Retry-After", 0) or 0) if e.headers else 0
                time.sleep(max(espera, 2.0 * (intento + 1)))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                ultimo = e
                time.sleep(2.0 * (intento + 1))
        raise ErrorWikimedia(f"No se pudo leer {url[:120]}: {ultimo}")

    def consultar(self, api: str, parametros: dict) -> dict:
        """GET a la API de MediaWiki devolviendo el JSON (con caché en disco)."""
        params = {"format": "json", "formatversion": "2", "maxlag": "5", **parametros}
        url = api + "?" + urllib.parse.urlencode(sorted(params.items()))
        archivo = None
        if self.cache_dir:
            archivo = self.cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".json")
            if archivo.exists():
                return json.loads(archivo.read_text(encoding="utf-8"))
        datos = json.loads(self._peticion(url).decode("utf-8"))
        if "error" in datos:
            raise ErrorWikimedia(f"{datos['error'].get('code')}: {datos['error'].get('info')}")
        if archivo:
            archivo.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
        return datos

    def descargar(self, url: str, destino: Path) -> bool:
        """Guarda una imagen en `destino`. Devuelve False si no se pudo."""
        destino = Path(destino)
        if destino.exists() and destino.stat().st_size > 0:
            return True
        try:
            datos = self._peticion(url)
        except ErrorWikimedia:
            return False
        if len(datos) < 1000:  # una imagen real pesa más; evita guardar páginas de error
            return False
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(datos)
        return True
