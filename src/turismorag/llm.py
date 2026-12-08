"""Cliente del LLM gratuito (Groq).

Variables de entorno (en .env, nunca en el código):
  GROQ_API_KEY            clave de https://console.groq.com/keys  (obligatoria para /rag)
  GROQ_MODEL              modelo; por defecto openai/gpt-oss-20b
  GROQ_REASONING_EFFORT   low | medium | high (opcional, solo modelos gpt-oss)

Nota: llama-3.1-8b-instant, el ejemplo del enunciado, fue dado de baja por Groq
el 16-ago-2026 para cuentas gratuitas; el reemplazo recomendado por Groq es
openai/gpt-oss-20b.
"""
from __future__ import annotations

from . import config

MODELO_POR_DEFECTO = "openai/gpt-oss-20b"


class LLMNoConfigurado(RuntimeError):
    """Falta la GROQ_API_KEY."""


class LLMError(RuntimeError):
    """La API del LLM falló o devolvió una respuesta vacía."""


class ClienteGroq:
    def __init__(self, api_key: str | None = None, modelo: str | None = None, cliente=None):
        self._api_key = api_key
        self.modelo = modelo or config.obtener("GROQ_MODEL", MODELO_POR_DEFECTO)
        self._cliente = cliente  # inyectable en las pruebas

    def _obtener_cliente(self):
        if self._cliente is None:
            clave = self._api_key or config.obtener("GROQ_API_KEY")
            if not clave:
                raise LLMNoConfigurado(
                    "Falta GROQ_API_KEY: créala en https://console.groq.com/keys "
                    "y ponla en el archivo .env"
                )
            from groq import Groq

            self._cliente = Groq(api_key=clave)
        return self._cliente

    def generar(
        self, mensajes: list[dict], temperatura: float = 0.2, max_tokens: int = 1500
    ) -> str:
        cliente = self._obtener_cliente()
        extra = {}
        esfuerzo = config.obtener("GROQ_REASONING_EFFORT")
        if esfuerzo:
            extra["reasoning_effort"] = esfuerzo
        try:
            r = cliente.chat.completions.create(
                model=self.modelo,
                messages=mensajes,
                temperature=temperatura,
                max_completion_tokens=max_tokens,
                **extra,
            )
        except Exception as e:  # el SDK define varias clases de error; todas se reportan igual
            raise LLMError(f"Falló la llamada a Groq ({self.modelo}): {e}") from e
        texto = (r.choices[0].message.content or "").strip()
        if not texto:
            raise LLMError(
                f"Groq ({self.modelo}) devolvió una respuesta vacía; "
                "puede haber agotado max_tokens razonando."
            )
        return texto
