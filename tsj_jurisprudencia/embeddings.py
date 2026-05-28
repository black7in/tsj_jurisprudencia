"""Cliente de embeddings usando OpenAI API."""
import logging
from openai import AsyncOpenAI

from .config import settings

log = logging.getLogger(__name__)


class EmbeddingsClient:
    """Cliente async para embeddings usando OpenAI.

    Usa text-embedding-3-small con dimensions=1024 (compatible con el esquema DB).
    El parámetro `tipo` (query/passage) es aceptado por compatibilidad pero ignorado
    — OpenAI no requiere prefijos como el modelo e5.
    """

    def __init__(self):
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_embedding_model
        self.dim = settings.embedding_dim

    async def close(self):
        await self.client.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()

    async def embedding(self, texto: str, *, tipo: str = "query") -> list[float]:
        """Genera embedding para un solo texto."""
        result = await self.embeddings_batch([texto])
        return result[0]

    async def embeddings_batch(
        self,
        textos: list[str],
        *,
        tipo: str = "passage",
        batch_size: int = 100,
    ) -> list[list[float]]:
        """Genera embeddings en batch (hasta 100 por request a OpenAI)."""
        if not textos:
            return []

        resultados: list[list[float]] = []

        for i in range(0, len(textos), batch_size):
            sub = textos[i : i + batch_size]
            log.debug("OpenAI embed: %d textos modelo=%s dims=%d", len(sub), self.model, self.dim)
            response = await self.client.embeddings.create(
                input=sub,
                model=self.model,
                dimensions=self.dim,
            )
            # La API devuelve los items en el mismo orden que el input
            batch_embs = [d.embedding for d in sorted(response.data, key=lambda x: x.index)]
            resultados.extend(batch_embs)

        return resultados
