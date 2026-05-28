"""Pipeline de indexación: trae detalle de GÉNESIS → chunks → embeddings → DB."""
import asyncio
import logging
from datetime import datetime
from typing import Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

from .config import settings
from .client import GenesisClient, ResolucionDetalle
from .chunker import chunkear_resolucion, html_a_texto, ChunkData
from .embeddings import EmbeddingsClient
from .models import Resolucion, Chunk, SessionLocal


class Indexer:
    """Pipeline que toma resoluciones de GÉNESIS y las indexa en la BD local."""

    def __init__(
        self,
        genesis: Optional[GenesisClient] = None,
        embeddings: Optional[EmbeddingsClient] = None,
    ):
        self.genesis = genesis or GenesisClient()
        self._owns_genesis = genesis is None
        self.embeddings = embeddings or EmbeddingsClient()
        self._owns_embeddings = embeddings is None

    async def close(self):
        if self._owns_genesis:
            await self.genesis.close()
        if self._owns_embeddings:
            await self.embeddings.close()

    # ----------------------------------------------------
    # Embeddings (en batch)
    # ----------------------------------------------------
    async def embeddings_batch(self, textos: list[str]) -> list[list[float]]:
        if not textos:
            return []
        return await self.embeddings.embeddings_batch(textos, tipo="passage")

    # ----------------------------------------------------
    # Indexar una resolución
    # ----------------------------------------------------
    async def indexar_resolucion(
        self, genesis_id: str | int, session: Session, *, force: bool = False
    ) -> Optional[Resolucion]:
        """Trae detalle de GÉNESIS, lo procesa y guarda con embeddings.
        
        Si ya existe en la BD y no se fuerza, retorna la existente.
        """
        genesis_id_str = str(genesis_id)

        # ¿Ya existe?
        existente = session.scalar(
            select(Resolucion).where(Resolucion.genesis_id == genesis_id_str)
        )
        if existente and not force:
            return existente

        # 1. Traer detalle de GÉNESIS
        detalle = await self.genesis.obtener_detalle(genesis_id)

        # 2. Hacer chunks
        chunks_data = chunkear_resolucion(detalle)
        if not chunks_data:
            return None

        # 3. Generar embeddings en batch
        textos = [c.texto for c in chunks_data]
        embeddings = await self.embeddings_batch(textos)

        # 4. Persistir
        if existente:
            # Si forzamos, limpiamos chunks viejos
            for ch in list(existente.chunks):
                session.delete(ch)
            resolucion = existente
        else:
            resolucion = Resolucion(genesis_id=genesis_id_str)
            session.add(resolucion)

        # Datos de la resolución
        resolucion.nro_resolucion = detalle.nro_resolucion
        resolucion.nro_expediente = detalle.nro_expediente
        if detalle.fecha_parsed:
            resolucion.fecha_emision = detalle.fecha_parsed.date()
            resolucion.gestion = detalle.fecha_parsed.year
        resolucion.sala = detalle.sala
        resolucion.materia = detalle.materia
        resolucion.tipo_resolucion = detalle.tipo_resolucion
        resolucion.subtipo_resolucion = detalle.subtipo_resolucion
        resolucion.forma_resolucion = detalle.formas_resoluciones
        resolucion.departamento = detalle.departamento
        resolucion.magistrado = detalle.magistrado
        resolucion.demandante = detalle.demandante
        resolucion.demandado = detalle.demandado
        resolucion.procesos = detalle.procesos
        resolucion.contenido_html = detalle.contenido
        resolucion.contenido_texto = html_a_texto(detalle.contenido or "")
        resolucion.tiene_html = detalle.tiene_html
        resolucion.actualizado_en = datetime.utcnow()

        # Persistir para tener ID si es nuevo
        session.flush()

        # Chunks
        for cd, emb in zip(chunks_data, embeddings):
            chunk = Chunk(
                resolucion_id=resolucion.id,
                tipo=cd.tipo,
                seccion=cd.seccion,
                orden=cd.orden,
                texto=cd.texto,
                tokens_estimados=cd.tokens_estimados,
                embedding=emb,
                metadatos=cd.metadatos,
            )
            session.add(chunk)

        session.commit()
        return resolucion

    # ----------------------------------------------------
    # Indexar muchas (a partir de IDs)
    # ----------------------------------------------------
    async def indexar_lote(
        self,
        genesis_ids: list[str | int],
        *,
        max_concurrentes: int = 1,
        on_progress=None,
    ) -> list[Resolucion]:
        """Indexa múltiples resoluciones con concurrencia limitada."""
        sem = asyncio.Semaphore(max_concurrentes)
        resultados = []

        async def _indexar_una(gid):
            async with sem:
                # Cada tarea usa su propia sesión
                with SessionLocal() as session:
                    try:
                        r = await self.indexar_resolucion(gid, session)
                        if on_progress:
                            on_progress(gid, r)
                        return r
                    except Exception as e:
                        log.error("Error indexando %s: %s: %s", gid, type(e).__name__, e)
                        if on_progress:
                            on_progress(gid, None, error=e)
                        return None

        tareas = [_indexar_una(gid) for gid in genesis_ids]
        resultados = await asyncio.gather(*tareas)
        return [r for r in resultados if r is not None]
