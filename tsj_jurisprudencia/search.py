"""Búsqueda híbrida: primero en la BD local (semántica), si insuficiente cae a GÉNESIS."""
import logging
from dataclasses import dataclass
from typing import Optional, Callable
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from .config import settings

log = logging.getLogger(__name__)


class ConsultaNoJuridicaError(Exception):
    """La consulta del usuario no está relacionada con derecho boliviano."""
    def __init__(self, mensaje: str):
        self.mensaje = mensaje
        super().__init__(mensaje)

# Mapeo entre labels del LLM y valores reales en GÉNESIS
# Valores exactos de GÉNESIS: Penal, Civil, Comercial, Familia, Del Trabajo,
# Seguridad Social, Administrativa, Contenciosa, Aduanera, Internacional,
# Constitucional, Plena, Compulsa, Tributaria, Niñez y Adolescencia
MATERIA_MAP = {
    # Penal
    "penal": "Penal",
    "criminal": "Penal",
    "delito": "Penal",
    # Civil
    "civil": "Civil",
    # Comercial
    "comercial": "Comercial",
    "mercantil": "Comercial",
    # Familia
    "familia": "Familia",
    "familiar": "Familia",
    "divorcio": "Familia",
    "matrimonio": "Familia",
    # Del Trabajo
    "laboral": "Del Trabajo",
    "trabajo": "Del Trabajo",
    "empleo": "Del Trabajo",
    "social": "Del Trabajo",
    # Seguridad Social
    "seguridad social": "Seguridad Social",
    "seguridad": "Seguridad Social",
    "jubilacion": "Seguridad Social",
    "pension": "Seguridad Social",
    "jubilación": "Seguridad Social",
    "pensión": "Seguridad Social",
    # Administrativa
    "administrativa": "Administrativa",
    "administrativo": "Administrativa",
    # Contenciosa
    "contenciosa": "Contenciosa",
    "contencioso": "Contenciosa",
    "contencioso administrativo": "Contenciosa",
    # Aduanera
    "aduanera": "Aduanera",
    "aduanero": "Aduanera",
    "aduana": "Aduanera",
    # Internacional
    "internacional": "Internacional",
    # Constitucional
    "constitucional": "Constitucional",
    # Plena
    "plena": "Plena",
    # Compulsa
    "compulsa": "Compulsa",
    # Tributaria
    "tributaria": "Tributaria",
    "tributario": "Tributaria",
    "impuestos": "Tributaria",
    "fiscal": "Tributaria",
    # Niñez y Adolescencia
    "niñez": "Niñez y Adolescencia",
    "adolescencia": "Niñez y Adolescencia",
    "menor": "Niñez y Adolescencia",
    "infancia": "Niñez y Adolescencia",
    "niñez y adolescencia": "Niñez y Adolescencia",
}


def normalizar_materia(materia: Optional[str]) -> Optional[str]:
    if not materia:
        return None
    return MATERIA_MAP.get(materia.lower().strip())
from .models import Resolucion, Chunk, SessionLocal
from .client import GenesisClient, Filter, FilterJuris
from .llm import LLMService, FiltrosExtraidos
from .embeddings import EmbeddingsClient
from .indexer import Indexer


@dataclass
class ResultadoBusqueda:
    """Una resolución encontrada con su score y fragmentos top."""
    resolucion: Resolucion
    score: float           # similitud máxima alcanzada
    chunks_top: list[Chunk]  # mejores chunks que matchearon
    fuente: str            # "local" | "genesis"


class SearchService:
    """Búsqueda híbrida con cascada local → GÉNESIS."""

    def __init__(
        self,
        llm: Optional[LLMService] = None,
        genesis: Optional[GenesisClient] = None,
    ):
        self.llm = llm or LLMService()
        self.genesis = genesis or GenesisClient()
        self.embeddings = EmbeddingsClient()
        # Indexer comparte el mismo cliente de embeddings para no duplicar conexiones
        self.indexer = Indexer(genesis=self.genesis, embeddings=self.embeddings)
        self._owns_genesis = genesis is None

    async def close(self):
        await self.embeddings.close()
        if self._owns_genesis:
            await self.genesis.close()

    # ----------------------------------------------------
    # 1. Búsqueda semántica local
    # ----------------------------------------------------
    def buscar_local(
        self,
        embedding: list[float],
        session: Session,
        *,
        top_k: int = 30,
        materia: Optional[str] = None,
        gestion: Optional[int] = None,
        umbral: float = None,
    ) -> list[ResultadoBusqueda]:
        """Búsqueda vectorial sobre chunks locales, agrupada por resolución."""
        umbral = umbral if umbral is not None else settings.local_search_threshold

        # Query: top N chunks por similitud coseno (pgvector usa <=> = cosine distance)
        # distancia = 1 - similitud_coseno, queremos distancia pequeña
        stmt = (
            select(Chunk, Chunk.embedding.cosine_distance(embedding).label("distancia"))
            .order_by("distancia")
            .limit(top_k * 5)  # traemos extra para luego agrupar
        )

        # Filtros estructurados (JOIN con Resolucion)
        if materia or gestion:
            stmt = stmt.join(Resolucion, Chunk.resolucion_id == Resolucion.id)
            if materia:
                stmt = stmt.where(func.lower(Resolucion.materia) == materia.lower())
            if gestion:
                stmt = stmt.where(Resolucion.gestion == gestion)

        rows = session.execute(stmt).all()

        def _agrupar(rows) -> list[ResultadoBusqueda]:
            por_resolucion: dict[int, ResultadoBusqueda] = {}
            for chunk, distancia in rows:
                similitud = 1.0 - float(distancia)
                if similitud < umbral:
                    continue
                score_efectivo = similitud
                if chunk.tipo in ("maxima", "ratio"):
                    score_efectivo *= 1.15
                elif chunk.tipo == "sintesis":
                    score_efectivo *= 1.08
                existente = por_resolucion.get(chunk.resolucion_id)
                if existente is None:
                    por_resolucion[chunk.resolucion_id] = ResultadoBusqueda(
                        resolucion=chunk.resolucion,
                        score=score_efectivo,
                        chunks_top=[chunk],
                        fuente="local",
                    )
                else:
                    if score_efectivo > existente.score:
                        existente.score = score_efectivo
                    existente.chunks_top.append(chunk)
            return sorted(por_resolucion.values(), key=lambda r: r.score, reverse=True)

        resultados = _agrupar(rows)

        # Fallback: si el filtro de materia no devolvió nada, reintenta sin él
        # (muchas resoluciones de GÉNESIS tienen materia NULL)
        if not resultados and materia:
            log.info("buscar_local: 0 resultados con materia=%s, reintentando sin filtro de materia", materia)
            stmt_sin_materia = (
                select(Chunk, Chunk.embedding.cosine_distance(embedding).label("distancia"))
                .order_by("distancia")
                .limit(top_k * 5)
            )
            if gestion:
                stmt_sin_materia = stmt_sin_materia.join(Resolucion, Chunk.resolucion_id == Resolucion.id)
                stmt_sin_materia = stmt_sin_materia.where(Resolucion.gestion == gestion)
            rows_fallback = session.execute(stmt_sin_materia).all()
            resultados = _agrupar(rows_fallback)

        return resultados[:top_k]

    # ----------------------------------------------------
    # 2. Enriquecer desde GÉNESIS
    # ----------------------------------------------------
    async def enriquecer_desde_genesis(
        self,
        queries: list[str],
        *,
        filtros: Optional[Filter] = None,
        max_por_query: int = 25,
    ) -> list[str]:
        """Busca en GÉNESIS, indexa lo nuevo, retorna IDs indexados."""
        ids_a_indexar: set[str] = set()

        # Buscar en todos los campos — contenido=True para no perder resultados
        filter_juris = FilterJuris(
            contenido=True, maxima=True, sintesis=True, ratio=True, precedente=True
        )

        for query in queries:
            try:
                async for r in self.genesis.buscar_paginado(
                    query,
                    max_resultados=max_por_query,
                    limit=25,
                    filter_juris=filter_juris,
                    filtros=filtros,
                ):
                    ids_a_indexar.add(r.id)
            except Exception as e:
                print(f"⚠️  Error buscando '{query}' en GÉNESIS: {e}")
                continue

        if not ids_a_indexar:
            return []

        # Indexar (el indexer ya saltea las que ya existen)
        indexados = await self.indexer.indexar_lote(
            list(ids_a_indexar), max_concurrentes=1
        )
        return [r.genesis_id for r in indexados]

    # ----------------------------------------------------
    # 3. Búsqueda híbrida (la principal)
    # ----------------------------------------------------
    async def buscar(
        self,
        pregunta: str,
        *,
        forzar_genesis: bool = False,
        on_progress: Optional[Callable] = None,
    ) -> tuple[list[ResultadoBusqueda], FiltrosExtraidos]:
        """Búsqueda híbrida con cascada local → GÉNESIS.

        Retorna (resultados, filtros_extraidos_por_llm).
        """
        async def _emit(paso: str, desc: str = "") -> None:
            if on_progress:
                await on_progress(paso, desc)

        # Validación básica de input
        pregunta = pregunta.strip()
        if len(pregunta) < 10:
            raise ConsultaNoJuridicaError("La consulta es demasiado corta. Por favor formulá una pregunta completa sobre jurisprudencia boliviana.")
        if len(pregunta) > 2000:
            raise ConsultaNoJuridicaError("La consulta es demasiado larga. Resumí tu pregunta en menos de 2000 caracteres.")

        # FASE 1: LLM analiza la pregunta
        await _emit("analizando", "Clasificando la consulta con IA...")
        log.info("FASE 1: extrayendo filtros con LLM...")
        filtros_llm = await self.llm.extraer_filtros(pregunta)
        if not filtros_llm.es_consulta_juridica:
            log.info("FASE 1: consulta rechazada — no es jurídica")
            raise ConsultaNoJuridicaError(filtros_llm.mensaje_rechazo)
        log.info("FASE 1 OK: queries=%s materia=%s gestion=%s", filtros_llm.queries, filtros_llm.materia, filtros_llm.gestion)

        # Embedding de la consulta original (mejor que las queries jurídicas)
        await _emit("embedding", "Vectorizando la consulta para búsqueda semántica...")
        log.info("FASE 2: generando embedding de la consulta...")
        embedding = await self.embeddings.embedding(pregunta, tipo="query")
        log.info("FASE 2 OK: embedding generado (%d dims)", len(embedding))

        # FASE 3: búsqueda local
        await _emit("busqueda_local", "Buscando en la base de datos local del TSJ...")
        log.info("FASE 3: búsqueda semántica local...")
        resultados_local = []
        if not forzar_genesis:
            with SessionLocal() as session:
                resultados_local = self.buscar_local(
                    embedding,
                    session,
                    top_k=settings.rerank_top_k,
                    materia=normalizar_materia(filtros_llm.materia),
                    gestion=filtros_llm.gestion,
                )
                # IMPORTANTE: expandir objetos antes de cerrar la sesión
                for r in resultados_local:
                    _ = r.resolucion.nro_resolucion
                    for c in r.chunks_top:
                        _ = c.texto
            log.info("FASE 3 OK: %d resultados locales (mejor score=%.3f)", len(resultados_local), resultados_local[0].score if resultados_local else 0)

        # FASE 4: ¿es suficiente?
        if (
            not forzar_genesis
            and len(resultados_local) >= settings.local_min_results
            and resultados_local[0].score >= settings.local_search_threshold + 0.10
        ):
            log.info("FASE 4: suficiente con local, saltando GÉNESIS")
            return resultados_local, filtros_llm

        # FASE 5: traer más de GÉNESIS
        await _emit("genesis", "Consultando repositorio oficial del TSJ Bolivia...")
        filtros_genesis = Filter(gestion=filtros_llm.gestion) if filtros_llm.gestion else None
        log.info("FASE 5: enriqueciendo desde GÉNESIS (queries=%s, max_por_query=%d, gestion=%s)...", filtros_llm.queries, settings.genesis_fetch_limit, filtros_llm.gestion)
        await self.enriquecer_desde_genesis(filtros_llm.queries, filtros=filtros_genesis, max_por_query=settings.genesis_fetch_limit)
        log.info("FASE 5 OK")

        # FASE 6: re-buscar local con los nuevos datos
        await _emit("busqueda_final", "Refinando resultados con las resoluciones indexadas...")
        log.info("FASE 6: re-buscando local con datos nuevos...")
        with SessionLocal() as session:
            resultados_final = self.buscar_local(
                embedding,
                session,
                top_k=settings.rerank_top_k,
                materia=normalizar_materia(filtros_llm.materia),
                gestion=filtros_llm.gestion,
            )
            for r in resultados_final:
                _ = r.resolucion.nro_resolucion
                for c in r.chunks_top:
                    _ = c.texto

        return resultados_final, filtros_llm
