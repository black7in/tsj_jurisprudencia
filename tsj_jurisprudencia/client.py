"""Cliente async para la API de GÉNESIS - TSJ Bolivia."""
import asyncio
from datetime import datetime
from typing import Optional, AsyncIterator
import httpx
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from .config import settings


# ============================================================
# Modelos de Request
# ============================================================

class FilterJuris(BaseModel):
    contenido: bool = True
    maxima: bool = True
    sintesis: bool = True
    ratio: bool = True
    precedente: bool = True


class Filter(BaseModel):
    idSala: Optional[int] = None
    gestion: Optional[int] = None
    idTipoResolucion: Optional[int] = None
    idMagistrado: Optional[int] = None
    idDepartamento: Optional[int] = None
    idMateria: Optional[int] = None
    idTipoProceso: Optional[int] = None
    idFormaResolucion: Optional[int] = None


class Paginate(BaseModel):
    page: int = 1
    limit: int = 25


# ============================================================
# Modelos de Response
# ============================================================

class ResolucionResumen(BaseModel):
    """Resultado de la búsqueda (lista)."""
    id: str
    nro_resolucion: str
    fecha_emision: str
    sala: str
    tipo_resolucion: str
    procesos: str = ""
    formas_resoluciones: str = ""
    resumen: str = ""


class JurisprudenciaItem(BaseModel):
    """Item del array `jurisprudencia` en el detalle."""
    ratio: Optional[str] = ""
    maxima: Optional[str] = ""
    sintesis: Optional[str] = ""
    descriptor: Optional[str] = ""
    restrictor: Optional[str] = ""
    precedente: Optional[str] = ""
    tipo_jurisprudencia: Optional[str] = ""


class ResolucionDetalle(BaseModel):
    """Detalle completo de una resolución."""
    id: int
    nro_resolucion: str
    nro_expediente: Optional[str] = None
    fecha_emision: str  # "04/09/2020"
    demandante: Optional[str] = None
    demandado: Optional[str] = None
    departamento: Optional[str] = None
    sala: Optional[str] = None
    tipo_resolucion: Optional[str] = None
    subtipo_resolucion: Optional[str] = None
    magistrado: Optional[str] = None
    materia: Optional[str] = None
    procesos: Optional[str] = None
    formas_resoluciones: Optional[str] = None
    contenido: Optional[str] = None  # HTML
    tiene_html: bool = True
    jurisprudencia: list[JurisprudenciaItem] = Field(default_factory=list)

    @property
    def fecha_parsed(self) -> Optional[datetime]:
        if not self.fecha_emision:
            return None
        for fmt in ("%d/%m/%Y", "%d-%m-%Y"):
            try:
                return datetime.strptime(self.fecha_emision, fmt)
            except ValueError:
                continue
        return None


class BusquedaMeta(BaseModel):
    count: int
    from_: int = Field(alias="from")
    to: int
    page: int
    perPage: int
    totalPages: int

    model_config = {"populate_by_name": True}


class BusquedaResultado(BaseModel):
    meta: BusquedaMeta
    resultados: list[ResolucionResumen]


# ============================================================
# Cliente
# ============================================================

class GenesisClient:
    """Cliente async para la API de GÉNESIS TSJ Bolivia."""

    def __init__(self, timeout: float = 30.0):
        self.client = httpx.AsyncClient(
            base_url=settings.genesis_base_url,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "username": settings.genesis_username,
                "apikey": settings.genesis_apikey,
                "Origin": settings.genesis_origin,
                "Referer": f"{settings.genesis_origin}/",
                "User-Agent": "Mozilla/5.0 (compatible; LegalAssistant/1.0)",
            },
            timeout=timeout,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.client.aclose()

    async def close(self):
        await self.client.aclose()

    # ----------------------------------------------------
    # Búsqueda
    # ----------------------------------------------------
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def buscar(
        self,
        search_text: str,
        *,
        page: int = 1,
        limit: int = 25,
        filter_juris: Optional[FilterJuris] = None,
        filtros: Optional[Filter] = None,
    ) -> BusquedaResultado:
        """Búsqueda simple en jurisprudencia."""
        payload = {
            "searchText": search_text,
            "filterJuris": (filter_juris or FilterJuris()).model_dump(),
            "filter": (filtros or Filter()).model_dump(),
            "paginate": Paginate(page=page, limit=limit).model_dump(),
        }

        response = await self.client.post(
            "/jurisprudencia/busqueda_simple", json=payload
        )
        response.raise_for_status()
        data = response.json()

        if not data.get("success"):
            raise RuntimeError(f"GÉNESIS error: {data.get('message')}")

        return BusquedaResultado(
            meta=BusquedaMeta(**data["data"]["meta"]),
            resultados=[ResolucionResumen(**r) for r in data["data"]["data"]],
        )

    async def buscar_paginado(
        self,
        search_text: str,
        max_resultados: int = 100,
        delay: float = None,
        **kwargs,
    ) -> AsyncIterator[ResolucionResumen]:
        """Itera múltiples páginas hasta `max_resultados`."""
        delay = delay if delay is not None else settings.request_delay
        traidos = 0
        page = 1
        while traidos < max_resultados:
            resultado = await self.buscar(search_text, page=page, **kwargs)
            for r in resultado.resultados:
                if traidos >= max_resultados:
                    return
                yield r
                traidos += 1
            if page >= resultado.meta.totalPages:
                return
            page += 1
            await asyncio.sleep(delay)

    # ----------------------------------------------------
    # Detalle
    # ----------------------------------------------------
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def obtener_detalle(self, resolucion_id: str | int) -> ResolucionDetalle:
        """GET /jurisprudencia/{id} - detalle completo con contenido HTML."""
        response = await self.client.get(f"/jurisprudencia/{resolucion_id}")
        response.raise_for_status()
        data = response.json()

        if not data.get("success"):
            raise RuntimeError(f"GÉNESIS error: {data.get('message')}")

        return ResolucionDetalle(**data["data"])
