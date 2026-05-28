"""Orquestador principal: punto de entrada del paquete."""
from dataclasses import dataclass, field
from typing import Optional, Callable

from .client import GenesisClient
from .config import settings
from .llm import LLMService, RespuestaJuridica, FiltrosExtraidos
from .search import SearchService, ResultadoBusqueda, ConsultaNoJuridicaError


@dataclass
class ConsultaResultado:
    """Resultado completo de una consulta."""
    pregunta: str
    respuesta: RespuestaJuridica
    filtros_extraidos: FiltrosExtraidos
    fuentes: list[ResultadoBusqueda] = field(default_factory=list)

    @property
    def texto(self) -> str:
        return self.respuesta.texto


class AsistenteJuridico:
    """Punto de entrada principal del paquete.
    
    Uso:
        asistente = AsistenteJuridico()
        resultado = await asistente.consultar("despido de embarazada")
        print(resultado.texto)
        await asistente.close()
    
    O con context manager:
        async with AsistenteJuridico() as asistente:
            resultado = await asistente.consultar("...")
    """

    def __init__(self):
        self.genesis = GenesisClient()
        self.llm = LLMService()
        self.search = SearchService(llm=self.llm, genesis=self.genesis)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()

    async def close(self):
        await self.search.close()
        await self.llm.close()
        await self.genesis.close()

    # ----------------------------------------------------
    # API principal
    # ----------------------------------------------------
    async def consultar(
        self, pregunta: str, *, forzar_genesis: bool = False, on_progress: Optional[Callable] = None
    ) -> ConsultaResultado:
        """Procesa una consulta del usuario y retorna respuesta + fuentes."""
        # 1. Búsqueda híbrida
        try:
            resultados, filtros = await self.search.buscar(
                pregunta, forzar_genesis=forzar_genesis, on_progress=on_progress
            )
        except ConsultaNoJuridicaError as e:
            return ConsultaResultado(
                pregunta=pregunta,
                respuesta=RespuestaJuridica(
                    texto=e.mensaje,
                    confianza="baja",
                ),
                filtros_extraidos=FiltrosExtraidos(es_consulta_juridica=False, queries=[]),
                fuentes=[],
            )

        # 2. Armar contextos para el LLM final
        # Prompt conservador: 4 fuentes × 400 chars ≈ 1600 chars de contexto
        _MAX_CONTEXTOS = 4
        _MAX_FIELD_CHARS = 400
        contextos = []
        for r in resultados[:_MAX_CONTEXTOS]:
            ctx = {
                "nro": r.resolucion.nro_resolucion,
                "fecha": r.resolucion.fecha_emision.isoformat() if r.resolucion.fecha_emision else None,
                "sala": r.resolucion.sala,
            }
            for c in r.chunks_top[:3]:
                if c.tipo == "maxima" and "maxima" not in ctx:
                    ctx["maxima"] = c.texto[:_MAX_FIELD_CHARS]
                elif c.tipo == "ratio" and "ratio" not in ctx:
                    ctx["ratio"] = c.texto[:_MAX_FIELD_CHARS]
                elif c.tipo == "sintesis" and "sintesis" not in ctx:
                    ctx["sintesis"] = c.texto[:_MAX_FIELD_CHARS]
                elif "fragmento" not in ctx:
                    ctx["fragmento"] = c.texto[:_MAX_FIELD_CHARS]
            contextos.append(ctx)

        # 3. LLM genera respuesta
        if on_progress:
            await on_progress("generando", "Generando análisis jurídico con citas...")
        respuesta = await self.llm.generar_respuesta(pregunta, contextos)

        return ConsultaResultado(
            pregunta=pregunta,
            respuesta=respuesta,
            filtros_extraidos=filtros,
            fuentes=resultados,
        )
