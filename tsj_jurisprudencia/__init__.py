"""Asistente jurídico con IA sobre jurisprudencia del TSJ Bolivia."""
from .asistente import AsistenteJuridico, ConsultaResultado
from .client import GenesisClient, ResolucionResumen, ResolucionDetalle
from .llm import LLMService, FiltrosExtraidos, RespuestaJuridica
from .search import SearchService, ResultadoBusqueda
from .indexer import Indexer
from .embeddings import EmbeddingsClient
from .models import Resolucion, Chunk, SessionLocal, init_db

__version__ = "0.1.0"

__all__ = [
    "AsistenteJuridico",
    "ConsultaResultado",
    "GenesisClient",
    "ResolucionResumen",
    "ResolucionDetalle",
    "LLMService",
    "FiltrosExtraidos",
    "RespuestaJuridica",
    "SearchService",
    "ResultadoBusqueda",
    "Indexer",
    "EmbeddingsClient",
    "Resolucion",
    "Chunk",
    "SessionLocal",
    "init_db",
]
