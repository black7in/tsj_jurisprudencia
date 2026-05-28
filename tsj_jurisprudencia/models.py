"""Modelos de base de datos: resoluciones + chunks con embeddings."""
from datetime import datetime, date
from typing import Optional
from sqlalchemy import (
    String, Text, Integer, DateTime, Date, ForeignKey, Index, Float, JSON
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector

from .config import settings


class Base(DeclarativeBase):
    pass


class Resolucion(Base):
    """Una resolución/Auto Supremo/Sentencia del TSJ."""
    __tablename__ = "resoluciones"

    # IDs
    id: Mapped[int] = mapped_column(primary_key=True)
    genesis_id: Mapped[str] = mapped_column(String(20), unique=True, index=True)

    # Identificación
    nro_resolucion: Mapped[str] = mapped_column(String(50), index=True)  # AS/0342/2020
    nro_expediente: Mapped[Optional[str]] = mapped_column(String(50))
    fecha_emision: Mapped[Optional[date]] = mapped_column(Date, index=True)
    gestion: Mapped[Optional[int]] = mapped_column(Integer, index=True)  # año

    # Clasificación
    sala: Mapped[Optional[str]] = mapped_column(String(100), index=True)
    materia: Mapped[Optional[str]] = mapped_column(String(100), index=True)
    tipo_resolucion: Mapped[Optional[str]] = mapped_column(String(50), index=True)
    subtipo_resolucion: Mapped[Optional[str]] = mapped_column(String(50))
    forma_resolucion: Mapped[Optional[str]] = mapped_column(String(100))
    departamento: Mapped[Optional[str]] = mapped_column(String(50), index=True)
    magistrado: Mapped[Optional[str]] = mapped_column(String(200))

    # Partes
    demandante: Mapped[Optional[str]] = mapped_column(Text)
    demandado: Mapped[Optional[str]] = mapped_column(Text)
    procesos: Mapped[Optional[str]] = mapped_column(Text)

    # Contenido
    contenido_html: Mapped[Optional[str]] = mapped_column(Text)
    contenido_texto: Mapped[Optional[str]] = mapped_column(Text)  # HTML stripped
    tiene_html: Mapped[bool] = mapped_column(default=True)

    # Auditoría
    indexado_en: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    actualizado_en: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    # Relaciones
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="resolucion", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Resolucion {self.nro_resolucion} ({self.fecha_emision})>"


class Chunk(Base):
    """Fragmento embebido para búsqueda semántica."""
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    resolucion_id: Mapped[int] = mapped_column(
        ForeignKey("resoluciones.id", ondelete="CASCADE"), index=True
    )

    # Tipo de chunk: "maxima", "ratio", "sintesis", "descriptor",
    # "considerando", "antecedentes", "fundamentos", "por_tanto"
    tipo: Mapped[str] = mapped_column(String(30), index=True)
    seccion: Mapped[Optional[str]] = mapped_column(String(50))  # ej: "I", "II", "III"
    orden: Mapped[int] = mapped_column(Integer, default=0)  # orden dentro de la resolución

    # Contenido del chunk
    texto: Mapped[str] = mapped_column(Text)
    tokens_estimados: Mapped[int] = mapped_column(Integer, default=0)

    # Embedding vector
    embedding: Mapped[list[float]] = mapped_column(Vector(settings.embedding_dim))

    # Metadata adicional opcional (descriptor, restrictor, etc.)
    metadatos: Mapped[Optional[dict]] = mapped_column(JSON)

    # Relación
    resolucion: Mapped["Resolucion"] = relationship(back_populates="chunks")

    def __repr__(self) -> str:
        return f"<Chunk {self.tipo}#{self.orden} de res {self.resolucion_id}>"


# Índice HNSW para búsqueda vectorial rápida
Index(
    "ix_chunks_embedding_hnsw",
    Chunk.embedding,
    postgresql_using="hnsw",
    postgresql_with={"m": 16, "ef_construction": 64},
    postgresql_ops={"embedding": "vector_cosine_ops"},
)


# ============================================================
# Setup
# ============================================================
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker


def get_engine():
    return create_engine(settings.database_url, echo=False, future=True)


SessionLocal = sessionmaker(bind=get_engine(), expire_on_commit=False, autoflush=False)


def init_db():
    """Crear extensión pgvector + tablas + índices."""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    Base.metadata.create_all(engine)
    print("✅ Base de datos inicializada")
