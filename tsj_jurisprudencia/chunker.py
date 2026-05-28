"""Parser HTML del contenido de la resolución y chunking semántico por secciones jurídicas."""
import re
from dataclasses import dataclass, field
from typing import Optional
from bs4 import BeautifulSoup

from .client import ResolucionDetalle


# Marcadores típicos de secciones en Autos Supremos del TSJ Bolivia
SECCION_PATTERNS = [
    ("vistos", r"^\s*VISTOS\s*:?"),
    ("considerando_i", r"CONSIDERANDO\s+I\s*:?"),
    ("considerando_ii", r"CONSIDERANDO\s+II\s*:?"),
    ("considerando_iii", r"CONSIDERANDO\s+III\s*:?"),
    ("considerando_iv", r"CONSIDERANDO\s+IV\s*:?"),
    ("considerando_v", r"CONSIDERANDO\s+V\s*:?"),
    ("considerando_vi", r"CONSIDERANDO\s+VI\s*:?"),
    ("por_tanto", r"^\s*POR\s+TANTO\s*:?"),
]

MAX_CHUNK_CHARS = 4500  # ~1200 tokens aprox
MIN_CHUNK_CHARS = 80    # descartar fragmentos triviales


@dataclass
class ChunkData:
    """Representa un chunk antes de ser embebido."""
    tipo: str            # "maxima", "ratio", "sintesis", "descriptor", "considerando", ...
    seccion: Optional[str]
    orden: int
    texto: str
    metadatos: Optional[dict] = field(default_factory=dict)

    @property
    def tokens_estimados(self) -> int:
        # Aproximación: ~1 token cada 3.5 caracteres para español
        return max(1, len(self.texto) // 4)


def html_a_texto(html: str) -> str:
    """Convierte el HTML del contenido a texto plano limpio."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "lxml")
    # Reemplazar <br>, </p> por saltos de línea
    for br in soup.find_all(["br"]):
        br.replace_with("\n")
    texto = soup.get_text(separator="\n")
    # Limpiar espacios múltiples pero conservar párrafos
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def dividir_por_secciones(texto: str) -> list[tuple[str, str]]:
    """Divide el texto plano en secciones según marcadores estándar.
    
    Devuelve lista de (nombre_seccion, texto_seccion).
    """
    # Encontrar todas las posiciones de los marcadores
    matches = []
    for nombre, patron in SECCION_PATTERNS:
        for m in re.finditer(patron, texto, flags=re.IGNORECASE | re.MULTILINE):
            matches.append((m.start(), nombre, m.group()))

    if not matches:
        return [("contenido", texto)]

    matches.sort(key=lambda x: x[0])

    secciones = []
    # Texto antes del primer marcador (encabezado: partes, fecha, etc.)
    if matches[0][0] > 0:
        encabezado = texto[: matches[0][0]].strip()
        if len(encabezado) >= MIN_CHUNK_CHARS:
            secciones.append(("encabezado", encabezado))

    for i, (inicio, nombre, _) in enumerate(matches):
        fin = matches[i + 1][0] if i + 1 < len(matches) else len(texto)
        contenido = texto[inicio:fin].strip()
        if len(contenido) >= MIN_CHUNK_CHARS:
            secciones.append((nombre, contenido))

    return secciones


def partir_chunk_largo(texto: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Si un chunk supera el máximo, lo parte por párrafos respetando el límite."""
    if len(texto) <= max_chars:
        return [texto]

    parrafos = re.split(r"\n\s*\n", texto)
    chunks = []
    actual = ""
    for p in parrafos:
        p = p.strip()
        if not p:
            continue
        if len(actual) + len(p) + 2 <= max_chars:
            actual = f"{actual}\n\n{p}" if actual else p
        else:
            if actual:
                chunks.append(actual)
            # Si un solo párrafo es más grande que max, lo partimos crudo
            if len(p) > max_chars:
                for i in range(0, len(p), max_chars):
                    chunks.append(p[i : i + max_chars])
                actual = ""
            else:
                actual = p
    if actual:
        chunks.append(actual)
    return chunks


def chunkear_resolucion(detalle: ResolucionDetalle) -> list[ChunkData]:
    """Estrategia de chunking jurídico para una resolución del TSJ.
    
    Genera chunks de 2 tipos:
    A) Pre-estructurados (maxima, ratio, sintesis, descriptor) - alta calidad
    B) Secciones del contenido HTML (considerandos, por tanto)
    """
    chunks: list[ChunkData] = []
    orden = 0

    # ====================================================
    # TIPO A: campos pre-estructurados de jurisprudencia[]
    # ====================================================
    for j_idx, j in enumerate(detalle.jurisprudencia):
        metadatos = {
            "descriptor": j.descriptor,
            "restrictor": j.restrictor,
            "tipo_jurisprudencia": j.tipo_jurisprudencia,
            "jurisprudencia_index": j_idx,
        }

        if j.maxima and len(j.maxima.strip()) >= MIN_CHUNK_CHARS:
            chunks.append(ChunkData(
                tipo="maxima",
                seccion=None,
                orden=orden,
                texto=j.maxima.strip(),
                metadatos=metadatos,
            ))
            orden += 1

        if j.ratio and len(j.ratio.strip()) >= MIN_CHUNK_CHARS:
            # El ratio puede ser largo, lo partimos si es necesario
            for sub in partir_chunk_largo(j.ratio.strip()):
                chunks.append(ChunkData(
                    tipo="ratio",
                    seccion=None,
                    orden=orden,
                    texto=sub,
                    metadatos=metadatos,
                ))
                orden += 1

        if j.sintesis and len(j.sintesis.strip()) >= MIN_CHUNK_CHARS:
            chunks.append(ChunkData(
                tipo="sintesis",
                seccion=None,
                orden=orden,
                texto=j.sintesis.strip(),
                metadatos=metadatos,
            ))
            orden += 1

        # Descriptor + restrictor concatenados = "tema" buscable
        if j.descriptor or j.restrictor:
            tema = f"{j.descriptor or ''} - {j.restrictor or ''}".strip(" -")
            if len(tema) >= MIN_CHUNK_CHARS:
                chunks.append(ChunkData(
                    tipo="descriptor",
                    seccion=None,
                    orden=orden,
                    texto=tema,
                    metadatos=metadatos,
                ))
                orden += 1

    # ====================================================
    # TIPO B: secciones del contenido HTML
    # ====================================================
    if detalle.contenido:
        texto_plano = html_a_texto(detalle.contenido)
        secciones = dividir_por_secciones(texto_plano)
        for nombre_seccion, contenido_seccion in secciones:
            for sub in partir_chunk_largo(contenido_seccion):
                chunks.append(ChunkData(
                    tipo=nombre_seccion,
                    seccion=nombre_seccion,
                    orden=orden,
                    texto=sub,
                ))
                orden += 1

    return chunks
