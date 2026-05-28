# tsj-jurisprudencia

Asistente jurídico con IA sobre jurisprudencia del Tribunal Supremo de Justicia (TSJ) de Bolivia. Pensado para integrarse en sistemas de gestión de expedientes.

## Arquitectura

```
Pregunta del usuario
        ↓
LLM (OpenCode Zen) → filtros + queries jurídicas
        ↓
Búsqueda semántica local (pgvector)
        ↓
¿Suficientes resultados? ──NO──→ GÉNESIS API → indexar → reintentar local
        │
        SÍ
        ↓
LLM (OpenCode Zen) responde con citas a Autos Supremos
```

## Instalación

```bash
# 1. Levantar PostgreSQL con pgvector
docker compose up -d

# 2. Instalar dependencias
pip install -e .

# 3. Configurar .env
cp .env.example .env
# Editar y agregar OPENCODE_API_KEY

# 4. Inicializar la BD
tsj init
```

## Uso por CLI

```bash
# Búsqueda raw en GÉNESIS (sin LLM, para inspeccionar)
tsj buscar "despido injustificado embarazo" --limit 10

# Indexar manualmente una resolución específica
tsj indexar 67971

# Consulta completa con IA
tsj consulta "¿qué pasa con el despido de una mujer embarazada?"

# Forzar refresco desde GÉNESIS (ignora cache local)
tsj consulta "..." --forzar-genesis

# Estadísticas de la BD local
tsj stats

# Salida JSON (para integrar con tu sistema)
tsj consulta "..." --json
```

## Uso como librería

```python
from tsj_jurisprudencia import AsistenteJuridico

async def main():
    async with AsistenteJuridico() as asistente:
        resultado = await asistente.consultar("despido de embarazada")
        print(resultado.texto)
        print("Fuentes:", resultado.respuesta.resoluciones_citadas)
```

## Estrategia de búsqueda híbrida

1. Toda consulta arranca local (rápido, gratis)
2. Si hay >=8 resultados con similitud >0.80 → responde con local
3. Si no, busca en GÉNESIS, indexa lo nuevo, vuelve a buscar local
4. La BD crece con cada consulta

## Estrategia de chunking

Cada resolución produce 5-10 chunks:

- **Chunks tipo A** (alta calidad): `maxima`, `ratio`, `sintesis`, `descriptor` — vienen pre-estructurados desde GÉNESIS
- **Chunks tipo B**: secciones del contenido HTML (CONSIDERANDOs, POR TANTO)

Boost de scoring: máxima/ratio pesan +15%, sintesis +8%.

## Configuración avanzada

Ver `.env.example` para tunear:
- `LOCAL_SEARCH_THRESHOLD`: umbral mínimo de similitud (0.70 default)
- `LOCAL_MIN_RESULTS`: mínimo de resultados locales para no ir a GÉNESIS
- `GENESIS_FETCH_LIMIT`: cuántos resultados traer por búsqueda externa
- `RERANK_TOP_K`: cuántas resoluciones pasar al LLM final
- `REQUEST_DELAY`: pausa entre peticiones a GÉNESIS (cortesía)
