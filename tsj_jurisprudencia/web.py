"""Servidor web simple para beta testing — FastAPI + HTML vanilla."""
import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from .asistente import AsistenteJuridico
from .rate_limiter import RateLimiter

log = logging.getLogger(__name__)

# Config del rate limiter: 5 consultas por IP cada 10 minutos
limiter = RateLimiter(max_requests=100, window_seconds=600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Crea el asistente una vez al arrancar y lo cierra al apagar."""
    app.state.asistente = AsistenteJuridico()
    log.info("AsistenteJuridico iniciado")
    yield
    await app.state.asistente.close()
    log.info("AsistenteJuridico cerrado")


app = FastAPI(title="JurisIA — Búsqueda de Jurisprudencia con IA", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ============================================================
# Request / Response
# ============================================================

class ConsultaRequest(BaseModel):
    pregunta: str


# ============================================================
# Endpoints
# ============================================================

@app.post("/consulta")
async def consulta(request: Request, body: ConsultaRequest):
    ip = request.client.host

    # Rate limiting
    permitido, espera = limiter.check(ip)
    if not permitido:
        return JSONResponse(
            status_code=429,
            content={
                "error": f"Demasiadas consultas. Esperá {espera} segundos antes de volver a intentar.",
                "wait_seconds": espera,
            },
        )

    restantes = limiter.requests_restantes(ip)

    try:
        asistente: AsistenteJuridico = request.app.state.asistente
        resultado = await asistente.consultar(body.pregunta)
    except Exception as e:
        log.error("Error procesando consulta: %s", e)
        return JSONResponse(
            status_code=500,
            content={"error": "Error interno procesando la consulta. Intentá de nuevo."},
        )

    return {
        "pregunta": resultado.pregunta,
        "respuesta": resultado.respuesta.texto,
        "confianza": resultado.respuesta.confianza,
        "resoluciones_citadas": resultado.respuesta.resoluciones_citadas,
        "es_juridica": resultado.filtros_extraidos.es_consulta_juridica,
        "fuentes": [
            {
                "nro": r.resolucion.nro_resolucion,
                "fecha": r.resolucion.fecha_emision.isoformat() if r.resolucion.fecha_emision else None,
                "sala": r.resolucion.sala or "-",
                "materia": r.resolucion.materia or "-",
                "score": round(r.score, 3),
            }
            for r in resultado.fuentes[:10]
        ],
        "consultas_restantes": restantes,
    }


@app.get("/consulta/stream")
async def consulta_stream(request: Request, pregunta: str = ""):
    """SSE endpoint — emite progreso paso a paso y el resultado final."""
    pregunta = pregunta.strip()

    async def _error_event(msg: str):
        yield f"data: {json.dumps({'tipo': 'error', 'mensaje': msg}, ensure_ascii=False)}\n\n"

    if len(pregunta) < 10:
        return StreamingResponse(_error_event("La consulta debe tener al menos 10 caracteres."), media_type="text/event-stream")

    ip = request.client.host
    permitido, espera = limiter.check(ip)
    if not permitido:
        return StreamingResponse(
            _error_event(f"Demasiadas consultas. Esperá {espera} segundos antes de volver a intentar."),
            media_type="text/event-stream",
        )

    queue: asyncio.Queue = asyncio.Queue()
    asistente_instance: AsistenteJuridico = request.app.state.asistente

    async def on_progress(paso: str, desc: str = "") -> None:
        await queue.put({"tipo": "progreso", "paso": paso, "desc": desc})

    async def run_consulta() -> None:
        try:
            resultado = await asistente_instance.consultar(pregunta, on_progress=on_progress)
            restantes = limiter.requests_restantes(ip)
            data = {
                "pregunta": resultado.pregunta,
                "respuesta": resultado.respuesta.texto,
                "confianza": resultado.respuesta.confianza,
                "resoluciones_citadas": resultado.respuesta.resoluciones_citadas,
                "es_juridica": resultado.filtros_extraidos.es_consulta_juridica,
                "fuentes": [
                    {
                        "nro": r.resolucion.nro_resolucion,
                        "fecha": r.resolucion.fecha_emision.isoformat() if r.resolucion.fecha_emision else None,
                        "sala": r.resolucion.sala or "-",
                        "materia": r.resolucion.materia or "-",
                        "score": round(r.score, 3),
                    }
                    for r in resultado.fuentes[:10]
                ],
                "consultas_restantes": restantes,
            }
            await queue.put({"tipo": "resultado", "data": data})
        except Exception as e:
            log.error("Error en consulta stream: %s", e)
            await queue.put({"tipo": "error", "mensaje": "Error al procesar la consulta. Intentá de nuevo."})
        finally:
            await queue.put(None)

    async def event_stream():
        task = asyncio.create_task(run_consulta())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        except GeneratorExit:
            task.cancel()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store",
            "X-Accel-Buffering": "no",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_TEMPLATE


# ============================================================
# HTML Template
# ============================================================

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>JurisIA — Búsqueda de Jurisprudencia con IA</title>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@700&display=swap" rel="stylesheet">
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    :root {
      --ink:          #0b1120;
      --ink-mid:      #162035;
      --ink-soft:     #1e2f4d;
      --gold:         #c6952a;
      --gold-dim:     #a07820;
      --gold-pale:    #f5ecd4;
      --gold-faint:   #faf5e9;
      --bg:           #f4f2ee;
      --card:         #ffffff;
      --card-alt:     #fdfcfa;
      --border:       #e6e1d8;
      --border-soft:  #ede9e1;
      --text:         #18181b;
      --text-mid:     #3f3f46;
      --muted:        #71717a;
      --muted-light:  #a1a1aa;
      --ok:           #166534;
      --ok-bg:        #f0fdf4;
      --ok-border:    #bbf7d0;
      --warn:         #92400e;
      --warn-bg:      #fffbeb;
      --warn-border:  #fde68a;
      --err:          #9f1239;
      --err-bg:       #fff1f2;
      --err-border:   #fecdd3;
      --radius-sm:    8px;
      --radius:       12px;
      --radius-lg:    18px;
      --shadow-sm:    0 1px 3px rgba(11,17,32,.07), 0 1px 2px rgba(11,17,32,.05);
      --shadow:       0 4px 16px rgba(11,17,32,.09), 0 1px 4px rgba(11,17,32,.06);
      --shadow-lg:    0 24px 64px rgba(11,17,32,.22), 0 4px 16px rgba(11,17,32,.12);
    }

    body {
      font-family: 'Inter', system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }

    /* ─── Header ─── */
    header {
      background: var(--ink);
      height: 58px;
      padding: 0 2rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
      position: sticky;
      top: 0;
      z-index: 10;
      border-bottom: 1px solid rgba(198,149,42,.15);
    }
    .logo { display: flex; align-items: center; gap: 0.55rem; text-decoration: none; }
    .logo-mark {
      width: 32px; height: 32px;
      background: linear-gradient(145deg, var(--gold) 0%, #e8b84b 100%);
      border-radius: var(--radius-sm);
      display: flex; align-items: center; justify-content: center;
      font-size: 17px;
      box-shadow: 0 2px 8px rgba(198,149,42,.4);
    }
    .logo-name { font-size: 1.05rem; font-weight: 700; color: #fff; letter-spacing: -0.2px; }
    .logo-name em { font-style: normal; color: var(--gold); }
    .beta-pill {
      font-size: 0.65rem; font-weight: 700; letter-spacing: 1px;
      color: var(--gold); border: 1px solid rgba(198,149,42,.4);
      padding: 0.18rem 0.55rem; border-radius: 999px;
    }

    /* ─── Hero ─── */
    .hero {
      background:
        radial-gradient(ellipse 80% 55% at 50% -10%, rgba(198,149,42,.1) 0%, transparent 65%),
        linear-gradient(170deg, var(--ink) 0%, var(--ink-mid) 55%, var(--ink-soft) 100%);
      padding: 3.5rem 1.5rem 4.25rem;
      text-align: center;
      color: #fff;
    }
    .hero-eyebrow {
      display: inline-flex; align-items: center; gap: 0.4rem;
      font-size: 0.7rem; font-weight: 600; letter-spacing: 1.2px;
      color: var(--gold); text-transform: uppercase;
      border: 1px solid rgba(198,149,42,.28);
      background: rgba(198,149,42,.07);
      padding: 0.28rem 0.9rem; border-radius: 999px;
      margin-bottom: 1.3rem;
    }
    .hero h1 {
      font-family: 'Playfair Display', Georgia, serif;
      font-size: clamp(1.75rem, 4vw, 2.55rem);
      font-weight: 700; line-height: 1.2; letter-spacing: -0.4px;
      margin-bottom: 0.9rem;
    }
    .hero h1 span {
      background: linear-gradient(90deg, #e8c96a 0%, var(--gold) 70%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    .hero p {
      font-size: 0.97rem; color: #8fa3bc; line-height: 1.7;
      max-width: 460px; margin: 0 auto 2.25rem;
    }

    /* ─── Caja de búsqueda ─── */
    .search-card {
      background: var(--card);
      border-radius: var(--radius-lg);
      border: 1px solid rgba(230,225,216,.6);
      padding: 1.2rem 1.2rem 0.95rem;
      max-width: 700px; margin: 0 auto;
      box-shadow: var(--shadow-lg);
    }
    textarea {
      width: 100%; min-height: 86px;
      padding: 0.4rem 0;
      border: none; outline: none; resize: none;
      font: 0.96rem/1.65 'Inter', sans-serif;
      color: var(--text);
    }
    textarea::placeholder { color: var(--muted-light); }
    .search-bar {
      display: flex; align-items: center; justify-content: space-between;
      padding-top: 0.8rem;
      border-top: 1px solid var(--border-soft);
      gap: 0.75rem;
    }
    #contador { font-size: 0.75rem; color: var(--muted-light); }
    .btn-search {
      background: linear-gradient(135deg, var(--ink-soft) 0%, var(--ink) 100%);
      color: #fff; border: none;
      padding: 0.6rem 1.3rem;
      border-radius: var(--radius-sm);
      font: 600 0.86rem 'Inter', sans-serif;
      cursor: pointer; white-space: nowrap;
      display: flex; align-items: center; gap: 0.45rem;
      box-shadow: 0 2px 10px rgba(11,17,32,.28);
      transition: opacity .18s, transform .12s, box-shadow .18s;
    }
    .btn-search:hover:not(:disabled) {
      opacity: .88; transform: translateY(-1px);
      box-shadow: 0 4px 18px rgba(11,17,32,.32);
    }
    .btn-search:disabled { opacity: .45; cursor: not-allowed; transform: none; }

    /* ─── Chips de ejemplo ─── */
    .chips {
      display: flex; flex-wrap: wrap; justify-content: center;
      gap: 0.45rem; max-width: 700px; margin: 1.3rem auto 0;
    }
    .chip {
      font-size: 0.75rem; color: rgba(255,255,255,.55);
      border: 1px solid rgba(255,255,255,.1);
      background: rgba(255,255,255,.05);
      border-radius: 999px; padding: 0.28rem 0.8rem;
      cursor: pointer;
      transition: color .15s, border-color .15s, background .15s;
    }
    .chip:hover {
      color: #fff;
      border-color: rgba(198,149,42,.5);
      background: rgba(198,149,42,.1);
    }

    /* ─── Contenido ─── */
    main {
      flex: 1; max-width: 740px; width: 100%;
      margin: 0 auto; padding: 2rem 1rem 3.5rem;
    }

    /* ─── Cards de resultado ─── */
    .rcard {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1.5rem;
      margin-bottom: 1.1rem;
      box-shadow: var(--shadow-sm);
    }
    .rcard-header {
      display: flex; justify-content: space-between; align-items: center;
      margin-bottom: 1rem; padding-bottom: 0.85rem;
      border-bottom: 1px solid var(--border-soft);
    }
    .rcard-label {
      font-size: 0.68rem; font-weight: 700; letter-spacing: 1px;
      text-transform: uppercase; color: var(--muted);
    }

    /* ─── Badge confianza ─── */
    .badge {
      font-size: 0.71rem; font-weight: 600;
      padding: 0.22rem 0.65rem; border-radius: 999px;
    }
    .badge-alta  { background: var(--ok-bg);   color: var(--ok);   border: 1px solid var(--ok-border); }
    .badge-media { background: var(--warn-bg);  color: var(--warn); border: 1px solid var(--warn-border); }
    .badge-baja  { background: var(--err-bg);   color: var(--err);  border: 1px solid var(--err-border); }

    /* ─── Markdown ─── */
    .md { font-size: 0.95rem; line-height: 1.78; color: var(--text-mid); }
    .md h2 { font-size: 0.97rem; font-weight: 700; color: var(--ink); margin: 1.1rem 0 0.35rem; }
    .md h3 { font-size: 0.92rem; font-weight: 600; margin: 0.9rem 0 0.3rem; }
    .md p  { margin-bottom: 0.65rem; }
    .md p:last-child { margin-bottom: 0; }
    .md strong { color: var(--ink); font-weight: 600; }
    .md ul, .md ol { margin: 0.4rem 0 0.65rem 1.4rem; }
    .md li { margin-bottom: 0.3rem; }

    /* ─── Fuentes ─── */
    .fuentes-list { display: flex; flex-direction: column; gap: 0.5rem; }
    .fuente {
      display: flex; align-items: center; justify-content: space-between;
      gap: 1rem; padding: 0.85rem 1rem;
      background: var(--card-alt);
      border: 1px solid var(--border-soft);
      border-radius: var(--radius-sm);
      transition: border-color .15s, box-shadow .15s;
    }
    .fuente:hover {
      border-color: rgba(198,149,42,.3);
      box-shadow: 0 2px 10px rgba(198,149,42,.07);
    }
    .fuente-nro { font-size: 0.87rem; font-weight: 700; color: var(--ink); }
    .fuente-meta { font-size: 0.74rem; color: var(--muted); margin-top: 0.18rem; }
    .fuente-rel {
      font-size: 0.74rem; font-weight: 600; white-space: nowrap;
      color: var(--gold-dim);
      background: var(--gold-faint);
      border: 1px solid rgba(198,149,42,.22);
      padding: 0.2rem 0.6rem; border-radius: 999px;
    }

    /* ─── Error ─── */
    .err-box {
      display: flex; gap: 0.65rem; align-items: flex-start;
      background: var(--err-bg); border: 1px solid var(--err-border);
      border-radius: var(--radius-sm);
      padding: 0.95rem 1.1rem; margin-bottom: 1.1rem;
      color: var(--err); font-size: 0.9rem; line-height: 1.55;
    }

    /* ─── Spinner ─── */
    .spin {
      display: inline-block;
      width: 13px; height: 13px;
      border: 2px solid rgba(255,255,255,.25);
      border-top-color: #fff;
      border-radius: 50%;
      animation: rot .6s linear infinite;
    }
    @keyframes rot { to { transform: rotate(360deg); } }

    /* ─── Footer ─── */
    footer {
      text-align: center; padding: 1.25rem 1rem;
      font-size: 0.74rem; color: var(--muted-light);
      border-top: 1px solid var(--border);
    }

    #resultado { display: none; }
  </style>
</head>
<body>

<header>
  <a class="logo" href="/">
    <div class="logo-mark">⚖</div>
    <span class="logo-name">Juris<em>IA</em></span>
  </a>
  <span class="beta-pill">BETA</span>
</header>

<div class="hero">
  <div class="hero-eyebrow">
    <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>
    Búsqueda semántica con IA
  </div>
  <h1>Encontrá jurisprudencia<br><span>relevante</span> al instante</h1>
  <p>Escribí tu consulta en lenguaje natural. La IA analiza, busca y te presenta los fallos más relacionados con tu caso.</p>

  <div class="search-card">
    <textarea id="pregunta" maxlength="500"
      placeholder="Ej: ¿Cuáles son los criterios para la inamovilidad laboral de una trabajadora en estado de gestación?"></textarea>
    <div class="search-bar">
      <span id="contador">Ctrl + Enter para buscar</span>
      <button class="btn-search" id="btn" onclick="consultar()">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>
        Buscar jurisprudencia
      </button>
    </div>
  </div>

  <div class="chips">
    <span class="chip" onclick="fill(this)">Despido de trabajadora embarazada</span>
    <span class="chip" onclick="fill(this)">Prescripción en materia civil</span>
    <span class="chip" onclick="fill(this)">Nulidad de contrato por vicios del consentimiento</span>
    <span class="chip" onclick="fill(this)">Derechos del imputado en proceso penal</span>
    <span class="chip" onclick="fill(this)">Pensión de asistencia familiar por divorcio</span>
  </div>
</div>

<main>
  <div id="resultado">
    <div id="err-box" class="err-box" style="display:none;">
      <span style="flex-shrink:0;font-size:1rem;">⚠</span>
      <span id="err-msg"></span>
    </div>

    <div id="resp-card" class="rcard" style="display:none;">
      <div class="rcard-header">
        <span class="rcard-label">Análisis jurídico</span>
        <span id="badge" class="badge"></span>
      </div>
      <div id="resp-body" class="md"></div>
    </div>

    <div id="src-card" class="rcard" style="display:none;">
      <div class="rcard-header">
        <span class="rcard-label">Resoluciones consultadas</span>
        <span id="src-count" style="font-size:0.77rem;color:var(--muted);"></span>
      </div>
      <div id="src-list" class="fuentes-list"></div>
    </div>
  </div>
</main>

<footer>
  JurisIA &mdash; Búsqueda semántica sobre jurisprudencia boliviana &middot; Proyecto académico
</footer>

<script>
  const ta  = document.getElementById('pregunta');
  const ctr = document.getElementById('contador');
  const btn = document.getElementById('btn');
  const ICON_SEARCH = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>`;

  ta.addEventListener('input', () => {
    const n = ta.value.length;
    ctr.textContent = n > 0 ? `${n} / 500` : 'Ctrl + Enter para buscar';
  });
  ta.addEventListener('keydown', e => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) consultar();
  });

  function fill(el) {
    ta.value = el.textContent.trim();
    ta.dispatchEvent(new Event('input'));
    ta.focus();
  }

  async function consultar() {
    const q = ta.value.trim();
    if (!q) return;

    btn.disabled = true;
    btn.innerHTML = `<span class="spin"></span> Analizando...`;
    document.getElementById('resultado').style.display = 'block';
    hide('err-box'); hide('resp-card'); hide('src-card');

    try {
      const res  = await fetch('/consulta', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pregunta: q }),
      });
      const data = await res.json();

      if (!res.ok)           { showErr(data.error || 'Error inesperado. Intentá de nuevo.'); return; }
      if (!data.es_juridica) { showErr(data.respuesta); return; }

      const labels = { alta: 'Confianza alta', media: 'Confianza media', baja: 'Confianza baja' };
      const badge  = document.getElementById('badge');
      badge.textContent = labels[data.confianza] || data.confianza;
      badge.className   = `badge badge-${data.confianza}`;
      document.getElementById('resp-body').innerHTML = marked.parse(data.respuesta);
      show('resp-card');

      if (data.fuentes?.length) {
        document.getElementById('src-count').textContent = `${data.fuentes.length} resoluciones`;
        document.getElementById('src-list').innerHTML = data.fuentes.map(f => `
          <div class="fuente">
            <div>
              <div class="fuente-nro">${f.nro}</div>
              <div class="fuente-meta">${f.fecha ?? 'Sin fecha'} &middot; ${f.sala} &middot; ${f.materia}</div>
            </div>
            <span class="fuente-rel">${Math.round(f.score * 100)}% relevancia</span>
          </div>`).join('');
        show('src-card');
      }

      if (data.consultas_restantes != null)
        ctr.textContent = `${ta.value.length} / 500  ·  ${data.consultas_restantes} consultas restantes`;

    } catch {
      showErr('Error de conexión. Verificá tu internet e intentá de nuevo.');
    } finally {
      btn.disabled = false;
      btn.innerHTML = `${ICON_SEARCH} Buscar jurisprudencia`;
    }
  }

  function showErr(msg) {
    document.getElementById('err-msg').textContent = msg;
    show('err-box');
  }
  function show(id) { document.getElementById(id).style.display = 'block'; }
  function hide(id) { document.getElementById(id).style.display = 'none'; }
</script>
</body>
</html>
"""
