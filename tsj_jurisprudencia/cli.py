"""CLI para pruebas por consola."""
import asyncio
import logging
import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from .asistente import AsistenteJuridico
from .client import GenesisClient
from .models import init_db, SessionLocal, Resolucion, Chunk
from sqlalchemy import select, func, delete

app = typer.Typer(help="CLI del asistente jurídico TSJ Bolivia")
console = Console()


@app.command("init")
def init_command():
    """Inicializa la base de datos (crea extensión pgvector + tablas)."""
    console.print("[cyan]Inicializando base de datos...[/cyan]")
    init_db()


@app.command("stats")
def stats_command():
    """Muestra estadísticas de la BD local."""
    with SessionLocal() as session:
        total = session.scalar(select(func.count(Resolucion.id))) or 0
        por_sala = session.execute(
            select(Resolucion.sala, func.count(Resolucion.id))
            .group_by(Resolucion.sala)
            .order_by(func.count(Resolucion.id).desc())
        ).all()

    console.print(f"\n[bold]📊 Resoluciones indexadas:[/bold] {total:,}\n")
    if por_sala:
        table = Table(title="Por sala")
        table.add_column("Sala")
        table.add_column("Cantidad", justify="right")
        for sala, cant in por_sala:
            table.add_row(sala or "(sin sala)", str(cant))
        console.print(table)


@app.command("limpiar")
def limpiar_command(
    confirmar: bool = typer.Option(False, "--confirmar", help="Confirma que querés borrar todo"),
):
    """Borra todos los chunks y resoluciones indexadas.

    Necesario al cambiar de proveedor de embeddings (los vectores son incompatibles).
    Después podés re-indexar con 'tsj consulta' (indexa automáticamente desde GÉNESIS).
    """
    if not confirmar:
        console.print("[yellow]⚠️  Esto borrará TODOS los datos indexados.[/yellow]")
        console.print("Ejecutá con [bold]--confirmar[/bold] para proceder.")
        return

    with SessionLocal() as session:
        chunks_borrados = session.execute(delete(Chunk)).rowcount
        resoluciones_borradas = session.execute(delete(Resolucion)).rowcount
        session.commit()

    console.print(f"✅ Borrados: {chunks_borrados:,} chunks, {resoluciones_borradas:,} resoluciones.")
    console.print("Re-indexá con [bold]tsj consulta 'tu pregunta'[/bold] (busca en GÉNESIS automáticamente).")


@app.command("buscar")
def buscar_command(
    termino: str = typer.Argument(..., help="Término a buscar"),
    limit: int = typer.Option(10, help="Resultados a mostrar"),
):
    """Búsqueda RAW en GÉNESIS (sin LLM, sin BD)."""

    async def _run():
        async with GenesisClient() as g:
            resultado = await g.buscar(termino, limit=limit)

        console.print(f"\n[bold]🔎 Total en GÉNESIS:[/bold] {resultado.meta.count:,}\n")
        table = Table(title=f"Resultados para: {termino}")
        table.add_column("ID")
        table.add_column("Nº")
        table.add_column("Fecha")
        table.add_column("Sala")
        table.add_column("Forma")
        for r in resultado.resultados:
            table.add_row(r.id, r.nro_resolucion, r.fecha_emision, r.sala, r.formas_resoluciones)
        console.print(table)

    asyncio.run(_run())


@app.command("indexar")
def indexar_command(
    genesis_id: str = typer.Argument(..., help="ID de la resolución en GÉNESIS"),
):
    """Indexa una resolución específica de GÉNESIS en la BD local."""
    from .indexer import Indexer

    async def _run():
        indexer = Indexer()
        try:
            with SessionLocal() as session:
                with Progress(SpinnerColumn(), TextColumn("[cyan]{task.description}")) as p:
                    t = p.add_task(f"Indexando {genesis_id}...", total=None)
                    r = await indexer.indexar_resolucion(genesis_id, session)
                    p.update(t, completed=True)

            if r:
                console.print(f"✅ [green]Indexada:[/green] {r.nro_resolucion}")
                console.print(f"   Chunks: {len(r.chunks)}")
            else:
                console.print("[yellow]⚠️  No se pudo indexar[/yellow]")
        finally:
            await indexer.close()

    asyncio.run(_run())


@app.command("consulta")
def consulta_command(
    pregunta: str = typer.Argument(..., help="Pregunta en lenguaje natural"),
    forzar_genesis: bool = typer.Option(False, "--forzar-genesis", help="Saltear cache local"),
    json_out: bool = typer.Option(False, "--json", help="Salida JSON"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Mostrar logs de cada fase"),
):
    """Consulta principal: pregunta → respuesta con jurisprudencia citada."""
    if verbose:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(message)s",
            datefmt="%H:%M:%S",
        )

    async def _run():
        async with AsistenteJuridico() as a:
            with Progress(SpinnerColumn(), TextColumn("[cyan]{task.description}")) as p:
                t = p.add_task("Analizando consulta...", total=None)
                resultado = await a.consultar(pregunta, forzar_genesis=forzar_genesis)
                p.update(t, completed=True)

        if json_out:
            import json
            print(json.dumps({
                "pregunta": resultado.pregunta,
                "respuesta": resultado.respuesta.texto,
                "confianza": resultado.respuesta.confianza,
                "resoluciones_citadas": resultado.respuesta.resoluciones_citadas,
                "filtros": resultado.filtros_extraidos.model_dump(),
                "fuentes": [
                    {
                        "nro": r.resolucion.nro_resolucion,
                        "fecha": r.resolucion.fecha_emision.isoformat() if r.resolucion.fecha_emision else None,
                        "sala": r.resolucion.sala,
                        "score": round(r.score, 3),
                    }
                    for r in resultado.fuentes
                ],
            }, ensure_ascii=False, indent=2))
            return

        # Salida bonita
        console.print()
        console.print(Panel(
            f"[bold]Pregunta:[/bold] {resultado.pregunta}\n\n"
            f"[bold]Queries jurídicas generadas:[/bold] {', '.join(resultado.filtros_extraidos.queries)}\n"
            f"[bold]Materia detectada:[/bold] {resultado.filtros_extraidos.materia or '-'}\n"
            f"[bold]Confianza:[/bold] {resultado.respuesta.confianza}",
            title="🔍 Análisis", border_style="cyan"
        ))

        console.print()
        console.print(Panel(Markdown(resultado.respuesta.texto), title="⚖️  Respuesta", border_style="green"))

        if resultado.fuentes:
            table = Table(title="📚 Fuentes utilizadas")
            table.add_column("Nº Resolución")
            table.add_column("Fecha")
            table.add_column("Sala")
            table.add_column("Score", justify="right")
            for r in resultado.fuentes[:15]:
                table.add_row(
                    r.resolucion.nro_resolucion,
                    r.resolucion.fecha_emision.isoformat() if r.resolucion.fecha_emision else "-",
                    r.resolucion.sala or "-",
                    f"{r.score:.3f}",
                )
            console.print(table)

    asyncio.run(_run())


@app.command("serve")
def serve_command(
    host: str = typer.Option("0.0.0.0", help="Host donde escuchar"),
    port: int = typer.Option(8000, help="Puerto"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload al cambiar código"),
):
    """Inicia el servidor web para el beta con estudiantes."""
    import uvicorn
    console.print(f"[cyan]🌐 Servidor iniciando en http://{host}:{port}[/cyan]")
    console.print("[yellow]Rate limit: 5 consultas por IP cada 10 minutos[/yellow]")
    uvicorn.run(
        "tsj_jurisprudencia.web:app",
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    app()
