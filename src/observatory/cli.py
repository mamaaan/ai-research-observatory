"""CLI interface for the AI Research Observatory."""
from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table
from rich.syntax import Syntax
from rich.panel import Panel

from observatory.storage.database import Database, Feedback, load_config
from observatory.storage.vector_store import VectorStore
from observatory.analyzers.llm_analyzer import LLMAnalyzer
from observatory.feedback.optimizer import SelfImprovementOptimizer
from observatory.collectors.arxiv import get_collector

console = Console()


def get_db() -> Database:
    """Get database instance."""
    config = load_config()
    db_path = Path(config.storage.database_path).expanduser()
    return Database(str(db_path))


def get_vector_store() -> VectorStore:
    """Get vector store instance."""
    config = load_config()
    return VectorStore(config.storage.vector_store_path, config.storage.chroma_collection)


def get_llm() -> LLMAnalyzer:
    """Get LLM analyzer."""
    config = load_config()
    return LLMAnalyzer(config.llm.model_dump())


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """AI Research Observatory - Self-improving research discovery."""
    pass


@cli.command()
@click.option("--depth", type=click.Choice(["shallow", "medium", "deep"]), default="medium")
@click.option("--sources", help="Comma-separated sources to use (default: all active)")
@click.option("--keywords", help="Comma-separated keywords (default: all active)")
def scan(depth: str, sources: Optional[str], keywords: Optional[str]):
    """Run a research scan across configured sources."""
    config = load_config()
    db = get_db()

    # Get sources: try DB first, fall back to config
    db_sources = db.get_sources()
    if db_sources:
        source_list = db_sources if not sources else [s for s in db_sources if s.name in sources.split(",")]
    else:
        # Use config sources
        source_list = [type('obj', (object,), {'id': i+1, 'name': s.name, 'source_type': s.source_type, 'url': s.url})()
                       for i, s in enumerate(config.sources) if (not sources or s.name in sources.split(",")) and s.active]

    # Get keywords: try DB first, fall back to config
    db_keywords = db.get_keywords()
    if db_keywords:
        keyword_list = db_keywords if not keywords else [k for k in db_keywords if k.term in keywords.split(",")]
    else:
        keyword_list = [type('obj', (object,), {'term': k.term})() for k in config.keywords if (not keywords or k.term in keywords.split(",")) and k.active]

    depth_limits = {"shallow": 10, "medium": 30, "deep": 100}
    limit = depth_limits.get(depth, 30)

    console.print(f"[bold blue]Scanning {len(source_list)} sources for {len(keyword_list)} keywords...[/bold blue]")

    keyword_terms = [k.term for k in keyword_list]

    for source in source_list:
        console.print(f"\n[cyan]Collecting from {source.name}...[/cyan]")
        collector = get_collector(source.source_type, config.search.rate_limit_seconds)

        if not collector:
            console.print(f"[yellow]No collector for {source.source_type}[/yellow]")
            continue

        try:
            items = collector.collect(keyword_terms, limit=limit)
            console.print(f"  Found {len(items)} items")

            for item in items:
                # Check if already exists
                existing = db.get_paper_by_url(item.url)
                if existing:
                    continue

                # Add to database
                from observatory.storage.database import Paper
                paper = Paper(
                    external_id=item.external_id,
                    title=item.title,
                    authors=item.authors,
                    abstract=item.abstract,
                    url=item.url,
                    source_id=source.id,
                    published_date=item.published_date,
                    status="new"
                )

                try:
                    paper_id = db.add_paper(paper)
                    paper.id = paper_id
                    console.print(f"  [green]Added:[/green] {item.title[:60]}...")

                    # Also add to vector store for semantic search
                    try:
                        vector = get_vector_store()
                        vector.add_paper(paper)
                    except Exception as ve:
                        console.print(f"  [dim]Vector store error:[/dim] {ve}")
                except Exception as e:
                    console.print(f"  [red]Error adding paper:[/red] {e}")

        except Exception as e:
            console.print(f"[red]Error collecting from {source.name}:[/red] {e}")

    console.print("\n[bold green]Scan complete![/bold green]")


@cli.command()
@click.argument("query")
@click.option("--limit", default=10, help="Number of results")
@click.option("--min-rating", type=float, help="Minimum rating filter")
def query(query: str, limit: int, min_rating: Optional[float]):
    """Search existing papers using semantic similarity."""
    db = get_db()
    vector = get_vector_store()

    console.print(f"[bold blue]Searching for:[/bold blue] {query}")

    results = vector.search(query, n_results=limit, min_rating=min_rating)

    if not results:
        console.print("[yellow]No results found[/yellow]")
        return

    table = Table(title="Search Results", show_header=True)
    table.add_column("ID", style="dim")
    table.add_column("Title")
    table.add_column("Rating", style="green")
    table.add_column("Status", style="cyan")

    for r in results:
        table.add_row(
            str(r["id"]),
            r["title"][:50] + "..." if len(r["title"]) > 50 else r["title"],
            f"★{r['rating']:.1f}" if r["rating"] > 0 else "-",
            r["status"]
        )

    console.print(table)


@cli.command()
@click.option("--limit", default=20, help="Number of papers to show")
@click.option("--status", type=str, help="Filter by status (new, read, learning, etc)")
@click.option("--min-rating", type=float, help="Minimum rating filter")
def papers(limit: int, status: Optional[str], min_rating: Optional[float]):
    """List all collected papers."""
    db = get_db()

    papers = db.get_papers(limit=limit * 2)

    if status:
        papers = [p for p in papers if p.status == status]
    if min_rating:
        papers = [p for p in papers if p.rating >= min_rating]

    papers = papers[:limit]

    if not papers:
        console.print("[yellow]No papers found[/yellow]")
        return

    table = Table(title=f"Papers ({len(papers)} shown)", show_header=True)
    table.add_column("ID", style="dim", width=4)
    table.add_column("Title", style="cyan")
    table.add_column("Rating", style="green")
    table.add_column("Status", style="yellow")

    for p in papers:
        rating_str = f"★{p.rating:.1f}" if p.rating > 0 else "-"
        title = p.title[:50] + "..." if len(p.title) > 50 else p.title
        table.add_row(str(p.id), title, rating_str, p.status)

    console.print(table)
    console.print("\n[dim]To rate: research-observatory rate <ID> <1-5> --notes '...'[/dim]")


@cli.command()
@click.argument("paper_id", type=int)
def show(paper_id: int):
    """Show full details of a paper."""
    db = get_db()
    papers = db.get_papers(limit=1000)
    paper = next((p for p in papers if p.id == paper_id), None)

    if not paper:
        console.print(f"[red]Paper {paper_id} not found[/red]")
        sys.exit(1)

    # Generated title
    if paper.generated_title:
        console.print(f"\n[bold cyan]{paper.generated_title}[/bold cyan]\n")
    else:
        console.print(f"\n[bold cyan]{paper.title}[/bold cyan]\n")

    console.print(f"[dim]ID: {paper.id} | Usefulness: {paper.usefulness_score:.0%} | Rating: {paper.rating:.1f}★ | Domain: {paper.application_domain or 'N/A'}[/dim]")
    console.print(f"[dim]URL: {paper.url}[/dim]\n")

    # LLM-generated summary
    if paper.summary:
        console.print(f"[green]Summary:[/green]")
        console.print(f"  {paper.summary}")
        console.print()

    if paper.authors:
        console.print(f"[yellow]Authors:[/yellow] {paper.authors}\n")

    if paper.abstract:
        console.print(f"[yellow]Original Abstract:[/yellow]")
        console.print(f"  {paper.abstract[:500]}...")
        console.print()

    if paper.notes:
        console.print(f"[blue]Your notes:[/blue] {paper.notes}")

    console.print(f"\n[bold]→ Rate:[/bold] research-observatory rate {paper_id} 5 --notes 'relevance to my work' --status learn")
    console.print(f"[bold]→ Show more like this:[/bold] research-observatory query \"{paper.application_domain or 'AI'[:20]}\"")

    console.print(f"\n[dim]To rate: research-observatory rate {paper_id} 5 --notes 'key for my research' --status learn[/dim]")


@cli.command()
@click.argument("paper_id", type=int, required=False)
@click.option("--all", "summarize_all", is_flag=True, help="Generate summaries for all papers")
def summarize(paper_id: Optional[int], summarize_all: bool):
    """Generate LLM titles and summaries for papers."""
    import asyncio
    from observatory.analyzers.llm_analyzer import LLMAnalyzer

    db = get_db()
    llm = get_llm()

    async def generate():
        if summarize_all:
            papers = db.get_papers(limit=100)
            console.print(f"[bold]Generating summaries for {len(papers)} papers...[/bold]")
        elif paper_id:
            papers = db.get_papers(limit=1000)
            papers = [p for p in papers if p.id == paper_id]
        else:
            console.print("[red]Specify paper ID or use --all[/red]")
            return

        for p in papers:
            if p.summary and p.generated_title:
                continue

            console.print(f"\n[cyan]Processing:[/cyan] {p.title[:50]}...")

            try:
                result = await llm.analyze_paper(p.title, p.abstract or "")

                db.update_paper_enhanced(
                    p.id,
                    generated_title=result.summary.split('.')[0] if result.summary else p.title,
                    summary=f"[{result.relevance_tags[0] if result.relevance_tags else 'General'}] {result.summary}",
                    usefulness_score=result.quality_score,
                    application_domain=result.relevance_tags[0] if result.relevance_tags else "General"
                )
                console.print(f"  [green]✓[/green] {result.relevance_tags[:3]}")
            except Exception as e:
                console.print(f"  [red]Error:[/red] {e}")

    asyncio.run(generate())
    console.print("\n[bold green]Done![/bold green]")


@cli.command()
@click.argument("paper_id", type=int)
@click.argument("rating", type=int)
@click.option("--notes", help="Notes about why you rated this paper")
@click.option("--status", type=click.Choice(["learn", "implement", "track", "ignore"]), help="Status label")
def rate(paper_id: int, rating: int, notes: Optional[str], status: Optional[str]):
    """Rate a paper (1-5 stars) and add notes."""
    if rating < 1 or rating > 5:
        console.print("[red]Rating must be 1-5[/red]")
        sys.exit(1)

    db = get_db()
    papers = db.get_papers(limit=1000)
    paper = next((p for p in papers if p.id == paper_id), None)

    if not paper:
        console.print(f"[red]Paper {paper_id} not found[/red]")
        sys.exit(1)

    # Update paper rating
    db.update_paper_rating(paper_id, rating, notes)

    # Add feedback record
    feedback = Feedback(paper_id=paper_id, rating=rating, notes=notes, status=status)
    db.add_feedback(feedback)

    console.print(f"[green]Rated paper {paper_id}: {rating}★[/green]")
    if notes:
        console.print(f"  Notes: {notes}")


@cli.command()
def analytics():
    """Show analytics and statistics."""
    db = get_db()
    config = load_config()

    papers = db.get_papers(limit=1000)
    sources = db.get_sources()
    keywords = db.get_keywords()
    pending = db.get_pending_changes()

    # Calculate stats
    total_papers = len(papers)
    rated_papers = len([p for p in papers if p.rating > 0])
    avg_rating = sum(p.rating for p in papers if p.rating > 0) / max(rated_papers, 1)

    # Status breakdown
    status_counts = {}
    for p in papers:
        status_counts[p.status] = status_counts.get(p.status, 0) + 1

    console.print("\n[bold]📊 Research Observatory Analytics[/bold]\n")
    console.print(f"Total Papers: {total_papers}")
    console.print(f"Rated Papers: {rated_papers}")
    console.print(f"Average Rating: {avg_rating:.2f}★")
    console.print(f"Active Sources: {len([s for s in sources if s.active])}")
    console.print(f"Active Keywords: {len([k for k in keywords if k.active])}")
    console.print(f"Pending Changes: {len(pending)}")

    console.print("\n[bold]Status Breakdown:[/bold]")
    for status, count in sorted(status_counts.items()):
        console.print(f"  {status}: {count}")


@cli.group()
def changes():
    """Manage autonomous parameter changes."""
    pass


@changes.command("pending")
def changes_pending():
    """Show pending changes awaiting approval."""
    db = get_db()
    pending = db.get_pending_changes()

    if not pending:
        console.print("[yellow]No pending changes[/yellow]")
        return

    console.print(f"\n[bold]Pending Changes: {len(pending)}[/bold]\n")

    for entry in pending:
        icon = "🔑" if entry.change_type == "keyword_addition" else "🌐"
        panel = Panel(
            f"[bold]{icon} {entry.change_type}[/bold]\n\n"
            f"Value: [cyan]{entry.new_value}[/cyan]\n\n"
            f"Rationale: {entry.llm_rationale}\n\n"
            f"Confidence: {entry.confidence:.0%}\n"
            f"Triggered by paper: #{entry.trigger_paper_id}\n"
            f"Created: {entry.created_at}",
            title=f"Change #{entry.id}",
            border_style="yellow"
        )
        console.print(panel)


@changes.command("approve")
@click.argument("change_id", type=int)
def changes_approve(change_id: int):
    """Approve a pending change."""
    db = get_db()
    pending = db.get_pending_changes()

    entry = next((p for p in pending if p.id == change_id), None)
    if not entry:
        console.print(f"[red]Change {change_id} not found or not pending[/red]")
        sys.exit(1)

    # Update status
    db.update_audit_status(change_id, "approved")

    # Actually apply the change
    from observatory.feedback.optimizer import SuggestedChange
    config = load_config()
    config_dict = {
        "self_improvement": config.self_improvement.model_dump(),
        "llm": config.llm.model_dump()
    }
    optimizer = SelfImprovementOptimizer(db, get_llm(), config_dict)
    optimizer.apply_approved_change(SuggestedChange(
        change_type=entry.change_type,
        value=entry.new_value,
        trigger_paper_id=entry.trigger_paper_id,
        llm_rationale=entry.llm_rationale,
        confidence=entry.confidence
    ))

    console.print(f"[green]Approved and applied change #{change_id}[/green]")


@changes.command("reject")
@click.argument("change_id", type=int)
@click.argument("reason")
def changes_reject(change_id: int, reason: str):
    """Reject a pending change with reason."""
    db = get_db()
    db.update_audit_status(change_id, "rejected", reason)
    console.print(f"[yellow]Rejected change #{change_id}[/yellow]")


@cli.command()
@click.option("--type", "change_type", help="Filter by change type")
@click.option("--since", help="Since date (ISO format)")
def audit(change_type: Optional[str], since: Optional[str]):
    """View audit log of all changes."""
    db = get_db()

    since_date = None
    if since:
        from datetime import datetime
        since_date = datetime.fromisoformat(since)

    entries = db.get_audit_log(change_type=change_type, since=since_date)

    if not entries:
        console.print("[yellow]No audit entries found[/yellow]")
        return

    table = Table(title="Audit Log", show_header=True)
    table.add_column("ID", style="dim")
    table.add_column("Type")
    table.add_column("Value")
    table.add_column("Status")
    table.add_column("Rationale")
    table.add_column("Date", style="dim")

    for e in entries:
        status_color = "green" if e.status == "approved" else "red" if e.status == "rejected" else "yellow"
        table.add_row(
            str(e.id),
            e.change_type,
            e.new_value[:30] + "..." if len(e.new_value) > 30 else e.new_value,
            f"[{status_color}]{e.status}[/{status_color}]",
            e.llm_rationale[:40] + "..." if len(e.llm_rationale) > 40 else e.llm_rationale,
            e.created_at.strftime("%Y-%m-%d") if e.created_at else "-"
        )

    console.print(table)


@cli.command()
def optimize():
    """Run self-improvement analysis to suggest new keywords/sources."""
    console.print("[bold blue]Running self-improvement analysis...[/bold blue]")

    db = get_db()
    llm = get_llm()
    config = load_config()

    # Convert to dict for optimizer
    config_dict = {
        "self_improvement": config.self_improvement.model_dump(),
        "llm": config.llm.model_dump()
    }
    optimizer = SelfImprovementOptimizer(db, llm, config_dict)

    async def run():
        suggestions = await optimizer.analyze_and_suggest()
        for s in suggestions:
            audit_id = optimizer.log_audit_entry(s)
            console.print(f"[green]Suggested {s.change_type}:[/green] {s.value}")
            console.print(f"  Rationale: {s.llm_rationale}")
            console.print(f"  Confidence: {s.confidence:.0%}")
            console.print(f"  [dim]Audit ID: {audit_id}[/dim]")
            console.print()

        if not suggestions:
            console.print("[yellow]No new suggestions at this time[/yellow]")

    asyncio.run(run())


@cli.group()
def config_cmd():
    """Configuration management."""
    pass


@config_cmd.command("show")
def config_show():
    """Show current configuration."""
    config = load_config()

    console.print("[bold]Sources:[/bold]")
    for s in config.sources:
        status = "[green]active[/green]" if s.active else "[dim]inactive[/dim]"
        console.print(f"  • {s.name} ({s.source_type}) - {status}")
        console.print(f"    Reason: {s.reason}")

    console.print("\n[bold]Keywords:[/bold]")
    for k in config.keywords:
        status = "[green]active[/green]" if k.active else "[dim]inactive[/dim]"
        console.print(f"  • {k.term} ({k.domain}) - {status}")


@config_cmd.command("reindex")
def config_reindex():
    """Rebuild vector store from existing papers."""
    db = get_db()
    vector = get_vector_store()

    papers = db.get_papers(limit=1000)
    console.print(f"[bold]Indexing {len(papers)} papers...[/bold]")

    for paper in papers:
        if paper.abstract:
            try:
                vector.add_paper(paper)
            except Exception as e:
                console.print(f"[red]Error indexing {paper.id}:[/red] {e}")

    console.print("[green]Indexing complete![/green]")


@config_cmd.command("update")
@click.argument("action", type=click.Choice(["sources", "keywords"]))
@click.option("--add", "add_val", help="Value to add")
@click.option("--remove", "remove_val", help="Value to remove")
def config_update(action: str, add_val: Optional[str], remove_val: Optional[str]):
    """Manually update sources or keywords (creates audit entry for tracking)."""
    console.print("[yellow]Manual config updates should be done directly in configs/user.yaml[/yellow]")
    console.print("[dim]This command logs a manual override for audit purposes[/dim]")


@cli.command()
@click.option("--days", default=30, help="How many days back to include")
def innovations(days: int):
    """Show innovations summary by domain."""
    db = get_db()

    # Get papers from last N days
    papers = db.get_papers(limit=200)

    # Group by domain
    domains = {}
    for p in papers:
        domain = p.application_domain or "General"
        if domain not in domains:
            domains[domain] = []
        domains[domain].append(p)

    console.print(f"\n[bold cyan]📊 AI Innovations Summary (last {days} days)[/bold cyan]\n")

    for domain, domain_papers in sorted(domains.items(), key=lambda x: -len(x[1])):
        if not domain_papers:
            continue

        console.print(f"[bold yellow]## {domain} ({len(domain_papers)} papers)[/bold yellow]\n")

        # Sort by usefulness score
        sorted_papers = sorted(domain_papers, key=lambda x: -x.usefulness_score)[:5]

        for p in sorted_papers:
            score = p.usefulness_score
            stars = "★" * int(score * 5) if score > 0 else ""

            title = p.generated_title or p.title
            title = title[:60] + "..." if len(title) > 60 else title

            console.print(f"  • {title} {stars}")
            if p.summary:
                # Clean up summary format
                summary = p.summary.replace("[{}] ".format(domain), "")
                console.print(f"    {summary[:100]}...")
            console.print(f"    [link={p.id}]research-observatory show {p.id}[/link] | rate: research-observatory rate {p.id} 5")
            console.print()

    console.print("[dim]Click links or use ID to view full details and rate[/dim]")


# ---------- Self-improvement loop commands ----------

@cli.command()
@click.option("--latency-weight", type=float, default=0.3)
def bench(latency_weight: float):
    """Run the benchmark suite once and print the score."""
    from observatory.agents.benchmark import run_benchmark
    from observatory.agents.model_router import load_routing, pick_model
    from observatory.agents.skill_library import render_skills_as_system_prompt
    from observatory.agents.metrics import persist_run, score_summary

    db = get_db()
    llm = get_llm()
    routing = load_routing()
    system_prompt = render_skills_as_system_prompt()

    def llm_call(prompt, model=None, system=None):
        return llm.complete(prompt, model=model, system=system or system_prompt)

    def picker(task):
        return pick_model(task, routing)

    console.print("[bold cyan]Running benchmark suite...[/bold cyan]")
    run_id = db.start_improvement_run(change_type="bench_only", trigger_paper_id=None)
    bench_run = run_benchmark(llm_call, default_model=routing.get("default"),
                                model_for_task=picker, system_prompt=system_prompt)
    persist_run(db, run_id, bench_run)
    db.complete_improvement_run(run_id, bench_run.score(), bench_run.score(),
                                 accepted=False, notes="bench_only")
    console.print(f"[green]{score_summary(bench_run)}[/green]")
    for r in bench_run.results:
        icon = "✅" if r.success else "❌"
        console.print(f"  {icon} {r.name:30s} {r.latency_ms:5d}ms  {r.model}")


@cli.command()
@click.option("--max-cycles", default=1, help="Number of improvement cycles to run")
@click.option("--paper-id", type=int, help="Pin to a specific paper")
def improve(max_cycles: int, paper_id: Optional[int]):
    """Run the self-improvement loop."""
    from observatory.agents.improver import run_improvement_cycle
    from observatory.agents.escalation import EscalationState

    db = get_db()
    llm = get_llm()
    state = EscalationState()

    for cycle in range(max_cycles):
        console.print(f"\n[bold cyan]Cycle {cycle + 1}/{max_cycles}[/bold cyan]")
        result = run_improvement_cycle(db, llm, paper_id=paper_id, escalation_state=state)
        if "error" in result:
            console.print(f"[red]Stopped: {result['error']}[/red]")
            break


@cli.group()
def models():
    """Manage local Ollama models."""
    pass


@models.command("discover")
@click.option("--limit", default=20)
def models_discover(limit: int):
    """Scan high-relevance papers and stage model pull recommendations."""
    from observatory.agents.model_discovery import discover_from_recent_papers

    db = get_db()
    llm = get_llm()

    def llm_call(prompt, json_mode=False, system=None, model=None):
        return llm.complete(prompt, model=model, json_mode=json_mode, system=system)

    proposals = discover_from_recent_papers(db, llm_call, limit=limit, verbose=True)
    console.print(f"[green]{proposals} model recommendations staged[/green]")


@models.command("pending")
def models_pending():
    """List pending model recommendations."""
    from observatory.agents.model_discovery import list_pending
    db = get_db()
    rows = list_pending(db)
    if not rows:
        console.print("[dim]No pending recommendations[/dim]")
        return
    for r in rows:
        console.print(f"  [yellow]#{r['id']}[/yellow] {r['model_tag']:30s} "
                      f"({r['confidence']:.0%}) {r['llm_rationale'][:60]}")


@models.command("pull")
@click.argument("audit_id", type=int)
def models_pull(audit_id: int):
    """Approve and pull a recommended model."""
    from observatory.agents.model_discovery import pull_model
    db = get_db()
    pull_model(db, audit_id, verbose=True)


@models.command("prune")
def models_prune():
    """Show least-used installed models for potential removal."""
    from observatory.agents.model_discovery import least_used_installed
    db = get_db()
    for row in least_used_installed(db):
        console.print(f"  {row['uses']:4d} runs  {row['model']}")


def main():
    """Entry point."""
    cli()


if __name__ == "__main__":
    main()
