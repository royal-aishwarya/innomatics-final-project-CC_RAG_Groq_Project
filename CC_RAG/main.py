"""
main.py — CLI chat interface for the RAG Support Assistant (Groq version).

Usage:
    python main.py
    python main.py --tickets
    python main.py --resolve TICKET_ID
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
from rich.console import Console
from rich.panel   import Panel
from rich.table   import Table
from rich.prompt  import Prompt
from rich         import print as rprint

from rag_support_assistant.service import RAGService
from rag_support_assistant.config  import config

console = Console()


def print_response(response) -> None:
    color = {"in_scope": "green", "escalate": "red", "out_of_scope": "yellow"}.get(response.intent, "white")
    title = f"[{color}]Intent: {response.intent.upper()}[/{color}]"
    if response.ticket_id:
        title += f"  |  🎫 Ticket: {response.ticket_id}"
    console.print(Panel(response.answer, title=title, border_style=color))
    console.print(
        f"[dim]  Nodes: {' → '.join(response.node_trace)}  |  "
        f"Score: {response.top_score:.3f}  |  "
        f"Model: {config.LLM_MODEL}[/dim]\n"
    )


def show_tickets(service: RAGService) -> None:
    tickets = service.get_pending_tickets()
    if not tickets:
        console.print("[green]✅ No pending tickets.[/green]")
        return
    table = Table(title="📋 Pending HITL Tickets", show_lines=True)
    table.add_column("Ticket ID", style="cyan", no_wrap=True)
    table.add_column("Query", style="white")
    table.add_column("Reason", style="yellow")
    table.add_column("Created", style="dim")
    for t in tickets:
        table.add_row(t.ticket_id, t.query[:80], t.reason, t.created_at[:19])
    console.print(table)


def resolve_ticket(service: RAGService, ticket_id: str) -> None:
    ticket = service._hitl_store.get_ticket(ticket_id)
    if not ticket:
        console.print(f"[red]Ticket {ticket_id} not found.[/red]")
        return
    console.print(Panel(ticket.query, title=f"Ticket {ticket_id} — Customer Query"))
    human_response = Prompt.ask("[bold yellow]Enter your response[/bold yellow]")
    service.resolve_ticket(ticket_id, human_response)
    console.print(f"[green]✅ Ticket {ticket_id} resolved.[/green]")


def chat_loop(service: RAGService) -> None:
    console.print(Panel(
        f"🛒 [bold cyan]E-commerce Customer Support Assistant[/bold cyan]\n"
        f"⚡ Powered by [bold green]Groq[/bold green] + [bold yellow]{config.LLM_MODEL}[/bold yellow]\n\n"
        f"Commands: [bold]/tickets[/bold] | [bold]/resolve TICKET_ID[/bold] | [bold]/quit[/bold]",
        border_style="cyan",
    ))

    while True:
        try:
            query = Prompt.ask("\n[bold green]You[/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not query:
            continue
        if query.lower() in ("/quit", "/exit", "quit", "exit"):
            console.print("[dim]Goodbye![/dim]")
            break
        if query.lower() == "/tickets":
            show_tickets(service)
            continue
        if query.lower().startswith("/resolve "):
            tid = query.split(maxsplit=1)[1].strip().upper()
            resolve_ticket(service, tid)
            continue

        with console.status("[bold cyan]⚡ Groq is thinking...[/bold cyan]"):
            response = service.ask(query)
        print_response(response)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Customer Support CLI (Groq)")
    parser.add_argument("--tickets", action="store_true", help="Show pending HITL tickets.")
    parser.add_argument("--resolve", type=str, metavar="ID", help="Resolve a ticket by ID.")
    args = parser.parse_args()

    console.print("[dim]Loading RAG service...[/dim]")
    try:
        service = RAGService()
    except ValueError as e:
        console.print(f"[red]❌ Error: {e}[/red]")
        console.print("[yellow]Get your FREE Groq API key at: https://console.groq.com[/yellow]")
        return

    if args.tickets:
        show_tickets(service)
    elif args.resolve:
        resolve_ticket(service, args.resolve.upper())
    else:
        chat_loop(service)


if __name__ == "__main__":
    main()
