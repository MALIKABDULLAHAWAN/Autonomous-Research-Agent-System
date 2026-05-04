"""Command-line interface for the autonomous research agent."""

import asyncio
import os
import sys
from pathlib import Path
from typing import Optional
import click
import structlog
from dotenv import load_dotenv

from .agent.research_agent import ResearchAgent
from .models.data_models import ResearchScope, OutputFormat
from .tools.file_operations import FileOperations

# Load environment variables
load_dotenv()

# Configure logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)


@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--log-level', default='INFO', help='Set log level (DEBUG, INFO, WARNING, ERROR)')
def cli(verbose: bool, log_level: str):
    """Autonomous Research Agent - AI-powered research assistant."""
    if verbose:
        log_level = 'DEBUG'
    
    # Set log level
    import logging
    logging.basicConfig(level=getattr(logging, log_level.upper()))


@cli.command()
@click.argument('query')
@click.option('--scope', '-s', 
              type=click.Choice(['narrow', 'medium', 'comprehensive']), 
              default='medium',
              help='Research scope')
@click.option('--max-sources', '-m', default=10, help='Maximum number of sources')
@click.option('--output-format', '-f',
              type=click.Choice(['markdown', 'json', 'html']),
              default='markdown',
              help='Output format')
@click.option('--save', '-o', help='Save results to file (optional filename)')
@click.option('--interactive', '-i', is_flag=True, help='Interactive mode')
def research(
    query: str,
    scope: str,
    max_sources: int,
    output_format: str,
    save: Optional[str],
    interactive: bool
):
    """Conduct research on a given query."""
    asyncio.run(_research_async(query, scope, max_sources, output_format, save, interactive))


async def _research_async(
    query: str,
    scope: str,
    max_sources: int,
    output_format: str,
    save: Optional[str],
    interactive: bool
):
    """Async research function."""
    try:
        click.echo(f"🔍 Starting research on: {query}")
        click.echo(f"📊 Scope: {scope}, Max sources: {max_sources}")
        
        # Check API keys
        missing_keys = _check_api_keys()
        if missing_keys:
            click.echo(f"⚠️  Warning: Missing API keys: {', '.join(missing_keys)}")
            click.echo("Some features may not work properly.")
        
        # Initialize agent
        agent = ResearchAgent()
        
        # Show system status if interactive
        if interactive:
            status = agent.get_system_status()
            click.echo("\n📋 System Status:")
            click.echo(f"  LLM: {'✅' if status['llm_manager']['primary_available'] else '❌'} Primary available")
            click.echo(f"  Search APIs: {len(status['web_search']['available_apis'])}/{status['web_search']['total_apis']} available")
            click.echo(f"  Knowledge Base: {status['rag_system']['database'].get('total_documents', 0)} documents")
            
            if not click.confirm("\nProceed with research?"):
                return
        
        # Convert string enums
        scope_enum = ResearchScope(scope)
        format_enum = OutputFormat(output_format)
        
        # Conduct research
        with click.progressbar(length=100, label='Researching') as bar:
            # This is a simplified progress bar - in a real implementation,
            # you'd want to integrate with the agent's progress reporting
            summary = await agent.research(
                query=query,
                scope=scope_enum,
                max_sources=max_sources,
                output_format=format_enum
            )
            bar.update(100)
        
        # Display results
        click.echo("\n" + "="*60)
        click.echo("📄 RESEARCH SUMMARY")
        click.echo("="*60)
        
        click.echo(f"\n📝 Executive Summary:")
        click.echo(summary.executive_summary)
        
        click.echo(f"\n🔍 Key Findings ({len(summary.key_findings)}):")
        for i, finding in enumerate(summary.key_findings, 1):
            click.echo(f"  {i}. {finding.title}")
            click.echo(f"     Confidence: {finding.confidence_score:.2f}")
        
        click.echo(f"\n📚 Sources Found: {len(summary.citations)}")

        click.echo(f"⏱️  Processing Time: {summary.generation_metadata.processing_time_seconds:.1f}s")
        
        # Save results if requested
        if save is not None:
            file_ops = FileOperations()
            saved_path = await file_ops.save_research_summary(
                summary, 
                filename=save if save else None,
                format=format_enum
            )
            click.echo(f"\n💾 Results saved to: {saved_path}")
        
        # Show usage summary
        usage = agent.get_usage_summary()
        click.echo(f"\n📊 Session Usage:")
        click.echo(f"  API Calls: {usage['llm_usage']['total_calls']}")
        
        # Cleanup
        await agent.cleanup()
        
    except Exception as e:
        logger.error("Research failed", error=str(e))
        click.echo(f"❌ Research failed: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
def status():
    """Show system status and configuration."""
    asyncio.run(_status_async())


async def _status_async():
    """Async status function."""
    try:
        click.echo("🔧 System Status")
        click.echo("="*40)
        
        # Check API keys
        api_keys = _check_api_keys()
        click.echo(f"\n🔑 API Keys:")
        
        keys_to_check = [
            ("GROQ_API_KEY", "Groq API"),
            ("OPENAI_API_KEY", "OpenAI API"),
            ("GOOGLE_SEARCH_API_KEY", "Google Search"),
            ("BING_SEARCH_API_KEY", "Bing Search"),
            ("SERP_API_KEY", "SerpAPI")
        ]
        
        for env_key, display_name in keys_to_check:
            status = "✅" if os.getenv(env_key) else "❌"
            click.echo(f"  {status} {display_name}")
        
        # Initialize agent to check component status
        agent = ResearchAgent()
        status = agent.get_system_status()
        
        click.echo(f"\n🤖 Agent Components:")
        click.echo(f"  ✅ Language Model Manager")
        click.echo(f"  {'✅' if status['llm_manager']['primary_available'] else '❌'} Groq API Connection")
        click.echo(f"  ✅ RAG System ({status['rag_system']['database'].get('total_documents', 0)} documents)")
        click.echo(f"  ✅ Web Search ({len(status['web_search']['available_apis'])}/{status['web_search']['total_apis']} APIs)")
        click.echo(f"  ✅ Content Extractor")
        

        
        await agent.cleanup()
        
    except Exception as e:
        logger.error("Status check failed", error=str(e))
        click.echo(f"❌ Status check failed: {str(e)}", err=True)


@cli.command()
@click.option('--retention-days', default=30, help='Days to retain content')
def cleanup(retention_days: int):
    """Clean up old content from knowledge base."""
    asyncio.run(_cleanup_async(retention_days))


async def _cleanup_async(retention_days: int):
    """Async cleanup function."""
    try:
        click.echo(f"🧹 Cleaning up content older than {retention_days} days...")
        
        agent = ResearchAgent()
        pruned_count = agent.rag_system.prune_knowledge_base(retention_days)
        
        click.echo(f"✅ Cleaned up {pruned_count} old documents")
        
        await agent.cleanup()
        
    except Exception as e:
        logger.error("Cleanup failed", error=str(e))
        click.echo(f"❌ Cleanup failed: {str(e)}", err=True)


@cli.command()
def interactive():
    """Start interactive research session."""
    asyncio.run(_interactive_async())


async def _interactive_async():
    """Async interactive function."""
    try:
        click.echo("🤖 Autonomous Research Agent - Interactive Mode")
        click.echo("Type 'help' for commands, 'quit' to exit")
        
        agent = ResearchAgent()
        
        while True:
            try:
                command = click.prompt("\nresearch-agent", type=str).strip()
                
                if command.lower() in ['quit', 'exit', 'q']:
                    break
                elif command.lower() == 'help':
                    _show_interactive_help()
                elif command.lower() == 'status':
                    await _show_interactive_status(agent)
                elif command.lower().startswith('research '):
                    query = command[9:].strip()
                    if query:
                        await _interactive_research(agent, query)
                    else:
                        click.echo("Please provide a research query")
                elif command.lower() == 'reset':
                    agent.reset_session()
                    click.echo("✅ Session reset")
                else:
                    click.echo("Unknown command. Type 'help' for available commands.")
                    
            except KeyboardInterrupt:
                break
            except Exception as e:
                click.echo(f"❌ Error: {str(e)}")
        
        click.echo("\n👋 Goodbye!")
        await agent.cleanup()
        
    except Exception as e:
        logger.error("Interactive mode failed", error=str(e))
        click.echo(f"❌ Interactive mode failed: {str(e)}", err=True)


def _show_interactive_help():
    """Show interactive mode help."""
    click.echo("\n📖 Available Commands:")
    click.echo("  research <query>  - Conduct research on a topic")
    click.echo("  status           - Show system status")
    click.echo("  reset            - Reset current session")
    click.echo("  help             - Show this help")
    click.echo("  quit/exit/q      - Exit interactive mode")


async def _show_interactive_status(agent):
    """Show status in interactive mode."""
    status = agent.get_system_status()
    usage = agent.get_usage_summary()
    
    click.echo(f"\n📊 Current Session:")
    click.echo(f"  Queries: {usage['session_info']['queries_processed']}")
    click.echo(f"  Content Retrieved: {usage['session_info']['content_retrieved']}")



async def _interactive_research(agent, query: str):
    """Conduct research in interactive mode."""
    try:
        click.echo(f"🔍 Researching: {query}")
        
        summary = await agent.research(query, max_sources=5)
        
        click.echo(f"\n📝 {summary.executive_summary}")
        click.echo(f"\n🔍 Found {len(summary.key_findings)} key findings")
        click.echo(f"📚 {len(summary.citations)} sources")

        
        if click.confirm("Save results?"):
            file_ops = FileOperations()
            saved_path = await file_ops.save_research_summary(summary)
            click.echo(f"💾 Saved to: {saved_path}")
            
    except Exception as e:
        click.echo(f"❌ Research failed: {str(e)}")


def _check_api_keys() -> list:
    """Check which API keys are missing."""
    required_keys = [
        "GROQ_API_KEY",
        "GOOGLE_SEARCH_API_KEY", 
        "BING_SEARCH_API_KEY",
        "SERP_API_KEY"
    ]
    
    missing = []
    for key in required_keys:
        if not os.getenv(key):
            missing.append(key)
    
    return missing


def main():
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()