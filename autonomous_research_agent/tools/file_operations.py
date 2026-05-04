"""File operations tool for saving research results."""

import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
import structlog
import aiofiles
from datetime import datetime

from ..models.data_models import ResearchSummary, OutputFormat

logger = structlog.get_logger(__name__)


class FileOperations:
    """Handles file operations for saving research results."""
    
    def __init__(self, output_dir: str = "./research_output"):
        """Initialize file operations.
        
        Args:
            output_dir: Directory to save research outputs.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        logger.info("File operations initialized", output_dir=str(self.output_dir))
    
    async def save_research_summary(
        self, 
        summary: ResearchSummary, 
        filename: Optional[str] = None,
        format: OutputFormat = OutputFormat.MARKDOWN
    ) -> str:
        """Save research summary to file.
        
        Args:
            summary: Research summary to save.
            filename: Optional filename. If None, generates timestamp-based name.
            format: Output format for the file.
            
        Returns:
            Path to saved file.
        """
        try:
            # Generate filename if not provided
            if not filename:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                query_slug = self._create_filename_slug(summary.executive_summary[:50])
                filename = f"research_{timestamp}_{query_slug}"
            
            # Add appropriate extension
            if format == OutputFormat.MARKDOWN:
                filepath = self.output_dir / f"{filename}.md"
                content = self._format_as_markdown(summary)
            elif format == OutputFormat.JSON:
                filepath = self.output_dir / f"{filename}.json"
                content = self._format_as_json(summary)
            elif format == OutputFormat.HTML:
                filepath = self.output_dir / f"{filename}.html"
                content = self._format_as_html(summary)
            else:
                raise ValueError(f"Unsupported output format: {format}")
            
            # Write file
            async with aiofiles.open(filepath, 'w', encoding='utf-8') as f:
                await f.write(content)
            
            logger.info(
                "Research summary saved",
                filepath=str(filepath),
                format=format.value,
                file_size=len(content)
            )
            
            return str(filepath)
            
        except Exception as e:
            logger.error("Failed to save research summary", error=str(e))
            raise
    
    async def save_citations_file(self, summary: ResearchSummary, filename: Optional[str] = None) -> str:
        """Save citations as a separate file.
        
        Args:
            summary: Research summary containing citations.
            filename: Optional filename.
            
        Returns:
            Path to saved citations file.
        """
        try:
            if not filename:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"citations_{timestamp}"
            
            filepath = self.output_dir / f"{filename}.txt"
            
            # Format citations
            citations_content = "# Research Citations\n\n"
            for i, citation in enumerate(summary.citations, 1):
                citations_content += f"{i}. {citation.format_citation()}\n"
                citations_content += f"   Credibility Score: {citation.credibility_score:.2f}\n\n"
            
            # Write file
            async with aiofiles.open(filepath, 'w', encoding='utf-8') as f:
                await f.write(citations_content)
            
            logger.info("Citations file saved", filepath=str(filepath))
            
            return str(filepath)
            
        except Exception as e:
            logger.error("Failed to save citations file", error=str(e))
            raise
    
    async def export_knowledge_base(self, rag_system, format: str = "json") -> str:
        """Export knowledge base contents.
        
        Args:
            rag_system: RAG system to export from.
            format: Export format ('json' or 'csv').
            
        Returns:
            Path to exported file.
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            if format == "json":
                filepath = self.output_dir / f"knowledge_base_export_{timestamp}.json"
                
                # Get knowledge base stats and sample data
                stats = rag_system.get_knowledge_base_stats()
                
                export_data = {
                    "export_timestamp": datetime.now().isoformat(),
                    "stats": stats,
                    "format": "knowledge_base_export"
                }
                
                async with aiofiles.open(filepath, 'w', encoding='utf-8') as f:
                    await f.write(json.dumps(export_data, indent=2, ensure_ascii=False))
                    
            else:
                raise ValueError(f"Unsupported export format: {format}")
            
            logger.info("Knowledge base exported", filepath=str(filepath), format=format)
            
            return str(filepath)
            
        except Exception as e:
            logger.error("Failed to export knowledge base", error=str(e))
            raise
    
    def _create_filename_slug(self, text: str) -> str:
        """Create a filename-safe slug from text."""
        import re
        
        # Remove special characters and replace spaces with underscores
        slug = re.sub(r'[^\w\s-]', '', text.lower())
        slug = re.sub(r'[-\s]+', '_', slug)
        
        # Limit length
        return slug[:30]
    
    def _format_as_markdown(self, summary: ResearchSummary) -> str:
        """Format research summary as Markdown."""
        content = f"""# Research Summary

**Generated:** {summary.generation_metadata.generation_time.strftime('%Y-%m-%d %H:%M:%S')}
**Model:** {summary.generation_metadata.model_used}
**Processing Time:** {summary.generation_metadata.processing_time_seconds:.1f} seconds
**Total Cost:** ${summary.cost_breakdown.total_cost:.4f}

## Executive Summary

{summary.executive_summary}

## Key Findings

"""
        
        for i, finding in enumerate(summary.key_findings, 1):
            content += f"### {i}. {finding.title}\n\n"
            content += f"{finding.description}\n\n"
            content += f"**Confidence Score:** {finding.confidence_score:.2f}\n"
            content += f"**Category:** {finding.category}\n\n"
        
        content += f"""## Detailed Analysis

{summary.detailed_analysis}

## Sources and Citations

"""
        
        for i, citation in enumerate(summary.citations, 1):
            content += f"{i}. {citation.format_citation()}\n"
            content += f"   - Credibility Score: {citation.credibility_score:.2f}\n\n"
        
        content += f"""## Research Metadata

- **Sources Processed:** {summary.generation_metadata.sources_processed}
- **Quality Score:** {summary.generation_metadata.quality_score:.2f}
- **Total Tokens Used:** {summary.generation_metadata.total_tokens}
- **Groq API Cost:** ${summary.cost_breakdown.groq_cost:.4f}
- **Total API Calls:** {summary.cost_breakdown.search_api_calls}

## Confidence Scores

"""
        
        for category, score in summary.confidence_scores.items():
            content += f"- **{category.title()}:** {score:.2f}\n"
        
        return content
    
    def _format_as_json(self, summary: ResearchSummary) -> str:
        """Format research summary as JSON."""
        # Convert summary to dictionary
        summary_dict = {
            "executive_summary": summary.executive_summary,
            "key_findings": [
                {
                    "title": f.title,
                    "description": f.description,
                    "supporting_sources": f.supporting_sources,
                    "confidence_score": f.confidence_score,
                    "category": f.category
                }
                for f in summary.key_findings
            ],
            "detailed_analysis": summary.detailed_analysis,
            "citations": [
                {
                    "source_url": c.source_url,
                    "title": c.title,
                    "author": c.author,
                    "access_date": c.access_date.isoformat(),
                    "credibility_score": c.credibility_score,
                    "formatted_citation": c.format_citation()
                }
                for c in summary.citations
            ],
            "confidence_scores": summary.confidence_scores,
            "generation_metadata": {
                "generation_time": summary.generation_metadata.generation_time.isoformat(),
                "model_used": summary.generation_metadata.model_used,
                "total_tokens": summary.generation_metadata.total_tokens,
                "processing_time_seconds": summary.generation_metadata.processing_time_seconds,
                "sources_processed": summary.generation_metadata.sources_processed,
                "quality_score": summary.generation_metadata.quality_score
            },
            "cost_breakdown": {
                "groq_tokens_used": summary.cost_breakdown.groq_tokens_used,
                "groq_cost": summary.cost_breakdown.groq_cost,
                "embedding_operations": summary.cost_breakdown.embedding_operations,
                "embedding_cost": summary.cost_breakdown.embedding_cost,
                "search_api_calls": summary.cost_breakdown.search_api_calls,
                "search_api_cost": summary.cost_breakdown.search_api_cost,
                "total_cost": summary.cost_breakdown.total_cost,
                "cost_per_query": summary.cost_breakdown.cost_per_query
            }
        }
        
        return json.dumps(summary_dict, indent=2, ensure_ascii=False)
    
    def _format_as_html(self, summary: ResearchSummary) -> str:
        """Format research summary as HTML."""
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Research Summary</title>
    <style>
        body {{ font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }}
        .metadata {{ background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 20px; }}
        .finding {{ border-left: 4px solid #007acc; padding-left: 15px; margin-bottom: 20px; }}
        .citation {{ margin-bottom: 10px; }}
        .confidence {{ color: #666; font-size: 0.9em; }}
    </style>
</head>
<body>
    <h1>Research Summary</h1>
    
    <div class="metadata">
        <strong>Generated:</strong> {summary.generation_metadata.generation_time.strftime('%Y-%m-%d %H:%M:%S')}<br>
        <strong>Model:</strong> {summary.generation_metadata.model_used}<br>
        <strong>Processing Time:</strong> {summary.generation_metadata.processing_time_seconds:.1f} seconds<br>
        <strong>Total Cost:</strong> ${summary.cost_breakdown.total_cost:.4f}
    </div>
    
    <h2>Executive Summary</h2>
    <p>{summary.executive_summary}</p>
    
    <h2>Key Findings</h2>
"""
        
        for i, finding in enumerate(summary.key_findings, 1):
            html_content += f"""
    <div class="finding">
        <h3>{i}. {finding.title}</h3>
        <p>{finding.description}</p>
        <div class="confidence">
            Confidence Score: {finding.confidence_score:.2f} | Category: {finding.category}
        </div>
    </div>
"""
        
        html_content += f"""
    <h2>Detailed Analysis</h2>
    <p>{summary.detailed_analysis}</p>
    
    <h2>Sources and Citations</h2>
    <ol>
"""
        
        for citation in summary.citations:
            html_content += f"""
        <li class="citation">
            {citation.format_citation()}
            <div class="confidence">Credibility Score: {citation.credibility_score:.2f}</div>
        </li>
"""
        
        html_content += """
    </ol>
</body>
</html>"""
        
        return html_content
    
    def list_saved_files(self) -> list:
        """List all saved research files.
        
        Returns:
            List of file paths in the output directory.
        """
        try:
            files = []
            for file_path in self.output_dir.iterdir():
                if file_path.is_file():
                    files.append({
                        "name": file_path.name,
                        "path": str(file_path),
                        "size": file_path.stat().st_size,
                        "modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()
                    })
            
            return sorted(files, key=lambda x: x["modified"], reverse=True)
            
        except Exception as e:
            logger.error("Failed to list saved files", error=str(e))
            return []