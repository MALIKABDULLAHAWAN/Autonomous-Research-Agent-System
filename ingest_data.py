import os
import sys
import json
import uuid
from datetime import datetime
from typing import List, Dict, Any

# Add the project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from autonomous_research_agent.rag.vector_database import VectorDatabase
from autonomous_research_agent.rag.embedding_model import EmbeddingModel
from autonomous_research_agent.models.data_models import TextChunk

def clean_text(text: str) -> str:
    """Strip domain-specific noise and excessive whitespace."""
    # Remove headers/footers if they follow a pattern (simplified)
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        # Skip lines that look like page numbers or generic headers
        if line.strip().isdigit() or "Page " in line:
            continue
        cleaned_lines.append(line.strip())
    
    text = ' '.join(cleaned_lines)
    # Remove excessive whitespace
    import re
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def semantic_chunking(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """Semantic chunking with sliding window overlap for better context retention."""
    import re
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks = []
    current_chunk = []
    current_length = 0
    
    i = 0
    while i < len(sentences):
        sentence = sentences[i]
        current_chunk.append(sentence)
        current_length += len(sentence)
        
        if current_length >= chunk_size:
            chunks.append(' '.join(current_chunk))
            # Move back to create overlap
            # Find how many sentences to keep for overlap
            overlap_len = 0
            overlap_count = 0
            for j in range(len(current_chunk)-1, -1, -1):
                overlap_len += len(current_chunk[j])
                overlap_count += 1
                if overlap_len >= overlap:
                    break
            
            # Reset chunk but keep some sentences for overlap
            current_chunk = current_chunk[-overlap_count:] if overlap_count < len(current_chunk) else []
            current_length = sum(len(s) for s in current_chunk)
        
        i += 1
        
    if current_chunk and current_length > 50: # Only add if not tiny
        chunks.append(' '.join(current_chunk))
        
    return chunks

def ingest_directory(directory_path: str):
    """Ingest all files in a directory."""
    print(f"Starting data ingestion from {directory_path}...")
    
    db = VectorDatabase()
    embedder = EmbeddingModel()
    
    files = [f for f in os.listdir(directory_path) if os.path.isfile(os.path.join(directory_path, f))]
    
    all_chunks = []
    
    for filename in files:
        file_path = os.path.join(directory_path, filename)
        print(f"Processing {filename}...")
        
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            raw_text = f.read()
            
        cleaned_text = clean_text(raw_text)
        text_chunks = semantic_chunking(cleaned_text)
        
        # Metadata enrichment
        doc_type = "research_paper" if "whitepaper" in filename else "market_report" if "report" in filename else "technical_spec"
        department = "Engineering" if "crypto" in raw_text.lower() or "spec" in filename else "Marketing"
        priority_level = "High" if "whitepaper" in filename or "crypto" in raw_text.lower() else "Medium"
        
        for i, chunk_text in enumerate(text_chunks):
            chunk_id = str(uuid.uuid4())
            embedding = embedder.embed_text(chunk_text)
            
            chunk = TextChunk(
                chunk_id=chunk_id,
                content=chunk_text,
                embedding=embedding,
                source_metadata={
                    "source_url": f"file://{file_path}",
                    "filename": filename,
                    "doc_type": doc_type,
                    "department": department,
                    "priority_level": priority_level,
                    "chunk_index": i,
                    "total_chunks": len(text_chunks),
                    "last_updated": datetime.now().isoformat()
                },
                semantic_tags=[doc_type, department, priority_level]
            )
            all_chunks.append(chunk)
            
    if all_chunks:
        stored_ids = db.store_embeddings(all_chunks)
        print(f"Successfully ingested {len(stored_ids)} chunks from {len(files)} files.")
    else:
        print("No chunks were generated.")

if __name__ == "__main__":
    data_dir = "Initial_Data"
    if os.path.exists(data_dir):
        ingest_directory(data_dir)
    else:
        print("Directory Initial_Data not found.")
