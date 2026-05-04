"""Vector database implementation using ChromaDB."""

import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import numpy as np
import structlog
import chromadb
from chromadb.config import Settings

from ..models.data_models import TextChunk

logger = structlog.get_logger(__name__)


class VectorDatabase:
    """Vector database for storing and retrieving text embeddings using ChromaDB."""
    
    def __init__(self, db_path: Optional[str] = None, collection_name: str = "research_knowledge"):
        """Initialize vector database.
        
        Args:
            db_path: Path to store the database. If None, uses environment variable or default.
            collection_name: Name of the collection to use.
        """
        self.db_path = db_path or os.getenv("CHROMADB_PATH", "./knowledge_base")
        self.collection_name = collection_name
        
        try:
            # Initialize ChromaDB client
            self.client = chromadb.PersistentClient(
                path=self.db_path,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Research knowledge base for autonomous agent"}
            )
            
            logger.info(
                "Vector database initialized",
                db_path=self.db_path,
                collection_name=self.collection_name,
                existing_documents=self.collection.count()
            )
            
        except Exception as e:
            logger.error("Failed to initialize vector database", error=str(e))
            raise
    
    def store_embeddings(self, chunks: List[TextChunk]) -> List[str]:
        """Store text chunks with their embeddings in the database.
        
        Args:
            chunks: List of text chunks to store.
            
        Returns:
            List of document IDs that were stored.
        """
        if not chunks:
            logger.warning("No chunks provided for storage")
            return []
        
        try:
            # Prepare data for ChromaDB
            documents = []
            embeddings = []
            metadatas = []
            ids = []
            
            for chunk in chunks:
                if chunk.embedding is None:
                    logger.warning("Chunk has no embedding, skipping", chunk_id=chunk.chunk_id)
                    continue
                
                documents.append(chunk.content)
                embeddings.append(chunk.embedding.tolist())
                
                # Prepare metadata (ChromaDB requires string values)
                metadata = {
                    "source_url": chunk.source_metadata.get("source_url", ""),
                    "content_type": chunk.source_metadata.get("content_type", ""),
                    "extraction_quality": str(chunk.source_metadata.get("extraction_quality", 0.0)),
                    "chunk_index": str(chunk.source_metadata.get("chunk_index", 0)),
                    "timestamp": datetime.now().isoformat(),
                    "semantic_tags": ",".join(chunk.semantic_tags) if chunk.semantic_tags else ""
                }
                
                # Add other metadata fields as strings
                for key, value in chunk.source_metadata.items():
                    if key not in metadata and value is not None:
                        metadata[f"meta_{key}"] = str(value)
                
                metadatas.append(metadata)
                ids.append(chunk.chunk_id)
            
            if not documents:
                logger.warning("No valid chunks with embeddings found")
                return []
            
            # Store in ChromaDB
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            
            logger.info(
                "Embeddings stored successfully",
                num_chunks=len(documents),
                collection_size=self.collection.count()
            )
            
            return ids
            
        except Exception as e:
            logger.error("Failed to store embeddings", error=str(e))
            return []
    
    def similarity_search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 5,
        filter_metadata: Optional[Dict[str, str]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar documents using vector similarity.
        
        Args:
            query_embedding: Query embedding vector.
            k: Number of results to return.
            filter_metadata: Optional metadata filters.
            
        Returns:
            List of matching documents with metadata and similarity scores.
        """
        try:
            if query_embedding.size == 0:
                logger.warning("Empty query embedding provided")
                return []
            
            # Prepare query parameters
            query_params = {
                "query_embeddings": [query_embedding.tolist()],
                "n_results": k
            }
            
            # Add metadata filter if provided
            if filter_metadata:
                # Convert filter to ChromaDB format
                where_clause = {}
                for key, value in filter_metadata.items():
                    where_clause[key] = {"$eq": value}
                query_params["where"] = where_clause
            
            # Perform search
            results = self.collection.query(**query_params)
            
            # Format results
            matches = []
            if results["documents"] and results["documents"][0]:
                for i in range(len(results["documents"][0])):
                    match = {
                        "id": results["ids"][0][i],
                        "document": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "distance": results["distances"][0][i] if results["distances"] else None,
                        "similarity": 1 - results["distances"][0][i] if results["distances"] else None
                    }
                    matches.append(match)
            
            logger.debug(
                "Similarity search completed",
                query_embedding_shape=query_embedding.shape,
                num_results=len(matches),
                filter_applied=filter_metadata is not None
            )
            
            return matches
            
        except Exception as e:
            logger.error("Similarity search failed", error=str(e))
            return []
    
    def check_semantic_similarity(
        self, 
        new_content: str, 
        new_embedding: np.ndarray,
        threshold: float = 0.85
    ) -> bool:
        """Check if semantically similar content already exists.
        
        Args:
            new_content: New content to check.
            new_embedding: Embedding of the new content.
            threshold: Similarity threshold (0.0 to 1.0).
            
        Returns:
            True if similar content exists, False otherwise.
        """
        try:
            # Search for similar content
            similar_docs = self.similarity_search(new_embedding, k=1)
            
            if not similar_docs:
                return False
            
            # Check if similarity exceeds threshold
            best_match = similar_docs[0]
            similarity = best_match.get("similarity", 0.0)
            
            if similarity >= threshold:
                logger.info(
                    "Similar content found",
                    similarity=similarity,
                    threshold=threshold,
                    existing_doc_id=best_match["id"]
                )
                return True
            
            return False
            
        except Exception as e:
            logger.error("Failed to check semantic similarity", error=str(e))
            return False
    
    def update_metadata(self, doc_id: str, metadata: Dict[str, str]) -> bool:
        """Update metadata for a document.
        
        Args:
            doc_id: Document ID to update.
            metadata: New metadata to set.
            
        Returns:
            True if update was successful, False otherwise.
        """
        try:
            # ChromaDB doesn't have direct update, so we need to get and re-add
            existing = self.collection.get(ids=[doc_id])
            
            if not existing["documents"]:
                logger.warning("Document not found for metadata update", doc_id=doc_id)
                return False
            
            # Update metadata
            updated_metadata = existing["metadatas"][0].copy()
            updated_metadata.update(metadata)
            updated_metadata["last_updated"] = datetime.now().isoformat()
            
            # Delete and re-add with updated metadata
            self.collection.delete(ids=[doc_id])
            self.collection.add(
                documents=existing["documents"],
                embeddings=existing["embeddings"] if existing["embeddings"] else None,
                metadatas=[updated_metadata],
                ids=[doc_id]
            )
            
            logger.debug("Metadata updated successfully", doc_id=doc_id)
            return True
            
        except Exception as e:
            logger.error("Failed to update metadata", doc_id=doc_id, error=str(e))
            return False
    
    def delete_documents(self, doc_ids: List[str]) -> bool:
        """Delete documents from the database.
        
        Args:
            doc_ids: List of document IDs to delete.
            
        Returns:
            True if deletion was successful, False otherwise.
        """
        try:
            if not doc_ids:
                return True
            
            self.collection.delete(ids=doc_ids)
            
            logger.info("Documents deleted", num_deleted=len(doc_ids))
            return True
            
        except Exception as e:
            logger.error("Failed to delete documents", doc_ids=doc_ids, error=str(e))
            return False
    
    def prune_old_content(self, retention_days: int = 30) -> int:
        """Remove old content based on retention policy.
        
        Args:
            retention_days: Number of days to retain content.
            
        Returns:
            Number of documents pruned.
        """
        try:
            cutoff_date = datetime.now() - timedelta(days=retention_days)
            cutoff_iso = cutoff_date.isoformat()
            
            # Get all documents
            all_docs = self.collection.get()
            
            # Find documents older than cutoff
            old_doc_ids = []
            for i, metadata in enumerate(all_docs["metadatas"]):
                timestamp_str = metadata.get("timestamp", "")
                if timestamp_str:
                    try:
                        doc_timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                        if doc_timestamp < cutoff_date:
                            old_doc_ids.append(all_docs["ids"][i])
                    except ValueError:
                        # If timestamp parsing fails, consider it old
                        old_doc_ids.append(all_docs["ids"][i])
            
            # Delete old documents
            if old_doc_ids:
                self.delete_documents(old_doc_ids)
                logger.info(
                    "Content pruned",
                    retention_days=retention_days,
                    documents_pruned=len(old_doc_ids)
                )
            
            return len(old_doc_ids)
            
        except Exception as e:
            logger.error("Failed to prune old content", error=str(e))
            return 0
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection.
        
        Returns:
            Dictionary with collection statistics.
        """
        try:
            count = self.collection.count()
            
            # Get sample of documents to analyze
            sample_size = min(100, count)
            if sample_size > 0:
                sample = self.collection.get(limit=sample_size)
                
                # Analyze content types
                content_types = {}
                source_domains = {}
                
                for metadata in sample["metadatas"]:
                    content_type = metadata.get("content_type", "unknown")
                    content_types[content_type] = content_types.get(content_type, 0) + 1
                    
                    source_url = metadata.get("source_url", "")
                    if source_url:
                        from urllib.parse import urlparse
                        domain = urlparse(source_url).netloc
                        source_domains[domain] = source_domains.get(domain, 0) + 1
                
                return {
                    "total_documents": count,
                    "collection_name": self.collection_name,
                    "content_types": content_types,
                    "top_source_domains": dict(sorted(source_domains.items(), key=lambda x: x[1], reverse=True)[:10]),
                    "sample_size": sample_size
                }
            else:
                return {
                    "total_documents": 0,
                    "collection_name": self.collection_name
                }
                
        except Exception as e:
            logger.error("Failed to get collection stats", error=str(e))
            return {"error": str(e)}
    
    def reset_collection(self) -> bool:
        """Reset the collection (delete all documents).
        
        Returns:
            True if reset was successful, False otherwise.
        """
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Research knowledge base for autonomous agent"}
            )
            
            logger.info("Collection reset successfully", collection_name=self.collection_name)
            return True
            
        except Exception as e:
            logger.error("Failed to reset collection", error=str(e))
            return False