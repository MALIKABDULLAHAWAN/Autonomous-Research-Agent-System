"""Complete RAG system implementation."""

from typing import Dict, List, Optional, Any
import structlog
from ..models.data_models import TextChunk, ExtractedContent
from .vector_database import VectorDatabase
from .embedding_model import EmbeddingModel

logger = structlog.get_logger(__name__)


class RAGSystem:
    """Complete RAG system for storing and retrieving knowledge."""
    
    def __init__(
        self, 
        vector_db: Optional[VectorDatabase] = None,
        embedding_model: Optional[EmbeddingModel] = None
    ):
        """Initialize RAG system.
        
        Args:
            vector_db: Vector database instance. If None, creates default.
            embedding_model: Embedding model instance. If None, creates default.
        """
        self.vector_db = vector_db or VectorDatabase()
        self.embedding_model = embedding_model or EmbeddingModel()
        
        logger.info(
            "RAG system initialized",
            embedding_model=self.embedding_model.model_name,
            vector_db_path=self.vector_db.db_path
        )
    
    def store_content(self, content: ExtractedContent, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Store extracted content in the RAG system.
        
        Args:
            content: Extracted content to store.
            chunk_size: Size of text chunks.
            overlap: Overlap between chunks.
            
        Returns:
            List of stored document IDs.
        """
        try:
            # Import here to avoid circular imports
            from ..tools.content_extractor import ContentExtractor
            
            # Create content extractor for chunking
            extractor = ContentExtractor()
            
            # Chunk the content
            chunks = extractor.chunk_content_for_rag(content, chunk_size, overlap)
            
            if not chunks:
                logger.warning("No chunks created from content", source_url=content.source_url)
                return []
            
            # Generate embeddings for chunks
            chunk_texts = [chunk.content for chunk in chunks]
            embeddings = self.embedding_model.embed_batch(chunk_texts)
            
            # Add embeddings to chunks
            for i, chunk in enumerate(chunks):
                chunk.embedding = embeddings[i]
            
            # Check for semantic similarity to avoid duplicates
            stored_ids = []
            for chunk in chunks:
                if not self.vector_db.check_semantic_similarity(
                    chunk.content, 
                    chunk.embedding, 
                    threshold=0.85
                ):
                    # Store chunk if not similar to existing content
                    ids = self.vector_db.store_embeddings([chunk])
                    stored_ids.extend(ids)
                else:
                    logger.debug("Skipping similar content", chunk_id=chunk.chunk_id)
            
            logger.info(
                "Content stored in RAG system",
                source_url=content.source_url,
                total_chunks=len(chunks),
                stored_chunks=len(stored_ids),
                skipped_similar=len(chunks) - len(stored_ids)
            )
            
            return stored_ids
            
        except Exception as e:
            logger.error("Failed to store content in RAG system", error=str(e))
            return []
    
    def retrieve_relevant_context(
        self, 
        query: str, 
        k: int = 5,
        min_similarity: float = 0.3,
        filter_metadata: Optional[Dict[str, str]] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant context for a query.
        
        Args:
            query: Query text to search for.
            k: Number of results to return.
            min_similarity: Minimum similarity threshold.
            filter_metadata: Optional metadata filters.
            
        Returns:
            List of relevant context chunks with metadata.
        """
        try:
            if not query or not query.strip():
                logger.warning("Empty query provided for context retrieval")
                return []
            
            # Generate query embedding
            query_embedding = self.embedding_model.embed_text(query)
            
            if query_embedding.size == 0:
                logger.warning("Failed to generate query embedding")
                return []
            
            # Search for similar content
            matches = self.vector_db.similarity_search(
                query_embedding, 
                k=k * 2,  # Get more results to filter by similarity
                filter_metadata=filter_metadata
            )
            
            # Filter by minimum similarity
            relevant_matches = []
            for match in matches:
                similarity = match.get("similarity", 0.0)
                if similarity >= min_similarity:
                    relevant_matches.append(match)
            
            # Limit to requested number of results
            relevant_matches = relevant_matches[:k]
            
            logger.debug(
                "Context retrieval completed",
                query_length=len(query),
                total_matches=len(matches),
                relevant_matches=len(relevant_matches),
                min_similarity=min_similarity
            )
            
            return relevant_matches
            
        except Exception as e:
            logger.error("Failed to retrieve relevant context", query=query[:100], error=str(e))
            return []
    
    def get_context_summary(self, query: str, max_context_length: int = 2000) -> str:
        """Get a summarized context for a query.
        
        Args:
            query: Query to get context for.
            max_context_length: Maximum length of context to return.
            
        Returns:
            Summarized context string.
        """
        try:
            # Retrieve relevant context
            context_chunks = self.retrieve_relevant_context(query, k=10)
            
            if not context_chunks:
                return ""
            
            # Combine context chunks
            context_parts = []
            current_length = 0
            
            for chunk in context_chunks:
                document = chunk["document"]
                source_url = chunk["metadata"].get("source_url", "")
                
                # Add source attribution
                context_part = f"[Source: {source_url}]\n{document}\n"
                
                if current_length + len(context_part) > max_context_length:
                    break
                
                context_parts.append(context_part)
                current_length += len(context_part)
            
            combined_context = "\n---\n".join(context_parts)
            
            logger.debug(
                "Context summary generated",
                query_length=len(query),
                num_chunks=len(context_parts),
                context_length=len(combined_context)
            )
            
            return combined_context
            
        except Exception as e:
            logger.error("Failed to generate context summary", error=str(e))
            return ""
    
    def check_duplicate_content(self, content: str, threshold: float = 0.85) -> bool:
        """Check if content is a duplicate of existing stored content.
        
        Args:
            content: Content to check.
            threshold: Similarity threshold for duplicate detection.
            
        Returns:
            True if content is likely a duplicate, False otherwise.
        """
        try:
            if not content or not content.strip():
                return False
            
            # Generate embedding for content
            content_embedding = self.embedding_model.embed_text(content)
            
            if content_embedding.size == 0:
                return False
            
            # Check for semantic similarity
            return self.vector_db.check_semantic_similarity(
                content, 
                content_embedding, 
                threshold=threshold
            )
            
        except Exception as e:
            logger.error("Failed to check duplicate content", error=str(e))
            return False
    
    def get_knowledge_base_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge base.
        
        Returns:
            Dictionary with knowledge base statistics.
        """
        try:
            db_stats = self.vector_db.get_collection_stats()
            model_info = self.embedding_model.get_model_info()
            
            return {
                "database": db_stats,
                "embedding_model": model_info,
                "system_status": "operational"
            }
            
        except Exception as e:
            logger.error("Failed to get knowledge base stats", error=str(e))
            return {"error": str(e)}
    
    def prune_knowledge_base(self, retention_days: int = 30) -> int:
        """Prune old content from the knowledge base.
        
        Args:
            retention_days: Number of days to retain content.
            
        Returns:
            Number of documents pruned.
        """
        try:
            pruned_count = self.vector_db.prune_old_content(retention_days)
            
            logger.info(
                "Knowledge base pruned",
                retention_days=retention_days,
                documents_pruned=pruned_count
            )
            
            return pruned_count
            
        except Exception as e:
            logger.error("Failed to prune knowledge base", error=str(e))
            return 0
    
    def reset_knowledge_base(self) -> bool:
        """Reset the entire knowledge base.
        
        Returns:
            True if reset was successful, False otherwise.
        """
        try:
            success = self.vector_db.reset_collection()
            
            if success:
                logger.info("Knowledge base reset successfully")
            else:
                logger.error("Failed to reset knowledge base")
            
            return success
            
        except Exception as e:
            logger.error("Failed to reset knowledge base", error=str(e))
            return False
    
    def search_by_metadata(
        self, 
        metadata_filters: Dict[str, str], 
        k: int = 10
    ) -> List[Dict[str, Any]]:
        """Search for content by metadata filters.
        
        Args:
            metadata_filters: Dictionary of metadata key-value pairs to filter by.
            k: Number of results to return.
            
        Returns:
            List of matching documents.
        """
        try:
            # Use a dummy query embedding (all zeros) since we're filtering by metadata
            dummy_embedding = self.embedding_model.embed_text("dummy")
            
            matches = self.vector_db.similarity_search(
                dummy_embedding,
                k=k,
                filter_metadata=metadata_filters
            )
            
            logger.debug(
                "Metadata search completed",
                filters=metadata_filters,
                num_results=len(matches)
            )
            
            return matches
            
        except Exception as e:
            logger.error("Failed to search by metadata", filters=metadata_filters, error=str(e))
            return []