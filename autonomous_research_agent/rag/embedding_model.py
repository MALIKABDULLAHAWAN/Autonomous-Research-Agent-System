"""Embedding model for text vectorization."""

import hashlib
import os
from typing import List, Optional
import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class EmbeddingModel:
    """Handles text embedding generation using hashed bag-of-words vectors."""
    
    def __init__(self, model_name: Optional[str] = None):
        """Initialize embedding model.
        
        Args:
            model_name: Name of the embedding model (for compatibility).
        """
        self.model_name = model_name or "simple-tfidf"
        self.embedding_dim = 384  # Standard dimension
        
        # Kept for compatibility; the hashed vectors do not use them
        self.vocabulary = {}
        self.idf_scores = {}
        
        logger.info("Simple embedding model initialized", model_name=self.model_name)
    
    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text using hashed bag-of-words.
        
        Args:
            text: Text to embed.
            
        Returns:
            Numpy array containing the embedding.
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding")
            return np.zeros(self.embedding_dim)
        
        try:
            # Simple tokenization
            words = text.lower().split()
            
            # Create a simple hash-based embedding
            embedding = np.zeros(self.embedding_dim)
            
            for word in words:
                # Simple hash function to map words to embedding dimensions
                # md5, not hash(): hash() changes between Python processes, which
                # would break matching against vectors already saved in ChromaDB
                word_hash = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16) % self.embedding_dim
                embedding[word_hash] += 1.0
            
            # Normalize the embedding
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            logger.debug("Text embedded", text_length=len(text), embedding_shape=embedding.shape)
            return embedding
            
        except Exception as e:
            logger.error("Failed to generate embedding", text_preview=text[:100], error=str(e))
            # Return zero vector as fallback
            return np.zeros(self.embedding_dim)
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts efficiently.
        
        Args:
            texts: List of texts to embed.
            
        Returns:
            Numpy array with shape (len(texts), embedding_dim).
        """
        if not texts:
            logger.warning("Empty text list provided for batch embedding")
            return np.array([]).reshape(0, self.embedding_dim)
        
        try:
            # Generate embeddings for each text
            embeddings = []
            for text in texts:
                embedding = self.embed_text(text)
                embeddings.append(embedding)
            
            result = np.array(embeddings)
            
            logger.info(
                "Batch embedding completed",
                total_texts=len(texts),
                embedding_shape=result.shape
            )
            
            return result
            
        except Exception as e:
            logger.error("Failed to generate batch embeddings", batch_size=len(texts), error=str(e))
            # Return zero vectors as fallback
            return np.zeros((len(texts), self.embedding_dim))
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model.
        
        Returns:
            Embedding dimension.
        """
        return self.embedding_dim
    
    def calculate_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings.
        
        Args:
            emb1: First embedding vector.
            emb2: Second embedding vector.
            
        Returns:
            Cosine similarity score between -1 and 1.
        """
        try:
            # Ensure embeddings are valid
            if emb1.size == 0 or emb2.size == 0:
                return 0.0
            
            # Calculate cosine similarity
            dot_product = np.dot(emb1, emb2)
            norm1 = np.linalg.norm(emb1)
            norm2 = np.linalg.norm(emb2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            
            # Clamp to valid range
            similarity = max(-1.0, min(1.0, similarity))
            
            return float(similarity)
            
        except Exception as e:
            logger.error("Failed to calculate similarity", error=str(e))
            return 0.0
    
    def find_most_similar(self, query_embedding: np.ndarray, candidate_embeddings: np.ndarray, top_k: int = 5) -> List[tuple]:
        """Find most similar embeddings to a query embedding.
        
        Args:
            query_embedding: Query embedding vector.
            candidate_embeddings: Array of candidate embeddings.
            top_k: Number of top results to return.
            
        Returns:
            List of (index, similarity_score) tuples, sorted by similarity.
        """
        try:
            if candidate_embeddings.size == 0:
                return []
            
            # Calculate similarities with all candidates
            similarities = []
            for i, candidate in enumerate(candidate_embeddings):
                similarity = self.calculate_similarity(query_embedding, candidate)
                similarities.append((i, similarity))
            
            # Sort by similarity (descending) and return top_k
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            return similarities[:top_k]
            
        except Exception as e:
            logger.error("Failed to find most similar embeddings", error=str(e))
            return []
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model.
        
        Returns:
            Dictionary with model information.
        """
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.get_embedding_dimension(),
            "max_sequence_length": 512,
            "model_type": "SimpleTFIDF"
        }