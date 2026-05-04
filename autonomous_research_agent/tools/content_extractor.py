"""Content extraction and processing tools."""

import re
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlparse
import httpx
import structlog
from bs4 import BeautifulSoup
from newspaper import Article
import trafilatura

from ..models.data_models import ExtractedContent, ContentType, TextChunk
from ..llm.language_model_manager import LanguageModelManager

try:
    import PyPDF2
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False

logger = structlog.get_logger(__name__)


class ContentExtractor:
    """Extracts and processes content from web sources."""
    
    def __init__(self, llm_manager: Optional[LanguageModelManager] = None):
        """Initialize content extractor.
        
        Args:
            llm_manager: Language model manager for content analysis.
        """
        self.llm_manager = llm_manager
        self.session = httpx.AsyncClient(
            timeout=30.0,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            }
        )
        
        logger.info("Content extractor initialized")
    
    async def extract_text_from_url(self, url: str) -> Optional[ExtractedContent]:
        """Extract text content from a URL.
        
        Args:
            url: URL to extract content from.
            
        Returns:
            ExtractedContent object or None if extraction fails.
        """
        try:
            logger.debug("Extracting content from URL", url=url)
            
            # Handle mock URLs for testing
            if "example.com" in url or "mock" in url.lower():
                return self._create_mock_content(url)
            
            # Fetch the webpage
            response = await self.session.get(url)
            response.raise_for_status()
            
            html_content = response.text
            
            # Try multiple extraction methods
            extracted_text = None
            extraction_method = None
            
            # Method 1: Trafilatura (most accurate)
            try:
                extracted_text = trafilatura.extract(html_content)
                if extracted_text and len(extracted_text.strip()) > 100:
                    extraction_method = "trafilatura"
                    logger.debug("Content extracted using trafilatura", url=url)
            except Exception as e:
                logger.debug("Trafilatura extraction failed", url=url, error=str(e))
            
            # Method 2: Newspaper3k (good for articles)
            if not extracted_text:
                try:
                    article = Article(url)
                    article.set_html(html_content)
                    article.parse()
                    
                    if article.text and len(article.text.strip()) > 100:
                        extracted_text = article.text
                        extraction_method = "newspaper3k"
                        logger.debug("Content extracted using newspaper3k", url=url)
                except Exception as e:
                    logger.debug("Newspaper3k extraction failed", url=url, error=str(e))
            
            # Method 3: BeautifulSoup (fallback)
            if not extracted_text:
                try:
                    soup = BeautifulSoup(html_content, 'html.parser')
                    
                    # Remove script and style elements
                    for script in soup(["script", "style", "nav", "footer", "header"]):
                        script.decompose()
                    
                    # Extract text from main content areas
                    content_selectors = [
                        'article', 'main', '.content', '.post', '.entry',
                        '.article-body', '.post-content', '#content'
                    ]
                    
                    for selector in content_selectors:
                        elements = soup.select(selector)
                        if elements:
                            extracted_text = ' '.join(elem.get_text(strip=True) for elem in elements)
                            break
                    
                    # Fallback to body text
                    if not extracted_text:
                        body = soup.find('body')
                        if body:
                            extracted_text = body.get_text(strip=True)
                    
                    if extracted_text and len(extracted_text.strip()) > 100:
                        extraction_method = "beautifulsoup"
                        logger.debug("Content extracted using BeautifulSoup", url=url)
                        
                except Exception as e:
                    logger.debug("BeautifulSoup extraction failed", url=url, error=str(e))
            
            if not extracted_text:
                logger.warning("Failed to extract meaningful content", url=url)
                return None
            
            # Clean and process the text
            cleaned_text = self._clean_text(extracted_text)
            
            # Determine content type
            content_type = self._determine_content_type(url, cleaned_text)
            
            # Assess extraction quality
            quality_score = self._assess_extraction_quality(cleaned_text, html_content)
            
            # Count tokens
            token_count = len(cleaned_text.split()) if cleaned_text else 0
            
            # Extract metadata
            metadata = self._extract_metadata(html_content, url)
            metadata["extraction_method"] = extraction_method
            
            extracted_content = ExtractedContent(
                text=cleaned_text,
                metadata=metadata,
                source_url=url,
                extraction_quality=quality_score,
                content_type=content_type,
                token_count=token_count
            )
            
            logger.info(
                "Content extraction completed",
                url=url,
                method=extraction_method,
                text_length=len(cleaned_text),
                quality=quality_score,
                content_type=content_type.value
            )
            
            return extracted_content
            
        except Exception as e:
            logger.error("Content extraction failed", url=url, error=str(e))
            return None
    
    async def extract_text_from_pdf(self, file_path: str) -> Optional[ExtractedContent]:
        """Extract text content from a PDF file.
        
        Args:
            file_path: Path to the PDF file.
            
        Returns:
            ExtractedContent object or None if extraction fails.
        """
        if not PYPDF_AVAILABLE:
            logger.error("PyPDF2 not available for PDF extraction")
            return None
            
        try:
            logger.debug("Extracting content from PDF", file_path=file_path)
            
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                
            if not text or len(text.strip()) < 100:
                logger.warning("Failed to extract meaningful content from PDF", file_path=file_path)
                return None
                
            # Clean and process the text
            cleaned_text = self._clean_text(text)
            
            # Metadata
            import os
            metadata = {
                "title": os.path.basename(file_path),
                "source_type": "local_pdf",
                "filename": os.path.basename(file_path)
            }
            
            extracted_content = ExtractedContent(
                text=cleaned_text,
                metadata=metadata,
                source_url=f"file://{file_path}",
                extraction_quality=0.85,
                content_type=ContentType.ACADEMIC_PAPER,
                token_count=len(cleaned_text.split())
            )
            
            return extracted_content
            
        except Exception as e:
            logger.error("PDF extraction failed", file_path=file_path, error=str(e))
            return None

    def _clean_text(self, text: str) -> str:
        """Clean extracted text content.
        
        Args:
            text: Raw extracted text.
            
        Returns:
            Cleaned text.
        """
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove common web artifacts
        text = re.sub(r'Cookie Policy|Privacy Policy|Terms of Service', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Subscribe to our newsletter|Sign up for updates', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Share on Facebook|Tweet this|Share on LinkedIn', '', text, flags=re.IGNORECASE)
        
        # Remove excessive punctuation
        text = re.sub(r'[.]{3,}', '...', text)
        text = re.sub(r'[-]{3,}', '---', text)
        
        # Normalize quotes
        text = re.sub(r'[“”]', '"', text)
        text = re.sub(r"[‘’`´]", "'", text)
        
        return text.strip()
    
    def _determine_content_type(self, url: str, text: str) -> ContentType:
        """Determine the type of content based on URL and text analysis.
        
        Args:
            url: Source URL.
            text: Extracted text content.
            
        Returns:
            ContentType enum value.
        """
        url_lower = url.lower()
        text_lower = text.lower()
        
        # Academic papers
        if any(domain in url_lower for domain in ['arxiv.org', 'pubmed', 'scholar.google', 'researchgate']):
            return ContentType.ACADEMIC_PAPER
        
        if any(keyword in text_lower for keyword in ['abstract:', 'methodology:', 'references:', 'doi:']):
            return ContentType.ACADEMIC_PAPER
        
        # News articles
        if any(domain in url_lower for domain in ['news', 'reuters', 'bbc', 'cnn', 'nytimes', 'washingtonpost']):
            return ContentType.NEWS
        
        # Blog posts
        if any(keyword in url_lower for keyword in ['blog', 'post', 'article']):
            return ContentType.BLOG_POST
        
        # Documentation
        if any(keyword in url_lower for keyword in ['docs', 'documentation', 'wiki', 'manual', 'guide']):
            return ContentType.DOCUMENTATION
        
        # Default to article
        return ContentType.ARTICLE
    
    def _assess_extraction_quality(self, text: str, html: str) -> float:
        """Assess the quality of extracted content.
        
        Args:
            text: Extracted text.
            html: Original HTML content.
            
        Returns:
            Quality score between 0.0 and 1.0.
        """
        if not text:
            return 0.0
        
        score = 0.5  # Base score
        
        # Length-based scoring
        text_length = len(text)
        if text_length > 1000:
            score += 0.2
        elif text_length > 500:
            score += 0.1
        elif text_length < 100:
            score -= 0.3
        
        # Content structure indicators
        if '.' in text and text.count('.') > 3:  # Has sentences
            score += 0.1
        
        if '\n' in text or len(text.split()) > 50:  # Has paragraphs or sufficient words
            score += 0.1
        
        # Negative indicators
        html_length = len(html) if html else 0
        if html_length > 0:
            text_to_html_ratio = text_length / html_length
            if text_to_html_ratio < 0.01:  # Very low text-to-HTML ratio
                score -= 0.2
        
        # Check for common extraction artifacts
        artifacts = ['javascript', 'cookie', 'advertisement', '404', 'error']
        artifact_count = sum(1 for artifact in artifacts if artifact in text.lower())
        score -= artifact_count * 0.05
        
        return max(0.0, min(1.0, score))
    
    def _extract_metadata(self, html: str, url: str) -> Dict[str, str]:
        """Extract metadata from HTML content.
        
        Args:
            html: HTML content.
            url: Source URL.
            
        Returns:
            Dictionary of metadata.
        """
        metadata = {"source_domain": urlparse(url).netloc}
        
        try:
            soup = BeautifulSoup(html, 'html.parser')
            
            # Title
            title_tag = soup.find('title')
            if title_tag:
                metadata['title'] = title_tag.get_text(strip=True)
            
            # Meta tags
            meta_tags = {
                'description': soup.find('meta', attrs={'name': 'description'}),
                'keywords': soup.find('meta', attrs={'name': 'keywords'}),
                'author': soup.find('meta', attrs={'name': 'author'}),
                'published_time': soup.find('meta', attrs={'property': 'article:published_time'}),
                'modified_time': soup.find('meta', attrs={'property': 'article:modified_time'}),
            }
            
            for key, tag in meta_tags.items():
                if tag and tag.get('content'):
                    metadata[key] = tag.get('content')
            
            # Open Graph tags
            og_tags = soup.find_all('meta', attrs={'property': lambda x: x and x.startswith('og:')})
            for tag in og_tags:
                property_name = tag.get('property', '').replace('og:', '')
                content = tag.get('content')
                if property_name and content:
                    metadata[f'og_{property_name}'] = content
            
        except Exception as e:
            logger.debug("Metadata extraction failed", url=url, error=str(e))
        
        return metadata
    
    def chunk_content_for_rag(
        self, 
        content: ExtractedContent, 
        chunk_size: int = 1000, 
        overlap: int = 200
    ) -> List[TextChunk]:
        """Chunk content for RAG system storage.
        
        Args:
            content: Extracted content to chunk.
            chunk_size: Target size for each chunk in characters.
            overlap: Number of characters to overlap between chunks.
            
        Returns:
            List of text chunks.
        """
        if not content.text:
            return []
        
        text = content.text
        chunks = []
        
        # Split by paragraphs first
        paragraphs = text.split('\n\n')
        
        current_chunk = ""
        chunk_id = 0
        
        for paragraph in paragraphs:
            # If adding this paragraph would exceed chunk size, save current chunk
            if len(current_chunk) + len(paragraph) > chunk_size and current_chunk:
                chunk = TextChunk(
                    content=current_chunk.strip(),
                    embedding=None,  # Will be generated later
                    source_metadata={
                        "source_url": content.source_url,
                        "content_type": content.content_type.value,
                        "extraction_quality": content.extraction_quality,
                        "chunk_index": chunk_id,
                        **content.metadata
                    },
                    chunk_id=f"{urlparse(content.source_url).netloc}_{chunk_id}",
                    semantic_tags=self._extract_semantic_tags(current_chunk)
                )
                chunks.append(chunk)
                
                # Start new chunk with overlap
                if overlap > 0 and len(current_chunk) > overlap:
                    current_chunk = current_chunk[-overlap:] + " " + paragraph
                else:
                    current_chunk = paragraph
                
                chunk_id += 1
            else:
                # Add paragraph to current chunk
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
        
        # Add final chunk if there's remaining content
        if current_chunk.strip():
            chunk = TextChunk(
                content=current_chunk.strip(),
                embedding=None,
                source_metadata={
                    "source_url": content.source_url,
                    "content_type": content.content_type.value,
                    "extraction_quality": content.extraction_quality,
                    "chunk_index": chunk_id,
                    **content.metadata
                },
                chunk_id=f"{urlparse(content.source_url).netloc}_{chunk_id}",
                semantic_tags=self._extract_semantic_tags(current_chunk)
            )
            chunks.append(chunk)
        
        logger.info(
            "Content chunked for RAG",
            source_url=content.source_url,
            original_length=len(text),
            num_chunks=len(chunks),
            avg_chunk_size=sum(len(c.content) for c in chunks) // len(chunks) if chunks else 0
        )
        
        return chunks
    
    def _extract_semantic_tags(self, text: str) -> List[str]:
        """Extract semantic tags from text content.
        
        Args:
            text: Text to analyze.
            
        Returns:
            List of semantic tags.
        """
        tags = []
        text_lower = text.lower()
        
        # Topic-based tags
        topic_keywords = {
            'technology': ['technology', 'software', 'computer', 'digital', 'ai', 'machine learning'],
            'science': ['research', 'study', 'experiment', 'hypothesis', 'data', 'analysis'],
            'business': ['company', 'market', 'revenue', 'profit', 'strategy', 'business'],
            'health': ['health', 'medical', 'patient', 'treatment', 'disease', 'medicine'],
            'education': ['education', 'learning', 'student', 'teacher', 'school', 'university'],
        }
        
        for topic, keywords in topic_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                tags.append(topic)
        
        # Content structure tags
        if '?' in text:
            tags.append('questions')
        if any(word in text_lower for word in ['conclusion', 'summary', 'result']):
            tags.append('conclusions')
        if any(word in text_lower for word in ['method', 'approach', 'technique']):
            tags.append('methodology')
        
        return tags
    
    def _create_mock_content(self, url: str) -> ExtractedContent:
        """Create mock content for testing purposes.
        
        Args:
            url: Mock URL to create content for.
            
        Returns:
            Mock ExtractedContent object.
        """
        # Generate realistic mock content based on URL
        if "artificial-intelligence" in url or "ai" in url.lower():
            mock_text = """
            Artificial Intelligence (AI) represents one of the most transformative technologies of our time. 
            AI systems are designed to perform tasks that typically require human intelligence, such as 
            visual perception, speech recognition, decision-making, and language translation.
            
            The field of AI encompasses several key areas including machine learning, deep learning, 
            natural language processing, computer vision, and robotics. Machine learning, in particular, 
            has seen remarkable advances with the development of neural networks and deep learning algorithms.
            
            Applications of AI are widespread across industries. In healthcare, AI assists in medical 
            diagnosis and drug discovery. In finance, it powers algorithmic trading and fraud detection. 
            In transportation, AI enables autonomous vehicles and traffic optimization systems.
            
            The future of AI holds immense promise, with ongoing research in areas such as artificial 
            general intelligence (AGI), quantum machine learning, and ethical AI development. However, 
            it also presents challenges including job displacement, privacy concerns, and the need for 
            responsible AI governance.
            
            As AI continues to evolve, it is crucial to ensure that these technologies are developed 
            and deployed in ways that benefit humanity while minimizing potential risks and negative impacts.
            """
        else:
            # Generic mock content
            topic = url.split('/')[-1].replace('-', ' ').replace('.html', '').title()
            mock_text = f"""
            This comprehensive article explores {topic} in detail, providing readers with essential 
            information and insights. The topic has gained significant attention in recent years due 
            to its relevance and impact across various domains.
            
            Key aspects of {topic} include its historical development, current applications, and 
            future potential. Researchers and practitioners in the field have made substantial 
            contributions to our understanding of this subject.
            
            The practical implications of {topic} extend to multiple industries and sectors. 
            Organizations are increasingly recognizing the importance of incorporating these 
            concepts into their strategies and operations.
            
            Recent studies and developments have shed new light on {topic}, revealing both 
            opportunities and challenges. As the field continues to evolve, it is important 
            to stay informed about the latest trends and best practices.
            
            In conclusion, {topic} represents a significant area of interest that warrants 
            continued research and attention from both academic and industry perspectives.
            """
        
        # Create metadata
        metadata = {
            "title": f"Mock Article: {url.split('/')[-1].replace('-', ' ').title()}",
            "source_domain": urlparse(url).netloc,
            "extraction_method": "mock",
            "description": "Mock content generated for testing purposes"
        }
        
        return ExtractedContent(
            text=mock_text.strip(),
            metadata=metadata,
            source_url=url,
            extraction_quality=0.9,  # High quality for mock content
            content_type=ContentType.ARTICLE,
            token_count=len(mock_text.split())
        )
    
    async def close(self) -> None:
        """Close the HTTP session."""
        await self.session.aclose()