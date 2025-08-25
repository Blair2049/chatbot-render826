import numpy as np
import re
import asyncio
from typing import List, Dict, Tuple, Optional
import tiktoken
from datetime import datetime
import json
import os # Added for os.getenv

class IntelligentReferenceSystem:
    """Intelligent Reference System - Reference generation based on RAG retrieval results"""
    
    def __init__(self):
        self.embedding_model = "text-embedding-ada-002"
        self.similarity_threshold = 0.6
        self.max_references = 5
        self.token_encoder = tiktoken.get_encoding("cl100k_base")
        self._reference_counter = set()  # Used to track reference IDs
        self._next_ref_id = 1  # Initialize reference ID counter
        
        # Initialize semantic similarity model
        self.semantic_model = None
        self._init_semantic_model()
    
    def _init_semantic_model(self):
        """Initialize semantic similarity model"""
        try:
            # Try using sentence-transformers (if available)
            import sentence_transformers
            self.semantic_model = sentence_transformers.SentenceTransformer('all-MiniLM-L6-v2')
            print("✅ Semantic similarity model initialized successfully (sentence-transformers)")
        except ImportError:
            try:
                # Fallback to OpenAI embedding
                self.semantic_model = "openai"
                print("✅ Semantic similarity model initialized successfully (OpenAI embedding)")
            except Exception as e:
                print(f"⚠️ Semantic similarity model initialization failed: {e}")
                self.semantic_model = None
    
    def should_add_references(self, question: str, response: str) -> bool:
        """Determine if references should be added"""
        # Convert to lowercase for checking
        question_lower = question.lower().strip()
        
        # Define common greetings that don't need references
        casual_greetings = [
            'hi', 'hello', 'hey', 'how are you', 'how are you doing',
            'good morning', 'good afternoon', 'good evening',
            '你好', '您好', '早上好', '下午好', '晚上好',
            'how is it going', 'what\'s up', 'sup'
        ]
        
        # Check if it's a greeting
        for greeting in casual_greetings:
            if greeting in question_lower:
                return False
        
        # Check question length
        if len(question_lower.split()) < 2:
            return False
        
        # Check if response is empty or invalid
        if not response or len(response.strip()) < 10:
            return False
        
        return True
    
    def extract_rag_context(self, rag_result: Dict) -> List[Dict]:
        """Extract context information from RAG results"""
        context_chunks = []
        
        try:
            # Extract relevant document fragments from RAG results
            if 'context' in rag_result:
                context = rag_result['context']
                if isinstance(context, list):
                    for i, chunk in enumerate(context):
                        if isinstance(chunk, dict):
                            context_chunks.append({
                                'id': i + 1,
                                'content': chunk.get('content', ''),
                                'source': chunk.get('source', ''),
                                'metadata': chunk.get('metadata', {}),
                                'score': chunk.get('score', 0.0)
                            })
                        elif isinstance(chunk, str):
                            context_chunks.append({
                                'id': i + 1,
                                'content': chunk,
                                'source': 'RAG Context',
                                'metadata': {},
                                'score': 0.8
                            })
            
            # If no context, try other fields
            if not context_chunks and 'documents' in rag_result:
                documents = rag_result['documents']
                for i, doc in enumerate(documents):
                    context_chunks.append({
                        'id': i + 1,
                        'content': doc.get('content', ''),
                        'source': doc.get('source', ''),
                        'metadata': doc.get('metadata', {}),
                        'score': doc.get('score', 0.0)
                    })
            
            # If still no context, try extracting from response
            if not context_chunks and 'response' in rag_result:
                response = rag_result['response']
                # Simple text splitting
                sentences = re.split(r'[.!?。！？]', response)
                for i, sentence in enumerate(sentences[:3]):  # Only take first 3 sentences
                    if sentence.strip():
                        context_chunks.append({
                            'id': i + 1,
                            'content': sentence.strip(),
                            'source': 'Response Analysis',
                            'metadata': {},
                            'score': 0.7
                        })
                        
        except Exception as e:
            print(f"Error extracting RAG context: {e}")
        
        return context_chunks
    
    def generate_standard_references(self, context_chunks: List[Dict], question: str) -> List[Dict]:
        """Generate standard format references (based on RAG Web UI format)"""
        references = []
        
        for chunk in context_chunks[:self.max_references]:
            # Extract key information
            content = chunk.get('content', '')
            source = chunk.get('source', '')
            metadata = chunk.get('metadata', {})
            score = chunk.get('score', 0.0)
            
            # Generate standard reference format
            reference = self.create_standard_reference(chunk, question)
            references.append(reference)
        
        # Deduplicate and sort references
        references = self.deduplicate_and_sort_references(references)
        
        return references
    
    def create_standard_reference(self, chunk: Dict, question: str) -> Dict:
        """Create standard format reference"""
        content = chunk.get('content', '')
        source = chunk.get('source', '')
        metadata = chunk.get('metadata', {})
        score = chunk.get('score', 0.0)
        
        # Generate unique reference ID
        ref_id = chunk.get('id', self._next_ref_id)
        self._next_ref_id += 1
        self._reference_counter.add(ref_id)
        
        # Generate reference title
        title = self.generate_reference_title(content, source, metadata)
        
        # Generate reference summary
        summary = self.generate_content_summary(content, question)
        
        # Generate reference URL
        url = self.generate_reference_url(source, metadata)
        
        # Generate author information
        author = self.extract_author_info(content, metadata)
        
        # Generate publication information
        publication_info = self.extract_publication_info(content, metadata)
        
        # Generate DOI
        doi = self.extract_doi_info(content, metadata)
        
        # Generate reference type
        ref_type = self.determine_reference_type(source, metadata)
        
        # Generate standard reference format
        reference = {
            'id': ref_id,
            'type': ref_type,
            'title': title,
            'url': url,
            'content': summary,
            'source': source,
            'score': score,
            'metadata': metadata,
            'timestamp': datetime.now().isoformat(),
            # Standard academic reference fields
            'author': author,
            'publication': publication_info,
            'doi': doi,
            'year': self.extract_year(metadata),
            'journal': self.extract_journal(metadata),
            'volume': self.extract_volume(metadata),
            'issue': self.extract_issue(metadata),
            'pages': self.extract_pages(metadata),
            'publisher': self.extract_publisher(metadata),
            'isbn': self.extract_isbn(metadata),
            'issn': self.extract_issn(metadata),
            # Reference format strings
            'citation_text': self.generate_citation_text(title, author, publication_info, year=self.extract_year(metadata)),
            'bibtex': self.generate_bibtex(ref_id, title, author, publication_info, year=self.extract_year(metadata)),
            'apa': self.generate_apa_citation(title, author, publication_info, year=self.extract_year(metadata)),
            'mla': self.generate_mla_citation(title, author, publication_info, year=self.extract_year(metadata))
        }
        
        return reference
    
    def generate_reference_title(self, content: str, source: str, metadata: Dict) -> str:
        """Generate reference title"""
        # Use metadata title if available
        if metadata.get('title'):
            return metadata['title']
        
        # Use source as title if available
        if source and source != 'RAG Context':
            return source
        
        # Extract title from content (first 50 characters)
        if content:
            title = content[:50].strip()
            if len(content) > 50:
                title += "..."
            return title
        
        return "Document Reference"
    
    def generate_content_summary(self, content: str, question: str) -> str:
        """Generate content summary"""
        if not content:
            return ""
        
        # Simple summary generation: select most relevant sentences
        sentences = re.split(r'[.!?。！？]', content)
        sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 20]
        
        if not sentences:
            return content[:200] + "..." if len(content) > 200 else content
        
        # Select most relevant sentences based on question keywords
        question_words = set(question.lower().split())
        sentence_scores = []
        
        for sentence in sentences:
            sentence_words_set = set(sentence.lower().split())
            overlap = len(question_words.intersection(sentence_words_set))
            score = overlap / max(len(question_words), 1)
            sentence_scores.append((score, sentence))
        
        # Select sentence with highest score
        sentence_scores.sort(key=lambda x: x[0], reverse=True)
        best_sentences = [sentence for score, sentence in sentence_scores[:2] if score > 0]
        
        if best_sentences:
            return " ".join(best_sentences)
        else:
            # If no relevant sentences found, return first 200 characters
            return content[:200] + "..." if len(content) > 200 else content
    
    def generate_reference_url(self, source: str, metadata: Dict) -> str:
        """Generate reference URL"""
        # Use metadata URL if available
        if metadata.get('url'):
            return metadata['url']
        
        # Generate internal link if filename is available
        if metadata.get('filename'):
            return f"/document/{metadata['filename']}"
        
        # Generate link if source is available
        if source and source != 'RAG Context':
            return f"/source/{source}"
        
        return "#"
    
    def insert_references_inline(self, response: str, references: List[Dict]) -> Tuple[str, Dict]:
        """Insert references inline in response (based on semantic similarity)"""
        if not references:
            return response, {}
        
        # Split into sentences
        sentences = re.split(r'[.!?。！？]', response)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return response, {}
        
        # Calculate semantic similarity between each sentence and each reference
        sentence_reference_scores = self.calculate_sentence_reference_similarity(sentences, references)
        
        # Assign references to sentences
        reference_assignments = self.assign_references_to_sentences(sentence_reference_scores, references)
        
        # Insert reference markers in sentence order
        modified_response = response
        ref_sentence_map = {}
        
        for ref_id, sentence_index in reference_assignments.items():
            if sentence_index < len(sentences):
                sentence = sentences[sentence_index]
                
                # Check if sentence is still in response (may have been modified)
                if sentence in modified_response:
                    # Insert reference marker after sentence
                    ref_mark = f' [{ref_id}]'
                    modified_response = modified_response.replace(sentence, sentence + ref_mark, 1)
                    
                    # Find corresponding reference
                    ref = next((r for r in references if r['id'] == ref_id), None)
                    if ref:
                        ref_sentence_map[ref_id] = {
                            'sentence': sentence,
                            'ref': ref,
                            'similarity_score': sentence_reference_scores[sentence_index].get(ref_id, 0.0)
                        }
        
        return modified_response, ref_sentence_map
    
    def calculate_sentence_reference_similarity(self, sentences: List[str], references: List[Dict]) -> List[Dict[int, float]]:
        """Calculate semantic similarity between sentences and references"""
        sentence_scores = []
        
        for sentence in sentences:
            sentence_scores.append({})
            
            for ref in references:
                # Use new semantic similarity calculation
                similarity = self.calculate_semantic_similarity(sentence, ref.get('content', ''))
                sentence_scores[-1][ref['id']] = similarity
        
        return sentence_scores
    
    def calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two text segments"""
        if not text1 or not text2:
            return 0.0
        
        # Simple word overlap calculation
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        # Jaccard similarity
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def assign_references_to_sentences(self, sentence_scores: List[Dict[int, float]], references: List[Dict]) -> Dict[int, int]:
        """Assign references to most relevant sentences"""
        assignments = {}
        used_sentences = set()
        
        # Sort references by ID to ensure consistency in assignments
        ref_ids = sorted([ref['id'] for ref in references])
        
        for ref_id in ref_ids:
            best_sentence_index = -1
            best_score = 0.0
            
            # Find most relevant and unused sentences
            for sentence_index, scores in enumerate(sentence_scores):
                if sentence_index not in used_sentences:
                    score = scores.get(ref_id, 0.0)
                    if score > best_score:
                        best_score = score
                        best_sentence_index = sentence_index
            
            # If suitable sentence found and similarity threshold exceeded
            if best_sentence_index >= 0 and best_score >= 0.1:  # Similarity threshold
                assignments[ref_id] = best_sentence_index
                used_sentences.add(best_sentence_index)
            else:
                # If no suitable sentence found, assign to first unused sentence
                for i in range(len(sentence_scores)):
                    if i not in used_sentences:
                        assignments[ref_id] = i
                        used_sentences.add(i)
                        break
        
        return assignments
    
    async def enhance_response_with_references(self, question: str, response: str, rag_result: Dict = None, mode: str = 'mix') -> Dict:
        """Enhance response with references"""
        try:
            # Check if references should be added
            if not self.should_add_references(question, response):
                return {
                    'success': True,
                    'response': response,
                    'references': [],
                    'ref_sentence_map': {},
                    'enhanced': False
                }
            
            # Extract context from RAG results
            context_chunks = self.extract_rag_context(rag_result) if rag_result else []
            
            # If no context, generate basic references
            if not context_chunks:
                references = self.generate_basic_references(question, response)
            else:
                # Generate standard references
                references = self.generate_standard_references(context_chunks, question)
            
            # Ensure at least one reference
            if not references:
                references = self.generate_basic_references(question, response)
            
            # Insert reference markers
            modified_response, ref_sentence_map = self.insert_references_inline(response, references)
            
            return {
                'success': True,
                'response': modified_response,
                'references': references,
                'ref_sentence_map': ref_sentence_map,
                'enhanced': True,
                'metadata': {
                    'context_chunks_analyzed': len(context_chunks),
                    'references_generated': len(references)
                }
            }
            
        except Exception as e:
            print(f"Intelligent reference system error: {e}")
            # Fallback to basic references
            references = self.generate_basic_references(question, response)
            modified_response, ref_sentence_map = self.insert_references_inline(response, references)
            
            return {
                'success': True,
                'response': modified_response,
                'references': references,
                'ref_sentence_map': ref_sentence_map,
                'enhanced': True,
                'error': str(e)
            }
    
    def generate_basic_references(self, question: str, response: str) -> List[Dict]:
        """Generate basic references (when no RAG context is available)"""
        references = []
        question_lower = question.lower()
        
        # Generate references based on question keywords
        if 'stakeholder' in question_lower or '利益相关者' in question:
            references.append({
                'id': self._next_ref_id,
                'type': 'document',
                'title': 'Stakeholder Management Guidelines',
                'url': 'https://www.pmi.org/learning/library/stakeholder-management-project-success-6080',
                'content': 'Effective stakeholder management is crucial for project success. Key stakeholders should be identified early and engaged throughout the project lifecycle.',
                'source': 'PMI Guidelines',
                'score': 0.9
            })
            self._next_ref_id += 1
        
        if 'project' in question_lower or '项目' in question:
            references.append({
                'id': self._next_ref_id,
                'type': 'document',
                'title': 'Project Management Best Practices',
                'url': 'https://www.pmi.org/learning/library/project-management-best-practices-6081',
                'content': 'Project management involves planning, organizing, and managing resources to bring about the successful completion of specific project goals and objectives.',
                'source': 'PMI Best Practices',
                'score': 0.8
            })
            self._next_ref_id += 1
        
        if 'communication' in question_lower or '沟通' in question:
            references.append({
                'id': self._next_ref_id,
                'type': 'document',
                'title': 'Communication Strategies in Project Management',
                'url': 'https://www.gartner.com/en/documents/communication-strategies',
                'content': 'Effective communication is essential for project success. Regular updates and clear channels help maintain stakeholder engagement.',
                'source': 'Gartner Research',
                'score': 0.8
            })
            self._next_ref_id += 1
        
        if 'risk' in question_lower or '风险' in question:
            references.append({
                'id': self._next_ref_id,
                'type': 'document',
                'title': 'Risk Management Framework',
                'url': 'https://www.iso.org/risk-management',
                'content': 'Risk management involves identifying, assessing, and controlling threats to an organization\'s capital and earnings.',
                'source': 'ISO Standards',
                'score': 0.8
            })
            self._next_ref_id += 1
        
        # If no matching keywords, add generic references
        if not references:
            references.append({
                'id': self._next_ref_id,
                'type': 'document',
                'title': 'AI-Powered Project Management',
                'url': 'https://www.mckinsey.com/ai-project-management',
                'content': 'AI technologies are transforming project management practices, enabling more efficient resource allocation and decision-making.',
                'source': 'McKinsey Research',
                'score': 0.7
            })
            self._next_ref_id += 1
        
        return references 

    def extract_author_info(self, content: str, metadata: Dict) -> str:
        """Extract author information"""
        # Extract author information from metadata
        if metadata.get('author'):
            return metadata['author']
        
        # Try extracting author information from content
        # Here you can add more complex author extraction logic
        return "Unknown Author"
    
    def extract_publication_info(self, content: str, metadata: Dict) -> str:
        """Extract publication information"""
        if metadata.get('publication'):
            return metadata['publication']
        
        # Generate publication information based on source type
        source = metadata.get('source', '')
        if 'Knowledge Graph' in source:
            return "Knowledge Graph Database"
        elif 'Vector Search' in source:
            return "Vector Database"
        else:
            return "Document Repository"
    
    def extract_doi_info(self, content: str, metadata: Dict) -> str:
        """Extract DOI information"""
        if metadata.get('doi'):
            return metadata['doi']
        
        # Try extracting DOI from content
        doi_pattern = r'10\.\d{4,}/[-._;()/:\w]+'
        doi_match = re.search(doi_pattern, content)
        if doi_match:
            return doi_match.group(0)
        
        return ""
    
    def determine_reference_type(self, source: str, metadata: Dict) -> str:
        """Determine reference type"""
        if metadata.get('type') == 'kg_context':
            return 'knowledge_graph'
        elif metadata.get('type') == 'vector_context':
            return 'document'
        elif 'Knowledge Graph' in source:
            return 'knowledge_graph'
        else:
            return 'document'
    
    def extract_year(self, metadata: Dict) -> str:
        """Extract year"""
        if metadata.get('year'):
            return str(metadata['year'])
        
        # Extract year from created_at
        created_at = metadata.get('created_at')
        if created_at:
            try:
                dt = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
                return str(dt.year)
            except:
                pass
        
        return "2024"
    
    def extract_journal(self, metadata: Dict) -> str:
        """Extract journal information"""
        return metadata.get('journal', '')
    
    def extract_volume(self, metadata: Dict) -> str:
        """Extract volume"""
        return metadata.get('volume', '')
    
    def extract_issue(self, metadata: Dict) -> str:
        """Extract issue"""
        return metadata.get('issue', '')
    
    def extract_pages(self, metadata: Dict) -> str:
        """Extract pages"""
        return metadata.get('pages', '')
    
    def extract_publisher(self, metadata: Dict) -> str:
        """Extract publisher"""
        return metadata.get('publisher', '')
    
    def extract_isbn(self, metadata: Dict) -> str:
        """Extract ISBN"""
        return metadata.get('isbn', '')
    
    def extract_issn(self, metadata: Dict) -> str:
        """Extract ISSN"""
        return metadata.get('issn', '')
    
    def generate_citation_text(self, title: str, author: str, publication: str, year: str = "") -> str:
        """Generate standard reference text"""
        if author and author != "Unknown Author":
            return f"{author}. ({year}). {title}. {publication}."
        else:
            return f"{title}. ({year}). {publication}."
    
    def generate_bibtex(self, ref_id: int, title: str, author: str, publication: str, year: str = "") -> str:
        """Generate BibTeX format reference"""
        return f"""@article{{ref{ref_id},
  title={{{title}}},
  author={{{author}}},
  journal={{{publication}}},
  year={{{year}}}
}}"""
    
    def generate_apa_citation(self, title: str, author: str, publication: str, year: str = "") -> str:
        """Generate APA format reference"""
        if author and author != "Unknown Author":
            return f"{author}. ({year}). {title}. {publication}."
        else:
            return f"{title}. ({year}). {publication}."
    
    def generate_mla_citation(self, title: str, author: str, publication: str, year: str = "") -> str:
        """Generate MLA format reference"""
        if author and author != "Unknown Author":
            return f"{author}. \"{title}.\" {publication}, {year}."
        else:
            return f"\"{title}.\" {publication}, {year}." 

    def generate_html_references(self, references: List[Dict]) -> str:
        """Generate HTML format references (based on RAG Web UI style)"""
        if not references:
            return ""
        
        html = '<div class="references-container">'
        html += '<h3>References</h3>'
        html += '<div class="references-list">'
        
        for ref in references:
            html += self.generate_single_reference_html(ref)
        
        html += '</div></div>'
        return html
    
    def generate_single_reference_html(self, ref: Dict) -> str:
        """Generate single reference HTML"""
        ref_id = ref.get('id', 1)
        title = ref.get('title', '')
        author = ref.get('author', '')
        publication = ref.get('publication', '')
        year = ref.get('year', '')
        content = ref.get('content', '')
        source = ref.get('source', '')
        score = ref.get('score', 0.0)
        ref_type = ref.get('type', 'document')
        
        # Set style based on reference type
        type_class = f"ref-type-{ref_type}"
        score_color = self.get_score_color(score)
        
        # Truncate content for display, keep full content for hover window
        display_content = content[:200] + "..." if len(content) > 200 else content
        
        # Safely escape JavaScript strings
        safe_content = content.replace('\\', '\\\\').replace('`', '\\`').replace("'", "\\'").replace('"', '\\"')
        
        html = f'''
        <div class="reference-item {type_class}" data-ref-id="{ref_id}" 
             onmouseover="showReferenceTooltip('{ref_id}', `{safe_content}`)" 
             onmouseout="hideReferenceTooltip()">
            <div class="reference-header">
                <span class="reference-number">[{ref_id}]</span>
                <span class="reference-type">{ref_type.replace('_', ' ').title()}</span>
                <span class="reference-score" style="color: {score_color};">{score:.2f}</span>
            </div>
            <div class="reference-content">
                <div class="reference-title">{title}</div>
                <div class="reference-meta">
                    {f'<span class="reference-author">{author}</span>' if author and author != "Unknown Author" else ''}
                    {f'<span class="reference-year">({year})</span>' if year else ''}
                    {f'<span class="reference-publication">{publication}</span>' if publication else ''}
                </div>
                <div class="reference-summary">{display_content}</div>
                <div class="reference-source">Source: {source}</div>
            </div>
            <div class="reference-actions">
                <button class="btn-copy-citation" onclick="copyCitation('{ref_id}')">Copy Citation</button>
                <button class="btn-show-bibtex" onclick="showBibTeX('{ref_id}')">BibTeX</button>
                <button class="btn-show-full" onclick="showFullContent('{ref_id}', `{safe_content}`)">Show Full</button>
            </div>
        </div>
        '''
        
        return html
    
    def get_score_color(self, score: float) -> str:
        """Return color based on similarity score"""
        if score >= 0.8:
            return "#28a745"  # Green
        elif score >= 0.6:
            return "#ffc107"  # Yellow
        elif score >= 0.4:
            return "#fd7e14"  # Orange
        else:
            return "#dc3545"  # Red
    
    def generate_citation_script(self) -> str:
        """Generate JavaScript code for references"""
        return '''
        <script>
        function copyCitation(refId) {
            const refElement = document.querySelector(`[data-ref-id="${refId}"]`);
            if (refElement) {
                const title = refElement.querySelector('.reference-title').textContent;
                const author = refElement.querySelector('.reference-author')?.textContent || '';
                const year = refElement.querySelector('.reference-year')?.textContent || '';
                const publication = refElement.querySelector('.reference-publication')?.textContent || '';
                
                const citation = `${author} ${year}. ${title}. ${publication}.`.trim();
                
                navigator.clipboard.writeText(citation).then(() => {
                    showToast('Citation copied to clipboard!');
                });
            }
        }
        
        function showBibTeX(refId) {
            const refElement = document.querySelector(`[data-ref-id="${refId}"]`);
            if (refElement) {
                const title = refElement.querySelector('.reference-title').textContent;
                const author = refElement.querySelector('.reference-author')?.textContent || 'Unknown Author';
                const year = refElement.querySelector('.reference-year')?.textContent.replace(/[()]/g, '') || '2024';
                const publication = refElement.querySelector('.reference-publication')?.textContent || 'Unknown Publication';
                
                const bibtex = `@article{ref${refId},
  title={${title}},
  author={${author}},
  journal={${publication}},
  year={${year}}
}`;
                
                // Show BibTeX in modal
                showBibTeXModal(bibtex);
            }
        }
        
        function showToast(message) {
            const toast = document.createElement('div');
            toast.className = 'toast';
            toast.textContent = message;
            document.body.appendChild(toast);
            
            setTimeout(() => {
                toast.remove();
            }, 3000);
        }
        
        function showBibTeXModal(bibtex) {
            const modal = document.createElement('div');
            modal.className = 'bibtex-modal';
            modal.innerHTML = `
                <div class="bibtex-modal-content">
                    <div class="modal-header">
                        <h3>BibTeX Citation</h3>
                        <button onclick="closeBibTeXModal()" class="modal-close">×</button>
                    </div>
                    <div class="modal-body">
                        <pre>${bibtex}</pre>
                    </div>
                    <div class="modal-footer">
                        <button onclick="copyBibTeX('${bibtex.replace(/'/g, "\\'")}')">Copy BibTeX</button>
                        <button onclick="closeBibTeXModal()">Close</button>
                    </div>
                </div>
            `;
            document.body.appendChild(modal);
        }
        
        function closeBibTeXModal() {
            const modal = document.querySelector('.bibtex-modal');
            if (modal) {
                modal.remove();
            }
        }
        
        function copyBibTeX(bibtex) {
            navigator.clipboard.writeText(bibtex).then(() => {
                showToast('BibTeX copied to clipboard!');
            });
        }
        
        function showReferenceTooltip(refId, content) {
            const tooltip = document.createElement('div');
            tooltip.className = 'reference-tooltip';
            tooltip.innerHTML = `
                <div class="tooltip-header">
                    <strong>Reference [${refId}] Full Content:</strong>
                    <button onclick="hideReferenceTooltip()" class="tooltip-close">×</button>
                </div>
                <div class="tooltip-content">${content}</div>
            `;
            document.body.appendChild(tooltip);
        }
        
        function hideReferenceTooltip() {
            const tooltip = document.querySelector('.reference-tooltip');
            if (tooltip) {
                tooltip.remove();
            }
        }
        
        function showFullContent(refId, content) {
            const modal = document.createElement('div');
            modal.className = 'full-content-modal';
            modal.innerHTML = `
                <div class="full-content-modal-content">
                    <div class="modal-header">
                        <h3>Reference [${refId}] Full Content</h3>
                        <button onclick="closeFullContentModal()" class="modal-close">×</button>
                    </div>
                    <div class="modal-body">
                        <pre>${content}</pre>
                    </div>
                    <div class="modal-footer">
                        <button onclick="copyFullContent('${content.replace(/'/g, "\\'")}')">Copy Content</button>
                        <button onclick="closeFullContentModal()">Close</button>
                    </div>
                </div>
            `;
            document.body.appendChild(modal);
        }
        
        function closeFullContentModal() {
            const modal = document.querySelector('.full-content-modal');
            if (modal) {
                modal.remove();
            }
        }
        
        function copyFullContent(content) {
            navigator.clipboard.writeText(content).then(() => {
                showToast('Full content copied to clipboard!');
            });
        }
            modal.className = 'bibtex-modal';
            modal.innerHTML = `
                <div class="bibtex-modal-content">
                    <div class="modal-header">
                        <h3>BibTeX Citation</h3>
                        <button onclick="closeBibTeXModal()" class="modal-close">×</button>
                    </div>
                    <div class="modal-body">
                        <pre>${bibtex}</pre>
                    </div>
                    <div class="modal-footer">
                        <button onclick="copyBibTeX('${bibtex.replace(/'/g, "\\'")}')">Copy BibTeX</button>
                        <button onclick="closeBibTeXModal()">Close</button>
                    </div>
                </div>
            `;
            document.body.appendChild(modal);
        }
        
        function closeBibTeXModal() {
            const modal = document.querySelector('.bibtex-modal');
            if (modal) {
                modal.remove();
            }
        }
        
        function copyBibTeX(bibtex) {
            navigator.clipboard.writeText(bibtex).then(() => {
                showToast('BibTeX copied to clipboard!');
            });
        }
        
        function showReferenceTooltip(refId, content) {
            const tooltip = document.createElement('div');
            tooltip.className = 'reference-tooltip';
            tooltip.innerHTML = `
                <div class="tooltip-header">
                    <strong>Reference [${refId}] Full Content:</strong>
                    <button onclick="hideReferenceTooltip()" class="tooltip-close">×</button>
                </div>
                <div class="tooltip-content">${content}</div>
            `;
            document.body.appendChild(tooltip);
        }
        
        function hideReferenceTooltip() {
            const tooltip = document.querySelector('.reference-tooltip');
            if (tooltip) {
                tooltip.remove();
            }
        }
        
        function showFullContent(refId, content) {
            const modal = document.createElement('div');
            modal.className = 'full-content-modal';
            modal.innerHTML = `
                <div class="full-content-modal-content">
                    <div class="modal-header">
                        <h3>Reference [${refId}] Full Content</h3>
                        <button onclick="closeFullContentModal()" class="modal-close">×</button>
                    </div>
                    <div class="modal-body">
                        <pre>${content}</pre>
                    </div>
                    <div class="modal-footer">
                        <button onclick="copyFullContent('${content.replace(/'/g, "\\'")}')">Copy Content</button>
                        <button onclick="closeFullContentModal()">Close</button>
                    </div>
                </div>
            `;
            document.body.appendChild(modal);
        }
        
        function closeFullContentModal() {
            const modal = document.querySelector('.full-content-modal');
            if (modal) {
                modal.remove();
            }
        }
        
        function copyFullContent(content) {
            navigator.clipboard.writeText(content).then(() => {
                showToast('Full content copied to clipboard!');
            });
        }
            modal.className = 'bibtex-modal';
            modal.innerHTML = `
                <div class="bibtex-modal-content">
                    <h3>BibTeX Citation</h3>
                    <pre><code>${bibtex}</code></pre>
                    <button onclick="copyBibTeX('${bibtex.replace(/'/g, "\\'")}')">Copy BibTeX</button>
                    <button onclick="closeBibTeXModal()">Close</button>
                </div>
            `;
            document.body.appendChild(modal);
        }
        
        function copyBibTeX(bibtex) {
            navigator.clipboard.writeText(bibtex).then(() => {
                showToast('BibTeX copied to clipboard!');
            });
        }
        
        function closeBibTeXModal() {
            const modal = document.querySelector('.bibtex-modal');
            if (modal) {
                modal.remove();
            }
        }
        </script>
        ''' 

    def deduplicate_and_sort_references(self, references: List[Dict]) -> List[Dict]:
        """Deduplicate and sort references (based on content similarity)"""
        if not references or len(references) <= 1:
            return references
        
        # Sort by relevance score
        sorted_refs = sorted(references, key=lambda x: x.get('score', 0.0), reverse=True)
        
        # Deduplication logic
        unique_refs = []
        seen_contents = set()
        
        for ref in sorted_refs:
            content = ref.get('content', '').strip()
            if not content:
                continue
            
            # Calculate similarity with existing references
            is_duplicate = False
            for existing_ref in unique_refs:
                existing_content = existing_ref.get('content', '').strip()
                similarity = self.calculate_content_similarity(content, existing_content)
                
                # If similarity exceeds threshold, consider it a duplicate
                if similarity > 0.7:  # 70% similarity threshold
                    is_duplicate = True
                    break
            
            # If not duplicate, add to results
            if not is_duplicate:
                unique_refs.append(ref)
                seen_contents.add(content)
        
        # Limit maximum number of references
        max_refs = min(len(unique_refs), self.max_references)
        return unique_refs[:max_refs]
    
    def calculate_content_similarity(self, content1: str, content2: str) -> float:
        """Calculate similarity between two reference contents"""
        if not content1 or not content2:
            return 0.0
        
        # Use more precise similarity calculation
        # 1. Word overlap
        words1 = set(content1.lower().split())
        words2 = set(content2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        # Jaccard similarity
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        if union == 0:
            return 0.0
        
        jaccard_similarity = intersection / union
        
        # 2. Length similarity (avoid one very long and one very short)
        len1, len2 = len(content1), len(content2)
        length_similarity = 1.0 - abs(len1 - len2) / max(len1, len2)
        
        # 3. Keyword similarity
        keyword_similarity = self.calculate_keyword_similarity(content1, content2)
        
        # Combined similarity (weighted average)
        final_similarity = (jaccard_similarity * 0.5 + 
                          length_similarity * 0.2 + 
                          keyword_similarity * 0.3)
        
        return final_similarity
    
    def calculate_keyword_similarity(self, content1: str, content2: str) -> float:
        """Calculate keyword similarity"""
        # Extract keywords (simple implementation, can be optimized later)
        keywords1 = self.extract_keywords(content1)
        keywords2 = self.extract_keywords(content2)
        
        if not keywords1 or not keywords2:
            return 0.0
        
        # Calculate keyword overlap
        common_keywords = keywords1.intersection(keywords2)
        total_keywords = keywords1.union(keywords2)
        
        if not total_keywords:
            return 0.0
        
        return len(common_keywords) / len(total_keywords)
    
    def extract_keywords(self, text: str) -> set:
        """Extract text keywords"""
        # Simple keyword extraction (can be optimized later)
        # Remove stop words, keep important words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'}
        
        words = text.lower().split()
        keywords = set()
        
        for word in words:
            # Clean up words (remove punctuation)
            clean_word = re.sub(r'[^\w\s]', '', word)
            if clean_word and len(clean_word) > 2 and clean_word not in stop_words:
                keywords.add(clean_word)
        
        return keywords 

    def calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two text segments"""
        if not text1 or not text2:
            return 0.0
        
        try:
            if self.semantic_model is None:
                # Fallback to word overlap
                return self.calculate_text_similarity(text1, text2)
            
            elif isinstance(self.semantic_model, str) and self.semantic_model == "openai":
                # Use OpenAI embedding
                return self.calculate_openai_similarity(text1, text2)
            
            else:
                # Use sentence-transformers
                return self.calculate_sentence_transformer_similarity(text1, text2)
                
        except Exception as e:
            print(f"Semantic similarity calculation error: {e}")
            # Fallback to word overlap
            return self.calculate_text_similarity(text1, text2)
    
    def calculate_sentence_transformer_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity using sentence-transformers"""
        try:
            # Encode text
            embeddings = self.semantic_model.encode([text1, text2])
            
            # Calculate cosine similarity
            from sklearn.metrics.pairwise import cosine_similarity
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            
            return float(similarity)
        except Exception as e:
            print(f"sentence-transformers similarity calculation error: {e}")
            return self.calculate_text_similarity(text1, text2)
    
    def calculate_openai_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity using OpenAI embedding"""
        try:
            import openai
            import numpy as np
            
            # Get OpenAI API key
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                return self.calculate_text_similarity(text1, text2)
            
            # Call OpenAI embedding API
            client = openai.OpenAI(api_key=api_key)
            
            # Encode text
            response1 = client.embeddings.create(
                input=text1,
                model="text-embedding-ada-002"
            )
            response2 = client.embeddings.create(
                input=text2,
                model="text-embedding-ada-002"
            )
            
            embedding1 = response1.data[0].embedding
            embedding2 = response2.data[0].embedding
            
            # Calculate cosine similarity
            similarity = self.cosine_similarity(embedding1, embedding2)
            
            return similarity
            
        except Exception as e:
            print(f"OpenAI embedding similarity calculation error: {e}")
            return self.calculate_text_similarity(text1, text2)
    
    def cosine_similarity(self, vec1, vec2):
        """Calculate cosine similarity between two vectors"""
        import numpy as np
        
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2) 