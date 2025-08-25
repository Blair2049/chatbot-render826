import os
import json
import asyncio
import numpy as np
from datetime import datetime
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc
from lightrag.llm import openai_complete_if_cache, openai_embedding
import logging
import tiktoken

# Initialize token encoder
try:
    token_encoder = tiktoken.get_encoding("cl100k_base")
except:
    token_encoder = None

def calculate_tokens(text):
    """Calculate token count for text"""
    if token_encoder is None:
        return len(text) // 4  # Rough estimate
    return len(token_encoder.encode(text))

class DocumentProcessor:
    """Independent document processor, creating separate workspaces for each document"""
    
    def __init__(self, base_processed_dir="static/processed_docs"):
        self.base_processed_dir = base_processed_dir
        self.document_mapping = {}  # Document ID to working directory mapping
        self.load_document_mapping()
        
        # Set up logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def load_document_mapping(self):
        """Load document mapping relationships"""
        mapping_file = os.path.join(self.base_processed_dir, "document_mapping.json")
        if os.path.exists(mapping_file):
            try:
                with open(mapping_file, 'r', encoding='utf-8') as f:
                    self.document_mapping = json.load(f)
            except Exception as e:
                self.logger.error(f"Failed to load document mapping: {e}")
                self.document_mapping = {}
    
    def save_document_mapping(self):
        """Save document mapping relationships"""
        os.makedirs(self.base_processed_dir, exist_ok=True)
        mapping_file = os.path.join(self.base_processed_dir, "document_mapping.json")
        try:
            with open(mapping_file, 'w', encoding='utf-8') as f:
                json.dump(self.document_mapping, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.error(f"Failed to save document mapping: {e}")
    
    def get_document_working_dir(self, doc_id):
        """Get document working directory"""
        return os.path.join(self.base_processed_dir, doc_id)
    
    def is_document_processed(self, doc_id):
        """Check if document is processed"""
        # Special handling for gasproject (global RAG system)
        if doc_id == 'gasproject':
            return os.path.exists('stakeholder_management_rag_sync/kv_store_doc_status.json')
        
        # Check new system documents
        working_dir = self.get_document_working_dir(doc_id)
        status_file = os.path.join(working_dir, "kv_store_doc_status.json")
        return os.path.exists(status_file)
    
    async def llm_model_func(self, prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs) -> str:
        """LLM model function - consistent with 721.1"""
        try:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                return "Error: API key not set. Please set OPENAI_API_KEY in environment variables."
            if not api_key.startswith("sk-"):
                return "Error: API key format incorrect, should start with 'sk-'."
            
            # Ensure API key is not truncated
            if len(api_key) < 100:
                return "Error: API key length too short, may be truncated. Please check environment variable settings."
            
            # Clean up key by removing spaces, but keep full key
            api_key = api_key.strip()
            
            # Add token limit to prevent exceeding 128,000 tokens
            max_total_tokens = 120000  # Leave space for output
            total_tokens = calculate_tokens(prompt)
            
            if system_prompt:
                total_tokens += calculate_tokens(system_prompt)
            
            for msg in history_messages:
                if isinstance(msg, dict):
                    total_tokens += calculate_tokens(msg.get('content', ''))
                else:
                    total_tokens += calculate_tokens(str(msg))
            
            if total_tokens > max_total_tokens:
                print(f"⚠️  Total token count ({total_tokens}) exceeds limit ({max_total_tokens}), truncating")
                # Truncate prompt
                max_prompt_tokens = max_total_tokens - 10000  # Leave space for other content
                truncated_prompt = token_encoder.decode(token_encoder.encode(prompt)[:max_prompt_tokens])
                prompt = truncated_prompt + "\n\n[Prompt content truncated]"
                print(f"✅ Prompt truncated, current token count: {calculate_tokens(prompt)}")
            
            return await openai_complete_if_cache(
                "gpt-4o-mini",
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                api_key=api_key,
                **kwargs
            )
        except Exception as e:
            print(f"LLM call error: {e}")
            error_str = str(e).lower()
            if "invalid_api_key" in error_str or "incorrect api key" in error_str:
                return "Error: API key invalid or format incorrect. Please check OPENAI_API_KEY in environment variables."
            elif "401" in error_str:
                return "Error: API authentication failed. Please check API key is correct."
            elif "invalid_request_error" in error_str:
                return "Error: API request invalid. Please check API key format."
            else:
                return f"Sorry, technical issue occurred while processing your request: {str(e)}"
    
    async def embedding_func(self, texts: list[str]) -> np.ndarray:
        """Embedding function - consistent with 721.1"""
        try:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                print("Warning: API key not set, using zero vector")
                return np.zeros((len(texts), 1536))
            
            # Ensure API key is not truncated
            if len(api_key) < 100:
                print("Warning: API key length too short, may be truncated")
                return np.zeros((len(texts), 1536))
            
            # Clean up key by removing spaces, but keep full key
            api_key = api_key.strip()
            
            # Add token limit to prevent exceeding 300,000 tokens
            max_tokens_per_text = 8000  # Set maximum token count for each text
            processed_texts = []
            
            for text in texts:
                text_tokens = calculate_tokens(text)
                if text_tokens > max_tokens_per_text:
                    print(f"⚠️  Text token count ({text_tokens}) exceeds limit ({max_tokens_per_text}), truncating")
                    truncated_text = token_encoder.decode(token_encoder.encode(text)[:max_tokens_per_text])
                    processed_texts.append(truncated_text + "\n[Text truncated]")
                else:
                    processed_texts.append(text)
            
            return await openai_embedding(
                processed_texts,
                model="text-embedding-ada-002",
                api_key=api_key
            )
        except Exception as e:
            print(f"Embedding call error: {e}")
            # Return zero vector as fallback
            return np.zeros((len(texts), 1536))
    
    async def process_document(self, doc_id, file_path):
        """Process single document - consistent with MyProject processing flow"""
        try:
            self.logger.info(f"Starting to process document: {doc_id}")
            
            # Ensure API key is set
            try:
                from api_key_config import setup_api_key, verify_api_key
                setup_api_key()
                verify_api_key()
            except ImportError:
                self.logger.warning("Failed to import API key configuration")
            
            # Create working directory
            working_dir = self.get_document_working_dir(doc_id)
            os.makedirs(working_dir, exist_ok=True)
            
            # Read document content - support PDF and text files
            content = self.extract_text_from_file(file_path)
            
            # Initialize LightRAG - consistent with 721.1
            rag = LightRAG(
                working_dir=working_dir,
                llm_model_func=self.llm_model_func,
                embedding_func=EmbeddingFunc(
                    embedding_dim=1536,
                    max_token_size=8192,
                    func=self.embedding_func,
                ),
                addon_params={
                    "insert_batch_size": 4,
                    "language": "English",  # Change to English processing
                    "entity_types": ["stakeholder", "event"],  # Implement dual-color classification
                    "example_number": 3
                },
                enable_llm_cache=True,
                enable_llm_cache_for_entity_extract=True
            )
            
            # Process document - use same splitting method as MyProject
            self.logger.info(f"Inserting document into RAG system...")
            await rag.ainsert([content], split_by_character="\n#")
            
            # Update document mapping
            self.document_mapping[doc_id] = {
                "working_dir": working_dir,
                "file_path": file_path,
                "processed_at": datetime.now().isoformat(),
                "status": "processed"
            }
            self.save_document_mapping()
            
            # Generate knowledge graph files
            try:
                self.generate_graph_files(doc_id)
                self.logger.info(f"Knowledge graph file generation completed: {doc_id}")
            except Exception as e:
                self.logger.error(f"Failed to generate knowledge graph file: {e}")
            
            self.logger.info(f"Document {doc_id} processing completed")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to process document {doc_id}: {e}")
            return False
    
    def get_rag_instance(self, doc_id):
        """Get document's RAG instance - consistent with MyProject settings"""
        # Special handling for gasproject (global RAG system)
        if doc_id == 'gasproject':
            # Directly create global RAG instance, avoid circular import
            global_rag = LightRAG(
                working_dir="./stakeholder_management_rag_sync",
                llm_model_func=self.llm_model_func,
                embedding_func=EmbeddingFunc(
                    embedding_dim=1536,
                    max_token_size=8192,
                    func=self.embedding_func,
                ),
                addon_params={
                    "insert_batch_size": 4,
                    "language": "English",  # Change to English processing
                    "entity_types": ["stakeholder", "event"],  # Implement dual-color classification
                    "example_number": 3
                },
                enable_llm_cache=True,
                enable_llm_cache_for_entity_extract=True
            )
            return global_rag
        
        # Check if document is in new system
        if doc_id not in self.document_mapping:
            raise ValueError(f"Document {doc_id} not found or not processed")
        
        working_dir = self.document_mapping[doc_id]["working_dir"]
        
        # Create RAG instance - consistent with MyProject
        rag = LightRAG(
            working_dir=working_dir,
            llm_model_func=self.llm_model_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=1536,
                max_token_size=8192,
                func=self.embedding_func,
            ),
            addon_params={
                "insert_batch_size": 4,
                "language": "English",  # Change to English processing
                "entity_types": ["stakeholder", "event"],  # Implement dual-color classification
                "example_number": 3
            },
            enable_llm_cache=True,
            enable_llm_cache_for_entity_extract=True
        )
        
        return rag
    
    async def query_document(self, doc_id, question, mode="mix"):
        """Query specific document"""
        try:
            rag = self.get_rag_instance(doc_id)
            
            # Execute query
            response = await rag.aquery(
                question,
                param=QueryParam(mode=mode)
            )
            
            return response
            
        except Exception as e:
            self.logger.error(f"Failed to query document {doc_id}: {e}")
            return f"Query failed: {str(e)}"
    
    def get_document_info(self, doc_id):
        """Get document information"""
        if doc_id not in self.document_mapping:
            return None
        
        info = self.document_mapping[doc_id].copy()
        
        # Add processing status information
        working_dir = info["working_dir"]
        status_file = os.path.join(working_dir, "kv_store_doc_status.json")
        
        if os.path.exists(status_file):
            try:
                with open(status_file, 'r', encoding='utf-8') as f:
                    status_data = json.load(f)
                    info["chunks_count"] = sum(doc.get("chunks_count", 0) for doc in status_data.values())
                    info["total_docs"] = len(status_data)
            except Exception as e:
                self.logger.error(f"Failed to read status file: {e}")
        
        return info
    
    def list_processed_documents(self):
        """List all processed documents"""
        return list(self.document_mapping.keys())
    
    def generate_graph_files(self, doc_id):
        """Generate knowledge graph files for document"""
        try:
            import networkx as nx
            import json
            
            # File paths
            working_dir = self.document_mapping[doc_id]["working_dir"]
            graphml_file = os.path.join(working_dir, "graph_chunk_entity_relation.graphml")
            graphs_dir = "static/graphs"
            html_path = os.path.join(graphs_dir, f"{doc_id}.html")
            json_path = os.path.join(graphs_dir, f"{doc_id}_graph_json.js")
            
            self.logger.info(f"Starting to generate knowledge graph file: {doc_id}")
            self.logger.info(f"GraphML file path: {graphml_file}")
            self.logger.info(f"HTML output path: {html_path}")
            self.logger.info(f"JSON output path: {json_path}")
            
            # Ensure graphs directory exists
            if not os.path.exists(graphs_dir):
                os.makedirs(graphs_dir)
                self.logger.info(f"Created directory: {graphs_dir}")
            
            # Check if GraphML file exists
            if not os.path.exists(graphml_file):
                self.logger.error(f"GraphML file does not exist: {graphml_file}")
                return
            
            # Convert to JSON
            self.logger.info("Starting to read GraphML file...")
            G = nx.read_graphml(graphml_file)
            self.logger.info(f"GraphML read successfully, number of nodes: {len(G.nodes)}, number of edges: {len(G.edges)}")
            
            # Fix NetworkX warning
            data = nx.node_link_data(G)
            self.logger.info("GraphML converted to JSON data successfully")
            
            json_data = json.dumps(data, ensure_ascii=False, indent=2)
            self.logger.info(f"JSON data serialization successful, size: {len(json_data)} characters")
            
            # Create JSON file
            js_content = "var graphJson = " + json_data
            with open(json_path, 'w', encoding='utf-8') as f:
                f.write(js_content)
            self.logger.info(f"JSON file written successfully: {json_path}")
            
            # Create HTML file
            self.logger.info("Starting to generate HTML template...")
            
            # Use string concatenation instead of f-string to avoid formatting issues
            html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Graph Visualization - ''' + doc_id + '''</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        body, html {
            margin: 0;
            padding: 0;
            width: 100%;
            height: 100%;
            overflow: hidden;
        }
        svg {
            width: 100%;
            height: 100%;
        }
        .links line {
            stroke: #999;
            stroke-opacity: 0.6;
        }
        .nodes circle {
            stroke: #fff;
            stroke-width: 1.5px;
        }
        .node-label {
            font-size: 12px;
            pointer-events: none;
        }
        .link-label {
            font-size: 10px;
            fill: #666;
            pointer-events: none;
            opacity: 0;
            transition: opacity 0.3s;
        }
        .link:hover .link-label {
            opacity: 1;
        }
        .tooltip {
            position: absolute;
            text-align: left;
            padding: 10px;
            font: 12px sans-serif;
            background: lightsteelblue;
            border: 0px;
            border-radius: 8px;
            pointer-events: none;
            opacity: 0;
            transition: opacity 0.3s;
            max-width: 300px;
        }
        .legend {
            position: absolute;
            top: 10px;
            right: 10px;
            background-color: rgba(255, 255, 255, 0.8);
            padding: 10px;
            border-radius: 5px;
        }
        .legend-item {
            margin: 5px 0;
        }
        .legend-color {
            display: inline-block;
            width: 20px;
            height: 20px;
            margin-right: 5px;
            vertical-align: middle;
        }
    </style>
</head>
<body>
    <svg></svg>
    <div class="tooltip"></div>
    <div class="legend"></div>
    <script type="text/javascript" src="./''' + doc_id + '''_graph_json.js"></script>
    <script>
        const graphData = graphJson;
        
        const width = window.innerWidth;
        const height = window.innerHeight;
        
        const svg = d3.select("svg")
            .attr("width", width)
            .attr("height", height);
        
        const g = svg.append("g");
        
        const tooltip = d3.select(".tooltip");
        const legend = d3.select(".legend");
        
        // Color mapping - set different colors for stakeholders and events
        const color = d3.scaleOrdinal()
            .domain(["\\"STAKEHOLDER\\"", "\\"EVENT\\"", "default"])
            .range(["#1f77b4", "#ff7f0e", "#2ca02c"]); // Blue=stakeholder, Orange=event, Green=default
        
        // Create force-directed graph - optimize layout parameters to spread out the graph
        const simulation = d3.forceSimulation(graphData.nodes)
            .force("link", d3.forceLink(graphData.links).id(d => d.id).distance(200))
            .force("charge", d3.forceManyBody().strength(-800))
            .force("center", d3.forceCenter(width / 2, height / 2))
            .force("collision", d3.forceCollide().radius(60));
        
        // Create connection lines
        const link = g.append("g")
            .attr("class", "links")
            .selectAll("line")
            .data(graphData.links)
            .enter().append("line")
            .attr("stroke-width", 2);
        
        // Create connection labels
        const linkLabel = g.append("g")
            .attr("class", "link-labels")
            .selectAll("text")
            .data(graphData.links)
            .enter().append("text")
            .attr("class", "link-label")
            .text(d => d.relation || "");
        
        // Create nodes
        const node = g.append("g")
            .attr("class", "nodes")
            .selectAll("circle")
            .data(graphData.nodes)
            .enter().append("circle")
            .attr("r", 8)
            .attr("fill", d => color(d.entity_type || "default"))
            .call(d3.drag()
                .on("start", dragstarted)
                .on("drag", dragged)
                .on("end", dragended));
        
        // Create node labels
        const nodeLabel = g.append("g")
            .attr("class", "node-labels")
            .selectAll("text")
            .data(graphData.nodes)
            .enter().append("text")
            .attr("class", "node-label")
            .text(d => d.name || d.id);
        
        // Add interactivity
        node.on("mouseover", function(event, d) {
            tooltip.transition()
                .duration(200)
                .style("opacity", .9);
            tooltip.html(`
                <strong>${d.name || d.id}</strong><br/>
                Type: ${d.entity_type || "Unknown"}<br/>
                ${d.description || ""}
            `)
                .style("left", (event.pageX + 5) + "px")
                .style("top", (event.pageY - 28) + "px");
        })
        .on("mouseout", function(d) {
            tooltip.transition()
                .duration(500)
                .style("opacity", 0);
        });
        
        // Add legend
        const legendItems = [
            { type: "\\"STAKEHOLDER\\"", color: "#1f77b4", label: "Stakeholders" },
            { type: "\\"EVENT\\"", color: "#ff7f0e", label: "Events" },
            { type: "default", color: "#2ca02c", label: "Other Entities" }
        ];
        
        legendItems.forEach(item => {
            legend.append("div")
                .attr("class", "legend-item")
                .html(`
                    <span class="legend-color" style="background-color: ${item.color}"></span>
                    <span>${item.label}</span>
                `);
        });
        
        // Update force-directed graph
        simulation.on("tick", ticked);
        
        function ticked() {
            link
                .attr("x1", d => d.source.x)
                .attr("y1", d => d.source.y)
                .attr("x2", d => d.target.x)
                .attr("y2", d => d.target.y);

            linkLabel
                .attr("x", d => (d.source.x + d.target.x) / 2)
                .attr("y", d => (d.source.y + d.target.y) / 2)
                .attr("text-anchor", "middle")
                .attr("dominant-baseline", "middle");

            node
                .attr("cx", d => d.x)
                .attr("cy", d => d.y);

            nodeLabel
                .attr("x", d => d.x + 8)
                .attr("y", d => d.y + 3);
        }

        function dragstarted(event) {
            if (!event.active) simulation.alphaTarget(0.3).restart();
            event.subject.fx = event.subject.x;
            event.subject.fy = event.subject.y;
        }

        function dragged(event) {
            event.subject.fx = event.x;
            event.subject.fy = event.y;
        }

        function dragended(event) {
            if (!event.active) simulation.alphaTarget(0);
            event.subject.fx = null;
            event.subject.fy = null;
        }

        const zoom = d3.zoom()
            .scaleExtent([0.1, 10])
            .on("zoom", zoomed);

        svg.call(zoom);

        function zoomed(event) {
            g.attr("transform", event.transform);
        }
    </script>
</body>
</html>'''
            

            
            with open(html_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            self.logger.info(f"HTML file written successfully: {html_path}")
            self.logger.info(f"Knowledge graph file generation completed: {html_path}, {json_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to generate knowledge graph file: {e}")
            raise

    def extract_text_from_file(self, file_path):
        """Extract text content from file, support PDF and text files"""
        try:
            file_ext = os.path.splitext(file_path)[1].lower()
            
            if file_ext == '.pdf':
                # Process PDF file
                try:
                    import PyPDF2
                    content = ""
                    with open(file_path, 'rb') as file:
                        pdf_reader = PyPDF2.PdfReader(file)
                        for page in pdf_reader.pages:
                            content += page.extract_text() + "\n"
                    self.logger.info(f"PDF file parsed successfully: {file_path}")
                    return content
                except ImportError:
                    self.logger.error("PyPDF2 not installed, cannot process PDF file")
                    raise Exception("PDF processing requires PyPDF2: pip install PyPDF2")
                except Exception as e:
                    self.logger.error(f"PDF file parsing failed: {e}")
                    raise Exception(f"PDF file parsing failed: {str(e)}")
            
            elif file_ext in ['.txt', '.md', '.json']:
                # Process text file
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                self.logger.info(f"Text file read successfully: {file_path}")
                return content
            
            else:
                raise Exception(f"Unsupported file format: {file_ext}")
                
        except Exception as e:
            self.logger.error(f"File reading failed: {e}")
            raise

    def delete_document(self, doc_id):
        """Delete document and its processing results"""
        if doc_id in self.document_mapping:
            working_dir = self.document_mapping[doc_id]["working_dir"]
            
            # Delete working directory
            if os.path.exists(working_dir):
                import shutil
                shutil.rmtree(working_dir)
            
            # Delete knowledge graph files
            graphs_dir = "static/graphs"
            html_path = os.path.join(graphs_dir, f"{doc_id}.html")
            json_path = os.path.join(graphs_dir, f"{doc_id}_graph_json.js")
            
            if os.path.exists(html_path):
                os.remove(html_path)
            if os.path.exists(json_path):
                os.remove(json_path)
            
            # Delete from mapping
            del self.document_mapping[doc_id]
            self.save_document_mapping()
            
            self.logger.info(f"Document {doc_id} deleted")
            return True
        
        return False

# Global document processor instance
document_processor = DocumentProcessor() 