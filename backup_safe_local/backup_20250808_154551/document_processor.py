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

# 初始化token编码器
try:
    token_encoder = tiktoken.get_encoding("cl100k_base")
except:
    token_encoder = None

def calculate_tokens(text):
    """计算文本的token数量"""
    if token_encoder is None:
        return len(text) // 4  # 粗略估算
    return len(token_encoder.encode(text))

class DocumentProcessor:
    """独立的文档处理器，为每个文档创建独立的工作空间"""
    
    def __init__(self, base_processed_dir="static/processed_docs"):
        self.base_processed_dir = base_processed_dir
        self.document_mapping = {}  # 文档ID到工作目录的映射
        self.load_document_mapping()
        
        # 设置日志
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def load_document_mapping(self):
        """加载文档映射关系"""
        mapping_file = os.path.join(self.base_processed_dir, "document_mapping.json")
        if os.path.exists(mapping_file):
            try:
                with open(mapping_file, 'r', encoding='utf-8') as f:
                    self.document_mapping = json.load(f)
            except Exception as e:
                self.logger.error(f"加载文档映射失败: {e}")
                self.document_mapping = {}
    
    def save_document_mapping(self):
        """保存文档映射关系"""
        os.makedirs(self.base_processed_dir, exist_ok=True)
        mapping_file = os.path.join(self.base_processed_dir, "document_mapping.json")
        try:
            with open(mapping_file, 'w', encoding='utf-8') as f:
                json.dump(self.document_mapping, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.error(f"保存文档映射失败: {e}")
    
    def get_document_working_dir(self, doc_id):
        """获取文档的工作目录"""
        return os.path.join(self.base_processed_dir, doc_id)
    
    def is_document_processed(self, doc_id):
        """检查文档是否已处理"""
        # 特殊处理gasproject（全局RAG系统）
        if doc_id == 'gasproject':
            return os.path.exists('stakeholder_management_rag_sync/kv_store_doc_status.json')
        
        # 检查新系统的文档
        working_dir = self.get_document_working_dir(doc_id)
        status_file = os.path.join(working_dir, "kv_store_doc_status.json")
        return os.path.exists(status_file)
    
    async def llm_model_func(self, prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs) -> str:
        """LLM模型函数 - 与721.1保持一致"""
        try:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                return "错误：API密钥未设置。请在环境变量中设置OPENAI_API_KEY。"
            if not api_key.startswith("sk-"):
                return "错误：API密钥格式不正确，应以'sk-'开头。"
            
            # 确保API密钥没有被截断
            if len(api_key) < 100:
                return "错误：API密钥长度不足，可能被截断。请检查环境变量设置。"
            
            # 清理密钥中的空格，但保留完整密钥
            api_key = api_key.strip()
            
            # 添加token限制，防止超过128,000 tokens的限制
            max_total_tokens = 120000  # 为输出留出空间
            total_tokens = calculate_tokens(prompt)
            
            if system_prompt:
                total_tokens += calculate_tokens(system_prompt)
            
            for msg in history_messages:
                if isinstance(msg, dict):
                    total_tokens += calculate_tokens(msg.get('content', ''))
                else:
                    total_tokens += calculate_tokens(str(msg))
            
            if total_tokens > max_total_tokens:
                print(f"⚠️  总token数量({total_tokens})超过限制({max_total_tokens})，进行截断")
                # 截断prompt
                max_prompt_tokens = max_total_tokens - 10000  # 为其他内容留出空间
                truncated_prompt = token_encoder.decode(token_encoder.encode(prompt)[:max_prompt_tokens])
                prompt = truncated_prompt + "\n\n[提示内容已截断]"
                print(f"✅ 提示已截断，当前token数量: {calculate_tokens(prompt)}")
            
            return await openai_complete_if_cache(
                "gpt-4o-mini",
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                api_key=api_key,
                **kwargs
            )
        except Exception as e:
            print(f"LLM调用错误: {e}")
            error_str = str(e).lower()
            if "invalid_api_key" in error_str or "incorrect api key" in error_str:
                return "错误：API密钥无效或格式错误。请检查环境变量中的OPENAI_API_KEY设置。"
            elif "401" in error_str:
                return "错误：API认证失败。请检查API密钥是否正确。"
            elif "invalid_request_error" in error_str:
                return "错误：API请求无效。请检查API密钥格式。"
            else:
                return f"抱歉，处理您的请求时遇到技术问题: {str(e)}"
    
    async def embedding_func(self, texts: list[str]) -> np.ndarray:
        """Embedding函数 - 与721.1保持一致"""
        try:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                print("警告：API密钥未设置，使用零向量")
                return np.zeros((len(texts), 1536))
            
            # 确保API密钥没有被截断
            if len(api_key) < 100:
                print("警告：API密钥长度不足，可能被截断")
                return np.zeros((len(texts), 1536))
            
            # 清理密钥中的空格，但保留完整密钥
            api_key = api_key.strip()
            
            # 添加token限制，防止超过300,000 tokens的限制
            max_tokens_per_text = 8000  # 为每个文本设置最大token数
            processed_texts = []
            
            for text in texts:
                text_tokens = calculate_tokens(text)
                if text_tokens > max_tokens_per_text:
                    print(f"⚠️  文本token数量({text_tokens})超过限制({max_tokens_per_text})，进行截断")
                    truncated_text = token_encoder.decode(token_encoder.encode(text)[:max_tokens_per_text])
                    processed_texts.append(truncated_text + "\n[文本已截断]")
                else:
                    processed_texts.append(text)
            
            return await openai_embedding(
                processed_texts,
                model="text-embedding-ada-002",
                api_key=api_key
            )
        except Exception as e:
            print(f"Embedding调用错误: {e}")
            # 返回零向量作为备用
            return np.zeros((len(texts), 1536))
    
    async def process_document(self, doc_id, file_path):
        """处理单个文档 - 仿照MyProject的处理流程"""
        try:
            self.logger.info(f"开始处理文档: {doc_id}")
            
            # 确保API密钥已设置
            try:
                from api_key_config import setup_api_key, verify_api_key
                setup_api_key()
                verify_api_key()
            except ImportError:
                self.logger.warning("无法导入API密钥配置")
            
            # 创建工作目录
            working_dir = self.get_document_working_dir(doc_id)
            os.makedirs(working_dir, exist_ok=True)
            
            # 读取文档内容 - 支持PDF和文本文件
            content = self.extract_text_from_file(file_path)
            
            # 初始化LightRAG - 与721.1保持一致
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
                    "language": "English",  # 改为英文处理
                    "entity_types": ["stakeholder", "event"],  # 实现双色分类
                    "example_number": 3
                },
                enable_llm_cache=True,
                enable_llm_cache_for_entity_extract=True
            )
            
            # 处理文档 - 使用与MyProject相同的分割方式
            self.logger.info(f"正在将文档插入到RAG系统...")
            await rag.ainsert([content], split_by_character="\n#")
            
            # 更新文档映射
            self.document_mapping[doc_id] = {
                "working_dir": working_dir,
                "file_path": file_path,
                "processed_at": datetime.now().isoformat(),
                "status": "processed"
            }
            self.save_document_mapping()
            
            # 生成知识图谱文件
            try:
                self.generate_graph_files(doc_id)
                self.logger.info(f"知识图谱文件生成完成: {doc_id}")
            except Exception as e:
                self.logger.error(f"生成知识图谱文件失败: {e}")
            
            self.logger.info(f"文档 {doc_id} 处理完成")
            return True
            
        except Exception as e:
            self.logger.error(f"处理文档 {doc_id} 失败: {e}")
            return False
    
    def get_rag_instance(self, doc_id):
        """获取文档的RAG实例 - 仿照MyProject的设置"""
        # 特殊处理gasproject（全局RAG系统）
        if doc_id == 'gasproject':
            # 直接创建全局RAG实例，避免循环导入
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
                    "language": "English",  # 改为英文处理
                    "entity_types": ["stakeholder", "event"],  # 实现双色分类
                    "example_number": 3
                },
                enable_llm_cache=True,
                enable_llm_cache_for_entity_extract=True
            )
            return global_rag
        
        # 检查文档是否在新系统中
        if doc_id not in self.document_mapping:
            raise ValueError(f"文档 {doc_id} 未找到或未处理")
        
        working_dir = self.document_mapping[doc_id]["working_dir"]
        
        # 创建RAG实例 - 与MyProject保持一致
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
                "language": "English",  # 改为英文处理
                "entity_types": ["stakeholder", "event"],  # 实现双色分类
                "example_number": 3
            },
            enable_llm_cache=True,
            enable_llm_cache_for_entity_extract=True
        )
        
        return rag
    
    async def query_document(self, doc_id, question, mode="mix"):
        """查询特定文档"""
        try:
            rag = self.get_rag_instance(doc_id)
            
            # 执行查询
            response = await rag.aquery(
                question,
                param=QueryParam(mode=mode)
            )
            
            return response
            
        except Exception as e:
            self.logger.error(f"查询文档 {doc_id} 失败: {e}")
            return f"查询失败: {str(e)}"
    
    def get_document_info(self, doc_id):
        """获取文档信息"""
        if doc_id not in self.document_mapping:
            return None
        
        info = self.document_mapping[doc_id].copy()
        
        # 添加处理状态信息
        working_dir = info["working_dir"]
        status_file = os.path.join(working_dir, "kv_store_doc_status.json")
        
        if os.path.exists(status_file):
            try:
                with open(status_file, 'r', encoding='utf-8') as f:
                    status_data = json.load(f)
                    info["chunks_count"] = sum(doc.get("chunks_count", 0) for doc in status_data.values())
                    info["total_docs"] = len(status_data)
            except Exception as e:
                self.logger.error(f"读取状态文件失败: {e}")
        
        return info
    
    def list_processed_documents(self):
        """列出所有已处理的文档"""
        return list(self.document_mapping.keys())
    
    def generate_graph_files(self, doc_id):
        """为文档生成知识图谱文件"""
        try:
            import networkx as nx
            import json
            
            # 文件路径
            working_dir = self.document_mapping[doc_id]["working_dir"]
            graphml_file = os.path.join(working_dir, "graph_chunk_entity_relation.graphml")
            graphs_dir = "static/graphs"
            html_path = os.path.join(graphs_dir, f"{doc_id}.html")
            json_path = os.path.join(graphs_dir, f"{doc_id}_graph_json.js")
            
            self.logger.info(f"开始生成知识图谱文件: {doc_id}")
            self.logger.info(f"GraphML文件路径: {graphml_file}")
            self.logger.info(f"HTML输出路径: {html_path}")
            self.logger.info(f"JSON输出路径: {json_path}")
            
            # 确保graphs目录存在
            if not os.path.exists(graphs_dir):
                os.makedirs(graphs_dir)
                self.logger.info(f"创建目录: {graphs_dir}")
            
            # 检查GraphML文件是否存在
            if not os.path.exists(graphml_file):
                self.logger.error(f"GraphML文件不存在: {graphml_file}")
                return
            
            # 转换为JSON
            self.logger.info("开始读取GraphML文件...")
            G = nx.read_graphml(graphml_file)
            self.logger.info(f"GraphML读取成功，节点数: {len(G.nodes)}, 边数: {len(G.edges)}")
            
            # 修复NetworkX警告
            data = nx.node_link_data(G)
            self.logger.info("GraphML转换为JSON数据成功")
            
            json_data = json.dumps(data, ensure_ascii=False, indent=2)
            self.logger.info(f"JSON数据序列化成功，大小: {len(json_data)} 字符")
            
            # 创建JSON文件
            js_content = "var graphJson = " + json_data
            with open(json_path, 'w', encoding='utf-8') as f:
                f.write(js_content)
            self.logger.info(f"JSON文件写入成功: {json_path}")
            
            # 创建HTML文件
            self.logger.info("开始生成HTML模板...")
            
            # 使用字符串连接而不是f-string来避免格式化问题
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
        
        // 颜色映射 - 为stakeholders和events设置不同颜色
        const color = d3.scaleOrdinal()
            .domain(["\\"STAKEHOLDER\\"", "\\"EVENT\\"", "default"])
            .range(["#1f77b4", "#ff7f0e", "#2ca02c"]); // 蓝色=stakeholder, 橙色=event, 绿色=default
        
        // 创建力导向图 - 优化布局参数使图谱更散开
        const simulation = d3.forceSimulation(graphData.nodes)
            .force("link", d3.forceLink(graphData.links).id(d => d.id).distance(200))
            .force("charge", d3.forceManyBody().strength(-800))
            .force("center", d3.forceCenter(width / 2, height / 2))
            .force("collision", d3.forceCollide().radius(60));
        
        // 创建连接线
        const link = g.append("g")
            .attr("class", "links")
            .selectAll("line")
            .data(graphData.links)
            .enter().append("line")
            .attr("stroke-width", 2);
        
        // 创建连接标签
        const linkLabel = g.append("g")
            .attr("class", "link-labels")
            .selectAll("text")
            .data(graphData.links)
            .enter().append("text")
            .attr("class", "link-label")
            .text(d => d.relation || "");
        
        // 创建节点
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
        
        // 创建节点标签
        const nodeLabel = g.append("g")
            .attr("class", "node-labels")
            .selectAll("text")
            .data(graphData.nodes)
            .enter().append("text")
            .attr("class", "node-label")
            .text(d => d.name || d.id);
        
        // 添加交互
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
        
        // 添加图例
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
        
        // 更新力导向图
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
            
            self.logger.info(f"HTML文件写入成功: {html_path}")
            self.logger.info(f"知识图谱文件生成完成: {html_path}, {json_path}")
            
        except Exception as e:
            self.logger.error(f"生成知识图谱文件失败: {e}")
            raise

    def extract_text_from_file(self, file_path):
        """从文件中提取文本内容，支持PDF和文本文件"""
        try:
            file_ext = os.path.splitext(file_path)[1].lower()
            
            if file_ext == '.pdf':
                # 处理PDF文件
                try:
                    import PyPDF2
                    content = ""
                    with open(file_path, 'rb') as file:
                        pdf_reader = PyPDF2.PdfReader(file)
                        for page in pdf_reader.pages:
                            content += page.extract_text() + "\n"
                    self.logger.info(f"PDF文件解析成功: {file_path}")
                    return content
                except ImportError:
                    self.logger.error("PyPDF2未安装，无法处理PDF文件")
                    raise Exception("PDF处理需要安装PyPDF2: pip install PyPDF2")
                except Exception as e:
                    self.logger.error(f"PDF文件解析失败: {e}")
                    raise Exception(f"PDF文件解析失败: {str(e)}")
            
            elif file_ext in ['.txt', '.md', '.json']:
                # 处理文本文件
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                self.logger.info(f"文本文件读取成功: {file_path}")
                return content
            
            else:
                raise Exception(f"不支持的文件格式: {file_ext}")
                
        except Exception as e:
            self.logger.error(f"文件读取失败: {e}")
            raise

    def delete_document(self, doc_id):
        """删除文档及其处理结果"""
        if doc_id in self.document_mapping:
            working_dir = self.document_mapping[doc_id]["working_dir"]
            
            # 删除工作目录
            if os.path.exists(working_dir):
                import shutil
                shutil.rmtree(working_dir)
            
            # 删除知识图谱文件
            graphs_dir = "static/graphs"
            html_path = os.path.join(graphs_dir, f"{doc_id}.html")
            json_path = os.path.join(graphs_dir, f"{doc_id}_graph_json.js")
            
            if os.path.exists(html_path):
                os.remove(html_path)
            if os.path.exists(json_path):
                os.remove(json_path)
            
            # 从映射中删除
            del self.document_mapping[doc_id]
            self.save_document_mapping()
            
            self.logger.info(f"文档 {doc_id} 已删除")
            return True
        
        return False

# 全局文档处理器实例
document_processor = DocumentProcessor() 