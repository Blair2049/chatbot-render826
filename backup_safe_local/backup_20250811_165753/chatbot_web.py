from flask import Flask, render_template, request, jsonify
import os
import sys
import json
from datetime import datetime, timezone, timedelta
import numpy as np
import asyncio
import tiktoken
import platform
from pathlib import Path
import pytz
from flask import session, redirect, url_for
from functools import wraps
import nest_asyncio
from flask import Response, request
import time
import threading
import uuid
import queue
import concurrent.futures
import re

# 应用nest_asyncio以支持嵌套event loop
nest_asyncio.apply()

# 添加当前目录到Python路径，以便导入本地lightrag模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 在导入其他模块前，先加载环境变量
def load_environment():
    """加载环境变量，支持Secret Files"""
    
    # 检查已设置的环境变量
    existing_api_key = os.getenv("OPENAI_API_KEY")
    if existing_api_key:
        # 验证现有API密钥的完整性
        if len(existing_api_key) < 100:
            print("⚠️  警告：已设置的API密钥长度不足，可能被截断")
            print(f"   当前密钥长度: {len(existing_api_key)}")
            print("   尝试重新加载环境变量...")
        else:
            print("✅ 使用已设置的环境变量")
            return True
    
    # 优先级1: 检查Render Secret Files
    secrets_dir = Path("/etc/secrets")
    if secrets_dir.exists():
        try:
            # 查找.env文件
            env_file = secrets_dir / ".env"
            if env_file.exists():
                with open(env_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            if '=' in line:
                                key, value = line.split('=', 1)
                                os.environ[key.strip()] = value.strip()
                print("✅ 从Render Secret Files加载环境变量")
                return True
            
            # 查找单独的密钥文件
            api_key_file = secrets_dir / "openai_api_key"
            if api_key_file.exists():
                with open(api_key_file, 'r') as f:
                    os.environ["OPENAI_API_KEY"] = f.read().strip()
                print("✅ 从Secret Files加载API密钥")
                return True
        except Exception as e:
            print(f"⚠️  读取Secret Files失败: {e}")
    
    # 优先级2: 检查本地.env文件
    env_files = [".env", ".env.local", ".env.production"]
    for env_file in env_files:
        if os.path.exists(env_file):
            try:
                with open(env_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            if '=' in line:
                                key, value = line.split('=', 1)
                                os.environ[key.strip()] = value.strip()
                print(f"✅ 从{env_file}加载环境变量")
                return True
            except Exception as e:
                print(f"⚠️  读取{env_file}失败: {e}")
    
    return False

# 加载环境变量
load_environment()

# 导入并设置API密钥配置
try:
    from api_key_config import setup_api_key, verify_api_key
    setup_api_key()
    verify_api_key()
except ImportError:
    print("⚠️  警告: 无法导入API密钥配置")

def get_local_time():
    """获取本地时区时间"""
    utc_now = datetime.now(timezone.utc)
    local_tz = timezone(timedelta(hours=8))  # UTC+8
    local_time = utc_now.astimezone(local_tz)
    return local_time

def get_current_time():
    """获取当前时间（本地时区）"""
    return get_local_time().strftime("%Y-%m-%d %H:%M:%S")

from lightrag import QueryParam
from lightrag import LightRAG
from lightrag.llm import openai_complete_if_cache, openai_embedding
from lightrag.utils import EmbeddingFunc
# from security_middleware import SecurityMiddleware, validate_input, require_api_key, log_security_event

app = Flask(__name__)

# 允许iframe嵌入，移除X-Frame-Options
@app.after_request
def remove_x_frame_options(response):
    response.headers.pop('X-Frame-Options', None)
    return response

# 设置Flask secret key用于session
app.secret_key = os.environ.get('SECRET_KEY', 'your-secret-key-change-this')

# 登录验证装饰器
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('logged_in'):
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# 初始化安全中间件（临时禁用）
# security = SecurityMiddleware(app)
# security.init_app(app)

# 全局变量
rag = None
token_encoder = None
cost_stats = {
    "total_input_tokens": 0,
    "total_output_tokens": 0,
    "total_embedding_tokens": 0,
    "total_cost": 0.0
}
query_history = []
token_usage_history = []  # 新增：token使用历史记录列表

# 成本估算配置
COST_CONFIG = {
    "gpt-4o-mini": {
        "input_cost_per_1k_tokens": 0.00015,  # $0.00015 per 1K input tokens
        "output_cost_per_1k_tokens": 0.0006,  # $0.0006 per 1K output tokens
    },
    "text-embedding-ada-002": {
        "cost_per_1k_tokens": 0.0001,  # $0.0001 per 1K tokens
    }
}

# 评分系统配置
SCORING_CONFIG = {
    "comprehensiveness_weight": 0.4,
    "diversity_weight": 0.3,
    "empowerment_weight": 0.3,
    "max_score": 10.0
}

# 专家模式系统提示词
SYSTEM_PROMPT_PROJECT_EXPERT = (
    "You are a senior project management expert with experience in large-scale infrastructure projects in Australia. "
    "Provide concise, professional answers with headings, subheadings, bullet points, and examples. "
    "Base your advice on widely accepted frameworks such as PMBOK and real-world best practices."
)

# 全局定义LLM和embedding函数
async def llm_model_func(
    prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs
) -> str:
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return "错误：API密钥未设置。请在Render环境变量中设置OPENAI_API_KEY。"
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
            return "错误：API密钥无效或格式错误。请检查Render环境变量中的OPENAI_API_KEY设置。"
        elif "401" in error_str:
            return "错误：API认证失败。请检查API密钥是否正确。"
        elif "invalid_request_error" in error_str:
            return "错误：API请求无效。请检查API密钥格式。"
        else:
            return f"抱歉，处理您的请求时遇到技术问题: {str(e)}"

async def embedding_func(texts: list[str]) -> np.ndarray:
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

def initialize_rag(working_dir="./stakeholder_management_rag_sync"):
    """初始化 LightRAG"""
    global rag, token_encoder
    
    try:
        # 检查环境变量中的API Key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY 环境变量未设置。请在部署时设置此环境变量。")
        
        # 验证API密钥格式
        if not api_key.startswith("sk-"):
            raise ValueError("API密钥格式不正确，应以'sk-'开头")
        
        if len(api_key) < 20:
            raise ValueError("API密钥长度不足，请检查是否完整")
        
        # 检查密钥是否包含特殊字符或空格
        stripped_key = api_key.strip()
        if stripped_key != api_key:
            print("⚠️  警告：API密钥包含前导或尾随空格")
            api_key = stripped_key
        
        print(f"✅ API密钥已设置 (长度: {len(api_key)})")
        print(f"   密钥预览: {api_key[:10]}...{api_key[-4:]}")
        
        # 初始化 token 编码器
        token_encoder = tiktoken.encoding_for_model("gpt-4o-mini")
        print(f"✅ Token编码器初始化完成")
        
    except Exception as e:
        print(f"❌ 初始化错误: {e}")
        print("\n🔧 解决方案:")
        print("1. 在Render控制台中设置环境变量")
        print("2. 变量名: OPENAI_API_KEY")
        print("3. 变量值: 您的完整OpenAI API密钥")
        print("4. 确保密钥格式正确（以'sk-'开头）")
        print("5. 重新部署服务")
        raise

    # 初始化LightRAG，使用与成功代码相同的配置
    rag = LightRAG(
        working_dir=working_dir,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=1536,
            max_token_size=8192,
            func=embedding_func,
        ),
        addon_params={
            "insert_batch_size": 4,
            "language": "English",
            "entity_types": ["stakeholder", "event"],
            "example_number": 3
        },
        enable_llm_cache=True,
        enable_llm_cache_for_entity_extract=True
    )
    
    print(f"✅ LightRAG 初始化完成 (工作目录: {working_dir})")

def get_rag_for_selected_document():
    """
    根据当前选择的文档获取对应的RAG实例
    注意：不改变原有的回答逻辑，只切换数据源
    """
    global rag

    # 获取当前选择的文档
    selected_doc = session.get('selected_document', 'gasproject')

    # 记录当前选择的文档
    if not hasattr(get_rag_for_selected_document, 'current_selected_doc') or get_rag_for_selected_document.current_selected_doc != selected_doc:
        print(f"📚 当前选择的文档: {selected_doc}")
        get_rag_for_selected_document.current_selected_doc = selected_doc

        # 根据选择的文档确定工作目录
        if selected_doc == 'gasproject':
            working_dir = "./stakeholder_management_rag_sync"
        else:
            # 动态处理任何文档，使用document_processor获取工作目录
            try:
                from document_processor import document_processor
                if document_processor.is_document_processed(selected_doc):
                    working_dir = document_processor.get_document_working_dir(selected_doc)
                else:
                    working_dir = "./stakeholder_management_rag_sync"  # 默认
            except Exception as e:
                print(f"⚠️ 获取文档工作目录失败: {e}")
                working_dir = "./stakeholder_management_rag_sync"  # 默认

        # 重新初始化RAG系统到对应的工作目录
        print(f"🔄 切换RAG系统到: {selected_doc} (工作目录: {working_dir})")
        try:
            initialize_rag(working_dir)
            print(f"✅ RAG系统切换成功: {selected_doc}")
        except Exception as e:
            print(f"❌ RAG系统切换失败: {e}")
            # 如果切换失败，使用默认目录
            initialize_rag("./stakeholder_management_rag_sync")

    # 确保RAG实例存在
    if rag is None:
        print("⚠️  RAG实例不存在，使用默认初始化")
        initialize_rag()

    return True

def detect_language(text):
    """简单的中英文检测"""
    chinese_chars = sum(1 for char in text if '\u4e00' <= char <= '\u9fff')
    return 'chinese' if chinese_chars > len(text) * 0.3 else 'english'

async def query_with_chatgpt_expert(question, language):
    """
    当 RAG 返回无效答案时，直接调用 ChatGPT 以项目管理专家身份回答
    修改原因：确保在 RAG 无法找到相关信息时，仍能提供专业的项目管理建议
    """
    try:
        # 获取 API 密钥
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return "错误：API密钥未设置"
        
        # 根据语言调整系统提示词
        if language == 'chinese':
            system_prompt = (
                "你是一位资深的项目管理专家，在澳大利亚大型基础设施项目方面有丰富经验。"
                "请提供简洁、专业的回答，使用标题、子标题、要点和示例。"
                "基于广泛接受的框架如PMBOK和实际最佳实践提供建议。"
            )
        else:
            system_prompt = SYSTEM_PROMPT_PROJECT_EXPERT
        
        # 直接调用 ChatGPT
        response = await openai_complete_if_cache(
            "gpt-4o-mini",
            question,
            system_prompt=system_prompt,
            api_key=api_key
        )
        
        # 计算token和成本
        input_tokens = calculate_tokens(question)
        output_tokens = calculate_tokens(response)
        cost_info = calculate_cost(input_tokens, output_tokens)
        
        # 更新成本统计
        cost_stats["total_input_tokens"] += input_tokens
        cost_stats["total_output_tokens"] += output_tokens
        cost_stats["total_cost"] += cost_info["total_cost"]
        
        # 记录到token_usage_history列表（用于前端图表显示）
        token_history_record = {
            "timestamp": datetime.now().isoformat(),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost": cost_info["total_cost"]
        }
        token_usage_history.append(token_history_record)
        
        return response
        
    except Exception as e:
        print(f"ChatGPT专家模式调用错误: {e}")
        return f"抱歉，专家模式暂时不可用: {str(e)}"

def is_invalid_response(response):
    """
    检测 RAG 返回的答案是否为无效答案
    修改原因：支持多个匹配关键字，确保准确识别无效答案
    """
    if not response:
        return True
    
    # 转换为小写进行匹配
    response_lower = response.lower().strip()
    
    # 无效答案的关键字列表
    invalid_keywords = [
        "insufficient data",
        "sorry, i'm not able to provide an answer",
        "sorry, i cannot provide",
        "sorry, i encountered an error",
        "i don't have enough information",
        "i cannot answer",
        "no relevant information found",
        "information not available",
        "data not available",
        "unable to provide",
        "cannot provide",
        "信息不足",
        "抱歉，我无法提供",
        "没有足够的信息",
        "无法回答",
        "未找到相关信息",
        "信息不可用",
        "数据不可用"
    ]
    
    # 检查是否包含任何无效关键字
    for keyword in invalid_keywords:
        if keyword in response_lower:
            return True
    
    # 检查响应是否过短（少于20个字符）
    # 但排除一些常见的有效短响应
    short_valid_responses = [
        "hello", "hi", "hey", "你好", "您好",
        "thanks", "thank you", "谢谢", "谢谢您",
        "bye", "goodbye", "再见", "拜拜",
        "ok", "okay", "好的", "可以"
    ]
    
    response_stripped = response.strip()
    if len(response_stripped) < 20:
        # 检查是否是有效的短响应
        if response_lower not in short_valid_responses:
            return True
        else:
            return False  # 如果是有效的短响应，返回False（有效）
    
    return False

def generate_system_prompt(question, language='english'):
    """生成智能系统提示词"""
    if language == 'chinese':
        return f"""你是一个专业的利益相关者管理顾问。基于提供的文档信息，请诚实、准确地回答用户问题。

回答要求：
1. 优先基于文档中的信息回答，如果信息不足，请以项目管理专家身份提供基于最佳实践的建议
2. 提供结构化的回答，使用要点和子要点
3. 如果涉及数据或事实，请引用具体来源
4. 对于评估类问题，如果文档中没有足够的主观评价信息，请说明信息不足
5. 保持专业、客观的语气
6. 当文档中没有相关信息时，以项目管理专家身份提供专业建议

用户问题：{question}

请基于以上要求回答："""
    else:
        return f"""You are a professional stakeholder management consultant. Based on the provided document information, please answer user questions honestly and accurately.

Answer requirements:
1. Prioritize answers based on information in the documents, if information is insufficient, provide recommendations as a project management expert based on best practices
2. Provide structured answers using bullet points and sub-points
3. If involving data or facts, cite specific sources
4. For evaluation questions, if documents lack sufficient subjective evaluation information, state insufficient information
5. Maintain professional and objective tone
6. When document information is not available, respond as a project management expert with professional advice

User question: {question}

Please answer based on the above requirements:"""

def calculate_tokens(text):
    """计算文本的token数量"""
    return len(token_encoder.encode(text))

def calculate_cost(input_tokens, output_tokens, embedding_tokens=0):
    """计算API调用成本"""
    # 计算LLM成本
    llm_input_cost = (input_tokens / 1000) * COST_CONFIG["gpt-4o-mini"]["input_cost_per_1k_tokens"]
    llm_output_cost = (output_tokens / 1000) * COST_CONFIG["gpt-4o-mini"]["output_cost_per_1k_tokens"]
    
    # 计算embedding成本
    embedding_cost = (embedding_tokens / 1000) * COST_CONFIG["text-embedding-ada-002"]["cost_per_1k_tokens"]
    
    total_cost = llm_input_cost + llm_output_cost + embedding_cost
    
    return {
        "llm_input_cost": llm_input_cost,
        "llm_output_cost": llm_output_cost,
        "embedding_cost": embedding_cost,
        "total_cost": total_cost
    }

def score_response(query, response, mode):
    """评分系统：基于原始文件的评估标准"""
    scores = {
        "comprehensiveness": 0.0,
        "diversity": 0.0,
        "empowerment": 0.0
    }
    
    # 检测通用问题类型
    general_questions = [
        "hi", "hello", "hey", "你好", "您好",
        "who are you", "what are you", "你是谁", "你是什么",
        "how are you", "你好吗", "你好吗？",
        "thanks", "thank you", "谢谢", "谢谢您",
        "bye", "goodbye", "再见", "拜拜"
    ]
    
    query_lower = query.lower().strip()
    is_general_question = any(gq in query_lower for gq in general_questions)
    
    # 计算comprehensiveness（完整性）
    response_length = len(response)
    query_complexity = len(query.split())
    
    if is_general_question:
        # 对于通用问题，只要不是"Insufficient Data"就给高分
        if "信息不足" not in response and "Insufficient Data" not in response:
            scores["comprehensiveness"] = 8.0
        else:
            # 如果是通用问题但返回了Insufficient Data，给较低分
            scores["comprehensiveness"] = 3.0
    else:
        # 对于项目相关问题，使用原有逻辑
        if response_length > 100 and "信息不足" not in response and "Insufficient Data" not in response:
            scores["comprehensiveness"] = min(10.0, response_length / 50)
        else:
            scores["comprehensiveness"] = max(1.0, response_length / 20)
    
    # 计算diversity（多样性）
    unique_words = len(set(response.lower().split()))
    total_words = len(response.split())
    if total_words > 0:
        diversity_ratio = unique_words / total_words
        scores["diversity"] = min(10.0, diversity_ratio * 15)
    
    # 计算empowerment（启发性）
    empowerment_keywords = ["建议", "推荐", "考虑", "分析", "评估", "建议", "recommend", "consider", "analyze", "evaluate"]
    empowerment_count = sum(1 for keyword in empowerment_keywords if keyword.lower() in response.lower())
    scores["empowerment"] = min(10.0, empowerment_count * 2)
    
    # 对于通用问题，增加empowerment分数
    if is_general_question and "信息不足" not in response and "Insufficient Data" not in response:
        scores["empowerment"] = min(10.0, scores["empowerment"] + 3.0)
    
    # 根据查询模式调整分数
    mode_bonus = {
        "mix": 1.2,
        "hybrid": 1.1,
        "global": 1.0,
        "local": 0.9,
        "naive": 0.8
    }
    
    for key in scores:
        scores[key] *= mode_bonus.get(mode, 1.0)
        scores[key] = min(10.0, scores[key])
    
    # 计算加权总分
    total_score = (
        scores["comprehensiveness"] * SCORING_CONFIG["comprehensiveness_weight"] +
        scores["diversity"] * SCORING_CONFIG["diversity_weight"] +
        scores["empowerment"] * SCORING_CONFIG["empowerment_weight"]
    )
    
    return {
        "total_score": round(total_score, 2),
        "comprehensiveness_score": scores["comprehensiveness"],
        "diversity_score": scores["diversity"],
        "empowerment_score": scores["empowerment"],
        "feedback": [
            f"Comprehensiveness: {scores['comprehensiveness']:.1f}/10",
            f"Diversity: {scores['diversity']:.1f}/10",
            f"Empowerment: {scores['empowerment']:.1f}/10"
        ]
    }

def smooth_progress(start, end, progress_callback, stop_event, step=1, interval=0.3):
    cur = start
    while cur < end and not stop_event.is_set():
        cur += step
        if cur > end:
            cur = end
        progress_callback(cur)
        stop_event.wait(interval)

async def query_with_mix_mode(question, language, progress_callback=None):
    """Default模式：使用mix模式快速查询（默认模式，快速响应）"""
    if progress_callback: progress_callback(20)  # 预处理完成
    system_prompt = generate_system_prompt(question, language)
    original_llm_func = rag.llm_model_func
    
    async def llm_with_system_prompt(prompt, system_prompt=None, history_messages=[], **kwargs):
        return await original_llm_func(prompt, system_prompt=system_prompt, history_messages=history_messages, **kwargs)
    
    rag.llm_model_func = llm_with_system_prompt
    
    smooth_thread = None
    stop_event = threading.Event()
    try:
        # 检索/召回阶段平滑补偿 20->50
        if progress_callback:
            smooth_thread = threading.Thread(target=smooth_progress, args=(20, 50, progress_callback, stop_event, 1, 0.3))
            smooth_thread.start()
        
        # 获取检索到的文档片段（从实际RAG查询过程中获取）
        retrieved_chunks = await get_retrieved_chunks_from_rag(question, rag, mode='mix', top_k=10)
        
        response = rag.query(question, param=QueryParam(mode='mix', top_k=10))
        if progress_callback:
            stop_event.set()
            smooth_thread.join()
            progress_callback(50)
        # fallback 检测增强：只要 response 为空、Insufficient Data.、或其他无效内容，必定 fallback
        if response is None or is_invalid_response(str(response)):
            print(f"🔄 RAG 返回无效答案，触发 fallback 到 ChatGPT 专家模式")
            expert_response = await query_with_chatgpt_expert(question, language)
            if expert_response:
                response = expert_response
                print(f"✅ ChatGPT 专家模式返回有效答案")
            else:
                response = "很抱歉，当前无法获取有效的专家建议。"
        else:
            print(f"✅ RAG 返回有效答案，无需 fallback")
        if progress_callback:
            stop_event.set()
            smooth_thread.join()
            progress_callback(80)
        # 计算token和成本
        input_tokens = calculate_tokens(question)
        output_tokens = calculate_tokens(response)
        cost_info = calculate_cost(input_tokens, output_tokens)
        
        # 评分
        score_info = score_response(question, response, 'mix')
        
        # 更新成本统计
        cost_stats["total_input_tokens"] += input_tokens
        cost_stats["total_output_tokens"] += output_tokens
        cost_stats["total_cost"] += cost_info["total_cost"]
        
        # 记录到token_usage_history列表（用于前端图表显示）
        token_history_record = {
            "timestamp": datetime.now().isoformat(),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost": cost_info["total_cost"]
        }
        token_usage_history.append(token_history_record)
        
        # 记录查询历史
        query_record = {
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "question": question,
            "response": response,
            "mode": 'mix',
            "language": language,
            "score": score_info["total_score"],
            "cost": cost_info["total_cost"],
            "input_tokens": input_tokens,
            "output_tokens": output_tokens
        }
        query_history.append(query_record)
        
        return {
            'response': response,
            'timestamp': query_record["timestamp"],
            'language': language,
            'mode': 'mix',
            'score': score_info,
            'cost': cost_info,
            'tokens': {
                'input': input_tokens,
                'output': output_tokens
            },
            'context': retrieved_chunks,  # 添加检索到的文档片段
            'documents': retrieved_chunks,  # 兼容性字段
            'metadata': {
                'retrieval_method': 'mix',
                'chunks_count': len(retrieved_chunks)
            }
        }
    except Exception as e:
        return {"error": str(e)}
    finally:
        rag.llm_model_func = original_llm_func
        if progress_callback: progress_callback(100)

async def get_retrieved_chunks(question, rag_instance, top_k=10):
    """获取检索到的文档片段"""
    try:
        # 从向量数据库中检索相关文档片段
        chunks = await rag_instance.chunks_vdb.query(question, top_k=top_k)
        
        retrieved_chunks = []
        for i, chunk in enumerate(chunks):
            chunk_data = {
                'id': i + 1,
                'content': chunk.get('content', ''),
                'source': chunk.get('full_doc_id', 'Unknown Document'),
                'metadata': {
                    'chunk_id': chunk.get('id', ''),
                    'tokens': chunk.get('tokens', 0),
                    'chunk_order_index': chunk.get('chunk_order_index', 0)
                },
                'score': chunk.get('score', 0.8)
            }
            retrieved_chunks.append(chunk_data)
        
        return retrieved_chunks
    except Exception as e:
        print(f"获取检索片段错误: {e}")
        return []

async def query_with_best_mode(question, language, progress_callback=None):
    """Best Model模式：运行所有5个模式评分，返回最佳结果（需要更多时间但提供最佳答案）"""
    modes = ["naive", "local", "global", "hybrid", "mix"]
    best_result = None
    best_score = 0
    best_mode = "mix"
    mode_results = {}
    system_prompt = generate_system_prompt(question, language)
    original_llm_func = rag.llm_model_func
    async def llm_with_system_prompt(prompt, system_prompt=None, history_messages=[], **kwargs):
        return await original_llm_func(prompt, system_prompt=system_prompt, history_messages=history_messages, **kwargs)
    rag.llm_model_func = llm_with_system_prompt
    
    def send_log(level, message):
        """发送日志信息"""
        if progress_callback:
            try:
                import json
                log_data = {
                    "type": "log",
                    "level": level,
                    "message": message
                }
                progress_callback(json.dumps(log_data))
            except:
                pass
    
    def send_progress(percent):
        """发送进度信息"""
        if progress_callback:
            try:
                import json
                progress_data = {
                    "type": "progress",
                    "value": percent
                }
                progress_callback(json.dumps(progress_data))
            except:
                pass
    
    try:
        send_log("INFO", "Starting Best Mode analysis...")
        send_progress(10)  # 开始
        
        modes = ["naive", "local", "global", "hybrid", "mix"]
        progress_points = [20, 35, 50, 65, 80]
        cur_progress = 10
        
        for idx, mode in enumerate(modes):
            next_progress = progress_points[idx] if idx < len(progress_points) else 80
            try:
                send_log("INFO", f"Processing {mode.upper()} mode...")
                response = rag.query(question, param=QueryParam(mode=mode, top_k=10))
                
                # 计算token和成本
                input_tokens = calculate_tokens(question)
                output_tokens = calculate_tokens(response)
                cost_info = calculate_cost(input_tokens, output_tokens)
                
                # 评分
                score_info = score_response(question, response, mode)
                
                # 记录结果
                result = {
                    "response": response,
                    "mode": mode,
                    "score": score_info["total_score"],
                    "cost": cost_info,
                    "tokens": {
                        "input": input_tokens,
                        "output": output_tokens
                    },
                    "score_details": score_info
                }
                
                mode_results[mode] = result
                
                # 更新最佳结果
                if score_info["total_score"] > best_score:
                    best_score = score_info["total_score"]
                    best_result = result
                    best_mode = mode
                    send_log("SUCCESS", f"{mode.upper()} mode achieved best score: {best_score:.2f}")
                else:
                    send_log("INFO", f"{mode.upper()} mode score: {score_info['total_score']:.2f}")
                
                # 每完成一个模式推送一次进度
                send_progress(next_progress)
                cur_progress = next_progress
                
            except Exception as e:
                send_log("ERROR", f"{mode.upper()} mode failed: {str(e)}")
                print(f"模式 {mode} 查询失败: {e}")
                continue
        
        # 统计/评分后推送90%
        send_log("INFO", "Analyzing all mode results...")
        send_progress(90)
        
        # 最终完成
        send_log("SUCCESS", f"Best Mode analysis complete. Best mode: {best_mode.upper()}")
        send_progress(100)
        
        rag.llm_model_func = original_llm_func
        if best_result:
            # 更新成本统计 - 统计所有5个模式的真实消耗
            total_input_tokens = sum(result["tokens"]["input"] for result in mode_results.values())
            total_output_tokens = sum(result["tokens"]["output"] for result in mode_results.values())
            total_cost = sum(result["cost"]["total_cost"] for result in mode_results.values())
            
            cost_stats["total_input_tokens"] += total_input_tokens
            cost_stats["total_output_tokens"] += total_output_tokens
            cost_stats["total_cost"] += total_cost
            
            # 记录到token_usage_history列表（用于前端图表显示）
            token_history_record = {
                "timestamp": datetime.now().isoformat(),
                "input_tokens": total_input_tokens,  # 使用真实的总消耗
                "output_tokens": total_output_tokens,  # 使用真实的总消耗
                "total_tokens": total_input_tokens + total_output_tokens,
                "cost": total_cost
            }
            token_usage_history.append(token_history_record)
            
            # 记录查询历史 - 优化存储结构，只保留必要信息
            query_record = {
                "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                "question": question,
                "response": best_result["response"],
                "mode": best_mode,
                "language": language,
                "score": best_result["score"],
                "cost": total_cost,  # 使用真实的总成本
                "input_tokens": total_input_tokens,  # 使用真实的总消耗
                "output_tokens": total_output_tokens,  # 使用真实的总消耗
                "mode_summary": {  # 只保留模式评分摘要，不存完整结果
                    "naive_score": mode_results.get("naive", {}).get("score", 0),
                    "local_score": mode_results.get("local", {}).get("score", 0),
                    "global_score": mode_results.get("global", {}).get("score", 0),
                    "hybrid_score": mode_results.get("hybrid", {}).get("score", 0),
                    "mix_score": mode_results.get("mix", {}).get("score", 0),
                    "best_mode": best_mode
                }
            }
            query_history.append(query_record)
            
            # 获取最佳模式的检索片段（从实际RAG查询过程中获取）
            retrieved_chunks = await get_retrieved_chunks_from_rag(question, rag, mode=best_mode, top_k=10)
            
            return {
                "response": best_result["response"],
                "timestamp": query_record["timestamp"],
                "language": language,
                "mode": best_mode,
                "score": best_result["score_details"],
                "cost": {"total_cost": total_cost},  # 返回真实总成本
                "tokens": {
                    "input": total_input_tokens,  # 返回真实总消耗
                    "output": total_output_tokens
                },
                "mode_results": mode_results,
                "best_mode": best_mode,
                'context': retrieved_chunks,  # 添加检索到的文档片段
                'documents': retrieved_chunks,  # 兼容性字段
                'metadata': {
                    'retrieval_method': best_mode,
                    'chunks_count': len(retrieved_chunks)
                }
            }
        else:
            return {"error": "所有模式都查询失败"}
            
    except Exception as e:
        rag.llm_model_func = original_llm_func
        return {"error": f"查询出错: {str(e)}"}
    finally:
        rag.llm_model_func = original_llm_func

# 文档ID到RAG实例的映射（简单内存实现，实际可优化为持久化/动态加载）
doc_rag_map = {}

def get_rag_for_doc(doc_id):
    if doc_id == 'gasproject':
        return rag
    if doc_id in doc_rag_map:
        return doc_rag_map[doc_id]
    
    # 动态获取文档的RAG实例
    try:
        from document_processor import document_processor
        if document_processor.is_document_processed(doc_id):
            new_rag = document_processor.get_rag_instance(doc_id)
            doc_rag_map[doc_id] = new_rag
            return new_rag
    except Exception as e:
        print(f"⚠️ 获取文档RAG实例失败: {e}")
    
    # 如果获取失败，返回默认RAG实例
    return rag

@app.route('/')
@login_required
def index():
    return render_template('dashboard.html')

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@app.route('/chat_interface')
@login_required
def chat_interface():
    return render_template('index.html')

@app.route('/chat/<doc_id>')
@login_required
def chat_with_document(doc_id):
    """跳转到聊天页面并指定文档"""
    return render_template('index.html', selected_doc_id=doc_id)

@app.route('/knowledge')
@login_required
def knowledge():
    return render_template('knowledge.html')

@app.route('/test_upload')
def test_upload():
    return send_file('test_multiple_upload.html')

@app.route('/settings')
@login_required
def settings():
    return render_template('settings.html')

@app.route('/charts')
@login_required
def charts():
    return render_template('charts.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        # 检查是否是JSON请求
        if request.is_json:
            data = request.get_json()
            username = data.get('username')
            password = data.get('password')
        else:
            username = request.form.get('username')
            password = request.form.get('password')

        # 这里应该从数据库或配置文件加载实际的用户名和密码
        # 为了简单起见，这里使用硬编码的值
        if username == 'admin' and password == 'password':
            session['logged_in'] = True
            if request.is_json:
                return jsonify({'success': True, 'redirect': url_for('index')})
            else:
                return redirect(url_for('index'))
        else:
            if request.is_json:
                return jsonify({'success': False, 'error': 'Invalid username or password'}), 401
            else:
                return render_template('login.html', error='Invalid username or password')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/chat', methods=['POST'])
@login_required
def chat():
    """
    聊天接口 - 完全按照721.1的逻辑
    """
    try:
        data = request.get_json()
        question = data.get('message', '')
        mode = data.get('mode', 'mix')  # 默认使用mix模式（快速）
        has_document = data.get('hasDocument', False)
        task_id = data.get('task_id') or str(uuid.uuid4())  # 获取或生成唯一task_id
        
        # 如果有文档内容，提取问题和文档
        actual_question = question
        if has_document and 'Document Content:' in question:
            parts = question.split('Question:', 1)
            if len(parts) == 2:
                document_content = parts[0].replace('Document Content:', '').strip()
                actual_question = parts[1].strip()
                
                # 计算token数量并限制文档长度
                max_document_tokens = 80000  # 为embedding和LLM留出空间
                document_tokens = calculate_tokens(document_content)
                
                if document_tokens > max_document_tokens:
                    print(f"⚠️  文档token数量({document_tokens})超过限制({max_document_tokens})，进行截断")
                    # 截断文档内容
                    truncated_content = token_encoder.decode(token_encoder.encode(document_content)[:max_document_tokens])
                    document_content = truncated_content + "\n\n[文档内容已截断，仅显示前80,000个tokens]"
                    print(f"✅ 文档已截断，当前token数量: {calculate_tokens(document_content)}")
                
                # 构建包含文档的prompt
                enhanced_question = f"""
Based on the following document content, please answer the question:

Document:
{document_content}

Question: {actual_question}

Please provide a comprehensive answer based on the document content.
"""
                question = enhanced_question
        
        # 输入验证
        if not question:
            return jsonify({'error': '请输入问题'})
        
        # 简单的输入验证
        if len(question.strip()) < 2:
            return jsonify({'error': '问题太短，请输入更详细的问题'})
        
        # 注册进度队列
        q = queue.Queue()
        set_task_progress_queue(task_id, q)
        def progress_callback(val):
            try:
                q.put(val)
            except Exception:
                pass
        
        # 记录当前选择的文档（不重新初始化RAG，保持原有逻辑）
        get_rag_for_selected_document()
        
        # 检测语言（使用实际问题检测语言）
        language = detect_language(actual_question)
        
        if mode == 'best':
            # 只有明确选择best模式时才运行所有模式评分
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import nest_asyncio
                    nest_asyncio.apply()
                    result = loop.run_until_complete(query_with_best_mode(actual_question, language, progress_callback))
                else:
                    result = loop.run_until_complete(query_with_best_mode(actual_question, language, progress_callback))
            except RuntimeError:
                result = asyncio.run(query_with_best_mode(actual_question, language, progress_callback))
        else:
            # 默认使用mix模式（快速响应）
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import nest_asyncio
                    nest_asyncio.apply()
                    result = loop.run_until_complete(query_with_mix_mode(actual_question, language, progress_callback=progress_callback))
                else:
                    result = loop.run_until_complete(query_with_mix_mode(actual_question, language, progress_callback=progress_callback))
            except RuntimeError:
                result = asyncio.run(query_with_mix_mode(actual_question, language, progress_callback=progress_callback))
        
        if 'error' in result:
            return jsonify({'success': False, 'error': result['error']})
        else:
            # 计算token使用情况
            try:
                input_tokens = calculate_tokens(actual_question)
                output_tokens = calculate_tokens(result['response'])
                total_tokens = input_tokens + output_tokens
                cost = calculate_cost(input_tokens, output_tokens)
            except Exception as e:
                print(f"⚠️ Token计算失败: {e}")
                input_tokens = 0
                output_tokens = 0
                total_tokens = 0
                cost = 0
            
            # 记录token使用情况
            try:
                token_usage_data = {
                    'timestamp': datetime.now().isoformat(),
                    'input_tokens': input_tokens,
                    'output_tokens': output_tokens,
                    'total_tokens': total_tokens,
                    'cost': cost,
                    'mode': mode
                }
                
                # 保存到token使用历史
                token_history_file = 'token_usage_history.json'
                try:
                    with open(token_history_file, 'r', encoding='utf-8') as f:
                        history = json.load(f)
                except (FileNotFoundError, json.JSONDecodeError):
                    history = []
                
                history.append(token_usage_data)
                
                # 只保留最近1000条记录
                if len(history) > 1000:
                    history = history[-1000:]
                
                with open(token_history_file, 'w', encoding='utf-8') as f:
                    json.dump(history, f, ensure_ascii=False, indent=2)
                    
            except Exception as e:
                print(f"⚠️ Token使用记录失败: {e}")
            
            # 生成空的引用列表（保持与725.1版本兼容）
            references = []
            
            return jsonify({
                'success': True,
                'response': result['response'],
                'references': references,  # 保持与725.1版本兼容
                'timestamp': result.get('timestamp', ''),
                'language': result.get('language', 'english'),
                'mode_used': result.get('mode', result.get('best_mode', 'mix')),
                'processing_time': 0,
                'score': result.get('score', {}),
                'cost': result.get('cost', {}),
                'tokens': result.get('tokens', {})
            })
        
    except Exception as e:
        print(f"❌ Chat接口异常: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'服务器内部错误: {str(e)}'})

@app.route('/upload_document', methods=['POST'])
@login_required
def upload_document():
    file = request.files.get('file')
    if not file:
        return jsonify({'success': False, 'message': '未选择文件'})
    
    # 保存文件到static/uploads/
    upload_dir = os.path.join('static', 'uploads')
    os.makedirs(upload_dir, exist_ok=True)
    save_path = os.path.join(upload_dir, file.filename)
    file.save(save_path)
    doc_id = os.path.splitext(file.filename)[0]
    
    # 使用独立的文档处理器
    try:
        from document_processor import document_processor
        
        # 检查文档是否已处理
        if document_processor.is_document_processed(doc_id):
            return jsonify({'success': True, 'message': '文档已存在，无需重复处理'})
        
        # 异步处理文档
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        success = loop.run_until_complete(document_processor.process_document(doc_id, save_path))
        loop.close()
        
        if success:
            return jsonify({'success': True, 'message': '文档上传并处理成功'})
        else:
            return jsonify({'success': False, 'message': '文档处理失败'})
            
    except Exception as e:
        return jsonify({'success': False, 'message': f'处理失败: {str(e)}'})

@app.route('/upload_documents', methods=['POST'])
@login_required
def upload_documents():
    """多文件上传接口"""
    files = request.files.getlist('files')
    if not files:
        return jsonify({'success': False, 'message': '未选择文件'})
    
    uploaded_count = 0
    failed_files = []
    
    # 保存文件到static/uploads/
    upload_dir = os.path.join('static', 'uploads')
    os.makedirs(upload_dir, exist_ok=True)
    
    # 创建进度队列
    task_id = str(uuid.uuid4())
    progress_queue = queue.Queue()
    set_task_progress_queue(task_id, progress_queue)
    
    def update_progress(progress):
        try:
            progress_queue.put(progress)
        except Exception as e:
            print(f"⚠️ 进度更新失败: {e}")
            # 不抛出异常，避免影响主流程
    
    try:
        total_files = len(files)
        for i, file in enumerate(files):
            try:
                # 更新进度 - 开始处理文件
                progress = int((i / max(total_files, 1)) * 80)  # 0-80%用于文件处理
                update_progress(progress)
                
                save_path = os.path.join(upload_dir, file.filename)
                file.save(save_path)
                
                doc_id = os.path.splitext(file.filename)[0]
                
                # 使用独立的文档处理器
                from document_processor import document_processor
                
                # 检查文档是否已处理
                if document_processor.is_document_processed(doc_id):
                    print(f"文档已存在，跳过: {doc_id}")
                    # 跳过时也要更新进度
                    skip_progress = int(((i + 1) / max(total_files, 1)) * 80)
                    update_progress(skip_progress)
                    continue
                
                # 异步处理文档
                import asyncio
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                success = loop.run_until_complete(document_processor.process_document(doc_id, save_path))
                loop.close()
                
                if success:
                    uploaded_count += 1
                    print(f"✅ 文档处理成功: {doc_id}")
                else:
                    failed_files.append(file.filename)
                    print(f"❌ 文档处理失败: {doc_id}")
                
                # 更新进度 - 文件处理完成
                progress = int(((i + 1) / max(total_files, 1)) * 80)
                update_progress(progress)
                    
            except Exception as e:
                failed_files.append(file.filename)
                print(f"❌ 文档处理异常: {file.filename} - {str(e)}")
                # 异常情况下也要更新进度
                progress = int(((i + 1) / max(total_files, 1)) * 80)
                update_progress(progress)
        
        # 更新进度 - 完成阶段 (80-100%)
        update_progress(100)
        
        if uploaded_count > 0:
            message = f"Successfully processed {uploaded_count} document(s)"
            if failed_files:
                message += f", failed {len(failed_files)}: {', '.join(failed_files)}"
            return jsonify({
                'success': True, 
                'message': message,
                'uploaded_count': uploaded_count,
                'failed_files': failed_files,
                'task_id': task_id
            })
        else:
            return jsonify({
                'success': False, 
                'message': f'All documents processing failed: {", ".join(failed_files)}',
                'failed_files': failed_files,
                'task_id': task_id
            })
            
    except Exception as e:
        update_progress(100)
        return jsonify({
            'success': False, 
            'message': f'Processing failed: {str(e)}',
            'task_id': task_id
        })
    finally:
        # 清理进度队列
        remove_task_progress_queue(task_id)

@app.route('/list_documents')
@login_required
def list_documents():
    try:
        from document_processor import document_processor
        
        # 获取已处理的文档列表
        processed_docs = document_processor.list_processed_documents()
        docs = []
        
        # 动态处理所有已处理的文档，不再限制白名单
        for doc_id in processed_docs:
            doc_info = document_processor.get_document_info(doc_id)
            if doc_info:
                # 从文件名获取文档名称
                file_name = os.path.basename(doc_info.get('file_path', ''))
                name = os.path.splitext(file_name)[0] if file_name else doc_id
                
                docs.append({
                    'id': doc_id,
                    'name': name,
                    'description': f'Processed document with {doc_info.get("chunks_count", 0)} chunks',
                    'document_count': doc_info.get('total_docs', 1),
                    'updated_at': doc_info.get('processed_at', 'unknown'),
                    'status': doc_info.get('status', 'processed')
                })
        
        # 添加默认的gasproject文档（全局RAG系统）
        # 读取全局RAG系统的文档状态
        try:
            global_status_file = "stakeholder_management_rag_sync/kv_store_doc_status.json"
            if os.path.exists(global_status_file):
                with open(global_status_file, 'r', encoding='utf-8') as f:
                    global_status = json.load(f)
                
                # 计算总文档数和最新更新时间
                total_docs = len(global_status)
                latest_time = max(doc.get('updated_at', '') for doc in global_status.values())
                
                gasproject_info = {
                    'id': 'gasproject',
                    'name': 'Gas Project',
                    'description': f'Woodside Scarborough Gas Project documents ({total_docs} documents)',
                    'document_count': total_docs,
                    'updated_at': latest_time,
                    'status': 'processed'
                }
                docs.append(gasproject_info)
        except Exception as e:
            print(f"读取全局RAG状态失败: {e}")
            # 如果读取失败，添加默认的gasproject信息
            gasproject_info = {
                'id': 'gasproject',
                'name': 'Gas Project',
                'description': 'Woodside Scarborough Gas Project documents (Global RAG system)',
                'document_count': 11,
                'updated_at': '2025-07-22T15:36:37.882164',
                'status': 'processed'
            }
            docs.append(gasproject_info)
        
        return jsonify({'documents': docs})
        
    except Exception as e:
        # 如果文档处理器不可用，返回空列表
        return jsonify({'documents': []})

@app.route('/select_document', methods=['POST'])
@login_required
def select_document():
    """选择当前文档"""
    try:
        data = request.get_json()
        doc_id = data.get('doc_id')
        
        if doc_id:
            # 动态验证文档是否存在，不再限制白名单
            from document_processor import document_processor
            
            # 检查是否是gasproject（全局RAG系统）
            if doc_id == 'gasproject':
                session['selected_document'] = doc_id
                return jsonify({'success': True, 'message': f'已选择文档: {doc_id}'})
            
            # 检查文档是否已处理
            if document_processor.is_document_processed(doc_id):
                session['selected_document'] = doc_id
                return jsonify({'success': True, 'message': f'已选择文档: {doc_id}'})
            else:
                return jsonify({'success': False, 'message': '文档未处理或不存在'})
        else:
            return jsonify({'success': False, 'message': '缺少文档ID'})
    except Exception as e:
        return jsonify({'success': False, 'message': f'选择文档失败: {str(e)}'})

@app.route('/get_selected_document')
@login_required
def get_selected_document():
    """获取当前选择的文档"""
    selected_doc = session.get('selected_document', 'gasproject')  # 默认为gasproject
    return jsonify({'selected_document': selected_doc})

@app.route('/delete_document', methods=['POST'])
@login_required
def delete_document():
    """删除文档"""
    try:
        data = request.get_json()
        doc_id = data.get('doc_id')
        
        if not doc_id:
            return jsonify({'success': False, 'message': 'Missing document ID'})
        
        # 不允许删除gasproject（默认文档）
        if doc_id == 'gasproject':
            return jsonify({'success': False, 'message': 'Cannot delete default document (gasproject)'})
        
        # 动态验证文档是否存在，不再限制白名单
        from document_processor import document_processor
        if not document_processor.is_document_processed(doc_id):
            return jsonify({'success': False, 'message': 'Document not found or not processed'})
        
        # 删除文档相关的所有文件
        import shutil
        import os
        
        # 1. 删除处理后的文档目录
        processed_dir = f"./static/processed_docs/{doc_id}"
        if os.path.exists(processed_dir):
            shutil.rmtree(processed_dir)
            print(f"✅ 删除处理目录: {processed_dir}")
        
        # 2. 删除知识图谱文件
        graph_html = f"./static/graphs/{doc_id}.html"
        graph_js = f"./static/graphs/{doc_id}_graph_json.js"
        
        if os.path.exists(graph_html):
            os.remove(graph_html)
            print(f"✅ 删除知识图谱HTML: {graph_html}")
        
        if os.path.exists(graph_js):
            os.remove(graph_js)
            print(f"✅ 删除知识图谱JS: {graph_js}")
        
        # 3. 删除上传的原始文件
        upload_file = f"./static/uploads/{doc_id}.txt"
        if os.path.exists(upload_file):
            os.remove(upload_file)
            print(f"✅ 删除原始文件: {upload_file}")
        
        # 4. 更新文档处理器状态
        try:
            from document_processor import document_processor
            if document_processor.delete_document(doc_id):
                print(f"✅ 更新文档处理器状态: 删除 {doc_id}")
            else:
                print(f"⚠️ 文档处理器中未找到文档: {doc_id}")
        except Exception as e:
            print(f"⚠️ 更新文档处理器状态失败: {e}")
            
            # 备用方案：直接更新文档映射文件
            mapping_file = "./static/processed_docs/document_mapping.json"
            if os.path.exists(mapping_file):
                try:
                    with open(mapping_file, 'r', encoding='utf-8') as f:
                        mapping = json.load(f)
                    
                    # 删除文档映射
                    if doc_id in mapping:
                        del mapping[doc_id]
                    
                    with open(mapping_file, 'w', encoding='utf-8') as f:
                        json.dump(mapping, f, ensure_ascii=False, indent=2)
                    
                    print(f"✅ 备用方案更新文档映射: 删除 {doc_id}")
                except Exception as e2:
                    print(f"⚠️ 备用方案更新文档映射失败: {e2}")
        
        # 5. 如果删除的是当前选中的文档，重置为gasproject
        if session.get('selected_document') == doc_id:
            session['selected_document'] = 'gasproject'
            print(f"✅ 重置当前选择文档为: gasproject")
        
        return jsonify({'success': True, 'message': f'Document {doc_id} deleted successfully'})
        
    except Exception as e:
        print(f"❌ 删除文档失败: {e}")
        return jsonify({'success': False, 'message': f'Delete failed: {str(e)}'})

@app.route('/stats')
@login_required
def get_stats():
    """获取统计信息"""
    return jsonify({
        'cost_stats': cost_stats,
        'query_history': query_history[-10:],  # 最近10条记录
        'total_queries': len(query_history)
    })

@app.route('/token_usage')
@login_required
def get_token_usage():
    """获取token使用情况"""
    try:
        # 获取查询参数
        days = request.args.get('days', 7, type=int)
        summary_only = request.args.get('summary', 'false').lower() == 'true'
        
        # 计算总使用情况
        total_input_tokens = sum(record.get('input_tokens', 0) for record in token_usage_history)
        total_output_tokens = sum(record.get('output_tokens', 0) for record in token_usage_history)
        total_cost = sum(record.get('cost', 0) for record in token_usage_history)
        
        total_usage = {
            "total_tokens": total_input_tokens + total_output_tokens,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "estimated_cost": total_cost
        }
        
        # 按模型分组（这里简化为单一模型）
        model_usage = {
            "gpt-4o-mini": {
                "total_tokens": total_usage["total_tokens"],
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "estimated_cost": total_cost,
                "requests": len(token_usage_history)
            }
        }
        
        response_data = {
            "total": total_usage,
            "models": model_usage,
            "last_updated": get_local_time().isoformat()
        }
        
        # 如果不只是摘要，添加每日使用情况
        if not summary_only:
            # 按日期分组统计
            from collections import defaultdict
            daily_stats = defaultdict(lambda: {"total_tokens": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0, "requests": 0})
            
            for record in token_usage_history:
                # 将ISO格式时间戳转换为本地日期格式
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(record["timestamp"].replace('Z', '+00:00'))
                    date = dt.strftime("%Y/%m/%d")  # 格式化为 YYYY/MM/DD
                except Exception as e:
                    print(f"⚠️ 日期解析失败: {e}")
                    date = record["timestamp"][:10]  # 备用方案
                daily_stats[date]["total_tokens"] += record.get("total_tokens", 0)
                daily_stats[date]["input_tokens"] += record.get("input_tokens", 0)
                daily_stats[date]["output_tokens"] += record.get("output_tokens", 0)
                daily_stats[date]["cost"] += record.get("cost", 0)
                daily_stats[date]["requests"] += 1
            
            # 转换为列表格式
            recent_daily = []
            for date, stats in sorted(daily_stats.items(), reverse=True)[:days]:
                recent_daily.append({
                    "date": date,
                    "total_tokens": stats["total_tokens"],
                    "input_tokens": stats["input_tokens"],
                    "output_tokens": stats["output_tokens"],
                    "estimated_cost": stats["cost"],
                    "requests": stats["requests"]
                })
            
            response_data["recent_daily"] = recent_daily
        
        return jsonify({
            "success": True,
            "data": response_data,
            "history": token_usage_history
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/token_usage')
@login_required
def get_token_usage_history():
    """获取token使用历史记录（用于前端图表）"""
    try:
        # 返回token_usage_history列表，格式符合前端图表需求
        return jsonify(token_usage_history)
    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

@app.route('/test_modes')
@login_required
def test_modes():
    """测试不同查询模式"""
    test_question = "What are the key stakeholder engagement strategies in the Scarborough project?"
    modes = ["naive", "local", "global", "hybrid", "mix"]
    results = []
    
    for mode in modes:
        try:
            response = rag.query(test_question, param=QueryParam(mode=mode, top_k=10))
            score_info = score_response(test_question, response, mode)
            results.append({
                'mode': mode,
                'response': response[:200] + "..." if len(response) > 200 else response,
                'score': score_info["total_score"],
                'feedback': score_info["feedback"]
            })
        except Exception as e:
            results.append({
                'mode': mode,
                'error': str(e)
            })
    
    return jsonify({'test_results': results})

@app.route('/health')
@login_required
def health():
    return jsonify({
        'status': 'healthy', 
        'rag_initialized': rag is not None,
        'total_queries': len(query_history),
        'total_cost': cost_stats["total_cost"]
    })

# --- SSE进度推送接口 ---
# 全局进度队列字典
task_progress_queues = {}

def set_task_progress_queue(task_id, q):
    task_progress_queues[task_id] = q

def get_task_progress_queue(task_id):
    return task_progress_queues.get(task_id)

def remove_task_progress_queue(task_id):
    task_progress_queues.pop(task_id, None)

@app.route('/progress')
def progress():
    task_id = request.args.get('task_id')
    if not task_id:
        # 如果没有task_id，直接返回完成状态
        def generate():
            yield f"data: 100\n\n"
        return Response(generate(), mimetype='text/event-stream')
    
    def event_stream():
        q = get_task_progress_queue(task_id)
        if not q:
            yield f"data: 100\n\n"
            return
        try:
            while True:
                try:
                    # 添加超时机制，避免无限等待
                    progress_data = q.get(timeout=30)  # 30秒超时
                    
                    # 检查是否是JSON格式的日志或进度信息
                    try:
                        import json
                        parsed_data = json.loads(progress_data)
                        if isinstance(parsed_data, dict) and 'type' in parsed_data:
                            # 这是JSON格式的日志或进度信息
                            yield f"data: {progress_data}\n\n"
                        else:
                            # 这是普通的进度数字
                            yield f"data: {progress_data}\n\n"
                    except (json.JSONDecodeError, TypeError):
                        # 不是JSON格式，按原来的方式处理
                        yield f"data: {progress_data}\n\n"
                    
                    # 检查是否完成
                    if isinstance(progress_data, (int, str)):
                        try:
                            progress_value = int(progress_data)
                            if progress_value >= 100:
                                break
                        except (ValueError, TypeError):
                            pass
                    elif isinstance(progress_data, str):
                        try:
                            parsed_data = json.loads(progress_data)
                            if parsed_data.get('type') == 'progress' and parsed_data.get('value', 0) >= 100:
                                break
                        except (json.JSONDecodeError, TypeError):
                            pass
                            
                except queue.Empty:
                    # 超时后返回100%进度
                    yield f"data: 100\n\n"
                    break
        except Exception as e:
            print(f"Progress stream error: {e}")
            yield f"data: 100\n\n"
        finally:
            remove_task_progress_queue(task_id)
    
    return Response(event_stream(), mimetype='text/event-stream')

async def get_retrieved_chunks_from_rag(question, rag_instance, mode='mix', top_k=10):
    """从LightRAG的实际查询过程中获取检索到的文档片段"""
    try:
        from lightrag.base import QueryParam
        
        # 创建查询参数
        query_param = QueryParam(mode=mode, top_k=top_k, only_need_context=True)
        
        # 调用LightRAG的查询函数获取上下文
        context_result = await rag_instance.aquery(question, query_param)
        
        retrieved_chunks = []
        
        if isinstance(context_result, dict):
            # 处理知识图谱上下文
            kg_context = context_result.get('kg_context', '')
            if kg_context:
                # 解析知识图谱上下文中的文档片段
                kg_chunks = parse_kg_context(kg_context, question)
                retrieved_chunks.extend(kg_chunks)
            
            # 处理向量检索上下文
            vector_context = context_result.get('vector_context', '')
            if vector_context:
                # 解析向量检索上下文中的文档片段
                vector_chunks = parse_vector_context(vector_context, question)
                retrieved_chunks.extend(vector_chunks)
        
        # 如果没有获取到上下文，尝试直接从向量数据库获取
        if not retrieved_chunks:
            retrieved_chunks = await get_retrieved_chunks(question, rag_instance, top_k)
        
        return retrieved_chunks
        
    except Exception as e:
        print(f"从RAG获取检索片段错误: {e}")
        # 回退到直接向量搜索
        return await get_retrieved_chunks(question, rag_instance, top_k)

def parse_kg_context(kg_context, question):
    """解析知识图谱上下文中的文档片段"""
    chunks = []
    
    try:
        # 按段落分割
        paragraphs = kg_context.split('\n\n')
        
        for i, paragraph in enumerate(paragraphs):
            if paragraph.strip() and len(paragraph.strip()) > 50:
                # 提取文档信息
                chunk_data = {
                    'id': i + 1,
                    'content': paragraph.strip(),
                    'source': 'Knowledge Graph',
                    'metadata': {
                        'type': 'kg_context',
                        'paragraph_index': i
                    },
                    'score': 0.8  # 知识图谱内容通常相关性较高
                }
                chunks.append(chunk_data)
        
        return chunks
    except Exception as e:
        print(f"解析知识图谱上下文错误: {e}")
        return []

def parse_vector_context(vector_context, question):
    """解析向量检索上下文中的文档片段"""
    chunks = []
    
    try:
        # 按chunk分割
        chunk_sections = vector_context.split('--New Chunk--')
        
        for i, section in enumerate(chunk_sections):
            if section.strip():
                # 提取时间信息
                created_at = None
                content = section.strip()
                
                # 检查是否有时间标记
                time_match = re.search(r'\[Created at: (.*?)\]\n', content)
                if time_match:
                    created_at = time_match.group(1)
                    content = content.replace(time_match.group(0), '').strip()
                
                if content and len(content) > 50:
                    chunk_data = {
                        'id': len(chunks) + 1,
                        'content': content,
                        'source': 'Vector Search',
                        'metadata': {
                            'type': 'vector_context',
                            'chunk_index': i,
                            'created_at': created_at
                        },
                        'score': 0.7
                    }
                    chunks.append(chunk_data)
        
        return chunks
    except Exception as e:
        print(f"解析向量上下文错误: {e}")
        return []

async def get_retrieved_chunks(question, rag_instance, top_k=10):
    """获取检索到的文档片段（回退方案）"""
    try:
        # 从向量数据库中检索相关文档片段
        chunks = await rag_instance.chunks_vdb.query(question, top_k=top_k)
        
        retrieved_chunks = []
        for i, chunk in enumerate(chunks):
            chunk_data = {
                'id': i + 1,
                'content': chunk.get('content', ''),
                'source': chunk.get('full_doc_id', 'Unknown Document'),
                'metadata': {
                    'chunk_id': chunk.get('id', ''),
                    'tokens': chunk.get('tokens', 0),
                    'chunk_order_index': chunk.get('chunk_order_index', 0)
                },
                'score': chunk.get('score', 0.8)
            }
            retrieved_chunks.append(chunk_data)
        
        return retrieved_chunks
    except Exception as e:
        print(f"获取检索片段错误: {e}")
        return []

if __name__ == '__main__':
    print("🚀 初始化 Stakeholder Management Chatbot Web 界面...")
    initialize_rag()
    print("🌐 启动 Web 服务器...")
    
    # 获取端口号，Render会自动设置PORT环境变量
    port = int(os.environ.get('PORT', 8081))
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True) 