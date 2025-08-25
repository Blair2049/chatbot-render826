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

# Apply nest_asyncio to support nested event loops
nest_asyncio.apply()

# Add current directory to Python path to import local lightrag modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables before importing other modules
def load_environment():
    """Load environment variables, support Secret Files"""
    
    # Check already set environment variables
    existing_api_key = os.getenv("OPENAI_API_KEY")
    if existing_api_key:
        # Verify integrity of existing API key
        if len(existing_api_key) < 100:
            print("⚠️  Warning: Set API key length insufficient, may be truncated")
            print(f"   Current key length: {len(existing_api_key)}")
            print("   Trying to reload environment variables...")
        else:
            print("✅ Using already set environment variables")
            return True
    
    # Priority 1: Check Render Secret Files
    secrets_dir = Path("/etc/secrets")
    if secrets_dir.exists():
        try:
            # Find .env file
            env_file = secrets_dir / ".env"
            if env_file.exists():
                with open(env_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            if '=' in line:
                                key, value = line.split('=', 1)
                                os.environ[key.strip()] = value.strip()
                print("✅ Loaded environment variables from Render Secret Files")
                return True
            
            # Find separate key file
            api_key_file = secrets_dir / "openai_api_key"
            if api_key_file.exists():
                with open(api_key_file, 'r') as f:
                    os.environ["OPENAI_API_KEY"] = f.read().strip()
                print("✅ Loaded API key from Secret Files")
                return True
        except Exception as e:
            print(f"⚠️  Failed to read Secret Files: {e}")
    
    # Priority 2: Check local .env files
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
                print(f"✅ Loaded environment variables from {env_file}")
                return True
            except Exception as e:
                print(f"⚠️  Failed to read {env_file}: {e}")
    
    return False

# Load environment variables
load_environment()

# Import and setup API key configuration
try:
    from api_key_config import setup_api_key, verify_api_key
    setup_api_key()
    verify_api_key()
except ImportError:
    print("⚠️  Warning: Cannot import API key configuration")

def get_local_time():
    """Get local timezone time"""
    utc_now = datetime.now(timezone.utc)
    local_tz = timezone(timedelta(hours=8))  # UTC+8
    local_time = utc_now.astimezone(local_tz)
    return local_time

def get_current_time():
    """Get current time（Local timezone）"""
    return get_local_time().strftime("%Y-%m-%d %H:%M:%S")

from lightrag import QueryParam
from lightrag import LightRAG
from lightrag.llm import openai_complete_if_cache, openai_embedding
from lightrag.utils import EmbeddingFunc
# from security_middleware import SecurityMiddleware, validate_input, require_api_key, log_security_event

app = Flask(__name__)

# AllowiframeEmbed，RemoveX-Frame-Options
@app.after_request
def remove_x_frame_options(response):
    response.headers.pop('X-Frame-Options', None)
    return response

# SetFlask secret keyForsession
app.secret_key = os.environ.get('SECRET_KEY', 'your-secret-key-change-this')

# Login verification decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('logged_in'):
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Initialize security middleware（Temporarily disabled）
# security = SecurityMiddleware(app)
# security.init_app(app)

# Global variables
rag = None
token_encoder = None
cost_stats = {
    "total_input_tokens": 0,
    "total_output_tokens": 0,
    "total_embedding_tokens": 0,
    "total_cost": 0.0
}
query_history = []
token_usage_history = []  # New：tokenToken usage history list

# Cost estimation configuration
COST_CONFIG = {
    "gpt-4o-mini": {
        "input_cost_per_1k_tokens": 0.00015,  # $0.00015 per 1K input tokens
        "output_cost_per_1k_tokens": 0.0006,  # $0.0006 per 1K output tokens
    },
    "text-embedding-ada-002": {
        "cost_per_1k_tokens": 0.0001,  # $0.0001 per 1K tokens
    }
}

# Scoring system configuration
SCORING_CONFIG = {
    "comprehensiveness_weight": 0.4,
    "diversity_weight": 0.3,
    "empowerment_weight": 0.3,
    "max_score": 10.0
}

# Expert mode system prompt
SYSTEM_PROMPT_PROJECT_EXPERT = (
    "You are a senior project management expert with experience in large-scale infrastructure projects in Australia. "
    "Provide concise, professional answers with headings, subheadings, bullet points, and examples. "
    "Base your advice on widely accepted frameworks such as PMBOK and real-world best practices."
)

# Global definitionLLMAndembeddingFunction
async def llm_model_func(
    prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs
) -> str:
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return "Error：APIAPI key notSet。PleaseRenderset in environment variablesSetOPENAI_API_KEY。"
        if not api_key.startswith("sk-"):
            return "Error：APIAPI key format incorrect，should start with'sk-'start。"
        
        # EnsureAPIAPI key is not truncated
        if len(api_key) < 100:
            return "Error：APIAPI key length insufficient，may be truncated。Please check environment variable settingsSet。"
        
        # Clean key of spaces，but keep full key
        api_key = api_key.strip()
        
        # AddtokenLimit，PreventExceed128,000 tokensOfLimit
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
            print(f"⚠️  TotaltokenQuantity({total_tokens})ExceedLimit({max_total_tokens})，Truncate")
            # Truncateprompt
            max_prompt_tokens = max_total_tokens - 10000  # Leave space for other content
            truncated_prompt = token_encoder.decode(token_encoder.encode(prompt)[:max_prompt_tokens])
            prompt = truncated_prompt + "\n\n[Prompt contentTruncate]"
            print(f"✅ PromptTruncate，CurrenttokenQuantity: {calculate_tokens(prompt)}")
        
        return await openai_complete_if_cache(
            "gpt-4o-mini",
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key=api_key,
            **kwargs
        )
    except Exception as e:
        print(f"LLMCallError: {e}")
        error_str = str(e).lower()
        if "invalid_api_key" in error_str or "incorrect api key" in error_str:
            return "Error：APIAPI key invalid or formatError。Please checkRenderset in environment variablesOfOPENAI_API_KEYSet。"
        elif "401" in error_str:
            return "Error：APIAuthentication failed。Please checkAPIif the API key is correct。"
        elif "invalid_request_error" in error_str:
            return "Error：APIInvalid request。Please checkAPIAPI key format。"
        else:
            return f"Sorry，ProcessYouOfencountered technical issues during request: {str(e)}"

async def embedding_func(texts: list[str]) -> np.ndarray:
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("Warning：APIAPI key notSet，Using zero vector")
            return np.zeros((len(texts), 1536))
        
        # EnsureAPIAPI key is not truncated
        if len(api_key) < 100:
            print("Warning：APIAPI key length insufficient，may be truncated")
            return np.zeros((len(texts), 1536))
        
        # Clean key of spaces，but keep full key
        api_key = api_key.strip()
        
        # AddtokenLimit，PreventExceed300,000 tokensOfLimit
        max_tokens_per_text = 8000  # For eachTextSetMaximumtokenNumber
        processed_texts = []
        
        for text in texts:
            text_tokens = calculate_tokens(text)
            if text_tokens > max_tokens_per_text:
                print(f"⚠️  TexttokenQuantity({text_tokens})ExceedLimit({max_tokens_per_text})，Truncate")
                truncated_text = token_encoder.decode(token_encoder.encode(text)[:max_tokens_per_text])
                processed_texts.append(truncated_text + "\n[TextAlreadyTruncate]")
            else:
                processed_texts.append(text)
        
        return await openai_embedding(
            processed_texts,
            model="text-embedding-ada-002",
            api_key=api_key
        )
    except Exception as e:
        print(f"EmbeddingCallError: {e}")
        # Return zero vector as fallback
        return np.zeros((len(texts), 1536))

def initialize_rag(working_dir="./stakeholder_management_rag_sync"):
    """Initialize LightRAG"""
    global rag, token_encoder
    
    try:
        # Checkset in environment variablesOfAPI Key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY Environment variable notSet。PleaseDuring deploymentSetThis environment variable。")
        
        # VerifyAPIAPI key format
        if not api_key.startswith("sk-"):
            raise ValueError("APIAPI key format incorrect，should start with'sk-'start")
        
        if len(api_key) < 20:
            raise ValueError("APIAPI key length insufficient，Please checkIs complete")
        
        # CheckAPI key contains special characters or spaces
        stripped_key = api_key.strip()
        if stripped_key != api_key:
            print("⚠️  Warning：APIAPI key contains leading or trailing spaces")
            api_key = stripped_key
        
        print(f"✅ APIAPI keyAlreadySet (Length: {len(api_key)})")
        print(f"   API keyPreview: {api_key[:10]}...{api_key[-4:]}")
        
        # Initialize token Encoder
        token_encoder = tiktoken.encoding_for_model("gpt-4o-mini")
        print(f"✅ TokenEncoderInitializeComplete")
        
    except Exception as e:
        print(f"❌ InitializeError: {e}")
        print("\n🔧 Solution:")
        print("1. InRenderconsoleSetEnvironment variables")
        print("2. Variable name: OPENAI_API_KEY")
        print("3. Variable value: YouOfCompleteOpenAI APIAPI key")
        print("4. EnsureAPI key formatCorrect（Start with'sk-'start）")
        print("5. Redeploy service")
        raise

    # InitializeLightRAG，Use same as success codeOfConfiguration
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
    
    print(f"✅ LightRAG InitializeComplete (Working directory: {working_dir})")

def get_rag_for_selected_document():
    """
    According toCurrentSelectOfGet corresponding documentOfRAGInstance
    Note：Do not change originalOfAnswer logic，Only switchNumberData source
    """
    global rag

    # GetCurrentSelectOfDocument
    selected_doc = session.get('selected_document', 'gasproject')

    # RecordCurrentSelectOfDocument
    if not hasattr(get_rag_for_selected_document, 'current_selected_doc') or get_rag_for_selected_document.current_selected_doc != selected_doc:
        print(f"📚 CurrentSelectOfDocument: {selected_doc}")
        get_rag_for_selected_document.current_selected_doc = selected_doc

        # According toSelectOfDocumentConfirmWorking directory
        if selected_doc == 'gasproject':
            working_dir = "./stakeholder_management_rag_sync"
        else:
            # DynamicProcessAnyDocument，Usedocument_processorGetWorking directory
            try:
                from document_processor import document_processor
                if document_processor.is_document_processed(selected_doc):
                    working_dir = document_processor.get_document_working_dir(selected_doc)
                else:
                    working_dir = "./stakeholder_management_rag_sync"  # Default
            except Exception as e:
                print(f"⚠️ GetDocumentWorking directoryFailed: {e}")
                working_dir = "./stakeholder_management_rag_sync"  # Default

        # ReInitializeRAGSystem to correspondingOfWorking directory
        print(f"🔄 SwitchRAGSystem to: {selected_doc} (Working directory: {working_dir})")
        try:
            initialize_rag(working_dir)
            print(f"✅ RAGSystemSwitchSuccessful: {selected_doc}")
        except Exception as e:
            print(f"❌ RAGSystemSwitchFailed: {e}")
            # IfSwitchFailed，UseDefaultDirectory
            initialize_rag("./stakeholder_management_rag_sync")

    # EnsureRAGInstanceExistsIn
    if rag is None:
        print("⚠️  RAGInstanceNotExistsIn，UseDefaultInitialize")
        initialize_rag()

    return True

def detect_language(text):
    """SimpleOfChinese-English detection"""
    chinese_chars = sum(1 for char in text if '\u4e00' <= char <= '\u9fff')
    return 'chinese' if chinese_chars > len(text) * 0.3 else 'english'

async def query_with_chatgpt_expert(question, language):
    """
    When RAG Return invalid answer，DirectlyCall ChatGPT Start withAnswer as project management expert
    Modification reason：EnsureIn RAG When unable to find relevant information，Still provide professionalOfProject management advice
    """
    try:
        # Get API API key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return "Error：APIAPI key notSet"
        
        # prompt
        if language == 'chinese':
            system_prompt = (
                "You are a seniorOfProject management expert, InWith rich experience in large-scale infrastructure projects in Australia。"
                "Please provide concise、ProfessionalOfAnswer, UseTitles, subheadings, key points And examples"
                "Provide suggestions based on widely accepted Of frameworks such as PMBOK And actual best practices."
            )
        else:
            system_prompt = SYSTEM_PROMPT_PROJECT_EXPERT
        
        # DirectlyCall ChatGPT
        response = await openai_complete_if_cache(
            "gpt-4o-mini",
            question,
            system_prompt=system_prompt,
            api_key=api_key
        )
        
        # token
        input_tokens = calculate_tokens(question)
        output_tokens = calculate_tokens(response)
        cost_info = calculate_cost(input_tokens, output_tokens)
        
        # update
        cost_stats["total_input_tokens"] += input_tokens
        cost_stats["total_output_tokens"] += output_tokens
        cost_stats["total_cost"] += cost_info["total_cost"]
        
        # Record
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
        print(f"ChatGPT expert mode CallError: {e}")
        return f"Sorry, expert mode not useful: {str(e)}"

def is_invalid_response(response):
    """
    Detect RAG returns whether the answer is an invalid answer
    Modification reason: Supports multiple matching keywords and ensures accurate identification of invalid answers
    """
    if not response:
        return True
    
    # Convert to lowercase for matching
    response_lower = response.lower().strip()
    
    # Invalid answer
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
        "Sorry, i can't provide",
        "没有足够信息",
        "无法回答",
        "未找到相关信息",
        "信息不可用",
    ]
    
    # Check if it contain any invalid keywords
    for keyword in invalid_keywords:
        if keyword in response_lower:
            return True
    
    # Check if the response is too short (less than 20 characters)
    short_valid_responses = [
        "hello", "hi", "hey", "你好", "你好",
        "thanks", "thank you", "谢谢", "谢谢你",
        "bye", "goodbye", "再见", "拜拜",
        "ok", "okay", "好"
    ]
    
    response_stripped = response.strip()
    if len(response_stripped) < 20:
        # Check
        if response_lower not in short_valid_responses:
            return True
        else:
            return False 
    
    return False

def generate_system_prompt(question, language='english'):
    """prompt"""
    if language == 'chinese':
        return f"""You are a professional stakeholder management consultant. Based on the Of Document information provided, please Answer users' questions honestly and accurately.

Answer Requirement:
1. Based on the Answer Of information in the Document first, and If information is Not sufficient, please provide suggestions based on best practices in the capacity of Start with Project management expert
2. Provide structured answers, using key points and sub-points
3. If data or facts are involved, please cite the specific source
4. For evaluation-related questions, if there is not enough subjective evaluation information in the document, please indicate that the information is insufficient
5. Maintain a professional and objective tone
6. When there is no relevant information in the document, provide professional advice as a project management expert

User Question: {question}

Please ask for an Answer based on Start with: """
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
    """TextOftokenQuantity"""
    return len(token_encoder.encode(text))

def calculate_cost(input_tokens, output_tokens, embedding_tokens=0):
    """APICall"""
    # LLM
    llm_input_cost = (input_tokens / 1000) * COST_CONFIG["gpt-4o-mini"]["input_cost_per_1k_tokens"]
    llm_output_cost = (output_tokens / 1000) * COST_CONFIG["gpt-4o-mini"]["output_cost_per_1k_tokens"]
    
    # embedding
    embedding_cost = (embedding_tokens / 1000) * COST_CONFIG["text-embedding-ada-002"]["cost_per_1k_tokens"]
    
    total_cost = llm_input_cost + llm_output_cost + embedding_cost
    
    return {
        "llm_input_cost": llm_input_cost,
        "llm_output_cost": llm_output_cost,
        "embedding_cost": embedding_cost,
        "total_cost": total_cost
    }

def score_response(query, response, mode):
    """Scoring System: Based on the original file Of evaluation criteria"""
    scores = {
        "comprehensiveness": 0.0,
        "diversity": 0.0,
        "empowerment": 0.0
    }
    
    # 
    general_questions = [
        "hi", "hello", "hey", "你好", "You好",
        "who are you", "what are you", "你是谁", "你是什么",
        "how are you", "你好吗", "你好吗？",
        "thanks", "thank you", "谢谢", "谢谢You",
        "bye", "goodbye", "再见", "拜拜"
    ]
    
    query_lower = query.lower().strip()
    is_general_question = any(gq in query_lower for gq in general_questions)
    
    # cal comprehensiveness
    response_length = len(response)
    query_complexity = len(query.split())
    
    if is_general_question:
        # For general questions, if Not is "Insufficient Data", a high score will be given
        if "信息Not足" not in response and "Insufficient Data" not in response:
            scores["comprehensiveness"] = 8.0
        else:
            # If is a general question but returns Insufficient Data, gives a lower score
            scores["comprehensiveness"] = 3.0
    else:
        # For project-related issues, Use the original logic
        if response_length > 100 and "信息Not足" not in response and "Insufficient Data" not in response:
            scores["comprehensiveness"] = min(10.0, response_length / 50)
        else:
            scores["comprehensiveness"] = max(1.0, response_length / 20)
    
    # cal diversity
    unique_words = len(set(response.lower().split()))
    total_words = len(response.split())
    if total_words > 0:
        diversity_ratio = unique_words / total_words
        scores["diversity"] = min(10.0, diversity_ratio * 15)
    
    # cal empowerment
    empowerment_keywords = ["建议", "推荐", "考虑", "分析", "评估", "建议", "recommend", "consider", "analyze", "evaluate"]
    empowerment_count = sum(1 for keyword in empowerment_keywords if keyword.lower() in response.lower())
    scores["empowerment"] = min(10.0, empowerment_count * 2)
    
    # For general questions, improve the score of empowerment
    if is_general_question and "信息Not足" not in response and "Insufficient Data" not in response:
        scores["empowerment"] = min(10.0, scores["empowerment"] + 3.0)
    
    # According to Query mode adjustment score 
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
    
    # cal Total score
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
    if progress_callback: progress_callback(20)  # 预ProcessComplete
    system_prompt = generate_system_prompt(question, language)
    original_llm_func = rag.llm_model_func
    
    async def llm_with_system_prompt(prompt, system_prompt=None, history_messages=[], **kwargs):
        return await original_llm_func(prompt, system_prompt=system_prompt, history_messages=history_messages, **kwargs)
    
    rag.llm_model_func = llm_with_system_prompt
    
    smooth_thread = None
    stop_event = threading.Event()
    try:
        # Smooth compensation in the retrieval/recall stage 20->50
        if progress_callback:
            smooth_thread = threading.Thread(target=smooth_progress, args=(20, 50, progress_callback, stop_event, 1, 0.3))
            smooth_thread.start()
        
        # Get from the actual RAG query process
        retrieved_chunks = await get_retrieved_chunks_from_rag(question, rag, mode='mix', top_k=10)
        
        response = rag.query(question, param=QueryParam(mode='mix', top_k=10))
        if progress_callback:
            stop_event.set()
            smooth_thread.join()
            progress_callback(50)
        # fallback Detect enhance
        if response is None or is_invalid_response(str(response)):
            print(f"🔄 RAG returns an invalid answer, triggering fallback to ChatGPT Expert mode.")
            expert_response = await query_with_chatgpt_expert(question, language)
            if expert_response:
                response = expert_response
                print(f"✅ ChatGPT's expert mode returns valid answers")
            else:
                response = "Sorry, Unable to Get valid Of expert advice."
        else:
            print(f"✅ RAG returns a valid answer without fallback")
        if progress_callback:
            stop_event.set()
            smooth_thread.join()
            progress_callback(80)
        # cal token And cost
        input_tokens = calculate_tokens(question)
        output_tokens = calculate_tokens(response)
        cost_info = calculate_cost(input_tokens, output_tokens)
        
        # Score
        score_info = score_response(question, response, 'mix')
        
        # Update cost statistics
        cost_stats["total_input_tokens"] += input_tokens
        cost_stats["total_output_tokens"] += output_tokens
        cost_stats["total_cost"] += cost_info["total_cost"]
        
        # Record
        token_history_record = {
            "timestamp": datetime.now().isoformat(),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost": cost_info["total_cost"]
        }
        token_usage_history.append(token_history_record)
        
        # query history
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
            'context': retrieved_chunks,  
            'documents': retrieved_chunks,  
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
    """Get检索到OfDocument片段"""
    try:
        # Retrieve relevant document fragments from the vector database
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
        print(f"Error in obtaining the retrieval fragment: {e}")
        return []

async def query_with_best_mode(question, language, progress_callback=None):
    """Best Model模式: Run all 5 mode scores and return the best result (it takes more time but provides the best answer)"""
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
        """Send log information"""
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
        """Send progress information"""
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
        send_progress(10)  
        
        modes = ["naive", "local", "global", "hybrid", "mix"]
        progress_points = [20, 35, 50, 65, 80]
        cur_progress = 10
        
        for idx, mode in enumerate(modes):
            next_progress = progress_points[idx] if idx < len(progress_points) else 80
            try:
                send_log("INFO", f"Processing {mode.upper()} mode...")
                response = rag.query(question, param=QueryParam(mode=mode, top_k=10))
                
                # cal token And cost
                input_tokens = calculate_tokens(question)
                output_tokens = calculate_tokens(response)
                cost_info = calculate_cost(input_tokens, output_tokens)
                
                # score
                score_info = score_response(question, response, mode)
                
                # Record results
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
                
                # update Best results
                if score_info["total_score"] > best_score:
                    best_score = score_info["total_score"]
                    best_result = result
                    best_mode = mode
                    send_log("SUCCESS", f"{mode.upper()} mode achieved best score: {best_score:.2f}")
                else:
                    send_log("INFO", f"{mode.upper()} mode score: {score_info['total_score']:.2f}")
                
                # Push the progress once each mode is completed
                send_progress(next_progress)
                cur_progress = next_progress
                
            except Exception as e:
                send_log("ERROR", f"{mode.upper()} mode failed: {str(e)}")
                print(f"模式 {mode} 查询Failed: {e}")
                continue
        
        # After statistics/scoring, 90% will be pushed
        send_log("INFO", "Analyzing all mode results...")
        send_progress(90)
        
        # complete
        send_log("SUCCESS", f"Best Mode analysis complete. Best mode: {best_mode.upper()}")
        send_progress(100)
        
        rag.llm_model_func = original_llm_func
        if best_result:
            # Update cost statistics - Calculate the actual consumption of all 5 models
            total_input_tokens = sum(result["tokens"]["input"] for result in mode_results.values())
            total_output_tokens = sum(result["tokens"]["output"] for result in mode_results.values())
            total_cost = sum(result["cost"]["total_cost"] for result in mode_results.values())
            
            cost_stats["total_input_tokens"] += total_input_tokens
            cost_stats["total_output_tokens"] += total_output_tokens
            cost_stats["total_cost"] += total_cost
            
            # Record
            token_history_record = {
                "timestamp": datetime.now().isoformat(),
                "input_tokens": total_input_tokens,  
                "output_tokens": total_output_tokens, 
                "total_tokens": total_input_tokens + total_output_tokens,
                "cost": total_cost
            }
            token_usage_history.append(token_history_record)
            
            # query history
            query_record = {
                "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                "question": question,
                "response": best_result["response"],
                "mode": best_mode,
                "language": language,
                "score": best_result["score"],
                "cost": total_cost,  
                "input_tokens": total_input_tokens,  
                "output_tokens": total_output_tokens,  
                "mode_summary": {  
                    "naive_score": mode_results.get("naive", {}).get("score", 0),
                    "local_score": mode_results.get("local", {}).get("score", 0),
                    "global_score": mode_results.get("global", {}).get("score", 0),
                    "hybrid_score": mode_results.get("hybrid", {}).get("score", 0),
                    "mix_score": mode_results.get("mix", {}).get("score", 0),
                    "best_mode": best_mode
                }
            }
            query_history.append(query_record)
            
            # Get from the actual RAG query process
            retrieved_chunks = await get_retrieved_chunks_from_rag(question, rag, mode=best_mode, top_k=10)
            
            return {
                "response": best_result["response"],
                "timestamp": query_record["timestamp"],
                "language": language,
                "mode": best_mode,
                "score": best_result["score_details"],
                "cost": {"total_cost": total_cost},  
                "tokens": {
                    "input": total_input_tokens,  
                    "output": total_output_tokens
                },
                "mode_results": mode_results,
                "best_mode": best_mode,
                'context': retrieved_chunks,  
                'documents': retrieved_chunks,  
                'metadata': {
                    'retrieval_method': best_mode,
                    'chunks_count': len(retrieved_chunks)
                }
            }
        else:
            return {"error": "All query modes are Failed"}
            
    except Exception as e:
        rag.llm_model_func = original_llm_func
        return {"error": f"Query error: {str(e)}"}
    finally:
        rag.llm_model_func = original_llm_func

# DocumentID
doc_rag_map = {}

def get_rag_for_doc(doc_id):
    if doc_id == 'gasproject':
        return rag
    if doc_id in doc_rag_map:
        return doc_rag_map[doc_id]
    
    # DynamicGetDocumentOfRAGInstance
    try:
        from document_processor import document_processor
        if document_processor.is_document_processed(doc_id):
            new_rag = document_processor.get_rag_instance(doc_id)
            doc_rag_map[doc_id] = new_rag
            return new_rag
    except Exception as e:
        print(f"⚠️ GetDocumentRAGInstanceFailed: {e}")
    
    # IfGetFailed，return DefaultRAGInstance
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
        if request.is_json:
            data = request.get_json()
            username = data.get('username')
            password = data.get('password')
        else:
            username = request.form.get('username')
            password = request.form.get('password')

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
    Chat interface 
    """
    try:
        data = request.get_json()
        question = data.get('message', '')
        mode = data.get('mode', 'mix')  
        has_document = data.get('hasDocument', False)
        task_id = data.get('task_id') or str(uuid.uuid4()) 
        
        actual_question = question
        if has_document and 'Document Content:' in question:
            parts = question.split('Question:', 1)
            if len(parts) == 2:
                document_content = parts[0].replace('Document Content:', '').strip()
                actual_question = parts[1].strip()
                
                max_document_tokens = 80000  
                document_tokens = calculate_tokens(document_content)
                
                if document_tokens > max_document_tokens:
                    print(f"⚠️  DocumenttokenQuantity({document_tokens})ExceedLimit({max_document_tokens})，Truncate")
                   
                    truncated_content = token_encoder.decode(token_encoder.encode(document_content)[:max_document_tokens])
                    document_content = truncated_content + "\n\n[Only display the first 80,000 tokens]"
                    print(f"✅ DocumentAlreadyTruncate，CurrenttokenQuantity: {calculate_tokens(document_content)}")
                
                
                enhanced_question = f"""
Based on the following document content, please answer the question:

Document:
{document_content}

Question: {actual_question}

Please provide a comprehensive answer based on the document content.
"""
                question = enhanced_question
        
        # InputVerify
        if not question:
            return jsonify({'error': 'Please Input Question'})
        
        # SimpleOfInputVerify
        if len(question.strip()) < 2:
            return jsonify({'error': 'The question is too short.'})
        
        # Register progress queue
        q = queue.Queue()
        set_task_progress_queue(task_id, q)
        def progress_callback(val):
            try:
                q.put(val)
            except Exception:
                pass
        
        # RecordCurrentSelectOfDocument
        get_rag_for_selected_document()
        
        # Detect language
        language = detect_language(actual_question)
        
        if mode == 'best':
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
            try:
                input_tokens = calculate_tokens(actual_question)
                output_tokens = calculate_tokens(result['response'])
                total_tokens = input_tokens + output_tokens
                cost = calculate_cost(input_tokens, output_tokens)
            except Exception as e:
                print(f"⚠️ Token计算Failed: {e}")
                input_tokens = 0
                output_tokens = 0
                total_tokens = 0
                cost = 0
            
            try:
                token_usage_data = {
                    'timestamp': datetime.now().isoformat(),
                    'input_tokens': input_tokens,
                    'output_tokens': output_tokens,
                    'total_tokens': total_tokens,
                    'cost': cost,
                    'mode': mode
                }
                
                token_history_file = 'token_usage_history.json'
                try:
                    with open(token_history_file, 'r', encoding='utf-8') as f:
                        history = json.load(f)
                except (FileNotFoundError, json.JSONDecodeError):
                    history = []
                
                history.append(token_usage_data)
                
                if len(history) > 1000:
                    history = history[-1000:]
                
                with open(token_history_file, 'w', encoding='utf-8') as f:
                    json.dump(history, f, ensure_ascii=False, indent=2)
                    
            except Exception as e:
                print(f"⚠️ TokenUseRecordFailed: {e}")
            
            references = []
            
            return jsonify({
                'success': True,
                'response': result['response'],
                'references': references, 
                'timestamp': result.get('timestamp', ''),
                'language': result.get('language', 'english'),
                'mode_used': result.get('mode', result.get('best_mode', 'mix')),
                'processing_time': 0,
                'score': result.get('score', {}),
                'cost': result.get('cost', {}),
                'tokens': result.get('tokens', {})
            })
        
    except Exception as e:
        print(f"❌ Chat Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'Error: {str(e)}'})

@app.route('/upload_document', methods=['POST'])
@login_required
def upload_document():
    file = request.files.get('file')
    if not file:
        return jsonify({'success': False, 'message': '未Select文件'})
    
    # static/uploads/
    upload_dir = os.path.join('static', 'uploads')
    os.makedirs(upload_dir, exist_ok=True)
    save_path = os.path.join(upload_dir, file.filename)
    file.save(save_path)
    doc_id = os.path.splitext(file.filename)[0]
    
    try:
        from document_processor import document_processor
        
        # CheckDocument
        if document_processor.is_document_processed(doc_id):
            return jsonify({'success': True, 'message': 'DocumentAlreadyExistsIn. No need to repeat Process'})
        
        # ProcessDocument
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        success = loop.run_until_complete(document_processor.process_document(doc_id, save_path))
        loop.close()
        
        if success:
            return jsonify({'success': True, 'message': 'The document has been uploaded and processed successfully'})
        else:
            return jsonify({'success': False, 'message': 'DocumentProcessFailed'})
            
    except Exception as e:
        return jsonify({'success': False, 'message': f'ProcessFailed: {str(e)}'})

@app.route('/upload_documents', methods=['POST'])
@login_required
def upload_documents():
    """Multi-file upload connection"""
    files = request.files.getlist('files')
    if not files:
        return jsonify({'success': False, 'message': 'Unselected file'})
    
    uploaded_count = 0
    failed_files = []
    
    # static/uploads/
    upload_dir = os.path.join('static', 'uploads')
    os.makedirs(upload_dir, exist_ok=True)
    
    # Create a progress queue
    task_id = str(uuid.uuid4())
    progress_queue = queue.Queue()
    set_task_progress_queue(task_id, progress_queue)
    
    def update_progress(progress):
        try:
            progress_queue.put(progress)
        except Exception as e:
            print(f"Schedule Update Failed: {e}")
    
    try:
        total_files = len(files)
        for i, file in enumerate(files):
            try:
                # Update progress - Start the Process file
                progress = int((i / max(total_files, 1)) * 80)  # 0-80%
                update_progress(progress)
                
                save_path = os.path.join(upload_dir, file.filename)
                file.save(save_path)
                
                doc_id = os.path.splitext(file.filename)[0]
                
                # DocumentProcess
                from document_processor import document_processor
                
                # Check if Document is Already Process
                if document_processor.is_document_processed(doc_id):
                    print(f"DocumentAlreadyExistsIn, jump: {doc_id}")
                    # Even after jumping, the progress should still be updated
                    skip_progress = int(((i + 1) / max(total_files, 1)) * 80)
                    update_progress(skip_progress)
                    continue
                
                # ProcessDocument
                import asyncio
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                success = loop.run_until_complete(document_processor.process_document(doc_id, save_path))
                loop.close()
                
                if success:
                    uploaded_count += 1
                    print(f"✅ DocumentProcessSuccessful: {doc_id}")
                else:
                    failed_files.append(file.filename)
                    print(f"❌ DocumentProcessFailed: {doc_id}")
                
                # update progress
                progress = int(((i + 1) / max(total_files, 1)) * 80)
                update_progress(progress)
                    
            except Exception as e:
                failed_files.append(file.filename)
                print(f"❌ DocumentProcess Error: {file.filename} - {str(e)}")
                # Progress should also be updated in abnormal circumstances
                progress = int(((i + 1) / max(total_files, 1)) * 80)
                update_progress(progress)
        
        # Update - Complete Stage (80-100%)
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
        # Clean the progress queue
        remove_task_progress_queue(task_id)

@app.route('/list_documents')
@login_required
def list_documents():
    try:
        from document_processor import document_processor
        
        # GetAlreadyProcessOfDocument列表
        processed_docs = document_processor.list_processed_documents()
        docs = []
        
        # DynamicProcess AlreadyProcessOfDocument
        for doc_id in processed_docs:
            doc_info = document_processor.get_document_info(doc_id)
            if doc_info:
                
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
        
        # AddDefaultOfgasprojectDocument
        
        try:
            global_status_file = "stakeholder_management_rag_sync/kv_store_doc_status.json"
            if os.path.exists(global_status_file):
                with open(global_status_file, 'r', encoding='utf-8') as f:
                    global_status = json.load(f)
                
               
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
            print(f"Read the global RAG state Failed: {e}")
           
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
        return jsonify({'documents': []})

@app.route('/select_document', methods=['POST'])
@login_required
def select_document():
    """SelectCurrentDocument"""
    try:
        data = request.get_json()
        doc_id = data.get('doc_id')
        
        if doc_id:
            from document_processor import document_processor
            
            if doc_id == 'gasproject':
                session['selected_document'] = doc_id
                return jsonify({'success': True, 'message': f'AlreadySelectDocument: {doc_id}'})
            
            if document_processor.is_document_processed(doc_id):
                session['selected_document'] = doc_id
                return jsonify({'success': True, 'message': f'AlreadySelectDocument: {doc_id}'})
            else:
                return jsonify({'success': False, 'message': 'Document未Process或NotExistsIn'})
        else:
            return jsonify({'success': False, 'message': '缺少DocumentID'})
    except Exception as e:
        return jsonify({'success': False, 'message': f'SelectDocumentFailed: {str(e)}'})

@app.route('/get_selected_document')
@login_required
def get_selected_document():
    """GetCurrentSelectOfDocument"""
    selected_doc = session.get('selected_document', 'gasproject')  # Default is gasproject
    return jsonify({'selected_document': selected_doc})

@app.route('/delete_document', methods=['POST'])
@login_required
def delete_document():
    """delete Document"""
    try:
        data = request.get_json()
        doc_id = data.get('doc_id')
        
        if not doc_id:
            return jsonify({'success': False, 'message': 'Missing document ID'})
        
        # Not Allow to delete gasproject（DefaultDocument）
        if doc_id == 'gasproject':
            return jsonify({'success': False, 'message': 'Cannot delete default document (gasproject)'})
        
        from document_processor import document_processor
        if not document_processor.is_document_processed(doc_id):
            return jsonify({'success': False, 'message': 'Document not found or not processed'})
        
        import shutil
        import os
        
        # 1. delete ProcessDirectory
        processed_dir = f"./static/processed_docs/{doc_id}"
        if os.path.exists(processed_dir):
            shutil.rmtree(processed_dir)
            print(f"✅ Delete ProcessDirectory: {processed_dir}")
        
        # 2. Delete the knowledge graph file
        graph_html = f"./static/graphs/{doc_id}.html"
        graph_js = f"./static/graphs/{doc_id}_graph_json.js"
        
        if os.path.exists(graph_html):
            os.remove(graph_html)
            print(f"✅ Delete the knowledge graph file: {graph_html}")
        
        if os.path.exists(graph_js):
            os.remove(graph_js)
            print(f"✅ Delete the knowledge graph file: {graph_js}")
        
        # 3. Delete the original uploaded file
        upload_file = f"./static/uploads/{doc_id}.txt"
        if os.path.exists(upload_file):
            os.remove(upload_file)
            print(f"✅ Delete the original uploaded file件: {upload_file}")
        
        # 4. Update
        try:
            from document_processor import document_processor
            if document_processor.delete_document(doc_id):
                print(f"✅ Update: delete {doc_id}")
            else:
                print(f"Document not found: {doc_id}")
        except Exception as e:
            print(f"Failed: {e}")
            
            # alternative scheme
            mapping_file = "./static/processed_docs/document_mapping.json"
            if os.path.exists(mapping_file):
                try:
                    with open(mapping_file, 'r', encoding='utf-8') as f:
                        mapping = json.load(f)
                    
                    if doc_id in mapping:
                        del mapping[doc_id]
                    
                    with open(mapping_file, 'w', encoding='utf-8') as f:
                        json.dump(mapping, f, ensure_ascii=False, indent=2)
                    
                    print(f"✅ alternative scheme: delete {doc_id}")
                except Exception as e2:
                    print(f"alternative scheme: {e2}")
        
        # 5.reset: gasproject
        if session.get('selected_document') == doc_id:
            session['selected_document'] = 'gasproject'
            print(f"✅ Current Select Document is: gasproject")
        
        return jsonify({'success': True, 'message': f'Document {doc_id} deleted successfully'})
        
    except Exception as e:
        print(f"❌ Delete DocumentFailed: {e}")
        return jsonify({'success': False, 'message': f'Delete failed: {str(e)}'})

@app.route('/stats')
@login_required
def get_stats():
    return jsonify({
        'cost_stats': cost_stats,
        'query_history': query_history[-10:],  
        'total_queries': len(query_history)
    })

@app.route('/token_usage')
@login_required
def get_token_usage():
    """GettokenUse"""
    try:
        days = request.args.get('days', 7, type=int)
        summary_only = request.args.get('summary', 'false').lower() == 'true'
        
        total_input_tokens = sum(record.get('input_tokens', 0) for record in token_usage_history)
        total_output_tokens = sum(record.get('output_tokens', 0) for record in token_usage_history)
        total_cost = sum(record.get('cost', 0) for record in token_usage_history)
        
        total_usage = {
            "total_tokens": total_input_tokens + total_output_tokens,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "estimated_cost": total_cost
        }
        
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
        
        if not summary_only:
            from collections import defaultdict
            daily_stats = defaultdict(lambda: {"total_tokens": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0, "requests": 0})
            
            for record in token_usage_history:
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(record["timestamp"].replace('Z', '+00:00'))
                    date = dt.strftime("%Y/%m/%d") 
                except Exception as e:
                    print(f"Failed: {e}")
                    date = record["timestamp"][:10] 
                daily_stats[date]["total_tokens"] += record.get("total_tokens", 0)
                daily_stats[date]["input_tokens"] += record.get("input_tokens", 0)
                daily_stats[date]["output_tokens"] += record.get("output_tokens", 0)
                daily_stats[date]["cost"] += record.get("cost", 0)
                daily_stats[date]["requests"] += 1
            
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
    try:
        return jsonify(token_usage_history)
    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

@app.route('/test_modes')
@login_required
def test_modes():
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

# --- SSE progress push interface ---
# Global progress queue dictionary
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
        # If there is no task_id, return the completed status directly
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
                    # Add timeout mechanism to avoid infinite waiting
                    progress_data = q.get(timeout=30)  
                    
                    # Check whether it is a log or progress information in JSON format
                    try:
                        import json
                        parsed_data = json.loads(progress_data)
                        if isinstance(parsed_data, dict) and 'type' in parsed_data:
                            yield f"data: {progress_data}\n\n"
                        else:
                            yield f"data: {progress_data}\n\n"
                    except (json.JSONDecodeError, TypeError):
                        yield f"data: {progress_data}\n\n"
                    
                    # Check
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
                    yield f"data: 100\n\n"
                    break
        except Exception as e:
            print(f"Progress stream error: {e}")
            yield f"data: 100\n\n"
        finally:
            remove_task_progress_queue(task_id)
    
    return Response(event_stream(), mimetype='text/event-stream')

async def get_retrieved_chunks_from_rag(question, rag_instance, mode='mix', top_k=10):
    try:
        from lightrag.base import QueryParam
        query_param = QueryParam(mode=mode, top_k=top_k, only_need_context=True)
        context_result = await rag_instance.aquery(question, query_param)
        
        retrieved_chunks = []
        
        if isinstance(context_result, dict):
            # Process Knowledge graph context
            kg_context = context_result.get('kg_context', '')
            if kg_context:
                kg_chunks = parse_kg_context(kg_context, question)
                retrieved_chunks.extend(kg_chunks)
            
            # Process Vector retrieval context
            vector_context = context_result.get('vector_context', '')
            if vector_context:
                vector_chunks = parse_vector_context(vector_context, question)
                retrieved_chunks.extend(vector_chunks)
        
        if not retrieved_chunks:
            retrieved_chunks = await get_retrieved_chunks(question, rag_instance, top_k)
        
        return retrieved_chunks
        
    except Exception as e:
        print(f"Error: {e}")
        return await get_retrieved_chunks(question, rag_instance, top_k)

def parse_kg_context(kg_context, question):
    """Parse the document fragments in the context of the knowledge graph"""
    chunks = []
    
    try:
        # Divide by paragraphs
        paragraphs = kg_context.split('\n\n')
        
        for i, paragraph in enumerate(paragraphs):
            if paragraph.strip() and len(paragraph.strip()) > 50:
                # Extract document information
                chunk_data = {
                    'id': i + 1,
                    'content': paragraph.strip(),
                    'source': 'Knowledge Graph',
                    'metadata': {
                        'type': 'kg_context',
                        'paragraph_index': i
                    },
                    'score': 0.8  # The content of knowledge graphs is usually highly relevant
                }
                chunks.append(chunk_data)
        
        return chunks
    except Exception as e:
        print(f"Error: {e}")
        return []

def parse_vector_context(vector_context, question):
    chunks = []
    
    try:
        chunk_sections = vector_context.split('--New Chunk--')
        
        for i, section in enumerate(chunk_sections):
            if section.strip():
                # Extract time information
                created_at = None
                content = section.strip()
                
                # Check if there is a time mark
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
        print(f"Parsing vector context Error: {e}")
        return []

async def get_retrieved_chunks(question, rag_instance, top_k=10):
    try:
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
        print(f"Error: {e}")
        return []

if __name__ == '__main__':
    print("🚀 Initialize Stakeholder Management Chatbot Web interface...")
    initialize_rag()
    print("🌐 Start the Web server...")
    
    port = int(os.environ.get('PORT', 8081))
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True) 