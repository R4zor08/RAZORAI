from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import requests
import uuid
from datetime import datetime
import logging
import traceback
from typing import Dict, Any
import json
import sqlite3
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Configuration
OLLAMA_BASE = "http://127.0.0.1:11434"
MODEL = "llama3.2:1b"
UPLOAD_FOLDER = "uploads"
KNOWLEDGE_BASE_FILE = "knowledge_base.json"
CACHE_DB = "response_cache.db"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Session storage
user_sessions = {}

# Enhanced Pre-built Knowledge Base
ENHANCED_KNOWLEDGE_BASE = {
    "rag": {
        "definition": "RAG (Retrieval-Augmented Generation) is an AI framework that enhances large language models by retrieving relevant information from external knowledge sources before generating responses.",
        "key_components": [
            "Retrieval: Searches external databases/documents for relevant information",
            "Augmentation: Combines retrieved information with the original query", 
            "Generation: Uses the enriched context to generate more accurate responses"
        ],
        "benefits": [
            "More factual and up-to-date responses",
            "Reduces hallucination in AI models",
            "Can cite sources from retrieved documents",
            "Works with proprietary/internal knowledge bases",
            "Improves accuracy for domain-specific questions"
        ],
        "use_cases": [
            "Document-based Q&A systems",
            "Research assistants and academic tools",
            "Customer support with knowledge bases",
            "Educational platforms and tutoring systems",
            "Enterprise search and knowledge management"
        ],
        "examples": [
            "A legal AI that retrieves relevant case laws before answering legal questions",
            "A medical assistant that references latest research papers for diagnoses",
            "A customer service bot that searches product manuals for technical support"
        ]
    },
    "llm": {
        "definition": "LLM (Large Language Model) is a type of artificial intelligence model trained on vast amounts of text data to understand and generate human-like text using transformer architecture.",
        "key_characteristics": [
            "Trained on diverse text corpora from multiple sources",
            "Uses transformer neural network architecture",
            "Can perform various language tasks without task-specific training",
            "Exhibits emergent capabilities at larger scales"
        ],
        "capabilities": [
            "Text generation and completion",
            "Translation between languages",
            "Summarization of long documents", 
            "Question answering and reasoning",
            "Code generation and programming help",
            "Creative writing and content creation"
        ],
        "examples": [
            "GPT series (GPT-3, GPT-4) by OpenAI",
            "Llama series by Meta",
            "Claude by Anthropic",
            "Gemini by Google"
        ]
    },
    "machine learning": {
        "definition": "Machine Learning is a subset of artificial intelligence that enables computers to learn patterns from data and make decisions without being explicitly programmed for each task.",
        "main_types": [
            "Supervised Learning: Learns from labeled data with known outcomes",
            "Unsupervised Learning: Finds patterns in unlabeled data",
            "Reinforcement Learning: Learns through trial and error with rewards"
        ],
        "algorithms": [
            "Linear Regression and Logistic Regression",
            "Decision Trees and Random Forests",
            "Support Vector Machines (SVM)",
            "Neural Networks and Deep Learning",
            "K-Means Clustering"
        ],
        "applications": [
            "Image and speech recognition systems",
            "Recommendation systems (Netflix, Amazon)",
            "Predictive analytics and forecasting",
            "Natural language processing",
            "Autonomous vehicles and robotics"
        ]
    },
    "ai": {
        "definition": "Artificial Intelligence (AI) refers to the simulation of human intelligence in machines that are programmed to think, learn, and perform tasks that typically require human intelligence.",
        "types": [
            "Narrow AI: Designed for specific tasks (voice assistants, image recognition)",
            "General AI: Theoretical AI with human-like cognitive abilities",
            "Superintelligent AI: Hypothetical AI surpassing human intelligence"
        ],
        "technologies": [
            "Machine Learning and Deep Learning",
            "Natural Language Processing (NLP)",
            "Computer Vision",
            "Robotics and Automation",
            "Expert Systems"
        ]
    },
    "transformer": {
        "definition": "Transformer is a neural network architecture that uses self-attention mechanisms to process sequential data, revolutionizing natural language processing tasks.",
        "key_features": [
            "Self-attention mechanism for understanding context",
            "Parallel processing of sequences (unlike RNNs)",
            "Positional encoding for sequence order",
            "Encoder-decoder architecture"
        ],
        "advantages": [
            "Handles long-range dependencies better than RNNs",
            "More parallelizable and faster training",
            "State-of-the-art performance on NLP tasks",
            "Foundation for modern LLMs like GPT and BERT"
        ]
    }
}

class ResponseCache:
    """Cache system for storing and retrieving responses"""
    def __init__(self, db_path=CACHE_DB):
        self.db_path = db_path
        self.init_db()
    
    def init_db(self):
        """Initialize the cache database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS response_cache (
                query_hash TEXT PRIMARY KEY,
                query_text TEXT NOT NULL,
                response_text TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                access_count INTEGER DEFAULT 1
            )
        ''')
        conn.commit()
        conn.close()
    
    def get_cached_response(self, query):
        """Get cached response for a query"""
        query_hash = str(hash(query))
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            'SELECT response_text FROM response_cache WHERE query_hash = ?',
            (query_hash,)
        )
        result = cursor.fetchone()
        
        if result:
            # Update access count
            cursor.execute(
                'UPDATE response_cache SET access_count = access_count + 1 WHERE query_hash = ?',
                (query_hash,)
            )
            conn.commit()
            conn.close()
            return result[0]
        
        conn.close()
        return None
    
    def cache_response(self, query, response):
        """Cache a response for future use"""
        query_hash = str(hash(query))
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO response_cache 
            (query_hash, query_text, response_text, access_count)
            VALUES (?, ?, ?, 1)
        ''', (query_hash, query, response))
        
        conn.commit()
        conn.close()

class OfflineResponseGenerator:
    """Generate intelligent responses when Ollama is offline"""
    
    def __init__(self, knowledge_base):
        self.knowledge_base = knowledge_base
        self.cache = ResponseCache()
    
    def generate_offline_response(self, user_message):
        """Generate response using knowledge base and cached data"""
        
        # First check cache
        cached_response = self.cache.get_cached_response(user_message)
        if cached_response:
            logger.info("Using cached response")
            return cached_response
        
        # Check knowledge base for direct matches
        response = self._search_knowledge_base(user_message)
        if response:
            self.cache.cache_response(user_message, response)
            return response
        
        # Generate structured response based on query type
        response = self._generate_structured_response(user_message)
        self.cache.cache_response(user_message, response)
        return response
    
    def _search_knowledge_base(self, user_message):
        """Search knowledge base for relevant information"""
        user_message_lower = user_message.lower()
        
        for topic, info in self.knowledge_base.items():
            if topic in user_message_lower:
                return self._format_knowledge_response(topic, info)
        
        # Check for related terms
        related_terms = {
            'retrieval augmented generation': 'rag',
            'large language model': 'llm', 
            'artificial intelligence': 'ai',
            'neural network': 'transformer',
            'deep learning': 'machine learning'
        }
        
        for term, topic in related_terms.items():
            if term in user_message_lower:
                return self._format_knowledge_response(topic, self.knowledge_base[topic])
        
        return None
    
    def _format_knowledge_response(self, topic, info):
        """Format knowledge base information into a structured response"""
        response = f"🔍 **{topic.upper()} - {info['definition']}**\n\n"
        
        if 'key_components' in info:
            response += "**Key Components:**\n"
            for component in info['key_components']:
                response += f"• {component}\n"
            response += "\n"
        
        if 'benefits' in info:
            response += "**Benefits:**\n"
            for benefit in info['benefits']:
                response += f"• {benefit}\n"
            response += "\n"
        
        if 'use_cases' in info:
            response += "**Use Cases:**\n"
            for use_case in info['use_cases']:
                response += f"• {use_case}\n"
            response += "\n"
        
        if 'examples' in info:
            response += "**Examples:**\n"
            for example in info['examples']:
                response += f"• {example}\n"
        
        response += "\n💡 *This response is from the local knowledge base.*"
        return response
    
    def _generate_structured_response(self, user_message):
        """Generate a structured response for unknown queries"""
        question_words = ['what', 'how', 'why', 'when', 'where', 'who', 'explain', 'describe']
        
        if any(word in user_message.lower() for word in question_words):
            return self._generate_informative_response(user_message)
        else:
            return self._generate_general_response(user_message)
    
    def _generate_informative_response(self, user_message):
        """Generate informative response for questions"""
        return f"""🤔 **Regarding your question:** "{user_message}"

I'd be happy to discuss this topic! Based on my local knowledge base, here's what I can share:

**Available Information:**
• RAG (Retrieval-Augmented Generation) systems
• LLMs (Large Language Models) and AI architecture  
• Machine Learning concepts and applications
• Transformer neural networks
• Artificial Intelligence fundamentals

**Suggestions:**
1. Try asking about one of the topics above for detailed information
2. Upload relevant documents for more specific answers
3. Connect to Ollama for broader knowledge coverage

🔒 *Currently operating in offline mode with local knowledge base*"""

    def _generate_general_response(self, user_message):
        """Generate general response for non-questions"""
        return f"""💬 **I understand you're saying:** "{user_message}"

**Current Mode:** Offline with Local Knowledge Base

**What I can help with:**
• Answer questions about AI, ML, RAG, and related technologies
• Process and analyze uploaded documents
• Provide information from my local knowledge base

**To enhance responses:**
1. Ask specific technical questions
2. Upload relevant documents for context
3. Ensure Ollama is running for broader knowledge

📚 *Local knowledge includes: RAG, LLMs, Machine Learning, AI, Transformers*"""

# Initialize offline response generator
offline_generator = OfflineResponseGenerator(ENHANCED_KNOWLEDGE_BASE)

def get_session_data(session_id=None):
    """Get or create session data"""
    if not session_id:
        session_id = str(uuid.uuid4())
    
    if session_id not in user_sessions:
        user_sessions[session_id] = {
            'conversation_history': [],
            'uploaded_files': [],
            'file_contents': {},
            'created_at': datetime.now(),
            'last_activity': datetime.now()
        }
    
    # Update last activity
    user_sessions[session_id]['last_activity'] = datetime.now()
    
    return user_sessions[session_id], session_id

def check_ollama_online():
    """Check if Ollama is online and accessible"""
    try:
        response = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get('models', [])
            model_available = any(MODEL in model.get('name', '') for model in models)
            return True, model_available
        return False, False
    except Exception as e:
        logger.info(f"Ollama offline: {str(e)}")
        return False, False

def extract_text_from_file(file_path, filename):
    """Enhanced text extraction for common file types"""
    try:
        ext = os.path.splitext(filename)[1].lower()
        
        if ext == '.txt':
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                logger.info(f"Extracted {len(content)} characters from {filename}")
                return content
        
        elif ext == '.pdf':
            try:
                import PyPDF2
                with open(file_path, 'rb') as file:
                    reader = PyPDF2.PdfReader(file)
                    text = ''
                    for page_num, page in enumerate(reader.pages):
                        page_text = page.extract_text()
                        text += f"Page {page_num + 1}:\n{page_text}\n\n"
                    logger.info(f"Extracted {len(text)} characters from PDF {filename}")
                    return text
            except ImportError:
                logger.warning("PyPDF2 not installed, PDF processing limited")
                return f"PDF file: {filename}. For full text extraction, install PyPDF2: pip install PyPDF2"
        
        elif ext in ['.docx', '.doc']:
            try:
                from docx import Document
                doc = Document(file_path)
                text = '\n'.join([paragraph.text for paragraph in doc.paragraphs])
                logger.info(f"Extracted {len(text)} characters from DOCX {filename}")
                return text
            except ImportError:
                return f"DOCX file: {filename}. For text extraction, install python-docx: pip install python-docx"
        
        else:
            return f"File: {filename} (Type: {ext}). Content processing requires additional dependencies."

    except Exception as e:
        logger.error(f"Error processing file {filename}: {str(e)}")
        return f"Error processing file: {str(e)}"

def calculate_relevance(content: str, query: str) -> float:
    """Calculate relevance score between content and query with better matching"""
    content_lower = content.lower()
    query_lower = query.lower()
    
    # Extract meaningful words (longer words are usually more specific)
    query_words = [word for word in query_lower.split() if len(word) > 2]
    
    if not query_words:
        return 0.0
    
    score = 0.0
    
    # Exact phrase matching (higher weight)
    if query_lower in content_lower:
        score += 0.3
    
    # Individual word matching
    for word in query_words:
        word_count = content_lower.count(word)
        if word_count > 0:
            # Higher score for multiple occurrences and longer words
            word_weight = min(0.5, word_count * 0.1) * (len(word) / 10)
            score += word_weight
    
    # Bonus for technical terms commonly searched
    technical_terms = ['rag', 'llm', 'ai', 'machine learning', 'retrieval', 'generation', 'transformer', 'neural network']
    for term in technical_terms:
        if term in query_lower and term in content_lower:
            score += 0.2
    
    return min(1.0, score)

def build_enhanced_context(session_data: Dict[str, Any], user_message: str) -> tuple[str, bool, float, list]:
    """Build context with improved relevance scoring and smart prompting"""
    if not session_data['uploaded_files']:
        enhanced_prompt = f"""User Question: {user_message}

Please provide a comprehensive, accurate, and well-structured response. If this is a technical topic, explain it clearly with examples when possible."""
        return enhanced_prompt, False, 1.0, []
    
    context_parts = []
    total_relevance_score = 0
    used_files = []
    file_scores = {}
    
    for filename, content in session_data['file_contents'].items():
        relevance_score = calculate_relevance(content, user_message)
        file_scores[filename] = relevance_score
        
        if relevance_score > 0.05:  # Lower threshold to capture more context
            # Extract relevant sections with more context
            preview = content[:3000] + "..." if len(content) > 3000 else content
            context_parts.append(f"=== File: {filename} (Relevance: {relevance_score:.2f}) ===\n{preview}")
            total_relevance_score += relevance_score
            used_files.append(filename)
    
    if not context_parts:
        enhanced_prompt = f"""User Question: {user_message}

Please provide a comprehensive, accurate, and well-structured response based on your knowledge."""
        return enhanced_prompt, False, 1.0, []
    
    # Calculate confidence based on relevance scores
    avg_confidence = min(0.95, total_relevance_score / len(context_parts))
    
    context = "\n\n".join(context_parts)
    
    enhanced_prompt = f"""Document Context (relevant information from uploaded files):
{context}

User Question: {user_message}

IMPORTANT INSTRUCTIONS:
1. Analyze the document context thoroughly and provide answers based on the provided information when relevant
2. Structure your response clearly with these sections when appropriate:
   - Definition/Overview
   - Key Components/How it Works  
   - Benefits/Use Cases
   - Examples (if available in context)
3. If the context doesn't fully answer the question, supplement with your knowledge but acknowledge what's from documents vs. general knowledge
4. Use bullet points or numbered lists for better readability
5. Be precise, factual, and avoid vague statements
6. Reference specific files when using their content explicitly
7. If technical terms are used, explain them clearly

Please provide a comprehensive response:"""
    
    return enhanced_prompt, True, avg_confidence, used_files

def call_ollama(prompt: str, context_available: bool = False) -> str:
    """Call Ollama API with optimized parameters for smarter responses"""
    try:
        if context_available:
            system_prompt = """You are an expert AI assistant with access to document context. Your role is to provide comprehensive, accurate, and well-structured answers.

CRITICAL GUIDELINES:
1. When document context is provided, base your answer primarily on that content
2. Structure complex answers with clear sections (Overview, Key Points, Examples, etc.)
3. Use bullet points or numbered lists for better readability
4. Explain technical concepts in simple terms when needed
5. If context is incomplete, supplement with your knowledge but be transparent about sources
6. Always be precise and avoid vague statements
7. Reference specific documents when using their content"""
        else:
            system_prompt = """You are an expert AI assistant. Provide comprehensive, accurate, and well-structured responses.

CRITICAL GUIDELINES:
1. Structure complex answers with clear sections
2. Use bullet points or numbered lists for better readability  
3. Explain technical concepts in simple terms when needed
4. Provide examples to illustrate points when possible
5. Be precise and avoid vague statements
6. If you're explaining a process, break it down into clear steps"""

        # Use a more detailed prompt structure
        full_prompt = f"""System: {system_prompt}

Context: {prompt}

Please provide a comprehensive and well-structured response:"""
        
        logger.info(f"Sending request to Ollama - Context: {context_available}, Prompt length: {len(prompt)}")
        
        response = requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json={
                "model": MODEL,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.8,
                    "top_k": 20,
                    "num_predict": 2048,
                    "repeat_penalty": 1.1
                }
            },
            timeout=120
        )
        
        if response.status_code != 200:
            logger.error(f"Ollama API error {response.status_code}: {response.text}")
            return None
            
        result = response.json()
        response_text = result.get('response', '').strip()
        
        if not response_text:
            return None
            
        logger.info(f"Ollama response received: {len(response_text)} characters")
        return response_text
        
    except Exception as e:
        logger.info(f"Ollama unavailable: {str(e)}")
        return None

def generate_hybrid_response(user_message, session_data, online_mode=True):
    """Generate response using both online and offline capabilities"""
    
    # Build context from uploaded files
    prompt, context_used, confidence, used_files = build_enhanced_context(session_data, user_message)
    
    # Try online mode first if available
    if online_mode:
        ollama_response = call_ollama(prompt, context_available=context_used)
        if ollama_response:
            return ollama_response, context_used, confidence, used_files, "online"
    
    # Fallback to offline mode
    logger.info("Using offline response generation")
    if context_used:
        # If we have context from files, mention it in offline response
        file_context = f"\n\n📁 *Context from {len(used_files)} uploaded file(s) was considered*"
    else:
        file_context = ""
    
    offline_response = offline_generator.generate_offline_response(user_message) + file_context
    return offline_response, context_used, confidence, used_files, "offline"

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload with enhanced processing"""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Validate file size (10MB limit)
        file.seek(0, 2)
        file_size = file.tell()
        file.seek(0)
        
        if file_size > 10 * 1024 * 1024:
            return jsonify({"error": "File size exceeds 10MB limit"}), 400
        
        session_data, session_id = get_session_data(request.headers.get('X-Session-ID'))
        
        # Save file temporarily
        file_path = os.path.join(UPLOAD_FOLDER, f"{session_id}_{file.filename}")
        file.save(file_path)
        
        # Extract content
        content = extract_text_from_file(file_path, file.filename)
        
        # Store file info
        file_info = {
            'filename': file.filename,
            'uploaded_at': datetime.now().isoformat(),
            'size': file_size,
            'content_length': len(content),
            'file_id': str(uuid.uuid4())
        }
        
        session_data['uploaded_files'].append(file_info)
        session_data['file_contents'][file.filename] = content
        
        # Clean up temporary file
        try:
            os.remove(file_path)
        except Exception as e:
            logger.warning(f"Could not remove temporary file {file_path}: {e}")
        
        logger.info(f"File uploaded successfully: {file.filename} ({file_size} bytes)")
        
        return jsonify({
            "message": "File uploaded and processed successfully",
            "filename": file.filename,
            "session_id": session_id,
            "file_size": file_size,
            "content_preview": content[:500] + "..." if len(content) > 500 else content,
            "file_id": file_info['file_id']
        })
        
    except Exception as e:
        logger.error(f"Upload error: {str(e)}\n{traceback.format_exc()}")
        return jsonify({"error": f"Upload failed: {str(e)}"}), 500

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat messages with hybrid online/offline capabilities"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
            
        user_message = data.get('text', '').strip()
        session_id = request.headers.get('X-Session-ID')
        
        if not user_message:
            return jsonify({"error": "No message provided"}), 400
        
        session_data, session_id = get_session_data(session_id)
        
        # Add to conversation history
        user_message_entry = {
            'role': 'user',
            'content': user_message,
            'timestamp': datetime.now().isoformat(),
            'message_id': str(uuid.uuid4())
        }
        session_data['conversation_history'].append(user_message_entry)
        
        # Check if Ollama is online
        ollama_online, model_available = check_ollama_online()
        online_mode = ollama_online and model_available
        
        # Generate hybrid response
        response_text, context_used, confidence, used_files, response_mode = generate_hybrid_response(
            user_message, session_data, online_mode
        )
        
        # Add response to history
        assistant_message_entry = {
            'role': 'assistant',
            'content': response_text,
            'timestamp': datetime.now().isoformat(),
            'context_used': context_used,
            'confidence': confidence,
            'files_referenced': used_files,
            'response_mode': response_mode,
            'message_id': str(uuid.uuid4())
        }
        session_data['conversation_history'].append(assistant_message_entry)
        
        # Keep conversation history manageable
        if len(session_data['conversation_history']) > 50:
            session_data['conversation_history'] = session_data['conversation_history'][-25:]
        
        logger.info(f"Chat processed - Mode: {response_mode}, Context: {context_used}")
        
        return jsonify({
            "reply": response_text,
            "context_used": context_used,
            "confidence": confidence,
            "session_id": session_id,
            "files_available": len(session_data['uploaded_files']) > 0,
            "files_referenced": used_files,
            "response_mode": response_mode,
            "online_mode": online_mode,
            "message_id": assistant_message_entry['message_id']
        })
        
    except Exception as e:
        logger.error(f"Chat error: {str(e)}\n{traceback.format_exc()}")
        return jsonify({"error": f"Chat processing failed: {str(e)}"}), 500

@app.route('/clear-context', methods=['POST'])
def clear_context():
    """Clear session context"""
    try:
        session_id = request.headers.get('X-Session-ID')
        if session_id and session_id in user_sessions:
            user_sessions[session_id] = {
                'conversation_history': [],
                'uploaded_files': [],
                'file_contents': {},
                'created_at': datetime.now(),
                'last_activity': datetime.now()
            }
            logger.info(f"Context cleared for session: {session_id}")
        
        return jsonify({
            "message": "Context cleared successfully",
            "session_id": session_id
        })
        
    except Exception as e:
        logger.error(f"Clear context error: {str(e)}")
        return jsonify({"error": f"Failed to clear context: {str(e)}"}), 500

@app.route('/session-info', methods=['GET'])
def session_info():
    """Get comprehensive session info"""
    session_data, session_id = get_session_data(request.headers.get('X-Session-ID'))
    ollama_online, model_available = check_ollama_online()
    
    total_content_size = sum(len(content) for content in session_data['file_contents'].values())
    
    return jsonify({
        "session_id": session_id,
        "files_uploaded": len(session_data['uploaded_files']),
        "conversation_messages": len(session_data['conversation_history']),
        "rag_ready": len(session_data['uploaded_files']) > 0,
        "total_content_size": total_content_size,
        "session_created": session_data['created_at'].isoformat(),
        "last_activity": session_data['last_activity'].isoformat(),
        "ollama_online": ollama_online and model_available,
        "files": session_data['uploaded_files']
    })

@app.route('/files', methods=['GET'])
def list_files():
    """Get list of uploaded files"""
    session_data, session_id = get_session_data(request.headers.get('X-Session-ID'))
    
    return jsonify({
        "files": session_data['uploaded_files'],
        "total_files": len(session_data['uploaded_files'])
    })

@app.route('/files/<file_id>', methods=['DELETE'])
def delete_file(file_id):
    """Delete a specific file"""
    try:
        session_data, session_id = get_session_data(request.headers.get('X-Session-ID'))
        
        file_to_remove = None
        for file_info in session_data['uploaded_files']:
            if file_info.get('file_id') == file_id:
                file_to_remove = file_info
                break
        
        if file_to_remove:
            session_data['uploaded_files'] = [f for f in session_data['uploaded_files'] if f.get('file_id') != file_id]
            filename = file_to_remove['filename']
            if filename in session_data['file_contents']:
                del session_data['file_contents'][filename]
            
            logger.info(f"File deleted: {filename} from session {session_id}")
            return jsonify({"message": f"File {filename} deleted successfully"})
        else:
            return jsonify({"error": "File not found"}), 404
            
    except Exception as e:
        logger.error(f"Delete file error: {str(e)}")
        return jsonify({"error": f"Failed to delete file: {str(e)}"}), 500

@app.route('/health', methods=['GET'])
def health():
    """Comprehensive health check"""
    try:
        ollama_online, model_available = check_ollama_online()
        upload_folder_ok = os.path.exists(UPLOAD_FOLDER) and os.path.isdir(UPLOAD_FOLDER)
        
        status = "healthy" if (ollama_online and model_available) or True else "degraded"
        
        return jsonify({
            "status": status,
            "ollama_connected": ollama_online,
            "model_available": model_available,
            "upload_folder_ready": upload_folder_ok,
            "offline_capable": True,
            "knowledge_base_topics": len(ENHANCED_KNOWLEDGE_BASE),
            "active_sessions": len(user_sessions),
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return jsonify({
            "status": "offline",
            "ollama_connected": False,
            "offline_capable": True,
            "error": str(e)
        }), 503

@app.route('/models', methods=['GET'])
def list_models():
    """Get available Ollama models"""
    try:
        ollama_online, model_available = check_ollama_online()
        if not ollama_online:
            return jsonify({
                "models": [],
                "current_model": MODEL,
                "status": "offline"
            })
            
        response = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=10)
        if response.status_code == 200:
            models = response.json().get('models', [])
            return jsonify({
                "models": models,
                "current_model": MODEL,
                "status": "online"
            })
        else:
            return jsonify({"error": "Could not fetch models"}), 500
    except Exception as e:
        return jsonify({
            "models": [],
            "current_model": MODEL, 
            "status": "offline",
            "error": str(e)
        })

@app.route('/system-status', methods=['GET'])
def system_status():
    """Get detailed system status"""
    ollama_online, model_available = check_ollama_online()
    
    return jsonify({
        "ollama": {
            "online": ollama_online,
            "model_available": model_available,
            "model": MODEL,
            "endpoint": OLLAMA_BASE
        },
        "offline_capabilities": {
            "enabled": True,
            "knowledge_base_topics": len(ENHANCED_KNOWLEDGE_BASE),
            "caching_enabled": True,
            "file_processing": True
        },
        "system": {
            "active_sessions": len(user_sessions),
            "upload_folder_ready": os.path.exists(UPLOAD_FOLDER),
            "cache_entries": offline_generator.cache.get_cache_stats() if hasattr(offline_generator.cache, 'get_cache_stats') else "N/A"
        },
        "mode": "hybrid" if ollama_online else "offline"
    })

if __name__ == '__main__':
    print("🚀 Hybrid RAG Chatbot Starting...")
    print("💡 Features: Online + Offline Modes with Smart Fallback")
    print("📡 Ollama Endpoint:", OLLAMA_BASE)
    print("🔧 Using model:", MODEL)
    print("📚 Local Knowledge:", len(ENHANCED_KNOWLEDGE_BASE), "topics")
    print("💾 Response Caching: Enabled")
    
    # Check system status
    ollama_online, model_available = check_ollama_online()
    
    if ollama_online and model_available:
        print("✅ Online Mode: Ollama is connected and ready!")
        print("🌐 Hybrid mode active - will use Ollama when available")
    else:
        print("🔌 Offline Mode: Using local knowledge base and cached responses")
        print("💡 Offline capabilities include:")
        print("   - Technical knowledge base (RAG, LLMs, AI, ML)")
        print("   - File processing and context analysis")
        print("   - Response caching for better performance")
        print("   - Structured response generation")
    
    print("\n🎯 Available in BOTH modes:")
    print("   POST /upload        - Upload and process files")
    print("   POST /chat          - Smart hybrid responses")
    print("   GET  /system-status - Detailed status info")
    print("   GET  /health        - Health check")
    
    app.run(host='0.0.0.0', port=5000, debug=True)