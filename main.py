import logging
import os
import time
import uuid
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()
DATA_FILE = f"{Path(__file__).parent}/{os.getenv("DATA_FILE")}"

# ---- Logging ----
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logfilepath = os.path.join(os.getcwd(), 'appollamaoffline.log')
file_handler = logging.FileHandler(logfilepath)
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
logger.addHandler(file_handler)


data_string = ""
# Step 1: Load from DATA_FILE path
if os.path.exists(DATA_FILE):
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data_string = f.read()
    except Exception as e:
        jsonify({'error': f'Could not read file {DATA_FILE} {e}'}), 400
else:
    jsonify({'error': f'File not found: {DATA_FILE} {os.getcwd()}'}), 400

print(f'File size: {len(data_string):,}')

splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=50, separators=["\n\n", "\n", " ", ""])
chunks = splitter.split_text(data_string)

# --- Step 2: Embeddings & Vectorstore ---
# Cache this so it doesn't reload on every UI click
# @st.cache_resource
def init_vectorstore():
    embeddings = OllamaEmbeddings(model=f"{os.getenv("OLLAMA_EMBEDDINGS", "all-minilm:l6-v2")}")
    # Using FAISS with Normalize_L2=True makes distance easier to calculate
    return FAISS.from_texts(chunks, embeddings)

vectorstore = init_vectorstore()

# --- Step 3: Create RAG pipeline ---
llm = ChatOllama(model=f"{os.getenv("OLLAMA_MODEL", "gemma3:latest")}", temperature=0.2)

system_prompt = (
    "You are a strict customer support bot. Use the following context to answer. "
    "If the answer isn't in the context, say you don't know.\n\n{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# New way to create chains (RetrievalQA is being deprecated)
combine_docs_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(vectorstore.as_retriever(search_kwargs={"k": 3}), combine_docs_chain)

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
def query_with_confidence(query: str, vectorstore_obj, threshold: float = CONFIDENCE_THRESHOLD):
    # Retrieve documents with scores
    results_with_scores = vectorstore_obj.similarity_search_with_score(query, k=3)

    if not results_with_scores:
        return None, 0.0

    # FAISS returns distances, convert to similarity (lower distance = higher similarity)
    # Distance range is typically 0-2 for normalized embeddings
    # Convert: similarity = 1 - (distance / 2)
    best_doc, best_distance = results_with_scores[0]
    best_similarity = 1 - (best_distance / 2)

    return results_with_scores, best_similarity


app = Flask(__name__)

@app.route("/")
def home():
    return render_template("chat.html")

@app.route(f"/api/generate", methods=['POST'])
def generate():
    start_time = time.perf_counter()
    request_id = uuid.uuid4()
    content_body = request.get_json()
    if not content_body or 'prompt' not in content_body:
        return jsonify({'error': 'Request must include a "prompt" field'}), 400
    else:
        query = content_body['prompt'].strip()
    if query:
        # Similarity search with score
        docs_and_scores = vectorstore.similarity_search_with_score(query, k=1)
        # FAISS distance: lower is better.
        # For all-minilm, a distance < 1.0 is usually a decent match.
        distance = docs_and_scores[0][1]
        confidence = max(0, 1 - (distance / 1.5))  # Approximate normalization
        print(confidence)

        if confidence < CONFIDENCE_THRESHOLD:
            response_text = "This question is not clear, try speaking with a customer rep @ 1-(666)-999-0000."
        else:
            result = rag_chain.invoke({"input": query})
            response_text = result["answer"]

        end_time = time.perf_counter()
        elapsed = end_time - start_time
        return jsonify({'response': f"{response_text}",
                        'elapsed' : elapsed,
                        'confidence' : f'{confidence}',
                        'request_id' : request_id
                        }), 200
    else:
        return jsonify({'response': "Prompt is empty"}), 400

@app.route("/api/fileinfo")
def fileinfo():
    return jsonify({'error': f"File size: {len(data_string):,} characters {data_string}"}), 200





#
#
# # Unanswered detection phrases (LLM is prompted to use these)
# _UNANSWERED_PHRASES = [
#     "i don't have sufficient information",
#     "please contact the hr department",
#     "not enough information",
#     "unable to find",
#     "no relevant policy",
# ]
#
# @app.route("/")
# def home():
#     return render_template("chat.html")
#
# @app.route("/api/generate", methods=['POST'])
# def chat_completions():
#     request_id = str(uuid.uuid4())[:8]
#     try:
#         content_body = request.get_json()
#         if not content_body or 'prompt' not in content_body:
#             return jsonify({'error': 'Request must include a "prompt" field'}), 400
#
#         query_text = content_body['prompt']
#         if not isinstance(query_text, str) or not query_text.strip():
#             return jsonify({'error': 'Prompt must be a non-empty string'}), 400
#         if len(query_text) > 2000:
#             return jsonify({'error': 'Prompt exceeds 2000 character limit'}), 400
#
#         logger.info(f'[{request_id}] Query received: {query_text[:100]}...')
#
#         # Check cache first
#         # cached = _cache_get(query_text.strip().lower())
#         # if cached:
#         #     logger.info(f'[{request_id}] Cache hit — returning cached response')
#         #     db_mgr.log_query(
#         #         query_text=query_text,
#         #         response_text=cached['response'],
#         #         sources=cached['sources'],
#         #         response_time_ms=0,
#         #         endpoint='/api/generate (cached)',
#         #         user_id=_get_anonymous_user_id(),
#         #     )
#         #     resp = jsonify({
#         #         'response': cached['response'],
#         #         'sources': cached['sources'],
#         #         'response_time_ms': 0,
#         #         'cached': True,
#         #         'request_id': request_id,
#         #     })
#         #     resp.headers['X-Request-Id'] = request_id
#         #     return resp
#
#         start_time = time.time()
#
#         # Single retrieval — chain stores retrieved docs in result['context']
#         # result = retrieval_chain.invoke({'input': query_text})
#
#         elapsed_ms = int((time.time() - start_time) * 1000)
#
#         # Build deduplicated source citations from chain context
#
#         resp = jsonify({
#             'response': "answer",
#             'sources': "sources",
#             'response_time_ms': elapsed_ms,
#             'unanswered': "unanswered",
#             'request_id': request_id,
#         })
#         resp.headers['X-Request-Id'] = request_id
#         return resp
#     except Exception as e:
#         logger.error(f'[{request_id}] Error generating response: {e}')
#         return jsonify({'error': 'An error occurred while generating the response', 'request_id': request_id}), 500
#
# def _is_unanswered(answer_text: str) -> bool:
#     """Check if the LLM's answer indicates it couldn't find an answer."""
#     lower = answer_text.lower()
#     return any(phrase in lower for phrase in _UNANSWERED_PHRASES)
#
#
# @app.route('/api/health', methods=['GET'])
# def health():
#     # stats = db_mgr.get_collection_stats()
#     return jsonify({
#         'version': '0.1.0',
#         'status': 'healthy',
#         # 'total_chunks': stats.get('total_chunks', 0),
#         # 'total_policies': stats.get('unique_policies', 0),
#         # 'llm_model': OLLAMA_LLM_MODEL,
#         # 'embedding_model': OLLAMA_EMBED_MODEL,
#         # 'chroma_documents': stats.get('total_chunks', 0),
#     })
#
if __name__ == "__main__":
    app.run(host='127.0.0.1', port=5001, debug=True)