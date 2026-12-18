import os
import uuid
import time
import logging
from typing import Dict, Any, Optional

from functools import wraps
from flask import (
    Flask,
    render_template,
    request,
    flash,
    redirect,
    url_for,
    session,
    jsonify,
)
from werkzeug.security import check_password_hash

from config import Config
from services import (
    DocumentService,
    EmbeddingService,
    RetrievalService,
    CacheService,
    ConversationMemoryService,
    LLMService,
)

# -----------------------------------------------------
# 1. APPLICATION & SERVICE INITIALIZATION
# -----------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s in %(module)s: %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["SECRET_KEY"] = Config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"] = Config.UPLOAD_FOLDER

# Core Services
cache_service = CacheService()
embedding_service = EmbeddingService(cache_service=cache_service)
retrieval_service = RetrievalService(
    chroma_db_dir=Config.CHROMA_DB_DIR,
    embedding_service=embedding_service,
)
document_service = DocumentService(upload_folder=Config.UPLOAD_FOLDER)
memory_service = ConversationMemoryService(redis_client=cache_service.redis_client)
llm_service = LLMService()

# Make Config accessible to Jinja templates
app.jinja_env.globals["config"] = Config


# -----------------------------------------------------
# 2. AUTHENTICATION, RBAC & SESSION HELPERS
# -----------------------------------------------------
def get_current_user() -> Optional[Dict[str, Any]]:
    """Return authenticated user dict from signed Flask session, or None."""
    return session.get("user")


def get_or_create_session_id() -> str:
    """Ensures each conversation has a unique, isolated session ID."""
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return session["session_id"]


def login_required(view_fn):
    """Redirect unauthenticated browser requests to /login (401 for JSON APIs)."""
    @wraps(view_fn)
    def wrapped(*args, **kwargs):
        if get_current_user() is None:
            if request.path.startswith("/metrics"):
                return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("login"))
        return view_fn(*args, **kwargs)
    return wrapped


def admin_required(view_fn):
    """Server-side RBAC guard allowing only users with role == 'admin'."""
    @wraps(view_fn)
    def wrapped(*args, **kwargs):
        current_user = get_current_user()
        if current_user is None:
            if request.path.startswith("/metrics"):
                return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("login"))
        if current_user.get("role") != "admin":
            if request.path.startswith("/metrics"):
                return jsonify({"error": "Admin role required."}), 403
            return render_template("forbidden.html", current_user=current_user), 403
        return view_fn(*args, **kwargs)
    return wrapped


@app.route("/login", methods=["GET", "POST"])
def login():
    if get_current_user() is not None:
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user_record = Config.USERS.get(username)

        if not user_record or not check_password_hash(user_record["password_hash"], password):
            return render_template("login.html", error="Invalid username or password."), 401

        session.permanent = True
        session["user"] = {
            "username": username,
            "full_name": user_record["full_name"],
            "role": user_record["role"],
            "allowed_departments": user_record["allowed_departments"],
        }
        get_or_create_session_id()
        return redirect(url_for("index"))

    return render_template("login.html", error=None)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# -----------------------------------------------------
# 3. MAIN DASHBOARD & Q&A ROUTES
# -----------------------------------------------------
@app.route("/")
@login_required
def index():
    tab = request.args.get("tab", "chat")
    current_user = get_current_user()
    if tab == "documents" and current_user["role"] != "admin":
        return render_template("forbidden.html", current_user=current_user), 403

    session_id = get_or_create_session_id()
    docs = document_service.get_document_list() if current_user["role"] == "admin" else []
    turn_count = memory_service.get_turn_count(session_id, current_user["username"])
    cache_metrics = cache_service.get_metrics()

    return render_template(
        "index.html",
        active_tab=tab if current_user["role"] == "admin" else "chat",
        documents=docs,
        current_user=current_user,
        memory_turns=turn_count,
        cache_metrics=cache_metrics,
    )


@app.route("/ask", methods=["POST"])
@login_required
def ask():
    question = request.form.get("question", "").strip()
    current_user = get_current_user()
    session_id = get_or_create_session_id()
    allowed_departments = current_user.get("allowed_departments", ["ALL"])

    docs = document_service.get_document_list() if current_user["role"] == "admin" else []
    turn_count = memory_service.get_turn_count(session_id, current_user["username"])
    cache_metrics = cache_service.get_metrics()

    if not question:
        return render_template(
            "index.html",
            error="Please enter a question.",
            active_tab="chat",
            documents=docs,
            current_user=current_user,
            memory_turns=turn_count,
            cache_metrics=cache_metrics,
        )

    # Validate OpenAI API key
    if not Config.OPENAI_API_KEY:
        return render_template(
            "index.html",
            question=question,
            error="OPENAI_API_KEY is not configured. Please set OPENAI_API_KEY in your .env file.",
            active_tab="chat",
            documents=docs,
            current_user=current_user,
            memory_turns=turn_count,
            cache_metrics=cache_metrics,
        )

    start_total_time = time.time()

    try:
        # STEP 1: Generate/Check Query Embedding (Cost Optimized via Embedding Cache)
        query_embedding = embedding_service.get_embedding(question)

        # STEP 2: Cost Optimization - Check Exact & Semantic Answer Cache
        # Never calls OpenAI Chat Completion API if a cached answer satisfies the security ACL
        cached_answer, cache_meta, hit_type = cache_service.get_cached_answer(
            question=question,
            allowed_departments=allowed_departments,
            query_embedding=query_embedding,
            model=Config.OPENAI_CHAT_MODEL,
            prompt_version=Config.PROMPT_VERSION,
        )

        if cached_answer and hit_type in ("EXACT", "SEMANTIC"):
            logger.info("Cache %s HIT for query: '%s'", hit_type, question[:40])

            # Update conversation memory with cached interaction
            memory_service.add_message(session_id, current_user["username"], "user", question)
            memory_service.add_message(session_id, current_user["username"], "assistant", cached_answer)

            updated_cache_metrics = cache_service.get_metrics()
            updated_turn_count = memory_service.get_turn_count(session_id, current_user["username"])

            return render_template(
                "index.html",
                question=question,
                answer=cached_answer,
                active_tab="chat",
                documents=docs,
                current_user=current_user,
                memory_turns=updated_turn_count,
                cache_metrics=updated_cache_metrics,
                    cache_hit=hit_type,
                cache_semantic_score=cache_meta.get("semantic_score", 1.0),
                citations=cache_meta.get("citations", []),
                model_used=Config.OPENAI_CHAT_MODEL,
                tokens_used=0,
                cost_usd=0.0,
                latency_ms=round((time.time() - start_total_time) * 1000.0, 1),
            )

        logger.info("Cache MISS for query: '%s'. Executing RAG pipeline...", question[:40])

        # STEP 3: ChromaDB Native Vector Retrieval with Server-Side Department Filtering
        retrieved_items, context_str = retrieval_service.search_relevant_chunks(
            query=question,
            allowed_departments=allowed_departments,
            query_embedding=query_embedding,
            top_k=Config.TOP_K_RETRIEVAL,
            min_confidence=Config.MIN_CONFIDENCE_SCORE,
        )

        # STEP 4: Fetch Isolated Conversation History
        history = memory_service.get_history(session_id, current_user["username"])

        # STEP 5: Call Grounded Company LLM Service
        llm_result = llm_service.generate_answer(
            question=question,
            context=context_str,
            allowed_departments=allowed_departments,
            conversation_history=history,
            company_name=Config.COMPANY_NAME,
            company_role=Config.COMPANY_ROLE,
        )

        generated_answer = llm_result["answer"]

        # STEP 6: Save Answer to Cache for Future Exact & Semantic Requests
        cache_service.set_cached_answer(
            question=question,
            answer=generated_answer,
            allowed_departments=allowed_departments,
            query_embedding=query_embedding,
            model=Config.OPENAI_CHAT_MODEL,
            prompt_version=Config.PROMPT_VERSION,
            metadata={
                "citations": retrieved_items,
                "retrieved_count": len(retrieved_items),
            },
            tokens_used=llm_result["tokens_used"],
        )

        # STEP 7: Save to Conversation Memory
        memory_service.add_message(session_id, current_user["username"], "user", question)
        memory_service.add_message(session_id, current_user["username"], "assistant", generated_answer)

        updated_cache_metrics = cache_service.get_metrics()
        updated_turn_count = memory_service.get_turn_count(session_id, current_user["username"])

        return render_template(
            "index.html",
            question=question,
            answer=generated_answer,
            active_tab="chat",
            documents=docs,
            current_user=current_user,
            memory_turns=updated_turn_count,
            cache_metrics=updated_cache_metrics,
            cache_hit="MISS",
            citations=retrieved_items,
            model_used=llm_result["model"],
            tokens_used=llm_result["tokens_used"],
            cost_usd=llm_result["cost_usd"],
            latency_ms=llm_result["latency_ms"],
        )

    except Exception as e:
        logger.error("Error processing ask request: %s", str(e), exc_info=True)
        return render_template(
            "index.html",
            question=question,
            error=f"Error generating answer: {str(e)}",
            active_tab="chat",
            documents=docs,
            current_user=current_user,
            memory_turns=turn_count,
            cache_metrics=cache_metrics,
        )


# -----------------------------------------------------
# 5. DOCUMENT MANAGEMENT ROUTES (Admin Only)
# -----------------------------------------------------
@app.route("/upload", methods=["POST"])
@admin_required
def upload_file():
    current_user = get_current_user()
    file = request.files.get("file")
    department = request.form.get("department", "ALL").strip().upper()

    # Enforce department authorization: non-admin users cannot upload to unauthorized departments
    if current_user["role"] != "admin" and department not in current_user.get("allowed_departments", ["ALL"]):
        flash(f"You do not have permission to upload documents for department '{department}'.", "error")
        return redirect(url_for("index", tab="documents"))

    success, message, result = document_service.process_and_save_upload(
        file=file, department=department
    )

    if not success:
        flash(message, "error")
        return redirect(url_for("index", tab="documents"))

    try:
        # Index document chunks into persistent ChromaDB
        chunk_count = retrieval_service.index_document_chunks(
            chunks=result["chunks"],
            chunk_ids=result["chunk_ids"],
            metadatas=result["metadatas"],
            filename=result["filename"],
        )

        # Invalidate cached answers for this department and global cache
        cache_service.invalidate_cache(department=department)

        flash(
            f"Successfully uploaded and indexed '{result['filename']}' ({chunk_count} vector chunks) for department '{department}'.",
            "success",
        )
    except Exception as e:
        logger.error("Error indexing document chunks: %s", str(e), exc_info=True)
        document_service.delete_physical_file(result["filename"])
        flash(f"Failed to vectorize and store document: {str(e)}", "error")

    return redirect(url_for("index", tab="documents"))


@app.route("/delete_document/<filename>", methods=["POST"])
@admin_required
def delete_document(filename):
    current_user = get_current_user()

    # Delete from ChromaDB
    retrieval_service.delete_document(filename)

    # Delete physical file from uploads folder
    document_service.delete_physical_file(filename)

    # Invalidate caches
    cache_service.invalidate_cache()

    flash(f"Document '{filename}' was permanently deleted and vectors removed.", "success")
    return redirect(url_for("index", tab="documents"))


@app.route("/remove_documents", methods=["POST"])
@admin_required
def remove_documents():
    current_user = get_current_user()
    if current_user["role"] != "admin":
        flash("Only administrators can reset the entire company knowledge base.", "error")
        return redirect(url_for("index", tab="documents"))

    # Remove all physical files
    if os.path.exists(Config.UPLOAD_FOLDER):
        for fname in os.listdir(Config.UPLOAD_FOLDER):
            fpath = os.path.join(Config.UPLOAD_FOLDER, fname)
            if os.path.isfile(fpath):
                try:
                    os.remove(fpath)
                except OSError:
                    pass

    # Clear ChromaDB
    retrieval_service.clear_all_documents()

    # Invalidate all caches
    cache_service.invalidate_cache()

    flash("All documents removed and vector database cleared successfully.", "success")
    return redirect(url_for("index", tab="documents"))


@app.route("/reset_conversation", methods=["POST"])
@login_required
def reset_conversation():
    current_user = get_current_user()
    session_id = get_or_create_session_id()
    memory_service.clear_history(session_id, current_user["username"])
    # Issue a new session id for a pristine conversation context
    session["session_id"] = str(uuid.uuid4())
    flash("Conversation context has been reset.", "success")
    return redirect(url_for("index"))


# -----------------------------------------------------
# 6. METRICS & HEALTHCHECK APIS
# -----------------------------------------------------
@app.route("/metrics", methods=["GET"])
@admin_required
def metrics():
    """Returns real-time telemetry metrics for monitoring."""
    c_metrics = cache_service.get_metrics()
    l_metrics = llm_service.get_metrics()
    e_metrics = embedding_service.get_metrics()

    return jsonify({
        "status": "healthy",
        "company": Config.COMPANY_NAME,
        "cache": c_metrics,
        "llm": l_metrics,
        "embeddings": e_metrics,
        "total_estimated_savings_usd": c_metrics["cost_saved_usd"],
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "service": Config.APP_NAME,
        "company": Config.COMPANY_NAME,
        "redis_connected": cache_service.is_redis_online(),
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
