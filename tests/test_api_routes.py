import io
from unittest.mock import patch

from config import Config


def _login(client, username: str, password: str):
    return client.post(
        "/login",
        data={"username": username, "password": password},
        follow_redirects=False,
    )


def test_health_endpoint(test_flask_app):
    client = test_flask_app.test_client()
    res = client.get("/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "healthy"
    assert data["company"] == Config.COMPANY_NAME


def test_login_page_and_auth_redirects(test_flask_app):
    client = test_flask_app.test_client()

    # Unauthenticated / redirects to /login; /metrics returns 401
    res_index = client.get("/", follow_redirects=False)
    assert res_index.status_code == 302
    assert "/login" in res_index.headers["Location"]
    assert client.get("/metrics").status_code == 401

    # /login serves password visibility toggle eye button
    res_login = client.get("/login")
    assert res_login.status_code == 200
    login_html = res_login.data.decode("utf-8")
    assert 'id="toggle-password"' in login_html

    # Invalid credentials return 401
    bad = _login(client, "admin", "wrong-password")
    assert bad.status_code == 401
    assert "Invalid username or password." in bad.data.decode("utf-8")


def test_admin_can_access_chat_and_documents(test_flask_app):
    client = test_flask_app.test_client()
    res = _login(client, "admin", "admin123")
    assert res.status_code == 302

    home = client.get("/")
    assert home.status_code == 200
    html = home.data.decode("utf-8")
    assert "Production RAG Application" in html
    assert "Documents Management" in html
    assert 'id="tabBtnDocs"' in html

    docs_tab = client.get("/?tab=documents")
    assert docs_tab.status_code == 200

    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    data = metrics_res.get_json()
    assert "cache" in data
    assert "hit_rate_pct" in data["cache"]


def test_user_can_access_only_chat_and_documents_blocked_server_side(test_flask_app):
    client = test_flask_app.test_client()
    res = _login(client, "user", "user123")
    assert res.status_code == 302

    # User sees Chat only; Documents tab & section are not rendered
    home = client.get("/")
    assert home.status_code == 200
    html = home.data.decode("utf-8")
    assert "Production RAG Application" in html
    assert 'id="tabBtnDocs"' not in html
    assert "Documents Management" not in html

    # Server-side RBAC blocks Documents & admin endpoints with 403
    assert client.get("/?tab=documents").status_code == 403
    assert client.get("/metrics").status_code == 403
    assert (
        client.post(
            "/upload",
            data={"department": "ALL", "file": (io.BytesIO(b"hello"), "test.txt")},
        ).status_code
        == 403
    )
    assert client.post("/delete_document/test.txt").status_code == 403
    assert client.post("/remove_documents").status_code == 403


def test_ask_endpoint_and_logout_as_user(test_flask_app):
    client = test_flask_app.test_client()
    _login(client, "user", "user123")

    import app as app_module

    fake_embedding = [0.05] * 1536
    mock_llm_result = {
        "answer": "According to our company policy, employee health coverage begins on day 1.",
        "tokens_used": 63,
        "prompt_tokens": 45,
        "completion_tokens": 18,
        "cost_usd": 0.0001,
        "latency_ms": 120.0,
        "model": "gpt-4o-mini",
    }

    with patch.object(Config, "OPENAI_API_KEY", "sk-test-mock-key"), \
         patch.object(app_module.embedding_service, "get_embedding", return_value=fake_embedding), \
         patch.object(app_module.retrieval_service, "search_relevant_chunks", return_value=(
             [{"filename": "Benefits.pdf", "department": "ALL", "text": "Health coverage begins on day 1.", "similarity": 0.95, "chunk_index": 0}],
             "Health coverage begins on day 1."
         )), \
         patch.object(app_module.llm_service, "generate_answer", return_value=mock_llm_result):

        res = client.post("/ask", data={"question": "When does health insurance start?"}, follow_redirects=True)
        assert res.status_code == 200
        html = res.data.decode("utf-8")
        assert "health coverage begins on day 1" in html

    # Conversation reset still works for logged-in users
    reset_res = client.post("/reset_conversation", follow_redirects=True)
    assert reset_res.status_code == 200
    assert "Conversation context has been reset" in reset_res.data.decode("utf-8")

    # Logout clears session
    logout_res = client.get("/logout", follow_redirects=False)
    assert logout_res.status_code == 302
    assert "/login" in logout_res.headers["Location"]
    assert client.get("/", follow_redirects=False).status_code == 302
