"""Flask backend for vibe-coding-price-compare."""
import threading
from datetime import datetime, timezone
from flask import Flask, jsonify, render_template, request

import ingest as ingest_module
import query as query_module
from scraper import TOOLS

app = Flask(__name__)

# ── module-level state (read/written only under _lock) ──────────────────────
_lock = threading.Lock()
_scrape_state = {
    "status": "idle",          # idle | running | done | error
    "last_scraped": None,
    "tools": {
        t["slug"]: {"name": t["name"], "status": "idle", "scraped_at": None, "error": None}
        for t in TOOLS
    },
}


def _update_state(**kwargs):
    with _lock:
        _scrape_state.update(kwargs)


def _update_tool(slug, **kwargs):
    with _lock:
        _scrape_state["tools"][slug].update(kwargs)


def _run_refresh():
    """Background worker: scrape all tools then re-ingest."""
    _update_state(status="running")
    for t in TOOLS:
        _update_tool(t["slug"], status="idle", error=None)

    def on_progress(slug, status):
        if status == "scraping":
            _update_tool(slug, status="scraping")
        elif status == "done":
            _update_tool(slug, status="done", scraped_at=datetime.now(timezone.utc).isoformat())
        elif status == "error":
            _update_tool(slug, status="error")

    from scraper import scrape_all
    results = scrape_all(on_progress=on_progress)

    # Mark errors from payloads
    for r in results:
        if "error" in r:
            _update_tool(r["tool_slug"], status="error", error=r["error"][:120])

    ingest_module.ingest()

    now = datetime.now(timezone.utc).isoformat()
    _update_state(status="done", last_scraped=now)


# ── routes ───────────────────────────────────────────────────────────────────

@app.get("/")
def index():
    return render_template("index.html")


@app.post("/refresh")
def refresh():
    with _lock:
        if _scrape_state["status"] == "running":
            return jsonify({"status": "already_running"}), 200

    t = threading.Thread(target=_run_refresh, daemon=True)
    t.start()
    return jsonify({"status": "scraping_started"}), 202


@app.post("/ask")
def ask():
    body = request.get_json(silent=True) or {}
    question = (body.get("question") or "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400
    if len(question) > 500:
        return jsonify({"error": "Question too long. Keep it under 500 characters."}), 400
    result = query_module.ask(question)
    return jsonify(result)


@app.get("/status")
def status():
    with _lock:
        return jsonify({
            "status": _scrape_state["status"],
            "last_scraped": _scrape_state["last_scraped"],
            "tools": list(_scrape_state["tools"].values()),
        })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002, debug=False)
