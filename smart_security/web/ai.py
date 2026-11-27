"""AI Assistant page, chat API and AI settings."""
import re
import time
from flask import g, jsonify, render_template, request
from smart_security.auth import admin_required, login_required
from smart_security.database import get_db, get_settings, save_settings
from smart_security.app import (_ai_allowed, _ai_config, _ai_usage_today, _resolve_media, ai_agent,
    AI_CHAT_LOCK, app, database)  # noqa: E402


@app.route("/ai-assistant")
@login_required
def ai_assistant_page():
    allowed, message = _ai_allowed()
    settings = get_settings()
    provider = settings.get("ai_provider", "gemini")
    return render_template("ai_assistant.html", user=g.user, settings=settings, allowed=allowed, blocked_message=message,
                           provider_label=(ai_agent.PROVIDERS.get(provider, {}).get("label", provider) if ai_agent else provider),
                           usage=_ai_usage_today(get_db()))


@app.route("/api/agent/history")
@login_required
def ai_history():
    rows = get_db().execute("""SELECT role, content, tools, media, created_at FROM ai_chat_messages
                               WHERE user_id=? ORDER BY id DESC LIMIT 60""", (g.user["id"],)).fetchall()
    return jsonify(ok=True, messages=[{"role": r["role"], "content": r["content"], "tools": [t for t in r["tools"].split(",") if t],
                                       "media": _resolve_media([m for m in (r["media"] or "").split(",") if m]),
                                       "time": r["created_at"]} for r in reversed(rows)])


@app.route("/api/agent/clear", methods=["POST"])
@login_required
def ai_clear():
    db = get_db()
    db.execute("DELETE FROM ai_chat_messages WHERE user_id=?", (g.user["id"],))
    db.commit()
    return jsonify(ok=True)


@app.route("/api/agent/chat", methods=["POST"])
@login_required
def ai_chat():
    allowed, message = _ai_allowed()
    if not allowed:
        return jsonify(ok=False, message=message), 403
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("message") or "").strip()
    if not question:
        return jsonify(ok=False, message="Type a question first."), 400
    db = get_db()
    settings = get_settings()
    try:
        limit = max(1, int(settings.get("ai_daily_limit", "150")))
    except ValueError:
        limit = 150
    if _ai_usage_today(db)["questions"] >= limit:
        return jsonify(ok=False, message=f"Today's AI question limit ({limit}) was reached. It resets at midnight."), 429
    history = [(r["role"], r["content"]) for r in reversed(db.execute(
        "SELECT role, content FROM ai_chat_messages WHERE user_id=? ORDER BY id DESC LIMIT 6", (g.user["id"],)).fetchall())]
    started = time.monotonic()
    try:
        # One question at a time keeps free-tier rate limits (requests per minute) safe.
        with AI_CHAT_LOCK:
            result = ai_agent.ask(database.DB_PATH, question, history, _ai_config(settings))
    except ai_agent.AgentError as exc:
        return jsonify(ok=False, message=str(exc)), 502
    except Exception as exc:
        print(f"[AIAssistant] Unexpected error: {exc}")
        return jsonify(ok=False, message="The AI Assistant failed unexpectedly. Check the server console."), 500
    tools = ",".join(dict.fromkeys(result["tools"]))
    db.execute("INSERT INTO ai_chat_messages(user_id, role, content) VALUES(?, 'user', ?)", (g.user["id"], question))
    media_refs = ",".join(result.get("media") or [])
    db.execute("INSERT INTO ai_chat_messages(user_id, role, content, tools, media) VALUES(?, 'assistant', ?, ?, ?)",
               (g.user["id"], result["answer"], tools, media_refs))
    db.execute("""INSERT INTO ai_usage(day, questions, requests) VALUES(date('now','localtime'), 1, ?)
                  ON CONFLICT(day) DO UPDATE SET questions=questions+1, requests=requests+excluded.requests""", (result["requests"],))
    # Keep the history small: last 200 messages per user.
    db.execute("""DELETE FROM ai_chat_messages WHERE user_id=? AND id NOT IN
                  (SELECT id FROM ai_chat_messages WHERE user_id=? ORDER BY id DESC LIMIT 200)""", (g.user["id"], g.user["id"]))
    db.commit()
    return jsonify(ok=True, answer=result["answer"], tools=[t for t in tools.split(",") if t],
                   media=_resolve_media(result.get("media") or []),
                   seconds=round(time.monotonic() - started, 1), usage=_ai_usage_today(db),
                   limit=int(settings.get("ai_daily_limit", "150") or 150))


@app.route("/admin/ai/settings", methods=["POST"])
@admin_required
def ai_save_settings():
    if ai_agent is None:
        return jsonify(ok=False, message="ai_agent.py is missing."), 500
    payload = request.get_json(silent=True) or {}
    provider = str(payload.get("provider", "gemini"))
    if provider not in ai_agent.PROVIDERS:
        return jsonify(ok=False, message="Unknown provider."), 400
    model = str(payload.get("model") or ai_agent.PROVIDERS[provider]["default_model"]).strip()
    if not re.fullmatch(r"[A-Za-z0-9._:/\-]{1,100}", model or "x"):
        return jsonify(ok=False, message="Model name has invalid characters."), 400
    base_url = str(payload.get("base_url") or "").strip()
    if base_url and not re.fullmatch(r"https?://[^\s]{3,200}", base_url):
        return jsonify(ok=False, message="Server URL must start with http:// or https://"), 400
    try:
        daily = str(max(1, min(5000, int(payload.get("daily_limit", 150)))))
    except (TypeError, ValueError):
        return jsonify(ok=False, message="Daily limit must be a number."), 400
    values = {"ai_provider": provider, "ai_model": model, "ai_base_url": base_url, "ai_daily_limit": daily}
    for key in ("enabled", "mask_names", "user_access"):
        if key in payload:
            values["ai_" + key] = "1" if payload[key] is True else "0"
    save_settings(values)
    return jsonify(ok=True, message="AI Assistant settings saved.", key=ai_agent.masked_key(provider),
                   key_source=ai_agent.key_source(provider))


@app.route("/admin/ai/key", methods=["POST"])
@admin_required
def ai_save_key():
    if ai_agent is None:
        return jsonify(ok=False, message="ai_agent.py is missing."), 500
    payload = request.get_json(silent=True) or {}
    try:
        ai_agent.save_api_key(str(payload.get("key") or ""))
    except ai_agent.AgentError as exc:
        return jsonify(ok=False, message=str(exc)), 400
    provider = get_settings().get("ai_provider", "gemini")
    return jsonify(ok=True, message="API key saved." if payload.get("key") else "API key removed.",
                   key=ai_agent.masked_key(provider), key_source=ai_agent.key_source(provider))


@app.route("/admin/ai/test", methods=["POST"])
@admin_required
def ai_test():
    if ai_agent is None:
        return jsonify(ok=False, message="ai_agent.py is missing."), 500
    try:
        result = ai_agent.test_connection(_ai_config())
    except ai_agent.AgentError as exc:
        return jsonify(ok=False, message=str(exc)), 502
    return jsonify(ok=True, message=f"Connected in {result['seconds']} s. Reply: {result['reply'] or '(empty)'}")
