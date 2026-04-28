"""
app.py
Flask server with chatbot UI for Phishing Detector.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from flask import Flask, jsonify, render_template_string, request
from core.detector import predict_url

app = Flask(__name__)

_CHAT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Phishing URL Detector</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', system-ui, sans-serif;
      background: #0d0f1a;
      color: #dde1f0;
      display: flex;
      flex-direction: column;
      height: 100dvh;
    }
    header {
      background: #13162a;
      padding: 14px 22px;
      border-bottom: 1px solid #1e2240;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    header .logo { font-size: 1.4rem; }
    header h1 { font-size: 1rem; font-weight: 700; color: #818cf8; letter-spacing: .02em; }
    header span { margin-left: auto; font-size: .72rem; color: #4b5280; }
    #chat {
      flex: 1;
      overflow-y: auto;
      padding: 20px 16px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      scroll-behavior: smooth;
    }
    .bubble {
      max-width: 78%;
      padding: 11px 16px;
      border-radius: 16px;
      font-size: .875rem;
      line-height: 1.55;
      word-break: break-word;
    }
    .bubble.user {
      background: #272b50;
      align-self: flex-end;
      border-bottom-right-radius: 4px;
      color: #c7caf5;
    }
    .bubble.bot {
      background: #161929;
      border: 1px solid #1e2240;
      align-self: flex-start;
      border-bottom-left-radius: 4px;
    }
    .bubble.phishing { border-left: 4px solid #f87171 !important; }
    .bubble.legit    { border-left: 4px solid #34d399 !important; }
    .bubble.typing   { color: #4b5280; font-style: italic; }
    .badge {
      display: inline-block;
      padding: 2px 11px;
      border-radius: 99px;
      font-size: .72rem;
      font-weight: 800;
      letter-spacing: .05em;
      margin-bottom: 7px;
    }
    .badge.p { background: #450a0a; color: #fca5a5; }
    .badge.l { background: #052e16; color: #6ee7b7; }
    .score { font-size: .8rem; color: #94a3b8; margin-bottom: 6px; }
    .warnings {
      margin-top: 8px;
      padding-top: 8px;
      border-top: 1px solid #1e2240;
      font-size: .78rem;
      color: #94a3b8;
    }
    .warnings li { margin: 4px 0 0 16px; }
    footer {
      padding: 12px 16px;
      background: #13162a;
      border-top: 1px solid #1e2240;
      display: flex;
      gap: 10px;
    }
    #urlInput {
      flex: 1;
      background: #0d0f1a;
      border: 1px solid #1e2240;
      color: #dde1f0;
      padding: 10px 14px;
      border-radius: 10px;
      font-size: .875rem;
      outline: none;
      transition: border-color .2s;
    }
    #urlInput:focus { border-color: #818cf8; }
    #urlInput::placeholder { color: #3d4166; }
    #scanBtn {
      background: #4f46e5;
      color: #fff;
      border: none;
      padding: 10px 22px;
      border-radius: 10px;
      font-size: .875rem;
      font-weight: 700;
      cursor: pointer;
      transition: background .2s;
      white-space: nowrap;
    }
    #scanBtn:hover:not(:disabled) { background: #4338ca; }
    #scanBtn:disabled { opacity: .45; cursor: not-allowed; }
  </style>
</head>
<body>
<header>
  <span class="logo">🔍</span>
  <h1>Phishing URL Detector</h1>
  <span>ML + Heuristic Engine</span>
</header>
<div id="chat">
  <div class="bubble bot">
    👋 Hi! Paste any URL below and I'll analyse it for phishing signals using
    machine learning <em>and</em> a live heuristic scan.
  </div>
</div>
<footer>
  <input id="urlInput" type="text" placeholder="https://example.com — paste a URL and press Enter or Scan"/>
  <button id="scanBtn" onclick="scan()">Scan</button>
</footer>
<script>
  const chat    = document.getElementById('chat');
  const input   = document.getElementById('urlInput');
  const scanBtn = document.getElementById('scanBtn');

  input.addEventListener('keydown', e => { if (e.key === 'Enter') scan(); });

  function append(html, cls) {
    const d = document.createElement('div');
    d.className = 'bubble ' + cls;
    d.innerHTML = html;
    chat.appendChild(d);
    chat.scrollTop = chat.scrollHeight;
    return d;
  }

  async function scan() {
    const raw = input.value.trim();
    if (!raw) return;
    append(raw, 'user');
    input.value = '';
    scanBtn.disabled = true;
    const typing = append('⏳ Scanning…', 'bot typing');
    try {
      const res  = await fetch('/predict', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ url: raw }),
      });
      const data = await res.json();
      typing.remove();
      if (data.error) {
        append('❌ ' + data.error, 'bot');
      } else {
        const isPhish = data.label === 'phishing';
        const pct     = (data.probability * 100).toFixed(1);
        const badge   = isPhish
          ? '<span class="badge p">⚠ PHISHING</span>'
          : '<span class="badge l">✅ LEGITIMATE</span>';
        const score   = `<div class="score">Confidence: <strong>${pct}%</strong></div>`;
        const allW    = [
          ...(data.deep_report?.url_warnings    || []),
          ...(data.deep_report?.dns_warnings     || []),
          ...(data.deep_report?.content_warnings || []),
          ...(data.deep_report?.nlp_warnings     || []),
        ];
        const warnHtml = allW.length
          ? '<div class="warnings"><strong>Signals detected:</strong><ul>'
              + allW.map(w => `<li>${w}</li>`).join('')
              + '</ul></div>'
          : '';
        append(badge + score + warnHtml, 'bot ' + (isPhish ? 'phishing' : 'legit'));
      }
    } catch (err) {
      typing.remove();
      append('❌ Network error. Is the server running?', 'bot');
    }
    scanBtn.disabled = false;
    input.focus();
  }
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(_CHAT_HTML)


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True, silent=True) or {}
    url  = (body.get("url") or "").strip()
    if not url:
        return jsonify({"error": "No URL provided"}), 400
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    label, probability, deep_report = predict_url(url)
    return jsonify({
        "url":         url,
        "label":       label,
        "probability": round(probability, 4),
        "deep_report": deep_report,
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🚀  Server running → http://0.0.0.0:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
