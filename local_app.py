#!/usr/bin/env python3
"""Serve the customer subscription predictor on http://127.0.0.1:8000.

Uses only the Python standard library for the web server and reuses the saved
model/scaler and prediction function from prediction_app.py.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
import html
import json
import mimetypes
import os

from prediction_app import DEMO_CUSTOMER, load_artifacts, predict_subscription

BASE_DIR = Path(__file__).resolve().parent
PORT = int(os.environ.get("PORT", "8000"))

MODEL, SCALER = load_artifacts()

MODEL_NAME = "unknown"
METADATA_PATH = BASE_DIR / "model_metadata.json"
if METADATA_PATH.exists():
    with METADATA_PATH.open(encoding="utf-8") as f:
        MODEL_NAME = json.load(f).get("selected_model", "unknown")


def esc(value):
    return html.escape(str(value), quote=True)


def field(values, name, cast, default):
    raw = values.get(name, [str(default)])[0].replace(",", "").strip()
    return cast(raw)


def render_page(result=None, submitted=None, error=None):
    values = dict(DEMO_CUSTOMER if submitted is None else submitted)

    form_fields = [
        ("age", "Age", "years", "number", "1", "120"),
        ("monthly_income", "Monthly income", "UGX", "text", "1", "5000000"),
        ("internet_usage", "Internet usage", "GB / month", "number", "0", "500"),
        ("previous_contacts", "Previous contacts", "count", "number", "0", "50"),
        ("contact_duration", "Contact duration", "minutes", "number", "0", "120"),
        ("engagement_score", "Engagement score", "1 - 10", "number", "1", "10"),
    ]

    inputs = "\n".join(
        f"""
        <label for="{name}">
          <span>{label}</span>
          <small>{hint}</small>
        </label>
        <input id="{name}" name="{name}" type="{input_type}"
               min="{minimum}" max="{maximum}" step="1"
               value="{esc(values.get(name, ''))}" required>
        """
        for name, label, hint, input_type, minimum, maximum in form_fields
    )

    result_html = ""
    if error:
        result_html = f"""
        <section class="result error">
          <h2>Could not make a prediction</h2>
          <p>{esc(error)}</p>
        </section>
        """
    elif result is not None:
        probability = result["probability_subscribed"]
        percent = probability * 100
        label = result["label"]
        result_class = "yes" if result["prediction"] == 1 else "no"
        result_html = f"""
        <section class="result {result_class}">
          <h2>Prediction: {esc(label)}</h2>
          <p class="probability">
            Probability of subscription:
            <strong>{probability:.4f} ({percent:.2f}%)</strong>
          </p>
          <div class="bar"><div class="bar-fill" style="width: {percent:.2f}%"></div></div>
          <p class="secondary">
            Probability of non-subscription:
            {result['probability_not_subscribed']:.4f}
            ({result['probability_not_subscribed'] * 100:.2f}%)
          </p>
        </section>
        """

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Customer Subscription Predictor</title>
  <style>
    :root {{
      --blue: #2563eb;
      --dark: #0f172a;
      --muted: #475569;
      --line: #e2e8f0;
      --bg: #f1f5f9;
      --card: #ffffff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
      background: linear-gradient(160deg, #e0f2fe 0%, var(--bg) 42%);
      color: var(--dark);
      min-height: 100vh;
    }}
    main {{ max-width: 920px; margin: 0 auto; padding: 36px 20px 60px; }}
    header {{
      background: var(--dark);
      color: white;
      padding: 28px 32px;
      border-radius: 18px 18px 0 0;
    }}
    header h1 {{ margin: 0 0 8px; font-size: 1.65rem; }}
    header p {{ margin: 0; color: #bfdbfe; }}
    .badge {{
      display: inline-block;
      margin-top: 14px;
      padding: 5px 11px;
      border-radius: 999px;
      background: rgba(37, 99, 235, .22);
      color: #bfdbfe;
      font-size: .8rem;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 0 0 18px 18px;
      padding: 28px 32px 32px;
      box-shadow: 0 18px 45px rgba(15, 23, 42, .10);
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 16px 22px;
    }}
    label {{ display: block; font-weight: 650; font-size: .92rem; }}
    label small {{ display: block; color: var(--muted); font-weight: 400; margin: 2px 0 7px; }}
    input {{
      width: 100%;
      padding: 11px 12px;
      border: 1px solid #cbd5e1;
      border-radius: 9px;
      font: inherit;
      background: #fff;
    }}
    input:focus {{ outline: 3px solid #bfdbfe; border-color: var(--blue); }}
    .actions {{ margin-top: 26px; display: flex; gap: 12px; align-items: center; }}
    button {{
      background: var(--blue);
      color: white;
      border: 0;
      border-radius: 9px;
      padding: 12px 22px;
      font: inherit;
      font-weight: 650;
      cursor: pointer;
    }}
    button:hover {{ background: #1d4ed8; }}
    a {{ color: var(--blue); }}
    .result {{
      margin-top: 26px;
      padding: 20px 22px;
      border-radius: 12px;
      border-left: 5px solid var(--blue);
      background: #eff6ff;
    }}
    .result.no {{ border-left-color: #f97316; background: #fff7ed; }}
    .result.error {{ border-left-color: #dc2626; background: #fef2f2; }}
    .result h2 {{ margin: 0 0 8px; font-size: 1.2rem; }}
    .probability {{ margin: 0 0 10px; }}
    .secondary {{ color: var(--muted); margin: 9px 0 0; font-size: .9rem; }}
    .bar {{ height: 10px; background: #dbeafe; border-radius: 999px; overflow: hidden; }}
    .bar-fill {{ height: 100%; background: var(--blue); }}
    footer {{ text-align: center; color: var(--muted); font-size: .82rem; margin-top: 20px; }}
  </style>
</head>
<body>
<main>
  <header>
    <h1>Customer Subscription Predictor</h1>
    <p>Logistic Regression with L2 regularization and a fitted StandardScaler</p>
    <span class="badge">Selected model: {esc(MODEL_NAME)}</span>
  </header>
  <div class="card">
    <form method="post" action="/">
      <div class="grid">
        {inputs}
      </div>
      <div class="actions">
        <button type="submit">Predict subscription</button>
        <a href="/">Reset to demonstration customer</a>
      </div>
    </form>
    {result_html}
  </div>
  <footer>
    UICT Regression Models and Algorithms capstone &middot;
    <a href="/files/technical_report.pdf">View technical report (PDF)</a> &middot;
    <a href="/files/Customer_Subscription_Capstone.ipynb">Download notebook</a>
  </footer>
</main>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_bytes(self, body, status=200, content_type="text/html; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            self.send_bytes(render_page().encode("utf-8"))
        elif path == "/health":
            self.send_bytes(b"ok", content_type="text/plain; charset=utf-8")
        elif path.startswith("/files/"):
            self.serve_file(path[len("/files/"):])
        else:
            self.send_bytes(b"Not found", status=404, content_type="text/plain; charset=utf-8")

    def do_POST(self):
        if urlparse(self.path).path != "/":
            self.send_bytes(b"Not found", status=404, content_type="text/plain; charset=utf-8")
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        values = parse_qs(raw, keep_blank_values=True)

        try:
            submitted = {
                "age": field(values, "age", int, DEMO_CUSTOMER["age"]),
                "monthly_income": field(values, "monthly_income", float, DEMO_CUSTOMER["monthly_income"]),
                "internet_usage": field(values, "internet_usage", float, DEMO_CUSTOMER["internet_usage"]),
                "previous_contacts": field(values, "previous_contacts", int, DEMO_CUSTOMER["previous_contacts"]),
                "contact_duration": field(values, "contact_duration", float, DEMO_CUSTOMER["contact_duration"]),
                "engagement_score": field(values, "engagement_score", float, DEMO_CUSTOMER["engagement_score"]),
            }
            if not 1 <= submitted["engagement_score"] <= 10:
                raise ValueError("Engagement score must be between 1 and 10.")
            result = predict_subscription(**submitted, model=MODEL, scaler=SCALER)
            page = render_page(result=result, submitted=submitted)
        except Exception as exc:
            page = render_page(submitted=dict(DEMO_CUSTOMER), error=str(exc))

        self.send_bytes(page.encode("utf-8"))

    def serve_file(self, requested):
        target = (BASE_DIR / unquote(requested)).resolve()
        base = BASE_DIR.resolve()
        if base not in target.parents or not target.is_file():
            self.send_bytes(b"Not found", status=404, content_type="text/plain; charset=utf-8")
            return

        body = target.read_bytes()
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or target.suffix in (".ipynb", ".json", ".csv"):
            content_type += "; charset=utf-8"
        self.send_bytes(body, content_type=content_type)

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args), flush=True)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Prediction app running at http://127.0.0.1:{PORT}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local prediction app.", flush=True)
        server.server_close()
