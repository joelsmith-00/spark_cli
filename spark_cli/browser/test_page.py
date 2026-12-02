"""Built-in local HTTP test server for Spark CLI browser engine verification."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from typing import Optional


MAIN_TEST_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Spark Browser Test Page</title>
  <style>
    body { font-family: sans-serif; margin: 24px; }
    .spacer { height: 1400px; background: linear-gradient(#f5f5f5, #e0e0e0); margin: 20px 0; }
  </style>
</head>
<body>
  <h1 id="heading">Spark Local Test Harness</h1>

  <div>
    <button id="action-btn" onclick="document.getElementById('btn-status').textContent='Clicked!';">
      Click Me
    </button>
    <span id="btn-status">Idle</span>
  </div>

  <div style="margin-top: 12px;">
    <input id="text-input" type="text" placeholder="Enter text here" />
  </div>

  <div style="margin-top: 12px;">
    <select id="color-select">
      <option value="">--choose--</option>
      <option value="red">Red</option>
      <option value="green">Green</option>
      <option value="blue">Blue</option>
    </select>
  </div>

  <div style="margin-top: 12px;">
    <input id="file-upload" type="file" onchange="
      const f = this.files[0];
      document.getElementById('upload-status').textContent = f ? f.name : 'none';
    " />
    <span id="upload-status">none</span>
  </div>

  <div style="margin-top: 12px;">
    <a id="download-link" href="/download" download="spark_test.txt">Download Test File</a>
    &nbsp;|&nbsp;
    <a id="popup-link" href="/popup" target="_blank">Open New Tab</a>
  </div>

  <div class="spacer">Scrollable area</div>
  <div id="bottom-target">Bottom Reached</div>
</body>
</html>
"""

POPUP_HTML = """<!DOCTYPE html>
<html><head><title>Spark Popup Tab</title></head>
<body><h1>Popup Page</h1></body></html>
"""

LOGIN_HTML = """<!DOCTYPE html>
<html><head><title>Sign In</title></head>
<body>
  <h1>Sign in to your account</h1>
  <form>
    <input type="text" name="username" />
    <input type="password" name="password" />
    <button type="submit">Log in</button>
  </form>
</body></html>
"""

TWO_FA_HTML = """<!DOCTYPE html>
<html><head><title>Verify</title></head>
<body>
  <h1>Two-factor authentication</h1>
  <p>Enter the verification code from your authenticator app.</p>
  <input type="text" autocomplete="one-time-code" />
</body></html>
"""

CAPTCHA_HTML = """<!DOCTYPE html>
<html><head><title>Security Check</title></head>
<body>
  <h1>Verify you are human</h1>
  <div class="g-recaptcha" data-sitekey="test-sitekey">reCAPTCHA placeholder</div>
</body></html>
"""

CONSENT_HTML = """<!DOCTYPE html>
<html><head><title>Privacy Consent</title></head>
<body>
  <h1>Before you continue to Google</h1>
  <button>Accept all cookies</button>
</body></html>
"""

FORM_HTML = """<!DOCTYPE html>
<html><head><title>Complex Form</title></head>
<body>
  <h1>Complex Form</h1>
  <form novalidate onsubmit="event.preventDefault(); document.getElementById('form-status').textContent='Submitted!';">
    <label for="f-name">Full Name</label>
    <input id="f-name" type="text" required placeholder="Your name" />

    <label for="f-email">Email</label>
    <input id="f-email" type="email" required placeholder="you@example.com" />

    <label for="f-color">Color</label>
    <select id="f-color">
      <option value="">--choose--</option>
      <option value="red">Red</option>
      <option value="green">Green</option>
      <option value="blue">Blue</option>
    </select>

    <label><input id="f-newsletter" type="checkbox" /> Subscribe to newsletter</label>

    <button id="submit-btn" type="submit">Submit Form</button>
  </form>
  <div id="form-status">Ready</div>
  <div style="margin-top: 16px;">
    <div id="f-editor" contenteditable="true" role="textbox" aria-label="Rich Notes"></div>
    <input id="f-file" type="file" onchange="document.getElementById('file-name').textContent=this.files[0]?.name || ''" />
    <span id="file-name"></span>
    <input type="hidden" name="secret_token" value="xyz" />
    <button id="hidden-btn" style="display:none">Hidden Button</button>
    <button id="zero-btn" style="width:0;height:0;padding:0;border:0;overflow:hidden">Zero</button>
    <a id="nested-link" href="/popup"><button type="button">Nested Action</button></a>
  </div>
  <div id="shadow-host"></div>
  <table id="data-table">
    <tr><th>Name</th><th>Score</th></tr>
    <tr><td>Alice</td><td>95</td></tr>
    <tr><td>Bob</td><td>88</td></tr>
  </table>
  <script>
    const host = document.getElementById('shadow-host');
    const root = host.attachShadow({mode: 'open'});
    root.innerHTML = '<button id="shadow-btn" onclick="window.__shadowClicked=true">Shadow Button</button>';
  </script>
</body></html>
"""

DROPDOWN_HTML = """<!DOCTYPE html>
<html><head><title>Custom Dropdown</title></head>
<body>
  <h1>Custom Dropdown</h1>
  <div id="combo" role="combobox" aria-expanded="false" tabindex="0"
       onclick="
         const lb = document.getElementById('listbox');
         const open = lb.style.display !== 'block';
         lb.style.display = open ? 'block' : 'none';
         this.setAttribute('aria-expanded', open ? 'true' : 'false');
       ">Select Fruit</div>
  <ul id="listbox" role="listbox" style="display:none">
    <li role="option" onclick="document.getElementById('chosen-fruit').textContent='Apple'">Apple</li>
    <li role="option" onclick="document.getElementById('chosen-fruit').textContent='Mango'">Mango</li>
    <li role="option" onclick="document.getElementById('chosen-fruit').textContent='Banana'">Banana</li>
  </ul>
  <div id="chosen-fruit">None</div>
</body></html>
"""

MODAL_HTML = """<!DOCTYPE html>
<html><head><title>Modal Dialog</title></head>
<body>
  <h1>Modal Host</h1>
  <dialog open aria-label="Confirm Action">
    <h2>Confirm Delete</h2>
    <p>Are you sure?</p>
    <button id="confirm-yes" onclick="this.closest('dialog').removeAttribute('open')">Confirm</button>
  </dialog>
</body></html>
"""

IFRAME_HOST_HTML = """<!DOCTYPE html>
<html><head><title>Iframe Host</title></head>
<body>
  <h1>Main Frame</h1>
  <button id="outer-btn">Outer Button</button>
  <iframe title="Child Frame" src="/iframe-child" width="400" height="200"></iframe>
</body></html>
"""

IFRAME_CHILD_HTML = """<!DOCTYPE html>
<html><head><title>Iframe Child</title></head>
<body>
  <button id="inner-btn" onclick="this.textContent='Inner Clicked'">Inner Button</button>
  <input id="inner-input" type="text" placeholder="Inner field" />
</body></html>
"""

OVERLAY_HTML = """<!DOCTYPE html>
<html><head><title>Overlay Test</title>
<style>
  .wrap { position: relative; width: 220px; height: 60px; }
  #covered-btn { width: 200px; height: 50px; }
  #blocker-overlay {
    position: absolute; top: 0; left: 0; width: 220px; height: 60px;
    background: rgba(0, 0, 0, 0.25); z-index: 10;
  }
</style>
</head>
<body>
  <h1>Overlay Page</h1>
  <div class="wrap">
    <button id="covered-btn" onclick="document.getElementById('overlay-res').textContent='Bypassed!'">Covered Button</button>
    <div id="blocker-overlay"></div>
  </div>
  <div id="overlay-res">Waiting</div>
</body></html>
"""


def _build_long_list_html(count: int = 200) -> str:
    items = "\n".join(
        f'<div style="height:36px"><button id="item-{i}">Item Button {i}</button></div>'
        for i in range(1, count + 1)
    )
    return f"""<!DOCTYPE html>
<html><head><title>Long List</title></head>
<body>
  <h1>Long List of {count} Items</h1>
  {items}
</body></html>
"""


class _TestRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving local browser test routes."""

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            self._send_html(MAIN_TEST_HTML)
        elif self.path == "/popup":
            self._send_html(POPUP_HTML)
        elif self.path in ("/login", "/signin"):
            self._send_html(LOGIN_HTML)
        elif self.path == "/2fa":
            self._send_html(TWO_FA_HTML)
        elif self.path == "/captcha":
            self._send_html(CAPTCHA_HTML)
        elif self.path == "/consent":
            self._send_html(CONSENT_HTML)
        elif self.path == "/form":
            self._send_html(FORM_HTML)
        elif self.path == "/dropdown":
            self._send_html(DROPDOWN_HTML)
        elif self.path == "/modal":
            self._send_html(MODAL_HTML)
        elif self.path == "/iframe-host":
            self._send_html(IFRAME_HOST_HTML)
        elif self.path == "/iframe-child":
            self._send_html(IFRAME_CHILD_HTML)
        elif self.path == "/overlay":
            self._send_html(OVERLAY_HTML)
        elif self.path == "/long-list":
            self._send_html(_build_long_list_html(200))
        elif self.path == "/download":
            payload = b"Spark Stage 3 download test payload\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header(
                "Content-Disposition", 'attachment; filename="spark_test.txt"'
            )
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_error(404, "Not Found")

    def _send_html(self, html: str) -> None:
        data = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        """Silence HTTP server request logs during CLI and test runs."""
        return


class LocalTestServer:
    """Context manager running a background local HTTP server on an ephemeral port."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self.port = port
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        """Return the active http://host:port base URL."""
        if self._server is None:
            raise RuntimeError("LocalTestServer is not started.")
        _, bound_port = self._server.server_address
        return f"http://{self.host}:{bound_port}"

    def start(self) -> str:
        """Start the local HTTP server on a background daemon thread."""
        self._server = ThreadingHTTPServer((self.host, self.port), _TestRequestHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        """Shutdown and close the local HTTP server."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "LocalTestServer":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()
