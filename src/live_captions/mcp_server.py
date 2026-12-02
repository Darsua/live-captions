"""Read-only StreamableHTTP MCP + OAuth 2.0 server for Live Captions transcripts."""

from __future__ import annotations

import argparse
import base64
import ctypes
from dataclasses import dataclass
from datetime import datetime, timedelta
import html
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import threading
import time
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode

from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    OAuthAuthorizationServerProvider,
    RefreshToken,
)
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions, RevocationOptions
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from mcp.types import Icon
from pydantic import AnyHttpUrl, AnyUrl
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route
import uvicorn

from .sessions import SessionStore, _sanitize_stem, list_sessions as _list_sessions, load_workspace

CONFIG_DIR = Path.home() / ".config" / "live-captions"
OAUTH_CONFIG_PATH = CONFIG_DIR / "mcp_oauth.json"
TOKENS_PATH = CONFIG_DIR / "mcp_tokens.json"
TUNNEL_TOKEN_PATH = CONFIG_DIR / "cloudflared_token"
DEFAULT_TRANSCRIPTS_DIR = Path.home() / "Documents" / "Transcripts"
DEFAULT_PUBLIC_URL = "https://captions.darsu.dev"

_ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#1e293b"/>
      <stop offset="100%" stop-color="#312e81"/>
    </linearGradient>
  </defs>
  <rect width="128" height="128" rx="28" fill="url(#bg)"/>
  <rect x="20" y="28" width="88" height="62" rx="14" fill="#ffffff" fill-opacity="0.12" stroke="#818cf8" stroke-width="4"/>
  <path d="M44 90 L34 106 L58 90 Z" fill="#818cf8"/>
  <rect x="34" y="45" width="38" height="8" rx="4" fill="#f8fafc"/>
  <rect x="78" y="45" width="16" height="8" rx="4" fill="#38bdf8"/>
  <rect x="34" y="61" width="24" height="8" rx="4" fill="#a5b4fc"/>
  <rect x="64" y="61" width="30" height="8" rx="4" fill="#f8fafc"/>
  <circle cx="96" cy="30" r="9" fill="#22c55e" stroke="#1e293b" stroke-width="3"/>
</svg>
"""


def _ensure_oauth_config() -> dict[str, str]:
    """Load or generate static OAuth client credentials and consent passphrase."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if OAUTH_CONFIG_PATH.exists():
        data = json.loads(OAUTH_CONFIG_PATH.read_text(encoding="utf-8"))
        if all(k in data for k in ("client_id", "client_secret", "passphrase")):
            return data
    data = {
        "client_id": f"lc_{secrets.token_urlsafe(16)}",
        "client_secret": secrets.token_urlsafe(32),
        "passphrase": secrets.token_urlsafe(12),
    }
    OAUTH_CONFIG_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.chmod(OAUTH_CONFIG_PATH, 0o600)
    return data


def _transcripts_dir() -> Path:
    return load_workspace() or DEFAULT_TRANSCRIPTS_DIR


def _resolve_session(workspace: Path, session: str | None) -> Path | None:
    if session:
        stem = _sanitize_stem(session)
        if not stem:
            return None
        candidate = workspace / f"{stem}.jsonl"
        return candidate if candidate.is_file() else None
    sessions = _list_sessions(workspace)
    return sessions[0].path if sessions else None


class _AllowGoogleRedirectClient(OAuthClientInformationFull):
    """Allow Google/Gemini HTTPS OAuth callbacks plus localhost for testing."""

    def validate_redirect_uri(self, redirect_uri: AnyUrl | None) -> AnyUrl:
        if redirect_uri is not None:
            host = (redirect_uri.host or "").lower()
            scheme = (redirect_uri.scheme or "").lower()
            if scheme == "https" and (
                host == "gemini.google.com"
                or host.endswith(".google.com")
                or host == "oauth-redirect.googleusercontent.com"
            ):
                return redirect_uri
            if scheme == "http" and host in ("localhost", "127.0.0.1"):
                return redirect_uri
        return super().validate_redirect_uri(redirect_uri)


@dataclass
class _PendingConsent:
    client_id: str
    params: AuthorizationParams
    created_at: float


class LocalOAuthProvider(
    OAuthAuthorizationServerProvider[AuthorizationCode, RefreshToken, AccessToken]
):
    """Single-user OAuth 2.0 provider gated by a local passphrase on /consent."""

    def __init__(self, issuer_url: str, creds: dict[str, str]) -> None:
        self.issuer_url = issuer_url.rstrip("/")
        self.creds = creds
        self._client = _AllowGoogleRedirectClient(
            client_id=creds["client_id"],
            client_secret=creds["client_secret"],
            client_name="Live Captions MCP",
            redirect_uris=[AnyUrl("https://gemini.google.com/")],
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            scope="captions:read",
            token_endpoint_auth_method="client_secret_basic",
        )
        self._pending: dict[str, _PendingConsent] = {}
        self._auth_codes: dict[str, AuthorizationCode] = {}
        self._access_tokens: dict[str, AccessToken] = {}
        self._refresh_tokens: dict[str, RefreshToken] = {}
        self._load_tokens()

    def _load_tokens(self) -> None:
        if not TOKENS_PATH.exists():
            return
        try:
            raw = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
            now = int(time.time())
            for tok, item in raw.get("access_tokens", {}).items():
                if item.get("expires_at") is None or item["expires_at"] > now:
                    self._access_tokens[tok] = AccessToken(**item)
            for tok, item in raw.get("refresh_tokens", {}).items():
                if item.get("expires_at") is None or item["expires_at"] > now:
                    self._refresh_tokens[tok] = RefreshToken(**item)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    def _save_tokens(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "access_tokens": {k: v.model_dump() for k, v in self._access_tokens.items()},
            "refresh_tokens": {k: v.model_dump() for k, v in self._refresh_tokens.items()},
        }
        TOKENS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.chmod(TOKENS_PATH, 0o600)

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        if client_id == self._client.client_id:
            return self._client
        return None

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        raise NotImplementedError("Dynamic client registration is disabled.")

    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        now = time.time()
        self._pending = {k: v for k, v in self._pending.items() if now - v.created_at <= 600}
        req_id = secrets.token_urlsafe(24)
        self._pending[req_id] = _PendingConsent(
            client_id=client.client_id,
            params=params,
            created_at=now,
        )
        return f"{self.issuer_url}/consent?{urlencode({'req': req_id})}"

    def complete_consent(self, req_id: str, passphrase: str) -> str | None:
        pending = self._pending.get(req_id)
        if pending is None or time.time() - pending.created_at > 600:
            self._pending.pop(req_id, None)
            return None
        if not secrets.compare_digest(passphrase.strip(), self.creds["passphrase"]):
            return ""
        self._pending.pop(req_id, None)
        code = secrets.token_urlsafe(32)
        scopes = pending.params.scopes or ["captions:read"]
        self._auth_codes[code] = AuthorizationCode(
            code=code,
            scopes=scopes,
            expires_at=time.time() + 300,
            client_id=pending.client_id,
            code_challenge=pending.params.code_challenge,
            redirect_uri=pending.params.redirect_uri,
            redirect_uri_provided_explicitly=pending.params.redirect_uri_provided_explicitly,
            resource=pending.params.resource,
        )
        q: dict[str, str] = {"code": code}
        if pending.params.state:
            q["state"] = pending.params.state
        sep = "&" if "?" in str(pending.params.redirect_uri) else "?"
        return f"{pending.params.redirect_uri}{sep}{urlencode(q)}"

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        return self._auth_codes.get(authorization_code)

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        self._auth_codes.pop(authorization_code.code, None)
        access_tok = secrets.token_urlsafe(32)
        refresh_tok = secrets.token_urlsafe(32)
        expires_in = 86400 * 7
        now = int(time.time())
        self._access_tokens[access_tok] = AccessToken(
            token=access_tok,
            client_id=client.client_id,
            scopes=authorization_code.scopes,
            expires_at=now + expires_in,
            resource=authorization_code.resource,
        )
        self._refresh_tokens[refresh_tok] = RefreshToken(
            token=refresh_tok,
            client_id=client.client_id,
            scopes=authorization_code.scopes,
            expires_at=now + 86400 * 90,
        )
        self._save_tokens()
        return OAuthToken(
            access_token=access_tok,
            token_type="Bearer",
            expires_in=expires_in,
            scope=" ".join(authorization_code.scopes),
            refresh_token=refresh_tok,
        )

    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> RefreshToken | None:
        tok = self._refresh_tokens.get(refresh_token)
        if tok and tok.client_id == client.client_id:
            return tok
        return None

    async def exchange_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: RefreshToken, scopes: list[str]
    ) -> OAuthToken:
        self._refresh_tokens.pop(refresh_token.token, None)
        access_tok = secrets.token_urlsafe(32)
        new_refresh = secrets.token_urlsafe(32)
        expires_in = 86400 * 7
        now = int(time.time())
        granted = scopes or refresh_token.scopes
        self._access_tokens[access_tok] = AccessToken(
            token=access_tok,
            client_id=client.client_id,
            scopes=granted,
            expires_at=now + expires_in,
        )
        self._refresh_tokens[new_refresh] = RefreshToken(
            token=new_refresh,
            client_id=client.client_id,
            scopes=granted,
            expires_at=now + 86400 * 90,
        )
        self._save_tokens()
        return OAuthToken(
            access_token=access_tok,
            token_type="Bearer",
            expires_in=expires_in,
            scope=" ".join(granted),
            refresh_token=new_refresh,
        )

    async def load_access_token(self, token: str) -> AccessToken | None:
        tok = self._access_tokens.get(token)
        if tok is None:
            return None
        if tok.expires_at is not None and tok.expires_at < int(time.time()):
            self._access_tokens.pop(token, None)
            self._save_tokens()
            return None
        return tok

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        if isinstance(token, AccessToken):
            self._access_tokens.pop(token.token, None)
        else:
            self._refresh_tokens.pop(token.token, None)
        self._save_tokens()


def build_app(public_url: str) -> Any:
    """Create the Starlette app serving /mcp + OAuth 2.0 metadata and /consent."""
    public_url = public_url.rstrip("/")
    creds = _ensure_oauth_config()
    oauth = LocalOAuthProvider(public_url, creds)
    host = AnyHttpUrl(public_url).host or "localhost"

    mcp = MCPServer(
        name="live-captions",
        title="Live Captions",
        description="Read-only access to live Japanese/English class captions in ~/Documents/Transcripts.",
        icons=[Icon(src=f"{public_url}/icon.svg", mimeType="image/svg+xml", sizes=["any"])],
        auth_server_provider=oauth,
        auth=AuthSettings(
            issuer_url=AnyHttpUrl(public_url),
            resource_server_url=AnyHttpUrl(f"{public_url}/mcp"),
            validate_token_resource=True,
            required_scopes=["captions:read"],
            client_registration_options=ClientRegistrationOptions(
                enabled=False,
                valid_scopes=["captions:read"],
                default_scopes=["captions:read"],
            ),
            revocation_options=RevocationOptions(enabled=True),
        ),
    )

    @mcp.tool()
    def get_live_captions(
        minutes: int = 5,
        limit: int = 40,
        session: str | None = None,
    ) -> dict[str, Any]:
        """Return recent Japanese/English captions from the active or named transcript session."""
        workspace = _transcripts_dir()
        path = _resolve_session(workspace, session)
        if path is None:
            return {"error": "No transcript sessions found.", "entries": []}
        store = SessionStore.load(path)
        entries = store.entries
        capped_limit = max(1, min(limit, 100))
        filtered = entries
        if minutes > 0 and entries:
            cutoff = datetime.now() - timedelta(minutes=minutes)
            recent = []
            for e in entries:
                try:
                    if datetime.fromisoformat(e.ts) >= cutoff:
                        recent.append(e)
                except ValueError:
                    continue
            if recent:
                filtered = recent
        tail = filtered[-capped_limit:]
        return {
            "session": store.title,
            "total_lines": len(entries),
            "returned": len(tail),
            "entries": [
                {
                    "ts": e.ts,
                    "language": e.language,
                    "original": e.original,
                    "translation": e.translation,
                }
                for e in tail
            ],
        }

    @mcp.tool()
    def list_sessions(limit: int = 10) -> dict[str, Any]:
        """List recent transcript sessions ordered newest first."""
        workspace = _transcripts_dir()
        capped = max(1, min(limit, 50))
        sessions = [
            {
                "session": s.title,
                "lines": s.line_count,
                "updated_at": datetime.fromtimestamp(s.mtime).isoformat(timespec="seconds"),
            }
            for s in _list_sessions(workspace)[:capped]
        ]
        return {"count": len(sessions), "sessions": sessions}

    @mcp.tool()
    def search_captions(
        query: str,
        session: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Search a transcript session (default: latest) by substring in original or translation."""
        q = query.strip().lower()
        if not q:
            return {"error": "Query cannot be empty.", "matches": []}
        workspace = _transcripts_dir()
        path = _resolve_session(workspace, session)
        if path is None:
            return {"error": "Transcript session not found.", "matches": []}
        store = SessionStore.load(path)
        capped = max(1, min(limit, 50))
        matches = [
            {
                "ts": e.ts,
                "original": e.original,
                "translation": e.translation,
            }
            for e in store.entries
            if q in e.original.lower() or q in e.translation.lower()
        ][-capped:]
        return {"session": store.title, "query": query, "matches": matches}

    app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[host, "127.0.0.1:*", "localhost:*"],
            allowed_origins=[public_url, "https://gemini.google.com"],
        ),
    )

    def _render_consent(req_id: str, error: str = "") -> HTMLResponse:
        err_html = f'<p style="color:#f87171">{html.escape(error)}</p>' if error else ""
        body = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Authorize Live Captions MCP</title>
<style>body{{font-family:system-ui,sans-serif;background:#111;color:#eee;display:grid;place-items:center;min-height:100vh;margin:0}}
form{{background:#1c1c1e;padding:24px;border-radius:12px;width:min(360px,90vw);border:1px solid #333}}
input,button{{width:100%;padding:10px 12px;margin-top:12px;border-radius:8px;border:1px solid #444;box-sizing:border-box;font-size:15px}}
input{{background:#2c2c2e;color:#fff}}button{{background:#2563eb;color:#fff;border:none;cursor:pointer;font-weight:600}}</style></head>
<body><form method="post" action="/consent">
<h3 style="margin:0 0 8px">Authorize Live Captions MCP</h3>
<p style="margin:0;color:#aaa;font-size:14px">Allow read-only access to ~/Documents/Transcripts?</p>
{err_html}
<input type="hidden" name="req" value="{html.escape(req_id)}">
<input type="password" name="passphrase" placeholder="Passphrase" autofocus required>
<button type="submit">Approve</button></form></body></html>"""
        return HTMLResponse(body, status_code=403 if error else 200)

    async def consent_get(request: Request) -> HTMLResponse:
        req_id = request.query_params.get("req", "")
        if req_id not in oauth._pending:
            return HTMLResponse("Invalid or expired authorization request.", status_code=400)
        return _render_consent(req_id)

    async def consent_post(request: Request) -> HTMLResponse | RedirectResponse:
        form = await request.form()
        req_id = str(form.get("req", ""))
        passphrase = str(form.get("passphrase", ""))
        redirect_to = oauth.complete_consent(req_id, passphrase)
        if redirect_to is None:
            return HTMLResponse("Invalid or expired authorization request.", status_code=400)
        if redirect_to == "":
            return _render_consent(req_id, "Invalid passphrase.")
        return RedirectResponse(redirect_to, status_code=302)

    async def healthz(_: Request) -> JSONResponse:
        return JSONResponse({"ok": True})

    async def icon_svg(_: Request) -> Response:
        return Response(
            _ICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    app.routes.extend(
        [
            Route("/consent", consent_get, methods=["GET"]),
            Route("/consent", consent_post, methods=["POST"]),
            Route("/healthz", healthz, methods=["GET"]),
            Route("/icon.svg", icon_svg, methods=["GET"]),
            Route("/favicon.ico", icon_svg, methods=["GET"]),
        ]
    )

    class _CompatTokenMiddleware:
        """Accept RFC 6749 Basic Auth (without client_id in form body) and client_secret_post on /token."""

        def __init__(self, inner: Any) -> None:
            self.inner = inner

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") != "http" or scope.get("path") != "/token" or scope.get("method") != "POST":
                await self.inner(scope, receive, send)
                return

            chunks: list[bytes] = []
            while True:
                msg = await receive()
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    break
            raw_body = b"".join(chunks)

            headers = list(scope.get("headers", []))
            auth_val = ""
            for k, v in headers:
                if k.lower() == b"authorization":
                    auth_val = v.decode("latin1")
                    break

            pairs = parse_qsl(raw_body.decode("utf-8", errors="ignore"), keep_blank_values=True)
            form_map = dict(pairs)

            if auth_val.startswith("Basic "):
                try:
                    decoded = base64.b64decode(auth_val[6:]).decode("utf-8")
                    if ":" in decoded:
                        cid, _ = decoded.split(":", 1)
                        cid = unquote(cid)
                        if not form_map.get("client_id"):
                            pairs.append(("client_id", cid))
                            raw_body = urlencode(pairs).encode("utf-8")
                except Exception:
                    pass
            elif form_map.get("client_id") and form_map.get("client_secret"):
                b64 = base64.b64encode(
                    f"{form_map['client_id']}:{form_map['client_secret']}".encode("utf-8")
                ).decode("ascii")
                headers.append((b"authorization", f"Basic {b64}".encode("ascii")))

            new_headers = [
                (k, str(len(raw_body)).encode("ascii") if k.lower() == b"content-length" else v)
                for k, v in headers
            ]
            new_scope = {**scope, "headers": new_headers}
            sent = False

            async def _replay_receive() -> dict[str, Any]:
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": raw_body, "more_body": False}
                return {"type": "http.disconnect"}

            await self.inner(new_scope, _replay_receive, send)

    return _CompatTokenMiddleware(app)


def _set_pdeathsig() -> None:
    """Ask Linux kernel to SIGTERM child process if parent exits unexpectedly."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG = 1
    except OSError:
        pass


class McpSidecar:
    """Run the MCP HTTP server and Cloudflare tunnel only while live-captions is active."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        host: str = "127.0.0.1",
        port: int = 8765,
        public_url: str = DEFAULT_PUBLIC_URL,
    ) -> None:
        self.enabled = enabled
        self.host = host
        self.port = port
        self.public_url = public_url
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self._tunnel: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> McpSidecar:
        if not self.enabled or not TUNNEL_TOKEN_PATH.is_file():
            return self
        cloudflared = shutil.which("cloudflared")
        config = uvicorn.Config(
            build_app(self.public_url),
            host=self.host,
            port=self.port,
            log_level="warning",
        )
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread = threading.Thread(target=self._server.run, name="live-captions-mcp", daemon=True)
        self._thread.start()
        if cloudflared:
            self._tunnel = subprocess.Popen(
                [
                    cloudflared,
                    "tunnel",
                    "--no-autoupdate",
                    "run",
                    "--token-file",
                    str(TUNNEL_TOKEN_PATH),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                preexec_fn=_set_pdeathsig,
            )
        return self

    def status_label(self) -> str | None:
        if not self.enabled or not TUNNEL_TOKEN_PATH.is_file():
            return None
        server_ok = self._thread is not None and self._thread.is_alive()
        if not server_ok:
            return "MCP off"
        if self._tunnel is None:
            return "MCP local"
        return "MCP" if self._tunnel.poll() is None else "MCP err"

    def __exit__(self, *_: object) -> None:
        if self._tunnel is not None and self._tunnel.poll() is None:
            self._tunnel.terminate()
            try:
                self._tunnel.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._tunnel.kill()
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Captions read-only MCP server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--public-url", default=DEFAULT_PUBLIC_URL)
    parser.add_argument("--print-creds", action="store_true", help="Print OAuth client credentials and exit")
    args = parser.parse_args()

    if args.print_creds:
        print(json.dumps(_ensure_oauth_config(), indent=2))
        return

    app = build_app(args.public_url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
