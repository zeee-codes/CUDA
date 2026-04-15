from __future__ import annotations

import asyncio
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock, Thread
from typing import Any, Callable

from config import UIConfig


class _QuietStaticHandler(SimpleHTTPRequestHandler):
    def log_message(self, _format: str, *args: object) -> None:  # noqa: D401
        return


class RealtimeUI:
    def __init__(
        self,
        config: UIConfig,
        *,
        command_handler: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    ) -> None:
        self.config = config
        self._command_handler = command_handler
        self._enabled = config.enabled
        self._web_root = Path(__file__).resolve().parent / "web"

        self._snapshot_lock = Lock()
        self._snapshot: dict[str, Any] = {
            "state": "IDLE",
            "amplitude": 0.0,
            "transcript": "",
            "response": "",
            "wake_word_enabled": False,
            "model": "",
            "models": [],
        }

        self._httpd: ThreadingHTTPServer | None = None
        self._http_thread: Thread | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws_server = None
        self._ws_thread: Thread | None = None
        self._clients: set[Any] = set()

    @property
    def dashboard_url(self) -> str:
        return f"http://{self.config.websocket_host}:{self.config.http_port}"

    def start(self) -> None:
        if not self._enabled:
            return
        self._start_http_server()
        self._start_ws_server()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

        if self._http_thread is not None:
            self._http_thread.join(timeout=2)
            self._http_thread = None

        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._ws_thread is not None:
            self._ws_thread.join(timeout=2)
            self._ws_thread = None

    def push(
        self,
        *,
        state: str | None = None,
        amplitude: float | None = None,
        transcript: str | None = None,
        response: str | None = None,
        wake_word_enabled: bool | None = None,
        model: str | None = None,
        models: list[str] | None = None,
    ) -> None:
        if not self._enabled:
            return

        with self._snapshot_lock:
            if state is not None:
                self._snapshot["state"] = state
            if amplitude is not None:
                self._snapshot["amplitude"] = max(0.0, min(1.0, float(amplitude)))
            if transcript is not None:
                self._snapshot["transcript"] = transcript
            if response is not None:
                self._snapshot["response"] = response
            if wake_word_enabled is not None:
                self._snapshot["wake_word_enabled"] = bool(wake_word_enabled)
            if model is not None:
                self._snapshot["model"] = str(model)
            if models is not None:
                self._snapshot["models"] = list(models)
            payload = dict(self._snapshot)

        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._broadcast(payload), self._loop)

    def _start_http_server(self) -> None:
        handler = partial(_QuietStaticHandler, directory=str(self._web_root))
        self._httpd = ThreadingHTTPServer(
            (self.config.websocket_host, self.config.http_port),
            handler,
        )
        self._http_thread = Thread(
            target=self._httpd.serve_forever,
            daemon=True,
            name="cuda-ui-http",
        )
        self._http_thread.start()

    def _start_ws_server(self) -> None:
        self._ws_thread = Thread(
            target=self._run_ws_loop,
            daemon=True,
            name="cuda-ui-websocket",
        )
        self._ws_thread.start()

    def _run_ws_loop(self) -> None:
        try:
            import websockets
        except ImportError:
            self._enabled = False
            return

        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        async def start_server() -> None:
            self._ws_server = await websockets.serve(
                self._handle_client,
                self.config.websocket_host,
                self.config.websocket_port,
                ping_interval=20,
                ping_timeout=20,
            )

        self._loop.run_until_complete(start_server())
        self._loop.run_forever()

        if self._ws_server is not None:
            self._ws_server.close()
            self._loop.run_until_complete(self._ws_server.wait_closed())
        self._loop.close()

    async def _handle_client(self, websocket: Any) -> None:
        self._clients.add(websocket)
        with self._snapshot_lock:
            initial = dict(self._snapshot)
        await websocket.send(json.dumps(initial))
        try:
            async for raw_message in websocket:
                if self._command_handler is None:
                    continue
                try:
                    payload = json.loads(raw_message)
                except json.JSONDecodeError:
                    await websocket.send(
                        json.dumps({"type": "error", "message": "Invalid JSON payload."})
                    )
                    continue
                if not isinstance(payload, dict):
                    await websocket.send(
                        json.dumps({"type": "error", "message": "Control payload must be an object."})
                    )
                    continue
                response = await asyncio.to_thread(self._command_handler, payload)
                if response is None:
                    continue
                await websocket.send(json.dumps({"type": "ack", "payload": response}))
        finally:
            self._clients.discard(websocket)

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        if not self._clients:
            return
        message = json.dumps(payload)
        stale: list[Any] = []
        for client in self._clients:
            try:
                await client.send(message)
            except Exception:  # noqa: BLE001
                stale.append(client)
        for client in stale:
            self._clients.discard(client)


