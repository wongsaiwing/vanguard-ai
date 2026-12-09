"""Local zero-dependency HTTP AI Inference Server for https://fanguard-d.pages.dev/ browser userscript HUD.

FanGuard's CSP explicitly permits `connect-src http://127.0.0.1:*` and `http://localhost:*`, so your normal
Chrome/Edge/Firefox browser on https://fanguard-d.pages.dev/ can query this local server in real time!
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

from vanguard_ai.agents.base import Agent

from .card_map import load_impauldio_fanguard_deck_json
from .playwright_bot import load_agent_from_args
from .state_bridge import FanGuardBridge, FanGuardSnapshot


def make_handler_class(bridge: FanGuardBridge):
    class FanGuardAIHandler(BaseHTTPRequestHandler):
        def _send_cors_headers(self) -> None:
            origin = self.headers.get("Origin", "*")
            self.send_header("Access-Control-Allow-Origin", origin if origin else "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Private-Network", "true")

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    {
                        "status": "ok",
                        "agent": bridge.agent.name,
                        "deck": bridge.deck_name,
                    }
                )
            elif self.path == "/deck":
                self._send_json(load_impauldio_fanguard_deck_json())
            else:
                self._send_json({"error": "Not found. Use GET /health, GET /deck, POST /decide, POST /reset"}, 404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, 400)
                return

            if self.path == "/reset":
                bridge.reset_match()
                self._send_json({"status": "reset"})
                return

            if self.path == "/decide":
                try:
                    snap = FanGuardSnapshot.from_dict(data)
                    dec = bridge.decide(snap)
                    if dec.command not in ("wait",):
                        print(
                            f"[AI T{snap.turn_number} P{snap.my_seat + 1} {snap.phase_name.upper()} "
                            f"G={snap.my_player.automod_gauge_count}] {dec.command} -> {dec.description}",
                            flush=True,
                        )
                    self._send_json(dec.to_dict())
                except Exception as exc:
                    print(f"[AI ERROR] {exc}", flush=True)
                    self._send_json({"error": str(exc), "command": "wait"}, 500)
                return

            self._send_json({"error": "Unknown POST endpoint"}, 404)

        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep console clean during live gameplay

    return FanGuardAIHandler


def create_server(
    agent: Agent,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> Tuple[ThreadingHTTPServer, FanGuardBridge]:
    bridge = FanGuardBridge(agent=agent, deck_name="impauldio")
    handler_cls = make_handler_class(bridge)
    server = ThreadingHTTPServer((host, port), handler_cls)
    return server, bridge


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run local Impauldio AI inference server for https://fanguard-d.pages.dev/ browser HUD."
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained best_model.pt")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mcts-sims", type=int, default=0, help="ISMCTS sims per determinization (0 = instant policy)")
    parser.add_argument("--mcts-dets", type=int, default=4, help="ISMCTS determinizations")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    agent = load_agent_from_args(args.checkpoint, mcts_sims=args.mcts_sims, mcts_dets=args.mcts_dets, device=args.device)
    server, _ = create_server(agent, host=args.host, port=args.port)
    print(f"[FanGuard-AI Server] 監聽中：http://{args.host}:{args.port} (Agent: {agent.name})")
    print("[FanGuard-AI Server] 請在瀏覽器打開 https://fanguard-d.pages.dev/ 並啟用 fanguard_ai_hud.user.js！")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[FanGuard-AI Server] 已停止。")
        server.server_close()


if __name__ == "__main__":
    main()
