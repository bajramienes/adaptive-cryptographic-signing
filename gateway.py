"""Verify an Ed25519 signature before acknowledging a telemetry batch."""
import base64
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

KEY_ROOT = Path(os.environ.get("KEY_ROOT", "keys"))
MAX_REQUEST = 256_000


class Gateway(BaseHTTPRequestHandler):
    trials = {}

    def reply(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"ready": True})
        else:
            self.reply(404, {"error": "Unknown route"})

    def do_POST(self):
        if self.path != "/verify":
            self.reply(404, {"error": "Unknown route"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST:
                raise ValueError("Invalid request size")
            packet = json.loads(self.rfile.read(length))
            body = base64.b64decode(packet["body"], validate=True)
            signature = base64.b64decode(packet["sig"], validate=True)
            batch = json.loads(body)
            trial = batch["trial"]
            if not re.fullmatch(r"[0-9a-f]{32}", trial):
                raise ValueError("Invalid trial identifier")
            key, last = self.trials.get(trial, (None, -1))
            if key is None:
                key = Ed25519PublicKey.from_public_bytes(
                    (KEY_ROOT / f"{trial}.pub").read_bytes()
                )
            begin = time.thread_time_ns()
            key.verify(signature, body)
            verify_ns = time.thread_time_ns() - begin
            messages = batch["messages"]
            expected = list(range(last + 1, last + 1 + len(messages)))
            if not messages or [m["seq"] for m in messages] != expected:
                raise ValueError("Duplicate or nonconsecutive sequence")
            self.trials[trial] = (key, expected[-1])
            self.reply(200, {"verified": len(messages), "verify_ns": verify_ns})
        except InvalidSignature:
            self.reply(400, {"error": "Invalid signature"})
        except (ValueError, KeyError, TypeError, OSError):
            self.reply(400, {"error": "Invalid batch"})

    def log_message(self, _format, *_args):
        pass


if __name__ == "__main__":
    from http.server import HTTPServer
    # One signer submits sequential batches. A single handler serializes replay state.
    HTTPServer(("0.0.0.0", 8080), Gateway).serve_forever()
