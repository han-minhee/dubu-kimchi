#!/usr/bin/env python3
"""Loopback HTTPS adapter for the optional OpenRouter smoke profile."""

import argparse
import http.client
import json
import os
import tomllib
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


def openrouter(method, path, key, body=None):
    conn = http.client.HTTPSConnection("openrouter.ai", timeout=100)
    headers = {"Authorization": f"Bearer {key}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    try:
        conn.request(method, "/api/v1" + path, body, headers)
        return conn, conn.getresponse()
    except Exception:
        conn.close()
        raise


def serve(profile, key):
    endpoints = [profile["planner"], profile["executor"]]
    if "endpoint" in profile.get("swarm", {}):
        endpoints.append(profile["swarm"]["endpoint"])
    models = {endpoint["model"] for endpoint in endpoints}
    if any(not model.endswith(":free") for model in models):
        raise ValueError("All smoke-test models must use explicit :free IDs.")
    urls = {endpoint["base_url"] for endpoint in endpoints}
    if len(urls) != 1:
        raise ValueError("Use the same loopback URL for every smoke-test endpoint.")
    address = urlsplit(urls.pop())
    if address.scheme != "http" or address.hostname != "127.0.0.1" or not address.port:
        raise ValueError("Use an explicit http://127.0.0.1:<port> endpoint.")

    conn, response = openrouter("GET", "/models", key)
    with closing(conn):
        if response.status != 200:
            raise ValueError(f"OpenRouter catalog returned HTTP {response.status}.")
        catalog = json.load(response)["data"]
    free = [
        model for model in catalog
        if model["id"] in models and model["pricing"].get("prompt") == "0"
        and model["pricing"].get("completion") == "0"
    ]
    unavailable = models - {model["id"] for model in free}
    if unavailable:
        raise ValueError(f"No free catalog entry for {', '.join(sorted(unavailable))}.")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, status, body, media_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, b'{"status":"ok"}')
            elif self.path == "/v1/models":
                self.reply(200, json.dumps({"data": free}).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            try:
                if (self.headers.get("Host") != address.netloc
                        or self.headers.get("Origin") is not None
                        or self.headers.get_content_type() != "application/json"):
                    raise ValueError("Expected a local JSON request")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1024 * 1024:
                    raise ValueError("Unexpected payload size")
                body = self.rfile.read(size)
                payload = json.loads(body)
                if not isinstance(payload, dict) or payload.get("model") not in models:
                    raise ValueError("Model is outside the smoke profile")
                fields = {"model", "messages", "max_tokens", "temperature", "stream"}
                if payload.keys() - fields:
                    raise ValueError("Unexpected field in the smoke request")
            except (ValueError, TypeError):
                self.send_error(400, "Expected a chat request for a configured free model")
                return

            try:
                conn, upstream = openrouter("POST", "/chat/completions", key, body)
            except (OSError, http.client.HTTPException):
                self.send_error(502, "Could not reach OpenRouter")
                return
            with closing(conn):
                media_type = upstream.getheader("Content-Type", "application/json")
                if upstream.status != 200 or "text/event-stream" not in media_type:
                    try:
                        result = upstream.read()
                    except (OSError, http.client.HTTPException):
                        self.send_error(502, "Could not read the OpenRouter response")
                        return
                    self.reply(upstream.status, result, media_type)
                    return
                self.send_response(upstream.status)
                self.send_header("Content-Type", media_type)
                self.end_headers()
                try:
                    while line := upstream.readline():
                        self.wfile.write(line)
                        self.wfile.flush()
                except (OSError, http.client.HTTPException):
                    self.close_connection = True

    with ThreadingHTTPServer((address.hostname, address.port), Handler) as server:
        print(f"OpenRouter smoke adapter ready at 127.0.0.1:{address.port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="Kimchi smoke-test TOML profile")
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("Set OPENROUTER_API_KEY in the adapter's environment.")
    try:
        with args.profile.open("rb") as file:
            serve(tomllib.load(file), key)
    except (ValueError, KeyError, OSError, http.client.HTTPException) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
