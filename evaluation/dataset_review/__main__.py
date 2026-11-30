"""Serve the local screenshot review desk from a source checkout."""
import argparse
import hashlib
import json
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .catalog import load_catalog


CHOICES = {
    "plausibility": {"likely", "unusual", "unsure"},
    "depth": {"countable", "partial", "ambiguous"},
    "use": {"product", "stress", "revisit"},
}
DEFAULT_ROOT = Path("D:/MinecraftDatasets/visible-block-training-v1")
DEFAULT_STATE = Path("C:/code/minecraft/unrenderer/runs/dataset-review")


class ReviewDesk:
    def __init__(self, root, state, items):
        self.root = root.resolve()
        self.items = {}
        self.paths = {}
        for item in items:
            public = item.copy()
            path = Path(public.pop("image_path"))
            key = public["id"]
            if key in self.items or not path.is_absolute() or not path.is_relative_to(self.root):
                raise ValueError(f"Unexpected catalog entry {key}")
            self.items[key] = public
            self.paths[key] = path
        if state.resolve().is_relative_to(self.root):
            raise ValueError("Choose a review state directory outside the dataset.")
        state.mkdir(parents=True, exist_ok=True)
        self.db = state / "review.sqlite3"
        self.dataset = self.root.name
        # Isolate different stores and frozen recipes even when they reuse frame IDs.
        recipe = self.root / "recipe" / "visible-block-recipes-v1.json"
        with recipe.open("rb") as stream:
            self.recipe_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        with (self.root / "plan.json").open("rb") as stream:
            self.plan_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        self.scope = f"{self.root}|{self.recipe_sha}|{self.plan_sha}"
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS reviews (scope TEXT, id TEXT, payload TEXT NOT NULL, PRIMARY KEY(scope,id))")

    def reviews(self):
        with closing(sqlite3.connect(self.db)) as conn:
            return {key: json.loads(value) for key, value in conn.execute(
                "SELECT id,payload FROM reviews WHERE scope=? ORDER BY id", (self.scope,)
            ) if key in self.items}

    def save(self, data):
        if not isinstance(data, dict) or not isinstance(data.get("id"), str) or data["id"] not in self.items:
            raise ValueError("Unknown screenshot.")
        review = {}
        for field, choices in CHOICES.items():
            value = data.get(field, "")
            if not isinstance(value, str) or (value and value not in choices):
                raise ValueError(f"Invalid {field} choice.")
            review[field] = value
        comment = data.get("comment", "")
        if not isinstance(comment, str) or len(comment) > 8000:
            raise ValueError("Comments may contain up to 8,000 characters.")
        review.update(comment=comment, updated_at=datetime.now(timezone.utc).isoformat())
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?)",
                         (self.scope, data["id"], json.dumps(review)))

    def export(self):
        for key, review in self.reviews().items():
            record = dict(schema_version=1, dataset=self.dataset, recipe_sha256=self.recipe_sha,
                          plan_sha256=self.plan_sha, frame=self.items[key], review=review,
                          complete=all(review[field] for field in CHOICES))
            yield json.dumps(record, ensure_ascii=False) + "\n"


class Handler(BaseHTTPRequestHandler):
    def allowed_host(self):
        return self.headers.get("Host") in {
            f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"
        }

    def reply(self, body, kind, status=200, download=False):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="unrenderer-reviews.jsonl"')
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, status=200):
        self.reply(json.dumps(data).encode(), "application/json", status)

    def do_GET(self):
        if not self.allowed_host():
            return self.send_error(403)
        desk = self.server.desk
        url = urlsplit(self.path)
        if url.path == "/":
            return self.reply(Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/catalog":
            return self.json(dict(dataset=desk.dataset, metadata=self.server.catalog_metadata, items=list(desk.items.values()), reviews=desk.reviews()))
        if url.path == "/api/export":
            return self.reply("".join(desk.export()).encode(), "application/x-ndjson", download=True)
        if url.path == "/image":
            path = desk.paths.get(parse_qs(url.query).get("id", [""])[0])
            if path is not None and path.resolve() == path and path.is_file():
                with path.open("rb") as stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(path.stat().st_size))
                    self.send_header("Cache-Control", "private, max-age=3600")
                    self.end_headers()
                    try:
                        shutil.copyfileobj(stream, self.wfile)
                    except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
                        pass
                return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if not self.allowed_host() or self.headers.get("Origin") not in {None, f"http://{self.headers.get('Host')}"}:
            return self.send_error(403)
        if self.path != "/api/review":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 100_000:
                raise ValueError("Invalid review size.")
            self.server.desk.save(json.loads(self.rfile.read(size)))
        except (ValueError, UnicodeError) as exc:
            return self.json({"error": str(exc)}, 400)
        self.json({"ok": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    root = args.root.resolve()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        items, metadata = load_catalog(root)
        server.desk = ReviewDesk(root, args.state_dir, items)
        server.catalog_metadata = metadata
        print(f"{len(server.desk.items):,} views at http://127.0.0.1:{server.server_port}/", flush=True)
        print(f"Progress database: {server.desk.db}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
