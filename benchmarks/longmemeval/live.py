"""Read-only live inspection of a LongMemEval run, bound to localhost."""

from __future__ import annotations

import argparse
import json
import os
import threading
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from benchmarks.lifecycle.ledger import safe

from .analysis import analysis_body, answer_metrics, question_csv, summarize
from .audit import question_body, question_detail, records
from .report import _page, write_analysis


def load(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {} if default is None else default


class RunView:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.offsets, self.attempts = {}, {}
        self.lock = threading.RLock()

    def scan(self):
        """Index only complete new records; keep payloads on disk until requested."""
        with self.lock:
            for path in self.directory.glob("provider_attempts.*.jsonl"):
                with path.open("rb") as stream:
                    stream.seek(self.offsets.get(path, 0))
                    while True:
                        offset = stream.tell()
                        line = stream.readline()
                        if not line.endswith(b"\n"):
                            break
                        row = json.loads(line)
                        summary = {k: v for k, v in row.items() if k not in {"request", "response_text"}}
                        self.attempts[row["attempt_id"]] = (path, offset, summary)
                        self.offsets[path] = stream.tell()

    def attempt(self, identity):
        self.scan()
        with self.lock:
            path, offset, _ = self.attempts[identity]
            with path.open("rb") as stream:
                stream.seek(offset)
                return json.loads(stream.readline())

    def identities(self):
        manifest = load(self.directory / "run_manifest.json")
        launch = load(self.directory / "launch.json")
        return set(manifest.get("selected_ids", [])) | {q["id"] for q in launch.get("questions", [])}

    def metrics(self):
        root = self.directory
        catalog = load(root / "dataset/manifest.json").get("questions", load(root / "launch.json").get("questions", []))
        return summarize(records(root / "result_rows.jsonl"), records(root / "scores.jsonl"), catalog)

    def export_metrics(self, stop):
        """Refresh saved metric files when answer or judge ledgers change."""
        previous = None
        filenames = ("dataset/manifest.json", "result_rows.jsonl", "scores.jsonl")
        while not stop.is_set():
            try:
                signature = tuple((path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None
                                  for path in (self.directory / name for name in filenames))
                if signature != previous:
                    write_analysis(self.directory, self.metrics())
                    previous = signature
            except (OSError, ValueError) as error:
                print(f"Metric export deferred ({type(error).__name__})", flush=True)
            stop.wait(5)

    def calls(self, *, component=None, page=0):
        self.scan()
        with self.lock:
            values = [v[2] for v in self.attempts.values() if not component or v[2].get("component") == component]
        values.sort(key=lambda a: a.get("time_ns", 0), reverse=True)
        return {"total": len(values), "page": page, "calls": values[page * 50:(page + 1) * 50]}

    def status(self):
        self.scan()
        root = self.directory
        launch, manifest = load(root / "launch.json"), load(root / "run_manifest.json")
        progress, execution = load(root / "progress.json"), load(root / "execution_status.json")
        process = load(root / "controller_process.json")
        alive = False
        if process.get("pid") and process.get("status") == "RUNNING":
            try:
                os.kill(process["pid"], 0)
                alive = True
            except ProcessLookupError:
                pass
        dataset = load(root / "dataset/manifest.json")
        catalog = dataset.get("questions", launch.get("questions", []))
        launch_questions = {q["id"]: q.get("question") for q in launch.get("questions", [])}
        rows, scores = records(root / "result_rows.jsonl"), records(root / "scores.jsonl")
        natives = {r["conversation_id"]: r for r in rows if r["method"] == "native"}
        verdicts = {s["question_id"]: s for s in scores}
        failures = load(root / "block_failures.json", [])
        failed = {r["conversation"]: r for r in failures}
        accepted_counts = {
            q["id"]: sum(len(record["messages"]) for record in records(root / "provenance" / f'{q["id"]}.jsonl'))
            for q in catalog
        }
        questions = []
        for q in catalog:
            result, score = natives.get(q["id"]), verdicts.get(q["question_id"])
            status = result["status"] if result else "INGESTION_FAILED" if q["id"] in failed else "IN_PROGRESS" if progress.get("conversation") == q["id"] else "PENDING"
            questions.append({**{k: q.get(k) for k in ("id", "question_id", "group", "messages", "sessions")},
                "question": result.get("question") if result else q.get("question") or launch_questions.get(q["id"]),
                "status": status, "prediction": result.get("prediction") if result else None,
                "accepted_messages": accepted_counts[q["id"]],
                "judge": score.get("label") if score else None,
                "token_f1": answer_metrics(result).get("token_f1"),
                "store_tokens": (result.get("context_tokens") or {}).get("database_returned_tokens") if result else None,
                "final_context_tokens": result.get("final_answer_context_tokens") if result else None,
                "methods_done": sum(r["conversation_id"] == q["id"] for r in rows),
                "error": result.get("error") if result else failed.get(q["id"], {}).get("error")})
        with self.lock:
            attempts = [value[2] for value in self.attempts.values()]
        usage = {}
        for component in sorted({a["component"] for a in attempts}):
            subset = [a for a in attempts if a["component"] == component]
            finished = [a for a in subset if a.get("state") == "FINISHED"]
            usage[component] = {"attempts": len(subset), "in_flight": len(subset) - len(finished),
                "failed": sum(a.get("status") == "FAILED" for a in finished),
                "known_tokens": sum((a.get("provider_input_tokens") or 0) + (a.get("provider_output_tokens") or 0) for a in finished),
                "unknown_usage": sum(a.get("provider_input_tokens") is None or a.get("provider_output_tokens") is None for a in finished)}
        return {"now": datetime.now(timezone.utc).isoformat(), "run_directory": str(root),
            "controller_alive": alive, "controller": process, "execution": execution,
            "progress": progress, "readiness": load(root / "readiness.json"),
            "summary": load(root / "summary.json"), "preflight": load(root / "provider_preflight.json"),
            "provider_failure": load(root / "provider_access_failure.json"), "failures": failures,
            "questions": questions, "expected_questions": len(catalog),
            "accepted_messages": sum(accepted_counts.values()),
            "expected_messages": sum(q.get("messages") or 0 for q in catalog),
            "expected_evaluations": manifest.get("expected_evaluations", launch.get("expected_evaluations")),
            "executed": len(rows), "judged": len(scores),
            "observed_judged_accuracy": sum(bool(s.get("label")) for s in scores) / len(scores) if scores else None,
            "usage": usage, "models": manifest.get("model_configuration", launch.get("models")),
            "recent_calls": sorted(attempts, key=lambda a: a.get("time_ns", 0), reverse=True)[:24],
            "validation": load(root / "validation.json")}


def handler(view):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, value, content_type="application/json; charset=utf-8", status=200):
            payload = json.dumps(safe(value), ensure_ascii=False).encode() if content_type.startswith("application/json") else value.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            try:
                if path == "/":
                    return self.respond(Path(__file__).with_name("live.html").read_text(), "text/html; charset=utf-8")
                if path == "/api/status":
                    return self.respond(view.status())
                if path == "/api/metrics":
                    return self.respond(view.metrics())
                if path == "/metrics.csv":
                    return self.respond(question_csv(view.metrics()), "text/csv; charset=utf-8")
                if path == "/metrics.html":
                    body = '<nav><a href="/">Live run</a> · <a href="/metrics.csv">Question metrics CSV</a> · <a href="/api/metrics">Complete metrics JSON</a></nav>'
                    return self.respond(_page("LongMemEval metrics", body + analysis_body(view.metrics())), "text/html; charset=utf-8")
                if path == "/api/calls":
                    query = parse_qs(urlsplit(self.path).query)
                    page = max(0, int(query.get("page", ["0"])[0]))
                    return self.respond(view.calls(component=query.get("component", [None])[0], page=page))
                if path.startswith("/api/attempt/"):
                    return self.respond(view.attempt(path.removeprefix("/api/attempt/")))
                for prefix, is_json in (("/api/question/", True), ("/questions/", False)):
                    if path.startswith(prefix):
                        identity = path.removeprefix(prefix).removesuffix(".html").removesuffix(".json")
                        if identity not in view.identities():
                            raise KeyError(identity)
                        detail = question_detail(view.directory, identity)
                        if is_json or path.endswith(".json"):
                            return self.respond(detail)
                        return self.respond(_page(detail["source_history"]["question"], question_body(detail,
                            json_link=f"/api/question/{identity}")), "text/html; charset=utf-8")
                # Serve only named report artifacts. Runtime credentials, source
                # configuration and arbitrary paths are never served.
                allowed = {"summary.html", "summary.json", "question_report.html", "management.csv",
                    "management_compact.csv", "technical.csv", "model_calls.csv", "token_attempts.csv",
                    "retrieval_comparisons.json", "accounting.json", "progress.json"}
                name = path.removeprefix("/")
                if name in allowed:
                    target = view.directory / name
                    media = "text/html" if name.endswith(".html") else "application/json" if name.endswith(".json") else "text/csv"
                    content = target.read_text()
                    return self.respond(json.loads(content) if media == "application/json" else content, media + "; charset=utf-8")
                raise KeyError(path)
            except (KeyError, FileNotFoundError):
                self.respond({"error": "Not available yet"}, status=404)
            except (ValueError, OSError) as error:
                self.respond({"error": type(error).__name__}, status=500)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8771)
    parser.add_argument("--export-metrics", action="store_true", help="Save the live metrics as HTML, JSON and CSV")
    args = parser.parse_args()
    view = RunView(args.run_dir)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(view)) as server:
        stop = threading.Event()
        if args.export_metrics:
            threading.Thread(target=view.export_metrics, args=(stop,), daemon=True).start()
        print(f"LongMemEval live report: http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        finally:
            stop.set()


if __name__ == "__main__":
    main()
