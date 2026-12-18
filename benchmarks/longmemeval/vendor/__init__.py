"""Load only the audited upstream prompt function, without its CLI imports."""

import ast
import hashlib
import json
from pathlib import Path


def verify():
    root = Path(__file__).parent
    provenance = json.loads((root / "provenance.json").read_text())
    for name, expected in provenance["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Vendored LongMemEval scorer checksum mismatch")
    return provenance


def prompt_builder():
    verify()
    source = (Path(__file__).parent / "evaluate_qa.py.reference").read_text()
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "get_anscheck_prompt"
    )
    namespace = {}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]), "official_longmemeval_prompt", "exec"
        ),
        namespace,
    )
    return namespace["get_anscheck_prompt"]
