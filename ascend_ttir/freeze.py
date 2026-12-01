"""Cross-check the H100 performance matrix against both report representations."""

import ast
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def digest(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def freeze(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_text() == content, f"Frozen file changed: {path}"
    else:
        path.write_text(content)


if __name__ == "__main__":
    table = ROOT / "complex_suite/operator_details.csv"
    with table.open() as f:
        rows = list(csv.DictReader(f))
    operators = {}
    for path in sorted(ROOT.glob("*/tmp/manifests/report_details.json")):
        op = path.relative_to(ROOT).parts[0]
        shapes = [r["shape"] for r in json.loads(path.read_text())["rows"]]
        cross = [
            list(ast.literal_eval(r["shape"]))
            for r in rows
            if r["operator"].replace("/", "_") == op
        ]
        assert shapes == cross and len(set(map(tuple, shapes))) == len(shapes)
        source = (ROOT / op / "original_triton.py").read_text()
        record = dict(
            shapes=shapes,
            report_details_sha256=digest(path.read_bytes()),
            source_sha256=digest(source),
        )
        if op in ("moe_routing", "norm_quant"):
            old, new = (
                (
                    "from triton.language.extra.cuda import libdevice",
                    "from triton.language.extra.cann import libdevice",
                )
                if op == "moe_routing"
                else (
                    "tl.extra.cuda.libdevice.nearbyint(q)",
                    "tl.extra.cann.libdevice.rint(q)",
                )
            )
            assert source.count(old) == 1
            adapted = source.replace(old, new)
            freeze(HERE / "source" / (op + ".py"), adapted)
            record.update(ascend_source_sha256=digest(adapted))
        operators[op] = record
    assert (
        len(operators) == 13
        and sum(len(v["shapes"]) for v in operators.values()) == len(rows) == 379
    )
    freeze(
        HERE / "matrix.json",
        json.dumps(
            dict(csv_sha256=digest(table.read_bytes()), operators=operators), indent=2
        )
        + "\n",
    )
