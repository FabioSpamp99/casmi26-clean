"""Assemble the historical Clean-v2 inference notebook using only the standard library."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import zlib

ROOT = Path(__file__).resolve().parent
STAGES = (
    ("environment",),
    ("fragnet",),
    ("retrieval", "scorers", "recombination", "rank"),
    ("network",),
    ("isomers",),
    ("finalize",),
)
LIMIT = 1_048_576


def sources():
    for group in STAGES:
        source = "\n\n".join((ROOT / "pipeline" / (name + ".py")).read_text(encoding="utf-8")
                         for name in group)
        compile(source, group[0], "exec")
        yield source


def wrap(index, source):
    """Preserve the shared namespace and the file-backed module used for Numba."""
    if index in (0, 5):
        return source
    encoded = base64.b64encode(zlib.compress(source.encode("utf-8"), 9)).decode("ascii")
    decode = f"_src = zlib.decompress(base64.b64decode('{encoded}')).decode('utf-8')\n"
    if index == 1:
        return ("import base64, pathlib, zlib\n"
                "_p = '/kaggle/working/_clean_fragnet.py'\n"
                + decode +
                "pathlib.Path(_p).write_text(_src, encoding='utf-8')\n"
                "exec(compile(_src, _p, 'exec'), globals())\n")
    return "import base64, zlib\n" + decode + "exec(compile(_src, '<clean_cell>', 'exec'), globals())\n"


def make_notebook():
    cells = []
    for i, body in enumerate(sources()):
        code = wrap(i, body)
        compile(code, f"cell-{i}", "exec")
        cells.append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[],
                          source=code.splitlines(keepends=True)))
    return dict(nbformat=4, nbformat_minor=4, cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })


def verify_original(path):
    """Compare with a trusted export, ignoring source comments and notebook metadata."""
    reference = json.loads(path.read_bytes())["cells"]
    hashes = json.loads((ROOT / "tests/source_hashes.json").read_bytes())
    for i, (cell, current, expected) in enumerate(zip(reference, sources(), hashes, strict=True)):
        original = "".join(cell["source"])
        if 1 <= i <= 4:
            original = zlib.decompress(base64.b64decode(
                re.search(r"b64decode\(['\"]([A-Za-z0-9+/=]+)['\"]\)", original)[1],
                validate=True)).decode("utf-8")
        if hashlib.sha256(original.encode()).hexdigest() != expected:
            raise ValueError(f"Original cell {i} does not match the recorded Kaggle export")
        if ast.dump(ast.parse(original)) != ast.dump(ast.parse(current)):
            raise ValueError(f"Executable code differs in cell {i}")


def build(directory, owner=None):
    template = ROOT / "kaggle/kernel-metadata.template.json"
    meta = json.loads(template.read_bytes())
    if owner:
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]*", owner):
            raise ValueError("Provide a Kaggle username without a slash")
        meta["id"] = owner + "/" + meta["id"].split("/", 1)[1]
    meta.update(is_private=True, enable_internet=False)
    payload = (json.dumps(make_notebook(), ensure_ascii=False, indent=1) + "\n").encode()
    if len(payload) >= LIMIT:
        raise ValueError(f"Notebook size {len(payload)} exceeds the competition limit")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "kernel-metadata.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())
    target = directory / meta["code_file"]
    target.write_bytes(payload)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", help="Kaggle username for the generated private metadata")
    parser.add_argument("--out", type=Path, default=ROOT / "build")
    parser.add_argument("--compare", type=Path, help="Local path to the original Clean-v2 notebook")
    args = parser.parse_args()
    if args.compare:
        verify_original(args.compare)
        print("All six code cells match the original Python syntax trees.")
    result = build(args.out, args.owner)
    print(f"Built {result} ({result.stat().st_size:,} bytes)")
    if not args.owner:
        print("Metadata contains a placeholder owner. Set --owner before using Kaggle.")
