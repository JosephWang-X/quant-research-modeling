"""校验 E021A 研究版本冻结清单：源码/文档/证据/测试日志的 SHA256 是否仍与冻结时一致。

用法：
    python scripts/verify_freeze.py \
        --manifest reports/30-e021a-freeze-manifest.json \
        --out-json reports/31-e021a-freeze-verification.json

判定：
- ``sources`` 与 ``evidence`` 中的 SHA256 必须完全一致；
- ``tests.log`` 的 SHA256 必须与冻结清单一致；
- 冻结清单引用的 ``hashes.json``（316 项证据文件清单）必须首先自校验，
  然后逐项校验其列出的文件；
- ``native_runs`` 中的原始回测 ZIP 与 session log 只做存在性与当前 SHA256 记录
  （冻结清单未记录这些文件的哈希，不能凭空宣称“未变”，只记录本次实测值）。

退出码：0 全部通过；1 存在缺失或不一致；2 清单不可读取。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_entries(root: Path, entries: dict[str, str]) -> list[dict]:
    results: list[dict] = []
    for rel, expected in sorted(entries.items()):
        path = root / rel
        if not path.is_file():
            results.append({"path": rel, "status": "missing", "expected": expected})
            continue
        actual = sha256_file(path)
        results.append(
            {
                "path": rel,
                "status": "ok" if actual == expected else "mismatch",
                "expected": expected,
                "actual": actual,
            }
        )
    return results


def summarize(name: str, results: list[dict]) -> dict:
    counts = {"checked": len(results), "ok": 0, "missing": 0, "mismatch": 0}
    for item in results:
        counts[item["status"]] += 1
    return {"name": name, **counts}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default="reports/30-e021a-freeze-manifest.json")
    parser.add_argument("--out-json", default="reports/31-e021a-freeze-verification.json")
    parser.add_argument("--root", default=None, help="仓库根目录，默认取脚本所在项目的上级目录")
    args = parser.parse_args()

    root = Path(args.root).resolve() if args.root else REPO_ROOT
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    if not manifest_path.is_file():
        print(f"manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    sections: list[dict] = []
    detail: dict[str, list[dict]] = {}

    for section in ("sources", "evidence"):
        entries = manifest.get(section) or {}
        results = check_entries(root, entries)
        detail[section] = results
        sections.append(summarize(section, results))

    tests = manifest.get("tests") or {}
    tests_log = tests.get("log")
    tests_result: dict = {"path": tests_log, "status": "missing"}
    if tests_log and (root / tests_log).is_file():
        expected = tests.get("sha256")
        actual = sha256_file(root / tests_log)
        tests_result.update(
            {"status": "ok" if actual == expected else "mismatch", "expected": expected, "actual": actual}
        )
    sections.append(summarize("tests.log", [tests_result]))

    evidence_dir = None
    for rel in (manifest.get("evidence") or {}):
        if rel.endswith("hashes.json"):
            evidence_dir = (root / rel).parent
            break
    evidence_hash_section: dict = {"name": "evidence_hashes", "checked": 0, "ok": 0, "missing": 0, "mismatch": 0}
    if evidence_dir is not None and (evidence_dir / "hashes.json").is_file():
        listed = json.loads((evidence_dir / "hashes.json").read_text(encoding="utf-8"))
        results = check_entries(root, listed)
        detail["evidence_hashes"] = results
        evidence_hash_section = summarize("evidence_hashes", results)
        recorded = manifest.get("evidence_files_verified")
        if isinstance(recorded, int) and recorded != evidence_hash_section["checked"]:
            evidence_hash_section["count_mismatch"] = {"recorded": recorded, "checked": len(results)}
    sections.append(evidence_hash_section)

    native_runs: dict[str, dict] = {}
    for name, run in (manifest.get("native_runs") or {}).items():
        record: dict = {}
        for kind in ("zip", "session_log"):
            raw = run.get(kind)
            if not raw:
                record[kind] = {"path": None, "exists": False}
                continue
            path = Path(raw)
            if path.is_file():
                record[kind] = {
                    "path": str(path),
                    "exists": True,
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            else:
                record[kind] = {"path": str(path), "exists": False}
        native_runs[name] = record
    native_missing = sum(
        1 for run in native_runs.values() for kind in ("zip", "session_log") if not run[kind]["exists"]
    )

    failed = any(
        item.get("missing", 0) or item.get("mismatch", 0) or item.get("count_mismatch") for item in sections
    )
    report = {
        "manifest": str(manifest_path),
        "manifest_id": manifest.get("id"),
        "manifest_date": manifest.get("date"),
        "repo_root": str(root),
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "sections": sections,
        "native_runs": native_runs,
        "native_runs_missing_files": native_missing,
        "ok": not failed,
    }

    out_path = Path(args.out_json)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    for item in sections:
        print(
            "{name}: checked={checked} ok={ok} missing={missing} mismatch={mismatch}".format(**item),
            end="",
        )
        if item.get("count_mismatch"):
            print(f" count_mismatch={item['count_mismatch']}", end="")
        print()
    print(f"native_runs: {len(native_runs)} runs, missing files={native_missing}")
    mismatch_detail = [
        f"{item['status']}: {item['path']}"
        for section in ("sources", "evidence", "evidence_hashes")
        for item in detail.get(section, [])
        if item["status"] != "ok"
    ]
    if tests_result["status"] != "ok":
        mismatch_detail.append(f"{tests_result['status']}: {tests_result.get('path')}")
    for line in mismatch_detail:
        print(f"  ! {line}")
    print("OK" if report["ok"] else "FAILED")
    print(f"report: {out_path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
