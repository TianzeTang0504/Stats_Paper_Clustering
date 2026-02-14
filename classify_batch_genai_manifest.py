#!/usr/bin/env python3
# -*- coding: utf-8 -*-


# =============================================================================
# USAGE / COMMANDS
#
# 1) Normal run (submit + collect + merge)
#    - Create manifest on first run (chunk only used once)
#    python classify_batch_genai_manifest.py \
#        --input paper_14000_filter.xlsx \
#        --output paper_classified_results.xlsx \
#        --root batches \
#        --model models/gemini-2.5-flash \
#        --chunk 100
#
# 2) Submit only (do not poll / download results)
#    python classify_batch_genai_manifest.py \
#        --root batches \
#        --submit_only
#
# 3) Collect only (poll finished jobs and download results)
#    python classify_batch_genai_manifest.py \
#        --root batches \
#        --collect_only
#
# 4) Collect only (only download already load results)
#    python classify_batch_genai_manifest.py \
#        --collect_only
#
# 4) Throttled submission (avoid quota / 429)
#    python classify_batch_genai_manifest.py \
#        --root batches \
#        --submit_only \
#        --max_submit 5 \
#        --submit_sleep 30
#
# 5) Cancel ALL submitted batch jobs (safe to re-run)
#    - Scans batches/jobs/*.job.json and cancels every active job
#    python classify_batch_genai_manifest.py \
#        --root batches \
#        --cancel_all
#
# 6) Force re-chunking (DANGEROUS)
#    - Deletes manifest.json and rebuilds batches from scratch
#    - Existing jobs/results are NOT deleted automatically
#    python classify_batch_genai_manifest.py \
#        --root batches \
#        --reset_manifest \
#        --chunk 200
#
# Notes:
# - chunk is ONLY used when manifest.json does not exist.
# - Batch identity is stable (hash of paper_id list), independent of chunk later.
# - You can interrupt the script anytime; re-running is idempotent.
# - API key must be set via export GEMINI_API_KEY="".
# =============================================================================


import os, json, time, argparse, hashlib
from typing import Dict, List, Tuple, Optional

import pandas as pd
from google import genai
from google.genai import types

CATEGORIES = [
    "Algorithm and Optimization", "Bayesian Statistics", "Deep Learning",
    "Biostatistics", "Nonparametrics", "Regression", "Unsupervised Learning",
    "Bio/Medical Statistics", "Clinical Statistics", "Experimental Design",
    "Hypothesis Testing", "Statistical Inference", "Latent Variable Models",
    "Machine Learning", "Mathematical Statistics", "Time Series Analysis",
    "Survey Sampling"
]

SYSTEM_INSTR = (
    "You are an expert in Statistics and Data Science. "
    "Classify the abstract into exactly one category from the provided list. "
    "If none fit well, output 'other'. "
    'Return STRICT JSON only: {"id": <int>, "class": "<string>"}.'
)

DONE_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}

def ensure_dirs(root: str) -> Dict[str, str]:
    d = {
        "root": root,
        "requests": os.path.join(root, "requests"),
        "jobs": os.path.join(root, "jobs"),
        "results": os.path.join(root, "results"),
        "logs": os.path.join(root, "logs"),
        "merged": os.path.join(root, "merged"),
    }
    for p in d.values():
        os.makedirs(p, exist_ok=True)
    return d

def safe_write_text(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)

def safe_write_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def get_api_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Missing API key. Set GEMINI_API_KEY (recommended) or GOOGLE_API_KEY.")
    return api_key

def with_retries(fn, *, max_tries: int = 6, base_sleep: float = 2.0):
    for attempt in range(max_tries):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            transient = any(s in msg for s in ["429", "RESOURCE_EXHAUSTED", "503", "502", "504", "DEADLINE_EXCEEDED"])
            if (attempt == max_tries - 1) or (not transient):
                raise
            sleep = base_sleep * (2 ** attempt) + 0.1 * attempt
            print(f"[retry] transient error: {msg[:200]} ... sleeping {sleep:.1f}s")
            time.sleep(sleep)
    raise RuntimeError("unreachable")

def make_request_text(idx: int, abstract: str) -> str:
    abstract = (abstract or "").strip()
    return (
        f"Categories: {', '.join(CATEGORIES)}\n"
        f"Paper id: {idx}\n"
        f"Abstract:\n{abstract}"
    )

def make_batch_id(paper_ids: List[int]) -> str:
    """
    Stable batch id independent of chunk param, based on exact paper id list.
    """
    s = ",".join(map(str, paper_ids)).encode("utf-8")
    h = hashlib.sha1(s).hexdigest()[:10]
    return f"ids_{paper_ids[0]}_{paper_ids[-1]}_n{len(paper_ids)}_{h}"

def manifest_path(dirs: Dict[str, str]) -> str:
    return os.path.join(dirs["root"], "manifest.json")

def build_or_load_manifest(df_proc: pd.DataFrame, dirs: Dict[str, str], chunk: int, reset: bool) -> dict:
    mpath = manifest_path(dirs)

    if reset and os.path.exists(mpath):
        # Only remove manifest; keep jobs/results so you can still merge by id if you want.
        os.remove(mpath)

    if os.path.exists(mpath):
        return load_json(mpath)

    # Create new manifest (first run)
    ids = [int(i) for i in df_proc.index.tolist()]
    batches = []
    for start in range(0, len(ids), chunk):
        paper_ids = ids[start:start+chunk]
        bid = make_batch_id(paper_ids)
        batches.append({
            "batch_id": bid,
            "paper_ids": paper_ids,
            "created_from_chunk": chunk,
        })

    manifest = {
        "version": 1,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_size": len(ids),
        "batches": batches,
    }
    safe_write_json(mpath, manifest)
    return manifest

def paths_for_batch(dirs: Dict[str, str], batch_id: str) -> Dict[str, str]:
    return {
        "request": os.path.join(dirs["requests"], f"{batch_id}.jsonl"),
        "job": os.path.join(dirs["jobs"], f"{batch_id}.job.json"),
        "out": os.path.join(dirs["results"], f"{batch_id}.out.jsonl"),
        "err": os.path.join(dirs["logs"], f"{batch_id}.err.jsonl"),
    }

def write_request_jsonl_for_batch(df_proc: pd.DataFrame, paper_ids: List[int], request_path: str) -> None:
    # Do not overwrite if exists; manifest is the source of truth.
    if os.path.exists(request_path):
        return

    lines = []
    for pid in paper_ids:
        abstract = str(df_proc.loc[pid, "cleaned_abstract"])
        req = {
            "key": str(pid),
            "request": {
                "contents": [{
                    "role": "user",
                    "parts": [{"text": make_request_text(pid, abstract)}]
                }],
                "system_instruction": {"parts": [{"text": SYSTEM_INSTR}]},
                "generation_config": {
                    "response_mime_type": "application/json",
                    "temperature": 0.0
                }
            }
        }
        lines.append(json.dumps(req, ensure_ascii=False))

    safe_write_text(request_path, "\n".join(lines) + "\n")

def submit_batch(client: genai.Client, model: str, request_jsonl: str, display_name: str) -> Tuple[str, str]:
    uploaded = with_retries(lambda: client.files.upload(
        file=request_jsonl,
        config=types.UploadFileConfig(display_name=display_name, mime_type="jsonl"),
    ))
    job = with_retries(lambda: client.batches.create(
        model=model,
        src=uploaded.name,
        config={"display_name": display_name},
    ))
    return job.name, uploaded.name

def get_job_state(client: genai.Client, job_name: str):
    job = with_retries(lambda: client.batches.get(name=job_name))
    return job.state.name, job

def download_file_text(client: genai.Client, file_name: str) -> str:
    content = with_retries(lambda: client.files.download(file=file_name))
    if isinstance(content, (bytes, bytearray)):
        return content.decode("utf-8", errors="replace")
    return str(content)

def parse_output_jsonl(text: str) -> Tuple[Dict[int, str], List[dict]]:
    mapping: Dict[int, str] = {}
    errors: List[dict] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            errors.append({"key": None, "error": "invalid_json_line", "raw_line": line[:500]})
            continue

        key = obj.get("key")
        if obj.get("error"):
            errors.append({"key": key, "error": obj.get("error")})
            continue

        resp = obj.get("response")
        if not resp:
            errors.append({"key": key, "error": "missing_response"})
            continue

        try:
            parts = resp["candidates"][0]["content"]["parts"]
            joined = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
            data = json.loads(joined)
            pid = int(data["id"])
            cls = str(data["class"])
            mapping[pid] = cls
        except Exception as e:
            errors.append({"key": key, "error": f"parse_failed:{e}"})
    return mapping, errors

def submit_missing_jobs(client: genai.Client, model: str, dirs: Dict[str, str], manifest: dict,
                        max_submit: int, submit_sleep: int) -> None:
    submitted = 0
    for b in manifest["batches"]:
        bid = b["batch_id"]
        p = paths_for_batch(dirs, bid)

        # Ensure request exists
        write_request_jsonl_for_batch(df_proc_global, b["paper_ids"], p["request"])

        # Skip if already submitted
        if os.path.exists(p["job"]):
            continue

        print(f"[submit] {bid}")
        job_name, uploaded_name = submit_batch(client, model, p["request"], bid)
        safe_write_json(p["job"], {
            "batch_id": bid,
            "job_name": job_name,
            "uploaded_file": uploaded_name,
            "model": model,
            "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

        submitted += 1
        if submit_sleep > 0:
            time.sleep(submit_sleep)
        if max_submit > 0 and submitted >= max_submit:
            print(f"[info] reached max_submit={max_submit}, stop submitting in this run")
            break

def collect_completed(client: genai.Client, dirs: Dict[str, str], manifest: dict, poll_sleep: int) -> None:
    for b in manifest["batches"]:
        bid = b["batch_id"]
        p = paths_for_batch(dirs, bid)

        if not os.path.exists(p["job"]):
            continue
        if os.path.exists(p["out"]):
            continue

        job_meta = load_json(p["job"])
        state, job = get_job_state(client, job_meta["job_name"])
        print(f"[state] {bid}: {state}")

        if state not in DONE_STATES:
            continue

        if state != "JOB_STATE_SUCCEEDED":
            job_meta["terminal_state"] = state
            job_meta["last_checked_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            safe_write_json(p["job"], job_meta)
            continue

        dest = job.dest.file_name
        out_text = download_file_text(client, dest)
        safe_write_text(p["out"], out_text)

        _, errs = parse_output_jsonl(out_text)
        if errs:
            safe_write_text(p["err"], "\n".join(json.dumps(e, ensure_ascii=False) for e in errs) + "\n")

        job_meta["dest_file"] = dest
        job_meta["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        safe_write_json(p["job"], job_meta)

        if poll_sleep > 0:
            time.sleep(poll_sleep)

def merge_all(dirs: Dict[str, str], manifest: dict) -> Tuple[Dict[int, str], int]:
    mapping: Dict[int, str] = {}
    nerr = 0
    for b in manifest["batches"]:
        bid = b["batch_id"]
        p = paths_for_batch(dirs, bid)
        if not os.path.exists(p["out"]):
            continue
        text = open(p["out"], "r", encoding="utf-8").read()
        m, errs = parse_output_jsonl(text)
        mapping.update(m)
        nerr += len(errs)

    merged_csv = os.path.join(dirs["merged"], "merged_results.csv")
    pd.DataFrame([{"index": k, "class": v} for k, v in mapping.items()]).to_csv(merged_csv, index=False)
    return mapping, nerr

def cancel_all_jobs(client: genai.Client, dirs: Dict[str, str]) -> None:
    """
    Cancel all jobs recorded in dirs["jobs"]/*.job.json.
    Safe to run multiple times.
    """
    job_dir = dirs["jobs"]
    files = [os.path.join(job_dir, f) for f in os.listdir(job_dir) if f.endswith(".job.json")]
    files.sort()

    if not files:
        print(f"[cancel] no job files found under: {job_dir}")
        return

    cancelled = 0
    skipped = 0
    failed = 0

    for jf in files:
        meta = load_json(jf)
        job_name = meta.get("job_name")
        bid = meta.get("batch_id") or os.path.basename(jf).replace(".job.json", "")

        if not job_name:
            print(f"[cancel][skip] {bid}: missing job_name in {jf}")
            skipped += 1
            continue

        # Optional: skip if already known terminal cancelled
        if meta.get("terminal_state") == "JOB_STATE_CANCELLED":
            skipped += 1
            continue

        try:
            # Best-effort check current state; if already done, skip cancel.
            state, _ = get_job_state(client, job_name)
            if state in DONE_STATES:
                meta["terminal_state"] = state
                meta["last_checked_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                safe_write_json(jf, meta)
                print(f"[cancel][skip] {bid}: already {state}")
                skipped += 1
                continue

            with_retries(lambda: client.batches.cancel(name=job_name))
            meta["terminal_state"] = "JOB_STATE_CANCELLED"
            meta["cancelled_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            safe_write_json(jf, meta)
            print(f"[cancel] {bid}: ok")
            cancelled += 1

        except Exception as e:
            meta["cancel_error"] = str(e)[:500]
            meta["cancel_error_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            safe_write_json(jf, meta)
            print(f"[cancel][fail] {bid}: {str(e)[:200]}")
            failed += 1

    print(f"[cancel] done. cancelled={cancelled}, skipped={skipped}, failed={failed}")


# Global df_proc access inside helper (keeps code minimal)
df_proc_global: Optional[pd.DataFrame] = None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="paper_14000_filter.xlsx")
    ap.add_argument("--output", default="paper_classified_results.xlsx")
    ap.add_argument("--root", default="batches")
    ap.add_argument("--model", default="models/gemini-2.5-flash")
    ap.add_argument("--chunk", type=int, default=100, help="ONLY used when creating manifest the first time")
    ap.add_argument("--reset_manifest", action="store_true", help="force re-chunking; use with care")
    ap.add_argument("--submit_only", action="store_true")
    ap.add_argument("--collect_only", action="store_true")
    ap.add_argument("--cancel_all", action="store_true", help="cancel all submitted batch jobs found in jobs/*.job.json and exit")
    ap.add_argument("--max_submit", type=int, default=0, help="limit submissions per run (0=no limit)")
    ap.add_argument("--submit_sleep", type=int, default=20, help="seconds between submissions")
    ap.add_argument("--poll_sleep", type=int, default=0, help="seconds between downloads")
    args = ap.parse_args()

    dirs = ensure_dirs(args.root)

    api_key = get_api_key()
    client = genai.Client(api_key=api_key)

    if args.cancel_all:
        cancel_all_jobs(client, dirs)
        return

    df = pd.read_excel(args.input)
    if "cleaned_abstract" not in df.columns:
        raise ValueError(f"missing column 'cleaned_abstract', got: {df.columns.tolist()}")

    df_proc = df[df["cleaned_abstract"].notna()].copy()
    global df_proc_global
    df_proc_global = df_proc

    manifest = build_or_load_manifest(df_proc, dirs, args.chunk, args.reset_manifest)
    print(f"[info] abstracts={len(df_proc)}, batches={len(manifest['batches'])}, manifest={manifest_path(dirs)}")

    if not args.collect_only:
        submit_missing_jobs(client, args.model, dirs, manifest, args.max_submit, args.submit_sleep)
        print("[info] submit pass complete")

    if not args.submit_only:
        collect_completed(client, dirs, manifest, args.poll_sleep)
        print("[info] collect pass complete")

    mapping, nerr = merge_all(dirs, manifest)
    print(f"[info] merged rows={len(mapping)}, parse_errors={nerr}")

    df_out = df.copy()
    df_out["class"] = df_out.index.map(lambda i: mapping.get(int(i)) if pd.notna(i) else None)
    df_out.to_excel(args.output, index=False)
    print(f"[info] wrote: {args.output}")

if __name__ == "__main__":
    main()
