"""Command line: analyse a file, extract branch scores, calibrate fusion, manage tokens and the audit log.

    deepshield analyze clip.mp4          (readable summary; add --json for the full record)
    deepshield extract --real data/real --fake data/fake --out scores.csv
    deepshield calibrate scores.csv --out models/fusion.json
    deepshield token --sub alice --role client
    deepshield serve --port 8000
    deepshield audit-verify
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from deepshield.branches import BRANCHES
from deepshield.config import Settings

MEDIA_EXTS = {".mp4", ".mov", ".webm", ".avi", ".mkv", ".wav", ".flac"}


DECISION_TEXT = {
    "accept": ("ACCEPT", "looks genuine, sign-in allowed"),
    "step_up": ("STEP-UP", "uncertain, ask for an extra check (e.g. OTP or a live call)"),
    "block": ("BLOCK", "likely deepfake, sign-in stopped"),
}
BRANCH_TEXT = {"spatial": "Face (video)", "acoustic": "Voice (audio)", "sync": "Lip sync"}
REASON_TEXT = {
    "no_face": "no face found",
    "no_video": "no video track",
    "no_audio": "no audio track",
    "silence": "audio is silent",
    "model_unavailable": "model file missing",
    "too_little_tracked_speech_or_flat_audio": "too little speech with a visible mouth",
    "face_not_analysed": "the face was not checked, so the result is capped at step-up",
    "fusion_not_calibrated": "fusion weights are not calibrated",
}


def _branch_line(name: str, logit, reason) -> str:
    import math
    label = BRANCH_TEXT.get(name, name)
    if logit is None:
        return f"  {label:<14} skipped ({REASON_TEXT.get(reason, reason)})"
    p = 1.0 / (1.0 + math.exp(-max(min(logit, 50.0), -50.0)))
    verdict = "suspicious" if p >= 0.5 else "looks real"
    note = "  (weak signal, low weight)" if name == "sync" else ""
    return f"  {label:<14} {verdict:<11} fake score {p:6.1%}{note}"


def format_summary(d: dict, file: str, tau1: float, tau2: float) -> str:
    title, meaning = DECISION_TEXT.get(d["decision"], (d["decision"].upper(), ""))
    lines = [f"File:      {file} ({d.get('duration_s', 0):.1f} s)",
             f"Decision:  {title} - {meaning}",
             f"P(fake):   {d['p_fake']:.1%}  (accept below {tau1:.1%}, block from {tau2:.1%})",
             "Branches:"]
    for name, b in d["branches"].items():
        lines.append(_branch_line(name, b.get("logit"), b.get("reason")))
    for r in d.get("reasons", []):
        lines.append(f"Note:      {REASON_TEXT.get(r, r)}")
    lines.append(f"Time:      {d['timings_ms'].get('total', 0) / 1000:.2f} s on CPU")
    return "\n".join(lines)


def cmd_analyze(args) -> None:
    from deepshield.pipeline import Analyzer
    analyzer = Analyzer(Settings())
    result = analyzer.analyze(Path(args.file)).to_dict()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_summary(result, args.file, analyzer.fusion.tau1, analyzer.fusion.tau2))


def cmd_extract(args) -> None:
    """Run all branches over labelled folders and write one row of logits per clip."""
    from deepshield.pipeline import Analyzer
    analyzer = Analyzer(Settings())
    items = [(p, 0) for p in sorted(Path(args.real).rglob("*")) if p.suffix.lower() in MEDIA_EXTS]
    items += [(p, 1) for p in sorted(Path(args.fake).rglob("*")) if p.suffix.lower() in MEDIA_EXTS]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", *BRANCHES, "sync_confidence", "sync_offset_s", "total_ms"])
        for i, (p, y) in enumerate(items, 1):
            try:
                r = analyzer.analyze(p)
            except Exception as exc:  # keep going; a bad file should not stop the run
                print(f"skip {p}: {exc}", file=sys.stderr)
                continue
            sd = r.branches["sync"].details
            w.writerow([str(p), y, *[r.branches[b].logit for b in BRANCHES],
                        sd.get("confidence"), sd.get("offset_s"), r.timings_ms.get("total")])
            if i % 20 == 0:
                print(f"{i}/{len(items)}", file=sys.stderr)


def _float(v: str):
    return None if v in ("", "None", "nan") else float(v)


def cmd_calibrate(args) -> None:
    from deepshield.fusion import eer, fit_fusion, fit_logistic, roc_auc
    rows, labels, sync_feats = [], [], []
    with open(args.scores) as f:
        for r in csv.DictReader(f):
            rows.append({b: _float(r[b]) for b in BRANCHES})
            labels.append(int(r["label"]))
            sync_feats.append((_float(r.get("sync_confidence", "")), _float(r.get("sync_offset_s", ""))))

    sync_head = None
    idx = [i for i, (c, o) in enumerate(sync_feats) if c is not None and o is not None]
    if len(idx) >= 20:
        import numpy as np
        X = np.array([[sync_feats[i][0], abs(sync_feats[i][1])] for i in idx])
        w, tau = fit_logistic(X, np.array([labels[i] for i in idx]))
        sync_head = {"bias": -tau, "w_confidence": float(w[0]), "w_abs_offset_s": float(w[1])}
        for j, i in enumerate(idx):  # re-score the sync branch with the fitted head
            rows[i]["sync"] = float(sync_head["bias"] + X[j] @ w)

    model = fit_fusion(rows, labels, max_false_block=args.max_false_block,
                       max_false_accept=args.max_false_accept)
    model.sync_head = sync_head
    report = {}
    for b in BRANCHES:
        ii = [i for i, r in enumerate(rows) if r[b] is not None]
        if ii and len({labels[i] for i in ii}) == 2:
            s = [rows[i][b] for i in ii]
            y = [labels[i] for i in ii]
            report[b] = {"n": len(ii), "auc": round(roc_auc(s, y), 4), "eer": round(eer(s, y), 4)}
    full = "+".join(BRANCHES)
    if full in model.subsets:
        ii = [i for i, r in enumerate(rows) if all(r[b] is not None for b in BRANCHES)]
        s = [model.subsets[full].score(rows[i]) for i in ii]
        y = [labels[i] for i in ii]
        report["fusion"] = {"n": len(ii), "auc": round(roc_auc(s, y), 4), "eer": round(eer(s, y), 4)}
    model.meta = {"source": str(args.scores), "n": len(rows), "in_sample_metrics": report}
    out = Path(args.out)
    model.save(out)
    # register the new fusion file and its hash in the manifest
    from deepshield.models import file_sha256
    manifest_path = out.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest["fusion"] = {"file": out.name, "sha256": file_sha256(out), "version": f"fusion-{out.stem}"}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"tau1": model.tau1, "tau2": model.tau2, "metrics": report}, indent=2))


def cmd_token(args) -> None:
    from deepshield.security.auth import issue_token
    secret = Settings().jwt_secret
    if not secret:
        sys.exit("set DEEPSHIELD_JWT_SECRET first")
    print(issue_token(secret, args.sub, args.role, args.ttl))


def cmd_serve(args) -> None:
    import uvicorn
    uvicorn.run("deepshield.api.app:create_app", factory=True, host=args.host, port=args.port)


def cmd_audit_verify(args) -> None:
    from deepshield.security.audit import AuditLog, load_or_create_signing_key
    s = Settings()
    key = load_or_create_signing_key(s.keys_dir / "audit_ed25519.pem")
    ok, msg = AuditLog.verify(s.data_dir / "audit.jsonl", key.public_key())
    print(("OK: " if ok else "TAMPERED: ") + msg)
    sys.exit(0 if ok else 1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="deepshield")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="analyse one media file and print the result")
    p.add_argument("file")
    p.add_argument("--json", action="store_true", help="print the full JSON record instead of the summary")
    p.set_defaults(fn=cmd_analyze)

    p = sub.add_parser("extract", help="branch logits for labelled folders -> CSV")
    p.add_argument("--real", required=True)
    p.add_argument("--fake", required=True)
    p.add_argument("--out", default="scores.csv")
    p.set_defaults(fn=cmd_extract)

    p = sub.add_parser("calibrate", help="fit fusion weights and thresholds from a scores CSV")
    p.add_argument("scores")
    p.add_argument("--out", default=str(Settings().models_dir / "fusion.json"))
    p.add_argument("--max-false-block", type=float, default=0.01)
    p.add_argument("--max-false-accept", type=float, default=0.01)
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("token", help="issue a JWT for the demo")
    p.add_argument("--sub", required=True)
    p.add_argument("--role", choices=["client", "operator"], default="client")
    p.add_argument("--ttl", type=int, default=3600)
    p.set_defaults(fn=cmd_token)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default=os.environ.get("DEEPSHIELD_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("audit-verify", help="check the audit log hash chain and signatures")
    p.set_defaults(fn=cmd_audit_verify)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
