"""Local reference labels are independent of production screening decisions."""
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent


def samples_with_labels():
    samples = json.loads((ROOT / "samples.json").read_text(encoding="utf8"))
    database = ROOT / "private" / "labels.sqlite3"
    if database.exists():
        with sqlite3.connect(database) as db:
            db.execute("CREATE TABLE IF NOT EXISTS labels (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            labels = {key:json.loads(value) for key,value in db.execute("SELECT id,payload FROM labels")}
        for sample in samples:
            sample.update(labels.get(sample["id"], {}))
    return samples


def source_for(sample):
    import hashlib
    path = ROOT / "private" / "abstracts.json"
    if not path.exists():
        raise ValueError("请先冻结公开摘要：python -m evaluation.experiment --freeze")
    record = json.loads(path.read_text(encoding="utf8"))[sample["pmid"]]
    digest = hashlib.sha256(json.dumps(record["passages"],ensure_ascii=False).encode()).hexdigest()
    if digest != sample["source_hash"]:
        raise ValueError("摘要已变化，请先核对数据集版本。")
    return record


def confirm(sample, label, reason, indices):
    record = source_for(sample)
    if label not in {"include","exclude","uncertain"} or not reason.strip() or len(reason)>1000:
        raise ValueError("请选择结论并填写 1–1000 字的标注理由。")
    if any(i < 0 or i >= len(record["passages"]) for i in indices):
        raise ValueError("来源片段越界。")
    if record["passages"] and not indices:
        raise ValueError("请至少选择一个参考片段。")
    if not record["passages"] and label != "uncertain":
        raise ValueError("缺摘要样本应标注为证据不足。")
    fields=dict(reference_label=label,reason=reason.strip(),reference_evidence=sorted(set(indices)),
                human_confirmed=True,confirmed_at=datetime.now(timezone.utc).isoformat())
    with sqlite3.connect(ROOT / "private" / "labels.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS labels (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("INSERT OR REPLACE INTO labels VALUES (?,?)",(sample["id"],json.dumps(fields)))
