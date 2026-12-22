"""All paid V2 trials share this one durable reservation ledger, including across restarts."""
import json
import sqlite3
import time
from pathlib import Path
import httpx
from evidence.qwen import BASE_URL

MODEL = "qwen-plus-2025-12-01"
DB = Path(__file__).resolve().parent / "private/v2/ledger.sqlite3"
CAP = 30_000_000_000  # nano-yuan


def connect():
    db = sqlite3.connect(DB, timeout=30)
    db.row_factory = sqlite3.Row
    return db


def initialize():
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS requests(id INTEGER PRIMARY KEY, run TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP,
        reserve INTEGER NOT NULL, estimate INTEGER, input INTEGER, output INTEGER, model TEXT, status INTEGER,
        seconds REAL, response TEXT, error TEXT);
        CREATE TABLE IF NOT EXISTS trials(run TEXT PRIMARY KEY, sample TEXT, mode TEXT, phase TEXT,
        prediction TEXT, result TEXT, error TEXT, seconds REAL);
        CREATE TABLE IF NOT EXISTS milestones(pct INTEGER PRIMARY KEY, amount INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP);
        """)


POOL=httpx.HTTPTransport(retries=0,limits=httpx.Limits(max_connections=20,max_keepalive_connections=12,keepalive_expiry=10))


class LedgerTransport(httpx.BaseTransport):
    def __init__(self,run,inner=None):
        self.run=run
        self.inner=inner if inner is not None else POOL

    def close(self):
        if self.inner is not POOL:
            self.inner.close()

    def handle_request(self,request):
        guard=getattr(self,"guard",None)
        if guard:guard(request)
        data=json.loads(request.content)
        limit=len(request.content)+4096
        out=data.get("max_tokens")
        if (request.method!="POST" or str(request.url)!=BASE_URL+"/chat/completions" or data["model"]!=MODEL
            or data.get("enable_thinking") is not False or data.get("stream") or data.get("n",1)!=1
            or type(out)!=int or not 1<=out<=1024 or limit>128000):
            raise ValueError("unexpected request contract")
        reserve=limit*800+out*2000
        with connect() as db:
            db.execute("BEGIN IMMEDIATE")
            used=db.execute("SELECT COALESCE(SUM(COALESCE(estimate,reserve)),0) FROM requests").fetchone()[0]
            if used+reserve>CAP: raise RuntimeError("V2 cumulative budget exhausted")
            if self.run.startswith("v3/"):
                v3_used=db.execute("SELECT COALESCE(SUM(COALESCE(estimate,reserve)),0) FROM requests WHERE run LIKE 'v3/%'").fetchone()[0]
                if v3_used+reserve>20_000_000_000: raise RuntimeError("V3 incremental budget exhausted")
            seq=db.execute("INSERT INTO requests(run,reserve,model) VALUES(?,?,?)",(self.run,reserve,MODEL)).lastrowid
            if self.run.startswith("v3/"):
                import hashlib
                db.execute("CREATE TABLE IF NOT EXISTS v3_bodies(id INTEGER PRIMARY KEY,body TEXT)")
                body = dict(data)
                body["messages"] = [{"role": m["role"], "fields": sorted(m), "length": len(json.dumps(m,ensure_ascii=False)),
                    "sha256": hashlib.sha256(json.dumps(m,ensure_ascii=False).encode()).hexdigest()} for m in data["messages"]]
                db.execute("INSERT INTO v3_bodies VALUES(?,?)",(seq,json.dumps(body,ensure_ascii=False)))
            for pct in (50,80):
                if used+reserve>=CAP*pct//100:
                    db.execute("INSERT OR IGNORE INTO milestones(pct,amount) VALUES(?,?)",(pct,used+reserve))
        start=time.monotonic()
        try:
            response=self.inner.handle_request(request)
            response.read()
            try: payload=response.json()
            except ValueError: payload={}
            usage=payload.get("usage") or {}
            i,o=usage.get("prompt_tokens"),usage.get("completion_tokens")
            estimate=i*800+o*2000 if type(i)==type(o)==int and min(i,o)>=0 else None
            # Store observable assistant messages, including invalid output, but no request headers.
            choices=payload.get("choices",[])
            with connect() as db:
                db.execute("UPDATE requests SET estimate=?,input=?,output=?,model=?,status=?,seconds=?,response=? WHERE id=?",
                    (estimate,i,o,payload.get("model",MODEL),response.status_code,time.monotonic()-start,
                     json.dumps(choices,ensure_ascii=False),seq))
            return response
        except Exception as err:
            with connect() as db:
                db.execute("UPDATE requests SET error=?,seconds=? WHERE id=?",(type(err).__name__,time.monotonic()-start,seq))
            raise
