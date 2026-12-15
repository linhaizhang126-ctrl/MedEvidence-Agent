"""Connectivity-aware scheduling for untouched jobs of a frozen experiment."""
from concurrent.futures import ThreadPoolExecutor
import json
import msvcrt
import socket
import ssl
import time
from evaluation.v3_run import DB, CACHE, OUT, attempt, configured_key, connect, fingerprint


def reachable():
    host="dashscope.aliyuncs.com"
    try:
        with socket.create_connection((host,443),timeout=5) as tcp:
            with ssl.create_default_context().wrap_socket(tcp,server_hostname=host):
                return True
    except OSError:return False


def main():
    freeze=json.loads((OUT/"freeze.json").read_text(encoding="utf8"))
    if freeze["files"]!=fingerprint():raise SystemExit("Frozen files differ")
    key=configured_key()
    with DB.with_name("v3-run.lock").open("a+b") as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        with connect() as c:
            for (run,) in c.execute("select run from v3_trials where status='running'").fetchall():
                if c.execute("select 1 from requests where run=?",(run,)).fetchone():
                    c.execute("insert or ignore into v3_review values(?,?)",(run,"interrupted"))
                    c.execute("update v3_trials set status='finished',error='interrupted',review=1 where run=?",(run,))
                else:c.execute("delete from v3_trials where run=?",(run,))
        rows=json.loads((CACHE/"records.json").read_text(encoding="utf8"))
        for phase,panel in (("test",rows),("repeat",rows[::10])):
            with connect() as db:done={r[0] for r in db.execute("select run from v3_trials")}
            jobs=[(r,m) for r in panel for m in ("A","B","C2",freeze["D"]) if f"v3/{phase}/{m}/{r['id']}" not in done]
            position=0
            workers=1
            streak=0
            with ThreadPoolExecutor(max_workers=6) as pool:
                while position<len(jobs):
                    if workers==1 and not reachable():
                        time.sleep(30)
                        continue
                    with connect() as db:
                        prior=db.execute("select max(id) from requests").fetchone()[0]
                        total,increment=db.execute("select sum(coalesce(estimate,reserve)),sum(case when run like 'v3/%' then coalesce(estimate,reserve) else 0 end) from requests").fetchone()
                        if total>=29_920_000_000 or increment>=19_920_000_000:raise SystemExit("Budget headroom exhausted")
                    block=jobs[position:position+workers]
                    list(pool.map(lambda pair:attempt(*pair,phase,key),block))
                    position+=len(block)
                    with connect() as db:
                        statuses=[r[0] for r in db.execute("select status from requests where id>? and run like 'v3/%'",(prior,))]
                    if any(s in (401,402,403) for s in statuses):raise SystemExit("Provider refused authorization")
                    if not statuses or all(s==200 for s in statuses):
                        streak=0;workers=min(6,workers+1)
                    else:
                        workers=1;streak+=1
                        if streak>=3:raise SystemExit("Repeated failed probes; inspect provider health")
                        time.sleep(25*streak)
                    if position%25<workers:print(phase,position,len(jobs),flush=True)


if __name__=="__main__":main()

