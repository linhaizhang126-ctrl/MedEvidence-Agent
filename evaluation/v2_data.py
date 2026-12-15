"""Build review-disjoint, PMID- and title-disjoint CLEF TAR abstract-stage samples."""
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

from evidence.sources import _request, parse_articles

ROOT=Path(__file__).resolve().parent
PRIVATE=ROOT/"private/v2"
BASE="https://raw.githubusercontent.com/CLEF-TAR/tar/dbc13d02bb3e2f8ebc90e62ff47f5eb591e5ca20/2019-TAR/"
PATHS={"dev":"Task2/Training/DTA/qrels/full.train.dta.abs.2019.qrels","test":"Task2/Testing/Intervention/qrels/full.test.intervention.abs.2019.qrels"}
TOPICS={"dev":["CD007427","CD008054","CD008081","CD008122","CD008587"],"test":["CD000996","CD001261","CD004414","CD006468","CD007867","CD009069"]}


def fetch(path,url):
    if not path.exists():
        path.write_bytes(urlopen(url,timeout=45).read())
    return path.read_bytes()


def prepare():
    PRIVATE.mkdir(parents=True,exist_ok=True)
    rng=random.Random(20261208)
    used_ids=set(x["pmid"] for x in json.loads((ROOT/"samples.json").read_text(encoding="utf8")))
    titles=set()
    chosen=[]
    for split,topics in TOPICS.items():
        groups=defaultdict(dict)
        for line in fetch(PRIVATE/(split+".qrels"),BASE+PATHS[split]).decode().splitlines():
            topic,_,pmid,score=line.split()
            if topic in topics: groups[topic][pmid]=int(score)
        for topic in topics:
            prefix="Task1/Training/DTA/protocols/" if split=="dev" else "Task1/Testing/Intervention/protocals/"
            protocol=ET.fromstring(fetch(PRIVATE/(topic+".xml"),BASE+prefix+topic+("" if split=="dev" else ".xml")))
            scope="\n".join(f"{el.tag}: {' '.join(''.join(el.itertext()).split())}" for el in protocol if el.text)
            candidates=sorted(set(groups[topic])-used_ids)
            rng.shuffle(candidates)
            n=20 if split=="dev" else 50
            natural=n//2
            positive=[i for i in candidates[natural:] if groups[topic][i]]
            ordered=candidates[:natural]+positive[:n//3]+candidates[natural:]
            order=list(dict.fromkeys(ordered))
            rows=[]
            for offset in range(0,len(order),n+10):
                ids=order[offset:offset+n+10]
                file=PRIVATE/(topic+"-"+hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]+".xml")
                if not file.exists():
                    time.sleep(.5)
                    file.write_bytes(_request("efetch.fcgi",id=",".join(ids),retmode="xml"))
                records={r["id"]:r for r in parse_articles(file.read_bytes())}
                for pmid in ids:
                    if pmid not in records:continue
                    r=records[pmid]
                    norm=re.sub(r"\W+","",r["title"].casefold())
                    if not r["passages"] or norm in titles or pmid in used_ids:continue
                    titles.add(norm);used_ids.add(pmid)
                    rows.append(dict(id=topic+"-"+pmid,split=split,review=topic,pmid=pmid,scope=scope,
                        record=r,label="include" if groups[topic][pmid] else "exclude",
                        stratum="natural_draw" if pmid in candidates[:natural] else "enriched"))
                    if len(rows)==n:break
                if len(rows)==n:break
            assert len(rows)==n,(topic,len(rows))
            chosen.extend(rows)
    rng.shuffle(chosen)
    assert len(chosen)==400
    repeat=set(r["id"] for r in rng.sample([r for r in chosen if r["split"]=="test"],50))
    for r in chosen:r["repeat"]=r["id"] in repeat
    (PRIVATE/"records.json").write_text(json.dumps(chosen,ensure_ascii=False),encoding="utf8")
    (ROOT/"v2-split.json").write_text(json.dumps([{k:v for k,v in r.items() if k not in {"scope","record"}} for r in chosen],indent=2),encoding="utf8")


if __name__=="__main__":prepare()
