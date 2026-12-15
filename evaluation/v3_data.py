"""Freeze a topic-disjoint CLEF abstract-screening panel before running inference."""
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from urllib.error import HTTPError
from xml.etree import ElementTree as ET

from evidence.sources import _request, parse_articles
from evaluation.v2_data import BASE, PRIVATE, TOPICS, fetch
from evaluation.v3_audit import OUT

CACHE = PRIVATE.parent / "v3"
SEED = 20261209


def identifiers(xml):
    found = {}
    for article in ET.fromstring(xml).findall(".//PubmedArticle"):
        pmid = article.findtext(".//MedlineCitation/PMID")
        doi = {e.text.strip().lower() for e in article.findall(".//ArticleId[@IdType='doi']") if e.text}
        text = " ".join(article.itertext())
        trials = set(re.findall(r"\b(?:NCT\d{8}|ISRCTN\d{8})\b", text.upper()))
        found[pmid] = doi | trials
    return found


def main():
    CACHE.mkdir(exist_ok=True)
    old = json.loads((PRIVATE/"records.json").read_text(encoding="utf8"))
    seen = {r["pmid"] for r in old}
    seen.update(r["pmid"] for r in json.loads((OUT.parent/"samples.json").read_text(encoding="utf8")))
    normalize = lambda title: re.sub(r"\W+", "",title.casefold())
    titles = {normalize(r["record"]["title"]) for r in old}
    related = set()
    for file in PRIVATE.glob("*-*.xml"):
        for pmid, ids in identifiers(file.read_bytes()).items():
            if pmid in seen:
                related.update(ids)
    groups = defaultdict(dict)
    for line in (PRIVATE/"dev.qrels").read_text().splitlines():
        topic,_,pmid,score = line.split()
        groups[topic][pmid] = int(score)
    rng = random.Random(SEED)
    topics = [t for t in sorted(groups) if t not in TOPICS["dev"]+TOPICS["test"] and sum(groups[t].values())>=20]
    rng.shuffle(topics)
    result = []
    for topic in topics:
        if len(result)>=500: break
        try:
            protocol = fetch(CACHE/(topic+".xml"),BASE+"Task1/Training/DTA/protocols/"+topic)
        except HTTPError as err:
            if err.code == 404: continue
            raise
        scope = "\n".join(f"{e.tag}: {' '.join(''.join(e.itertext()).split())}" for e in ET.fromstring(protocol) if e.text)
        candidates = sorted(groups[topic].keys()-seen)
        rng.shuffle(candidates)
        natural = candidates[:32]
        sample = natural+[p for p in candidates[32:] if groups[topic][p]][:22]+candidates[32:]
        order = list(dict.fromkeys(sample))
        rows = []
        for offset in range(0,len(order),75):
            ids = order[offset:offset+75]
            f=CACHE/(topic+"-"+hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]+".xml")
            if not f.exists():
                time.sleep(.4)
                f.write_bytes(_request("efetch.fcgi",id=",".join(ids),retmode="xml"))
            xml=f.read_bytes()
            keys=identifiers(xml)
            articles={r["id"]:r for r in parse_articles(xml)}
            for pmid in ids:
                r=articles.get(pmid)
                if not r or not r["passages"] or normalize(r["title"]) in titles or keys[pmid]&related:continue
                rows.append(dict(id=topic+"-"+pmid,pmid=pmid,review=topic,scope=scope,record=r,
                    label="include" if groups[topic][pmid] else "exclude",stratum="natural" if pmid in natural else "enriched"))
                seen.add(pmid);titles.add(normalize(r["title"]));related.update(keys[pmid])
                if len(rows)==50:break
            if len(rows)==50:break
        result.extend(rows)
        print(topic,len(result),flush=True)
    for path,value in ((CACHE/"records.json",result),(OUT/"split.json",[{k:v for k,v in r.items() if k not in ("scope","record")} for r in result])):
        payload=json.dumps(value,ensure_ascii=False,indent=2).encode()
        if path.exists() and path.read_bytes()!=payload:raise RuntimeError("Frozen dataset differs")
        path.write_bytes(payload)


if __name__=="__main__":main()

