"""Restore public V3 sources using the frozen split without requiring a private V2 corpus."""
import hashlib
import json
from pathlib import Path
import time
from xml.etree import ElementTree as ET
from evidence.sources import _request,parse_articles
from evaluation.v2_data import BASE,fetch
from evaluation.v3_data import OUT,CACHE


def main():
    freeze=json.loads((OUT/"freeze.json").read_text(encoding="utf8"))
    expected=freeze["files"]["evaluation/private/v3/records.json"]
    target=CACHE/"records.json"
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise SystemExit("Existing corpus differs; preserved")
        print("Frozen corpus verified");return
    CACHE.mkdir(parents=True,exist_ok=True)
    panel=json.loads((OUT/"split.json").read_text(encoding="utf8"))
    source={}
    for review in sorted({x["review"] for x in panel}):
        protocol=ET.fromstring(fetch(CACHE/(review+".xml"),BASE+"Task1/Training/DTA/protocols/"+review))
        scope="\n".join(f"{e.tag}: {' '.join(''.join(e.itertext()).split())}" for e in protocol if e.text)
        ids=[x["pmid"] for x in panel if x["review"]==review]
        xml=_request("efetch.fcgi",id=",".join(ids),retmode="xml")
        for r in parse_articles(xml):source[review,r["id"]]=(r,scope)
        time.sleep(.5)
    result=[]
    for x in panel:
        r,scope=source[x["review"],x["pmid"]]
        result.append(dict(id=x["id"],pmid=x["pmid"],review=x["review"],scope=scope,record=r,label=x["label"],stratum=x["stratum"]))
    payload=json.dumps(result,ensure_ascii=False,indent=2).encode()
    actual=hashlib.sha256(payload).hexdigest()
    if actual!=expected:
        (CACHE/("reconstructed-"+actual[:12]+".json")).write_bytes(payload)
        raise SystemExit("Public source changed since freeze. Reconstruction kept separately.")
    with target.open("xb") as f:f.write(payload)
    print("Restored and verified",len(result),"records")


if __name__=="__main__":main()

