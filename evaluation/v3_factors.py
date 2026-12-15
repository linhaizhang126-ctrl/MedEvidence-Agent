"""Paired one-turn submission probes on 20 development samples, outside the test set."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
import httpx
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage,ToolMessage
from langchain_openai import ChatOpenAI
from langsmith import tracing_context
from evidence.qwen import BASE_URL,configured_key
from evidence.screening import Decision,validate_decisions
from evidence.v3_screen import READ,SUBMIT,arguments,returned_calls,RULE
from evaluation.v2_transport import connect,DB,LedgerTransport,MODEL
from evaluation.v3_audit import OUT

VARIANTS=("reference","flat","both","free","1024","chinese")
NEST={"name":"submit_decisions","description":"Submit a single evidence-backed decision.",
    "parameters":{"type":"object","properties":{"rows":{"type":"array","items":Decision.model_json_schema()}},"required":["rows"]}}


def probe(row,variant,key):
    run="v3/factor/"+variant+"/"+row["id"]
    with connect() as db:
        if not db.execute("insert or ignore into v3_probes(run) values(?)",(run,)).rowcount:return
    output={"sample":row["id"],"variant":variant,"parsed":False,"validated":False,"recovered":False}
    try:
        with httpx.Client(transport=LedgerTransport(run),timeout=35,trust_env=False) as client,tracing_context(enabled=False):
            model=ChatOpenAI(model=MODEL,base_url=BASE_URL,api_key=key,http_client=client,max_retries=0,
                temperature=0,streaming=False,stream_usage=False,use_responses_api=False,extra_body={"enable_thinking":False,"max_tokens":1024 if variant=="1024" else 512})
            tools=[SUBMIT if variant=="flat" else NEST]
            if variant=="both":tools.insert(0,READ)
            kwargs={} if variant=="free" else {"tool_choice":"submit_decisions"}
            messages=[SystemMessage(content=RULE.replace("English","Chinese") if variant=="chinese" else RULE),
                HumanMessage(content=row["scope"]),AIMessage(content="",tool_calls=[dict(name="read_records",args={},id="read")]),
                ToolMessage(content=json.dumps([row["record"]]),tool_call_id="read")]
            response=model.bind_tools([{"type":"function","function":t} for t in tools],**kwargs).invoke(messages)
            calls=returned_calls(response)
            if len(calls)!=1 or calls[0]["function"]["name"]!="submit_decisions":raise ValueError("tool selection")
            raw=calls[0]["function"]["arguments"]
            value,repaired=arguments(raw)
            output["parsed"]=not repaired
            decisions=[Decision.model_validate(r) for r in ([value] if variant=="flat" else value["rows"])]
            validated=validate_decisions([row["record"]],decisions)
            output.update(validated=not repaired,recovered=True,decision=validated[0]["decision"])
    except Exception as exc:output["error"]=type(exc).__name__
    with connect() as db:db.execute("update v3_probes set output=? where run=?",(json.dumps(output),run))


def main():
    key=configured_key()
    rows=[r for r in json.loads(DB.with_name("records.json").read_text(encoding="utf8")) if r["split"]=="dev"][:20]
    with connect() as db:db.execute("create table if not exists v3_probes(run text primary key,output text)")
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in rows:
            list(pool.map(lambda v:probe(row,v,key),VARIANTS))
            with connect() as db:
                status=[r[0] for r in db.execute("select status from requests where run like 'v3/factor/%' order by id desc limit 4")]
                if any(s in (401,403,402) for s in status):raise RuntimeError("provider refused")
                if 429 in status:time.sleep(8)
    with connect() as db:
        data=[json.loads(r[0]) for r in db.execute("select output from v3_probes where output is not null")]
    (OUT/"factors.json").write_text(json.dumps(data,indent=2),encoding="utf8")


if __name__=="__main__":main()

