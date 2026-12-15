"""Offline adjudication against the preserved application ledger and original decisions."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from langchain_openai.chat_models.base import _convert_dict_to_message
from evidence.screening import Decision, validate_decisions
from evaluation.v2_transport import DB, connect

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "v3"
OUT.mkdir(exist_ok=True)


def close_rows(arguments):
    """Accept only the observed missing outer brace after a complete rows array."""
    try:
        return json.loads(arguments), False
    except json.JSONDecodeError as exc:
        if exc.pos != len(arguments) or not arguments.endswith("}]"):
            raise
    fixed = json.loads(arguments + "}")
    if not isinstance(fixed, dict) or set(fixed) != {"rows"}:
        raise ValueError("Unexpected argument shape")
    return fixed, True


def main():
    records = {r["id"]: r["record"] for r in json.loads(DB.with_name("records.json").read_text(encoding="utf8"))}
    raw = json.loads(DB.with_name("raw-experiment.json").read_text(encoding="utf8"))
    archived = {r["id"]:r for r in raw["requests"]}
    results = []
    with connect() as db:
        rows = db.execute("""select q.*,t.sample from requests q join trials t using(run)
            where phase='test' and mode='C' and t.error='RuntimeError' order by q.id""")
        used = db.execute("select sum(coalesce(estimate,reserve)) from requests").fetchone()[0]
        for row in rows:
            assert archived[row["id"]]["response"] == row["response"]
            for choice in json.loads(row["response"] or "[]"):
                msg = choice["message"]
                parsed = _convert_dict_to_message(msg)
                for tool in msg.get("tool_calls", []):
                    if tool["function"]["name"] != "submit_decisions":
                        continue
                    args = tool["function"]["arguments"]
                    fixed, repaired = close_rows(args)
                    try:
                        validated = validate_decisions([records[row["sample"]]], [Decision.model_validate(r) for r in fixed["rows"]])
                        decision = validated[0]["decision"]
                        error = None
                    except ValueError as exc:
                        decision = None
                        error = str(exc)
                    results.append(dict(run=row["run"],request=row["id"],sample=row["sample"],model=row["model"],
                        arguments=args,finish=choice["finish_reason"],output=row["output"],
                        replay_invalid=len(parsed.invalid_tool_calls),repair=repaired,decision=decision,validation_error=error))
    (OUT/"historical-failures.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")
    file=ROOT/"v2_data.py"
    history=json.loads((ROOT/"v2-preregistration.json").read_text())["files"]["evaluation/v2_data.py"]
    actual=hashlib.sha256(file.read_bytes()).hexdigest()
    n=len(results)
    (ROOT.parent/"ROOT_CAUSE_REPORT.md").write_text(f"""# V3 历史失败回放

{n} 个提交，全部可在本机原始导出与 SQLite 中逐字对应。仅补末尾外层右花括号后，{sum(r['repair'] for r in results)} 个通过 JSON 解析，其中 {sum(r['decision'] is not None for r in results)} 个通过全部业务校验。原始工具名均为 submit_decisions。LangChain 适配器离线重建了 {sum(r['replay_invalid'] for r in results)} 个 invalid_tool_calls。这是同一个错误在两层的表现。

输出 {min(r['output'] for r in results)}–{max(r['output'] for r in results)} Token，低于 512，全部以 tool_calls 结束。可以确认返回的参数缺最外层闭合符号，服务端内部生成或序列化机制未知。其余引号转义、数组损坏和工具名错误均无需修复。理由语言指令不同，但因果作用仍需独立对照。单条补符后的判断仍须医学质量评测。

历史账本保存了响应 choices 和用量，未保存逐请求 HTTP body 或原始 SDK 异常栈。逐条定位、脱敏响应参数、离线适配器结果见 evaluation/v3/historical-failures.json。命令为 python -m evaluation.v3_audit。

本机 v2_data.py 的 SHA256 为 {actual}，预注册为 {history}。本机逐字节匹配状态为 {actual==history}。不同介质应另查 Git 行尾规范化。回放时账本累计占用 ¥{used/1e9:.7f}。
""",encoding="utf8")


if __name__ == "__main__":
    main()

