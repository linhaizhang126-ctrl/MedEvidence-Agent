"""Bounded PubMed retrieval and clearly labeled offline fixtures."""

import json
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree
from .execution_policy import ACTIVE, TOOL_DEADLINE, request_timeout
from .pubmed_gate import slot
from .telemetry import span

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
DEMO_QUERY = "(hypertension OR elevated blood pressure) AND (exercise OR training)"
DEMO_SCOPE = "纳入成人高血压人群的运动干预随机对照研究，且报告血压结局。"
MAX_RECORDS = 100


class PubMedError(RuntimeError):
    """Retrieval error with a message safe to show without the request URL."""


def _retry_delay(value):
    if not value:
        return 1
    value = value.strip()
    if value.isascii() and value.isdecimal():
        return max(1, float(value))
    try:
        retry_at = parsedate_to_datetime(value)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(1, (retry_at - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, OverflowError):
        return 1


def _request(endpoint, **params):
    url = BASE_URL + endpoint + "?" + urlencode({"db": "pubmed", "tool": "medical_evidence_agent", **params})
    attempts = 1 if ACTIVE.get() or TOOL_DEADLINE.get() is not None else 2
    for attempt in range(attempts):
        try:
            with span("pubmed.http"), slot(request_timeout("pubmed", 12)) as timeout:
                with urlopen(url, timeout=timeout) as response:
                    return response.read()
        except HTTPError as error:
            delay = _retry_delay(error.headers.get("Retry-After") if error.headers else None)
            code = error.code
            error.close()
            if code == 429 and ACTIVE.get():
                ACTIVE.get().defer_transport("pubmed", delay)
            if code not in {429, 500, 502, 503, 504} or attempt == attempts - 1 or delay > 5:
                raise PubMedError(f"PubMed 请求失败（HTTP {code}），请稍后重试。") from error
            time.sleep(delay)
        except (URLError, TimeoutError, IncompleteRead) as error:
            if attempt == attempts - 1:
                raise PubMedError("PubMed 网络超时或连接失败，请稍后重试。") from error
            time.sleep(1)


def _text(element):
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def parse_articles(xml):
    records = {}
    root = ElementTree.fromstring(xml)
    for entry in root:
        if entry.tag == "PubmedArticle":
            pmid = entry.findtext("./MedlineCitation/PMID", "").strip()
            article = entry.find("./MedlineCitation/Article")
        elif entry.tag == "PubmedBookArticle":
            pmid = entry.findtext("./BookDocument/PMID", "").strip()
            article = entry.find("./BookDocument")
        else:
            continue
        if not pmid.isascii() or not pmid.isdecimal():
            continue
        if article is None:
            continue
        passages = [
            {"label": item.get("Label", "摘要"), "text": _text(item)}
            for item in article.findall("./Abstract/AbstractText") if _text(item)
        ]
        records.setdefault(pmid, {
            "id": pmid,
            "title": _text(article.find("./ArticleTitle")) or f"PubMed {pmid}",
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "types": [_text(item) for item in (
                article.findall("./PublicationTypeList/PublicationType") + article.findall("./PublicationType")
            )],
            "authors": [(_text(a.find("CollectiveName")) or " ".join(filter(None, [a.findtext("ForeName"), a.findtext("LastName")]))) for a in article.findall("./AuthorList/Author")],
            "year": article.findtext("./Journal/JournalIssue/PubDate/Year") or article.findtext("./ArticleDate/Year") or "",
            "passages": passages,
        })
    return list(records.values())


def retrieve(mode, query, *, limit=6):
    if mode == "demo":
        return json.loads(Path(__file__).with_name("demo_records.json").read_text(encoding="utf-8"))
    if mode != "live" or type(limit) is not int or not 1 <= limit <= MAX_RECORDS:
        raise ValueError("无效的 PubMed 检索配置。")
    try:
        result = json.loads(_request("esearch.fcgi", term=query, retmax=limit, retmode="json"))
        ids = result["esearchresult"]["idlist"]
    except (ValueError, KeyError, TypeError) as error:
        raise PubMedError("PubMed 搜索响应格式异常。") from error
    if not isinstance(ids, list) or len(ids) > limit or any(
        not isinstance(pmid, str) or not pmid.isascii() or not pmid.isdecimal() for pmid in ids
    ):
        raise PubMedError("PubMed 搜索响应含无效记录编号。")
    ids = list(dict.fromkeys(ids))
    if not ids:
        return []
    time.sleep(0.35)
    try:
        records = []
        for start in range(0,len(ids),20):
            if start: time.sleep(0.35)
            records.extend(parse_articles(_request("efetch.fcgi", id=",".join(ids[start:start+20]), retmode="xml")))
    except ElementTree.ParseError as error:
        raise PubMedError("PubMed 摘要响应格式异常。") from error
    by_id = {record["id"]: record for record in records}
    if set(ids) != by_id.keys():
        raise PubMedError("PubMed 返回的记录不完整，请稍后重试。")
    return [by_id[pmid] for pmid in ids]
