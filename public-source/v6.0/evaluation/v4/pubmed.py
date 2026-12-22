"""V4 PubMed retrieval with a reproducible search manifest."""

import argparse
import json
import time
from datetime import datetime, timezone
from xml.etree import ElementTree

from evidence.sources import PubMedError, _request as _legacy_request, parse_articles
from evidence.execution_policy import ACTIVE, TOOL_DEADLINE

SORTS = {"best-match": "relevance", "publication-date": "pub date"}


def _request(endpoint, **params):
    for attempt in range(2):
        try:
            return _legacy_request(endpoint, **params)
        except ConnectionResetError as error:
            if attempt or ACTIVE.get() or TOOL_DEADLINE.get() is not None:
                raise PubMedError("PubMed 连接被重置，请稍后重试。") from error
            time.sleep(1)


def search(query, *, limit=100, page_size=100, sort="best-match", fetch_abstracts=True):
    if not isinstance(query, str) or not query.strip() or sort not in SORTS or any(
        type(value) is not int or not 1 <= value <= cap
        for value, cap in ((limit, 10000), (page_size, 500))
    ):
        raise ValueError("Invalid PubMed search settings")
    started = datetime.now(timezone.utc).isoformat()
    ids = []
    seen = set()
    pages = []
    count = None
    translation = None
    while count is None or len(ids) < min(limit, count):
        offset = len(ids)
        size = min(page_size, limit - offset)
        if pages:
            time.sleep(0.35)
        payload = _request("esearch.fcgi", term=query, sort=SORTS[sort],
                           retstart=offset, retmax=size, retmode="json")
        try:
            result = json.loads(payload)["esearchresult"]
            total = int(result["count"])
            batch = result["idlist"]
            translated = result["querytranslation"]
            returned_offset = int(result["retstart"])
            if (total < 0 or returned_offset != offset or not isinstance(translated, str)
                or not isinstance(batch, list) or len(batch) != min(size, max(0, total - offset))
                or any(not isinstance(p, str) or not p.isascii() or not p.isdecimal() for p in batch)):
                raise ValueError("Invalid page")
        except (ValueError, KeyError, TypeError) as error:
            raise PubMedError("PubMed 搜索分页响应格式异常。") from error
        if ((count is not None and (total != count or translated != translation))
            or len(set(batch)) != len(batch) or seen.intersection(batch)):
            raise PubMedError("PubMed 分页结果发生变化或存在重复 PMID，请重试。")
        count, translation = total, translated
        seen.update(batch)
        ids.extend(batch)
        pages.append({"retstart": offset, "retmax": size, "returned": len(batch)})

    articles = {}
    if fetch_abstracts:
        for start in range(0, len(ids), 100):
            batch = ids[start:start + 100]
            time.sleep(0.35)
            try:
                parsed = parse_articles(_request("efetch.fcgi", id=",".join(batch), retmode="xml"))
            except ElementTree.ParseError as error:
                raise PubMedError("PubMed 摘要响应格式异常。") from error
            by_id = {article["id"]: article for article in parsed}
            if set(by_id) != set(batch):
                raise PubMedError("PubMed 返回的记录不完整，请稍后重试。")
            articles.update(by_id)
    return {
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "query": query, "query_translation": translation, "total_count": count,
        "limit": limit, "page_size": page_size, "sort": sort, "ncbi_sort": SORTS[sort],
        "truncated": len(ids) < count, "pages": pages, "fetched_metadata": fetch_abstracts,
        "records": [
            {"pmid": pmid, "position": position, "article": articles.get(pmid)}
            for position, pmid in enumerate(ids, 1)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--sort", choices=SORTS, default="best-match")
    parser.add_argument("--ids-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(search(args.query, limit=args.limit, page_size=args.page_size,
                            sort=args.sort, fetch_abstracts=not args.ids_only),
                     ensure_ascii=True, indent=2))
