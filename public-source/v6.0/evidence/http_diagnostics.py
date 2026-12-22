"""Bounded, allowlisted HTTP response summaries shared by both model clients."""

import codecs
import json
import re
from html.parser import HTMLParser

BODY_LIMIT = 8192
REQUEST_ID_HEADERS = ("x-request-id", "request-id", "x-ds-request-id")
HEADER_PATTERNS = {
    "content-type": r"[a-z0-9!#$&^_.+-]{1,36}/[a-z0-9!#$&^_.+-]{1,54}",
    "content-length": r"[0-9]{1,14}",
    "server": r"[A-Za-z0-9][A-Za-z0-9 ._()/+-]{0,95}",
    "via": r"[A-Za-z0-9][A-Za-z0-9 ._(),:/+-]{0,119}",
    "cf-ray": r"[A-Za-z0-9-]{1,64}",
    "x-envoy-upstream-service-time": r"[0-9]{1,10}",
    **dict.fromkeys(REQUEST_ID_HEADERS, r"[A-Za-z0-9_.:-]{1,128}"),
}
SENSITIVE_HEADER = re.compile(r"\b(?:sk[-_]|bearer\b|authorization\b|set-cookie\b|api[-_ ]?key\b|password\b|token=)|://", re.I)
ERROR_TAGS = {
    "invalid_request_error", "invalid_request", "invalid_parameter", "invalid_api_key",
    "authentication_error", "rate_limit_exceeded", "insufficient_quota", "insufficient_balance",
    "context_length_exceeded", "model_not_found", "server_error", "invalid_request_body",
}
PATH_SEGMENT = (
    r"(?:messages|tools|tool_choice|parallel_tool_calls|thinking|max_tokens|max_completion_tokens|reasoning_effort|"
    r"reasoning_content|content|role|function|parameters|properties|additionalProperties|required|name|type|"
    r"items|rows|record_id|decision|reason|passage_indices|enum|anyOf|minLength|maxLength|minItems|maxItems|"
    r"strict|response_format|stream_options|temperature|model|stream|text|n|tool_call_id)"
)
PATH_PATTERN = re.compile(
    rf"(?<![\w-]){PATH_SEGMENT}(?:\[\d{{1,4}}\]|\.(?:{PATH_SEGMENT}|\d{{1,4}}))*(?![\w-])"
)
REASON_PATTERN = re.compile(
    r"invalid type(?:\s*:\s*(?:a |an )?(?:map|object|sequence|array|string|integer|boolean|null|number))?"
    r"|expected\s+(?:a |an )?(?:map|object|sequence|array|string|integer|boolean|null|number)"
    r"|unknown field|missing field|required field|not supported|unsupported media type|unsupported|invalid format|"
    r"failed to deserialize|invalid value|invalid schema|expected one of|must be|required|"
    r"at line [0-9]{1,6} column [0-9]{1,6}|out of range|cannot be empty|"
    r"(?:400\s+)?bad request|request blocked|request rejected|invalid host|"
    r"bad gateway|gateway timeout|service unavailable|access denied|payment required|too many requests|"
    r"internal server error|error\s+(?:10[0-9]{2}|50[0-9]|52[0-9])\b",
    re.I,
)
GATEWAYS = {
    "cloudflare", "cloudfront", "nginx", "envoy", "openresty", "bad_gateway",
    "gateway_timeout", "proxy_error", "web_application_firewall",
}
CLASSIFICATIONS = {
    "provider_json_error", "provider_plain_text_error", "provider_html_error",
    "empty_error_response", "unknown_error_response", "transport_error",
}
ENVELOPES = {
    "error_object", "other_json_object", "json_string", "plain_text", "html",
    "empty", "unclassified", "unreadable", "unavailable",
}
HINTS = {
    "thinking_or_reasoning", "tool_definition", "output_limit", "message_format",
    "invalid_request_unspecified", "authentication", "billing_or_quota", "rate_limit",
    "provider_error", "unknown",
}
TRANSPORT_KINDS = {"dns_error", "connect_timeout", "connect_error", "response_read_error",
                   "remote_protocol_error", "read_timeout", "unknown"}


def _headers(values, secret=None):
    output = {}
    for name, pattern in HEADER_PATTERNS.items():
        value = values.get(name)
        if not isinstance(value, str):
            continue
        if name == "content-type":
            value = value.partition(";")[0].strip().lower()
        if re.fullmatch(pattern, value) and not SENSITIVE_HEADER.search(value) and (not secret or secret not in value):
            output[name] = value
    return output


def _distinct(matches):
    return list(dict.fromkeys(" ".join(match.group().split()) for match in matches))


def safe_error(data, secret=None):
    error = data.get("error")
    if not isinstance(error, dict):
        return {}
    message = error.get("message")
    message = message[:BODY_LIMIT] if isinstance(message, str) else ""
    if secret:
        message = message.replace(secret, " ")
    message = re.split(r"\b(?:body|payload|request)\s*[:=]\s*[\[{]", message, maxsplit=1, flags=re.I)[0]
    message = re.sub(r"(?im)^.*(?:authorization|bearer\s|api[-_ ]?key).*$", " ", message)
    message = re.sub(r"\bsk-[A-Za-z0-9_-]+", " ", message)
    paths = [value for value in _distinct(PATH_PATTERN.finditer(message)) if len(value) <= 160][:12]
    reasons = _distinct(REASON_PATTERN.finditer(message))[:16]
    result = {
        "field_paths": [value for value in paths if not secret or secret not in value],
        "safe_error_message": _bounded_summary([value for value in paths + reasons if not secret or secret not in value]),
    }
    for name in ("type", "code"):
        value = error.get(name)
        result[f"error_{name}"] = value if isinstance(value, str) and value in ERROR_TAGS and value != secret else None
    param = error.get("param")
    result["error_param"] = (param if isinstance(param, str) and len(param) <= 160 and PATH_PATTERN.fullmatch(param)
                             and (not secret or secret not in param) else None)
    return result


def _bounded_summary(parts, limit=500):
    result = []
    length = 0
    for part in dict.fromkeys(parts):
        extra = len(part) + (3 if result else 0)
        if length + extra > limit:
            break
        result.append(part)
        length += extra
    return " | ".join(result) or None


class _PageHints(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.in_title = False
        self.hidden = None
        self.title = []
        self.visible = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden = tag
        elif tag == "title":
            self.in_title = True

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None
        elif tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if not self.hidden:
            (self.title if self.in_title else self.visible).append(data)

    def summaries(self, secret):
        title, visible = " ".join(self.title), " ".join(self.visible)
        if secret:
            title, visible = title.replace(secret, " "), visible.replace(secret, " ")
        combined = (title + " " + visible).casefold()
        markers = sorted(marker for marker in GATEWAYS if re.search(
            rf"\b{re.escape(marker.replace('_', ' '))}\b", combined,
        ))
        reasons = _distinct(REASON_PATTERN.finditer(visible))
        title_hints = _distinct(REASON_PATTERN.finditer(title))
        title_hints.extend(marker for marker in markers if marker.replace("_", " ") in title.casefold())
        return {"html_title": _bounded_summary(title_hints, 120), "html_gateway_markers": markers,
                "safe_error_message": _bounded_summary(title_hints + reasons)}


def _error_object(value, depth=0):
    """Look through known error wrappers only, with a small depth and fan-out."""
    if isinstance(value, str):
        return {"message": value}
    if depth >= 3:
        return {}
    if isinstance(value, list):
        for member in value[:4]:
            if candidate := _error_object(member, depth + 1):
                return candidate
    if isinstance(value, dict):
        metadata = {key: value[key] for key in ("type", "code", "param") if isinstance(value.get(key), str)}
        for key in ("error", "detail", "errors", "data", "message", "title"):
            if candidate := _error_object(value.get(key), depth + 1):
                return {**metadata, **candidate}
        return metadata
    return {}


def _hint(status, fields):
    description = " ".join(filter(None, (fields.get("error_param"), fields.get("safe_error_message")))).casefold()
    if "reasoning_content" in description or "thinking" in description:
        return "thinking_or_reasoning"
    if "tool" in description and any(word in description for word in ("schema", "parameter", "function")):
        return "tool_definition"
    if "max_tokens" in description or "max_completion_tokens" in description:
        return "output_limit"
    if "messages" in description or "role" in description:
        return "message_format"
    return {400: "invalid_request_unspecified", 401: "authentication", 402: "billing_or_quota",
            429: "rate_limit"}.get(status, "unknown")


def summarize_http_response(response, secret=None, *, body_available=True):
    """Inspect already-buffered bytes; never alter or close the HTTP response."""
    headers = _headers(response.headers, secret) if response is not None else {}
    status = response.status_code if response is not None else None
    media = headers.get("content-type")
    info = {"http_status": status, "response_headers": headers, "response_media_type": media,
            "request_id": next((headers[name] for name in REQUEST_ID_HEADERS if name in headers), None),
            "response_body_bytes": len(response.content) if body_available else None}
    if not body_available:
        return {**info, "http_error_classification": "transport_error",
                "error_envelope": "unreadable" if response is not None else "unavailable",
                "provider_error_category": "unknown"}
    if status < 400:
        return info
    raw = response.content
    sample = raw[:BODY_LIMIT]
    try:
        text = codecs.getincrementaldecoder("utf-8-sig")().decode(sample, final=len(raw) <= BODY_LIMIT)
    except UnicodeError:
        text = ""
    html = media == "text/html" or bool(re.match(r"\s*(?:<!doctype\s+html|<html\b)", text, re.I))
    if not raw or (text and not text.strip()):
        kind, shape, fields = "empty_error_response", "empty", {}
    elif html:
        parser = _PageHints()
        try:
            parser.feed(text)
            fields = parser.summaries(secret)
        except (AssertionError, ValueError):
            fields = {}
        kind, shape = "provider_html_error", "html"
    else:
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, (dict, list, str)):
            shape = ("error_object" if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict)
                     else "json_string" if isinstance(parsed, str) else "other_json_object")
            kind = "provider_json_error"
            fields = safe_error({"error": _error_object(parsed)}, secret)
        elif text and (media == "text/plain" or media is None) and all(
            char.isprintable() or char in "\t\r\n" for char in text
        ):
            kind, shape = "provider_plain_text_error", "plain_text"
            fields = safe_error({"error": {"message": text}}, secret)
        else:
            kind, shape, fields = "unknown_error_response", "unclassified", {}
    return {**info, "http_error_classification": kind, "error_envelope": shape, **fields,
            "provider_error_category": _hint(status, fields),
            **{f"provider_error_{key}": fields[f"error_{key}"] for key in ("code", "type", "param")
               if fields.get(f"error_{key}") is not None}}


def filter_trace_diagnostics(fields):
    """Validate summaries again before accepting them into the persistent trace."""
    result = {}
    if "response_headers" in fields and isinstance(fields["response_headers"], dict):
        headers = _headers(fields["response_headers"])
        result.update(response_headers=headers, response_media_type=headers.get("content-type"),
                      request_id=next((headers[name] for name in REQUEST_ID_HEADERS if name in headers), None))
    length = fields.get("response_body_bytes")
    if "response_body_bytes" in fields and (length is None or type(length) is int and length >= 0):
        result["response_body_bytes"] = length
    for key, allowed in (
        ("error_code", ERROR_TAGS), ("error_type", ERROR_TAGS), ("provider_error_code", ERROR_TAGS),
        ("provider_error_type", ERROR_TAGS), ("provider_error_category", HINTS),
        ("http_error_classification", CLASSIFICATIONS), ("error_envelope", ENVELOPES),
        ("transport_error_kind", TRANSPORT_KINDS),
    ):
        if isinstance(fields.get(key), str) and fields[key] in allowed:
            result[key] = fields[key]
    for key in ("error_param", "provider_error_param"):
        if isinstance(fields.get(key), str) and len(fields[key]) <= 160 and PATH_PATTERN.fullmatch(fields[key]):
            result[key] = fields[key]
    for key, pattern, limit in (("safe_error_message", PATH_PATTERN, 500), ("html_title", None, 120)):
        value = fields.get(key)
        if isinstance(value, str):
            result[key] = _bounded_summary([
                item for item in value[:limit].split(" | ")
                if REASON_PATTERN.fullmatch(item) or item in GATEWAYS or (pattern and pattern.fullmatch(item))
            ], limit)
    for key, allowed in (("field_paths", PATH_PATTERN.fullmatch), ("html_gateway_markers", GATEWAYS.__contains__)):
        if isinstance(fields.get(key), list):
            result[key] = [item for item in fields[key][:12] if isinstance(item, str) and len(item) <= 160 and allowed(item)]
    return result
