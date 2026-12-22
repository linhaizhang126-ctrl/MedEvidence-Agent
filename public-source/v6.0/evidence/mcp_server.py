"""MCP stdio process serving only public/supplied-text tools."""

import json
import logging
import sys

import anyio
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from .tool_registry import Caller, PUBLIC, REGISTRY, ToolDenied
from . import telemetry as otel
from .fault_attribution import StageFault

DESCRIPTIONS = {
    "search_pubmed": "Search public PubMed and return source positions and PMIDs.",
    "fetch_articles": "Fetch public titles and abstract passages for a list of PMIDs.",
    "rank_articles": "Rank caller-provided documents using BM25 over the supplied pool.",
    "verify_evidence": "Check whether a literal quotation occurs at a supplied zero-based passage index.",
}


def build_server(registry=REGISTRY):
    server = Server("MedEvidence public tools", version="5.2.0")
    public = {spec.name: registry.specs[spec.name] for spec in PUBLIC}
    limiter = anyio.CapacityLimiter(2)
    logging.getLogger("mcp.server.lowlevel.server").setLevel(logging.ERROR)

    def audit(item):
        print(json.dumps({"mcp_tool": item}, ensure_ascii=True), file=sys.stderr, flush=True)

    @server.list_tools()
    async def list_tools():
        return [types.Tool(name=spec.name, description=DESCRIPTIONS[spec.name],
                           inputSchema=spec.input.model_json_schema(),
                           outputSchema=spec.output.model_json_schema(),
                           meta={"medevidence/version": spec.version, "medevidence/timeoutSeconds": spec.timeout,
                                 "medevidence/retries": spec.retries, "medevidence/risk": spec.risk},
                           annotations=types.ToolAnnotations(readOnlyHint=True,
                                                             openWorldHint=spec.risk == "external_read"))
                for spec in public.values()]

    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        metadata = server.request_context.meta
        parent = getattr(metadata, "traceparent", None)
        if not isinstance(parent, str) or len(parent) != 55:
            parent = None
        with otel.span("mcp.call", traceparent=parent,
                       attrs={"tool.name": name if name in public else "unregistered"}):
            return await invoke(name, arguments)

    async def invoke(name, arguments):
        spec = public.get(name)
        if not spec:
            audit({"name": "unregistered", "version": None, "status": "denied", "elapsed_ms": 0})
            raise StageFault("tool_selection", "tool unavailable in public scope")

        try:
            with anyio.fail_after(spec.timeout):
                return await anyio.to_thread.run_sync(
                    registry.call, name, arguments, Caller("public", "public", audit=audit),
                    limiter=limiter, abandon_on_cancel=True,
                )
        except TimeoutError:
            raise StageFault("network", "tool timeout") from None
        except (ValidationError, ValueError):
            raise StageFault("tool_parameters", "invalid tool input or output") from None
        except ToolDenied:
            raise StageFault("permission", "tool unavailable in public scope") from None
        except Exception as error:
            if isinstance(error.__cause__, TimeoutError):
                raise StageFault("network", "tool timeout") from None
            raise StageFault("manual_analysis", "public tool failed") from None

    return server


async def serve(server=None):
    server = server or build_server()
    async with stdio_server() as (incoming, outgoing):
        await server.run(incoming, outgoing, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(serve)
