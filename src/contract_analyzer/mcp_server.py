"""An MCP server that lets AI clients (Claude Desktop, Cursor, ...) use a Contract Analyzer.

It runs next to the client over stdio and calls the REST API with the user's API key,
so it has exactly the access that key has and nothing more.
"""

import asyncio
import uuid
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from contract_analyzer import __version__

INSTRUCTIONS = (
    "Tools for one organisation's contracts. Use search_contracts to find passages, "
    "get_contract for the extracted terms of one contract with the quote behind each value, "
    "and ask for a cited answer that may draw on several contracts."
)


class McpSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CONTRACT_ANALYZER_", frozen=True)

    url: str = "http://127.0.0.1:8000"
    api_key: SecretStr
    timeout_s: float = 120.0


class ApiCallError(ToolError):
    """An error the AI client should see as a failed tool call, not a server fault."""


def build_server(api: httpx.AsyncClient) -> MCPServer:
    server = MCPServer("contract-analyzer", version=__version__, instructions=INSTRUCTIONS)

    @server.tool()
    async def list_contracts(limit: int = 20, cursor: str | None = None) -> dict[str, Any]:
        """List contracts newest first with their status. Pass next_cursor to page."""
        params: dict[str, str | int] = {"limit": max(1, min(limit, 100))}
        if cursor:
            params["cursor"] = cursor
        page: dict[str, Any] = await _call(api, "GET", "/v1/contracts", params=params)
        return page

    @server.tool()
    async def get_contract(contract_id: str) -> dict[str, Any]:
        """One contract's extracted terms; each value carries the quote it was read from."""
        contract: dict[str, Any] = await _call(api, "GET", f"/v1/contracts/{_uuid(contract_id)}")
        return contract

    @server.tool()
    async def search_contracts(
        query: str, contract_ids: list[str] | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Search contract text by meaning and keywords; returns passages with their contract."""
        body: dict[str, Any] = {"query": query, "limit": max(1, min(limit, 20))}
        if contract_ids:
            body["contract_ids"] = [str(_uuid(value)) for value in contract_ids]
        result: list[dict[str, Any]] = await _call(api, "POST", "/v1/search", json=body)
        return result

    @server.tool()
    async def ask(question: str, contract_ids: list[str] | None = None) -> dict[str, Any]:
        """Ask a question about the contracts; the answer cites its sources as [S1], [S2]..."""
        body: dict[str, Any] = {"question": question}
        if contract_ids:
            body["contract_ids"] = [str(_uuid(value)) for value in contract_ids]
        answer: dict[str, Any] = await _call(api, "POST", "/v1/questions", json=body)
        return answer

    return server


async def _call(
    api: httpx.AsyncClient,
    method: str,
    path: str,
    *,
    params: dict[str, str | int] | None = None,
    json: dict[str, Any] | None = None,
) -> Any:
    response = await api.request(method, path, params=params, json=json)
    if response.is_success:
        return response.json()
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    raise ApiCallError(f"Contract Analyzer API returned {response.status_code}: {detail}")


def _uuid(value: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError as e:
        raise ApiCallError(f"{value!r} is not a contract id") from e


async def _serve(settings: McpSettings) -> None:
    async with httpx.AsyncClient(
        base_url=settings.url,
        headers={"Authorization": f"Bearer {settings.api_key.get_secret_value()}"},
        timeout=settings.timeout_s,
    ) as api:
        await build_server(api).run_stdio_async()


def main() -> None:
    asyncio.run(_serve(McpSettings()))
