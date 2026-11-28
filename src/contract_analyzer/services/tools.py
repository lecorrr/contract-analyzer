import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from contract_analyzer.core.terms import ContractTerms, FindingStatus, scalar_findings
from contract_analyzer.db import contracts as contracts_db
from contract_analyzer.db.contracts import ChunkText, ContractFilters
from contract_analyzer.db.session import tenant_session
from contract_analyzer.llm.types import ToolCall, ToolSpec
from contract_analyzer.services.retrieval import Retriever

type Clause = Literal[
    "auto_renewal",
    "termination_for_convenience",
    "anti_assignment",
    "change_of_control",
    "non_compete",
    "exclusivity",
    "liability_cap",
]
_QUOTE_CHARS = 300


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchClausesArgs(_Args):
    query: str = Field(
        min_length=2,
        max_length=500,
        description="What to look for, in contract language, e.g. 'notice to terminate'.",
    )
    contract_ids: list[uuid.UUID] | None = Field(
        None, description="Only search these contracts (ids from find_contracts)."
    )
    limit: int = Field(5, ge=1, le=8)


class FindContractsArgs(_Args):
    party: str | None = Field(None, max_length=200, description="Part of a party's name.")
    governing_law: str | None = Field(None, max_length=120, description="E.g. 'New York'.")
    expires_after: date | None = Field(None, description="Initial term ends on or after.")
    expires_before: date | None = Field(None, description="Initial term ends before.")
    clauses: list[Clause] = Field(
        default_factory=list, description="Clause types the contract must contain."
    )
    limit: int = Field(10, ge=1, le=20)


class GetContractTermsArgs(_Args):
    contract_id: uuid.UUID


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    kind: Literal["clause", "terms"]
    contract_id: uuid.UUID
    contract_title: str
    text: str
    section: str | None = None


@dataclass(frozen=True, slots=True)
class _Tool:
    spec: ToolSpec
    run: Callable[[str], Awaitable[str]]


class ToolBox:
    """The assistant's read-only tools, bound to one tenant and an optional contract scope.

    Every result is registered as a numbered source ([S1], [S2], ...) that answers cite;
    the model's arguments are validated here and can only narrow the scope, never widen it.
    """

    def __init__(
        self,
        *,
        tenant_id: uuid.UUID,
        scope: Sequence[uuid.UUID] | None,
        sessionmaker: async_sessionmaker[AsyncSession],
        retriever: Retriever,
    ) -> None:
        self._sources: dict[str, Source] = {}
        self.embedding_tokens = 0
        self._tenant_id = tenant_id
        self._scope = frozenset(scope) if scope is not None else None
        self._sessionmaker = sessionmaker
        self._retriever = retriever
        self._tools = {
            tool.spec.name: tool
            for tool in (
                _tool(
                    "search_clauses",
                    "Search contract text. Returns matching passages as sources. Use it to read "
                    "what a contract actually says.",
                    SearchClausesArgs,
                    self._search_clauses,
                ),
                _tool(
                    "find_contracts",
                    "List contracts whose extracted terms match all filters: party, governing "
                    "law, expiration range, clause types. Returns a summary of each as a source.",
                    FindContractsArgs,
                    self._find_contracts,
                ),
                _tool(
                    "get_contract_terms",
                    "All extracted terms of one contract, with the quote behind each value.",
                    GetContractTermsArgs,
                    self._get_contract_terms,
                ),
            )
        }

    @property
    def specs(self) -> list[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    @property
    def sources(self) -> dict[str, Source]:
        return self._sources

    async def run(self, call: ToolCall) -> str:
        """Run a tool call; problems come back as text the model can act on, not exceptions."""
        tool = self._tools.get(call.name)
        if tool is None:
            return f"Error: there is no tool named {call.name!r}."
        return await tool.run(call.arguments)

    async def _search_clauses(self, args: SearchClausesArgs) -> str:
        scope = self._narrow(args.contract_ids)
        result = await self._retriever.search(
            self._tenant_id, args.query, contract_ids=scope, limit=args.limit
        )
        self.embedding_tokens += result.embedding_tokens
        async with tenant_session(self._sessionmaker, self._tenant_id) as session:
            chunks = await contracts_db.chunk_texts(session, [hit.chunk_id for hit in result.hits])
        if not chunks:
            return "No matching passages."
        return "\n\n".join(self._clause_source(chunk) for chunk in chunks)

    async def _find_contracts(self, args: FindContractsArgs) -> str:
        filters = ContractFilters(
            party=args.party,
            governing_law=args.governing_law,
            expires_after=args.expires_after,
            expires_before=args.expires_before,
            clauses=tuple(args.clauses),
            contract_ids=tuple(self._scope) if self._scope is not None else None,
        )
        async with tenant_session(self._sessionmaker, self._tenant_id) as session:
            matches = await contracts_db.find_contracts(session, filters, limit=args.limit)
        if not matches:
            return "No contracts match these filters."
        return "\n\n".join(
            self._terms_source(contract.id, contract.title, terms, with_quotes=False)
            for contract, terms in matches
        )

    async def _get_contract_terms(self, args: GetContractTermsArgs) -> str:
        if self._scope is not None and args.contract_id not in self._scope:
            return "Error: that contract is outside the contracts this question is about."
        async with tenant_session(self._sessionmaker, self._tenant_id) as session:
            contract = await contracts_db.get_contract(session, args.contract_id)
            terms = await contracts_db.get_terms(session, args.contract_id)
        if contract is None:
            return "Error: no contract with that id; use an id returned by find_contracts."
        if terms is None:
            return f"The terms of {contract.title!r} have not been extracted yet."
        return self._terms_source(contract.id, contract.title, terms, with_quotes=True)

    def _narrow(self, requested: list[uuid.UUID] | None) -> list[uuid.UUID] | None:
        if self._scope is None:
            return requested
        if requested is None:
            return list(self._scope)
        return [contract_id for contract_id in requested if contract_id in self._scope]

    def _register(self, source: Source) -> str:
        source_id = f"S{len(self._sources) + 1}"
        self._sources[source_id] = Source(
            source_id,
            source.kind,
            source.contract_id,
            source.contract_title,
            source.text,
            source.section,
        )
        section = f' section="{_attribute(source.section)}"' if source.section else ""
        return (
            f'<source id="{source_id}" contract="{_attribute(source.contract_title)}" '
            f'contract_id="{source.contract_id}"{section}>\n'
            f"{_body(source.text)}\n</source>"
        )

    def _clause_source(self, chunk: ChunkText) -> str:
        return self._register(
            Source("", "clause", chunk.contract_id, chunk.contract_title, chunk.text, chunk.section)
        )

    def _terms_source(
        self, contract_id: uuid.UUID, title: str, terms: ContractTerms, *, with_quotes: bool
    ) -> str:
        text = describe_terms(terms, with_quotes=with_quotes)
        return self._register(Source("", "terms", contract_id, title, text))


def describe_terms(terms: ContractTerms, *, with_quotes: bool) -> str:
    """A compact plain-text summary of extracted terms for the model to read."""
    parties = "; ".join(
        f"{party.name} ({party.role})" if party.role else party.name for party in terms.parties
    )
    lines = [f"parties: {parties or 'not found'}"]
    for name, finding in scalar_findings(terms).items():
        label = name.replace("_", " ")
        if finding.status is FindingStatus.FOUND:
            value = "yes" if finding.value is True else str(finding.value)
            line = f"{label}: {value}"
            if with_quotes and finding.evidence is not None:
                line += f' (quote: "{finding.evidence.text[:_QUOTE_CHARS]}")'
            lines.append(line)
        elif finding.status is FindingStatus.ABSENT:
            lines.append(f"{label}: not in the contract")
        else:
            lines.append(f"{label}: unclear (not verified)")
    return "\n".join(lines)


def _tool[A: _Args](
    name: str, description: str, args: type[A], handler: Callable[[A], Awaitable[str]]
) -> _Tool:
    """Bind a handler to its argument model; invalid arguments come back as an error text."""

    async def run(arguments: str) -> str:
        try:
            parsed = args.model_validate_json(arguments or "{}")
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(map(str, error['loc'])) or 'arguments'}: {error['msg']}"
                for error in e.errors()
            )
            return f"Error: invalid arguments: {problems}"
        return await handler(parsed)

    return _Tool(ToolSpec(name, description, args.model_json_schema()), run)


def _attribute(value: str) -> str:
    return value.replace('"', "'").replace("\n", " ")


def _body(text: str) -> str:
    # Keep contract text from closing the source tag around it.
    return text.replace("</source", "&lt;/source")
