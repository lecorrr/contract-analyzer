import argparse
import asyncio
import json
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import uvicorn
from alembic import command
from alembic.config import Config
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from contract_analyzer import __version__, worker
from contract_analyzer.core.enums import Scope
from contract_analyzer.db.session import create_engine, create_sessionmaker
from contract_analyzer.logs import configure_logging
from contract_analyzer.services import auth, feedback
from contract_analyzer.settings import DatabaseSettings, Settings

type Command = Callable[[argparse.Namespace], int]


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handler: Command = args.handler
    return handler(args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="contract-analyzer", description="Contract Analyzer")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    api = commands.add_parser("api", help="serve the HTTP API")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=_port, default=8000)
    api.set_defaults(handler=_api)

    commands.add_parser("worker", help="run background jobs").set_defaults(handler=_worker)
    commands.add_parser("migrate", help="apply database migrations").set_defaults(handler=_migrate)

    tenant = commands.add_parser("create-tenant", help="create a tenant and print its id")
    tenant.add_argument("name")
    tenant.add_argument("--monthly-budget", type=_money, help="USD; no limit when omitted")
    tenant.set_defaults(handler=_create_tenant)

    key = commands.add_parser("create-key", help="create an API key and print it once")
    key.add_argument("tenant_id", type=uuid.UUID)
    key.add_argument("--name", default="default")
    key.add_argument(
        "--scope",
        action="append",
        choices=[scope.value for scope in Scope],
        help="repeat for several scopes; all scopes when omitted",
    )
    key.set_defaults(handler=_create_key)

    revoke = commands.add_parser("revoke-key", help="revoke an API key by its prefix")
    revoke.add_argument("prefix", help="the 12 characters after 'ca_'")
    revoke.set_defaults(handler=_revoke_key)

    export = commands.add_parser(
        "export-corrections", help="write reviewers' corrections as JSONL evaluation cases"
    )
    export.add_argument("tenant_id", type=uuid.UUID)
    export.add_argument("--since", type=date.fromisoformat, default=date(1970, 1, 1))
    export.add_argument("--output", type=Path, required=True)
    export.set_defaults(handler=_export_corrections)
    return parser


def _api(args: argparse.Namespace) -> int:
    settings = Settings()
    configure_logging(settings.log_level, settings.log_format)
    uvicorn.run(
        "contract_analyzer.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        log_config=None,
        proxy_headers=True,
        server_header=False,
    )
    return 0


def _worker(args: argparse.Namespace) -> int:
    settings = Settings()
    configure_logging(settings.log_level, settings.log_format)
    worker.run(settings)
    return 0


def _migrate(args: argparse.Namespace) -> int:
    configure_logging("INFO", "console")
    config = Config()
    config.set_main_option("script_location", "contract_analyzer:migrations")
    config.attributes["database_url"] = DatabaseSettings().migrations_url
    command.upgrade(config, "head")
    return 0


def _create_tenant(args: argparse.Namespace) -> int:
    async def run(sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        tenant_id = await auth.create_tenant(
            sessionmaker, args.name, monthly_budget_usd=args.monthly_budget
        )
        print(tenant_id)

    return _with_database(run)


def _create_key(args: argparse.Namespace) -> int:
    scopes = [Scope(scope) for scope in args.scope] if args.scope else list(Scope)

    async def run(sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        key = await auth.issue_api_key(sessionmaker, args.tenant_id, args.name, scopes)
        print(key.plaintext)
        print("Store this key now; it is not shown again.", file=sys.stderr)

    return _with_database(run)


def _revoke_key(args: argparse.Namespace) -> int:
    revoked = False

    async def run(sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        nonlocal revoked
        revoked = await auth.revoke_api_key(sessionmaker, args.prefix)

    _with_database(run)
    if not revoked:
        print(f"no active key with prefix {args.prefix!r}", file=sys.stderr)
        return 1
    return 0


def _export_corrections(args: argparse.Namespace) -> int:
    since = datetime.combine(args.since, datetime.min.time(), tzinfo=UTC)

    async def run(sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        cases = await feedback.correction_cases(sessionmaker, args.tenant_id, since=since)
        lines = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
        args.output.write_text(lines, encoding="utf-8")
        print(f"wrote {len(cases)} case(s) to {args.output}", file=sys.stderr)

    return _with_database(run)


def _with_database(run: Callable[[async_sessionmaker[AsyncSession]], Awaitable[None]]) -> int:
    async def wrapper() -> None:
        engine = create_engine(DatabaseSettings().database_url, pool_size=1)
        try:
            await run(create_sessionmaker(engine))
        finally:
            await engine.dispose()

    asyncio.run(wrapper())
    return 0


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"port must be 1-65535, got {port}")
    return port


def _money(value: str) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation as e:
        raise argparse.ArgumentTypeError(f"not an amount: {value!r}") from e
    if not amount.is_finite() or amount < 0 or amount != amount.quantize(Decimal("0.01")):
        raise argparse.ArgumentTypeError("budget must be zero or more, with at most two decimals")
    return amount


if __name__ == "__main__":
    sys.exit(main())
