from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
from anthropic import AsyncAnthropic
from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from google import genai
from google.genai import types as genai_types
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from contract_analyzer.core.errors import ServiceUnavailableError
from contract_analyzer.db.session import create_engine, create_sessionmaker
from contract_analyzer.embeddings.cache import CachedEmbedder
from contract_analyzer.embeddings.gemini_embeddings import GeminiEmbedder
from contract_analyzer.embeddings.openai_embeddings import OpenAIEmbedder
from contract_analyzer.embeddings.types import Embedder
from contract_analyzer.llm.anthropic_chat import AnthropicChatModel
from contract_analyzer.llm.gemini_chat import GeminiChatModel
from contract_analyzer.llm.instrumented import InstrumentedChatModel
from contract_analyzer.llm.openai_chat import OpenAIChatModel
from contract_analyzer.llm.types import ChatModel
from contract_analyzer.search.index import ContractIndex
from contract_analyzer.services.contracts import ContractService
from contract_analyzer.services.extraction import ExtractionLimits
from contract_analyzer.services.processing import ContractProcessor
from contract_analyzer.services.questions import QuestionService
from contract_analyzer.services.ratelimit import RateLimiter
from contract_analyzer.services.retrieval import Retriever
from contract_analyzer.services.secretbox import SecretBox
from contract_analyzer.services.webhooks import WebhookEndpoints, WebhookSender
from contract_analyzer.settings import ChatProvider, EmbeddingProvider, ProviderSettings, Settings


def utc_now() -> datetime:
    return datetime.now(UTC)


class ArqQueue:
    def __init__(self, redis: ArqRedis) -> None:
        self._redis = redis

    async def enqueue(self, function: str, *args: str, job_id: str) -> None:
        try:
            await self._redis.enqueue_job(function, *args, _job_id=job_id)
        except (RedisError, OSError) as e:
            raise ServiceUnavailableError("the job queue is unavailable") from e


@dataclass(frozen=True, slots=True)
class Overrides:
    """Replacements for external services, used by tests and the evaluation harness."""

    chat_models: Mapping[str, ChatModel] | None = None
    embedder: Embedder | None = None
    webhook_http: httpx.AsyncClient | None = None
    clock: Callable[[], datetime] | None = None


@dataclass(frozen=True, slots=True)
class Container:
    settings: Settings
    clock: Callable[[], datetime]
    engine: AsyncEngine
    sessionmaker: async_sessionmaker[AsyncSession]
    redis: ArqRedis
    qdrant: AsyncQdrantClient
    index: ContractIndex
    retriever: Retriever
    chat_models: Mapping[str, ChatModel]
    rate_limiter: RateLimiter
    contracts: ContractService
    questions: QuestionService
    processor: ContractProcessor
    webhook_endpoints: WebhookEndpoints
    webhook_sender: WebhookSender


@asynccontextmanager
async def build_container(
    settings: Settings, overrides: Overrides | None = None
) -> AsyncIterator[Container]:
    """Create every client and service once; close them all on exit."""
    overrides = overrides or Overrides()
    async with AsyncExitStack() as stack:
        clock = overrides.clock or utc_now
        engine = create_engine(settings.database_url, pool_size=settings.database_pool_size)
        stack.push_async_callback(engine.dispose)
        sessionmaker = create_sessionmaker(engine)

        redis = await create_pool(RedisSettings.from_dsn(settings.redis_url))
        stack.push_async_callback(redis.aclose)

        qdrant = _qdrant(settings)
        stack.push_async_callback(qdrant.close)

        clients = ProviderClients(settings, stack)
        chat_models = dict(overrides.chat_models or build_chat_models(settings, clients))
        embedder = CachedEmbedder(
            overrides.embedder or build_embedder(settings, clients),
            redis,
            ttl_s=settings.embedding_cache_ttl_s,
        )
        index = ContractIndex(qdrant, settings.qdrant_collection)
        await index.ensure_collection(embedder.dimensions)
        retriever = Retriever(embedder, index)

        webhook_http = overrides.webhook_http
        if webhook_http is None:
            webhook_http = httpx.AsyncClient(
                timeout=settings.webhook_timeout_s, follow_redirects=False
            )
            stack.push_async_callback(webhook_http.aclose)

        queue = ArqQueue(redis)
        secret_box = SecretBox(settings.webhook_key_bytes)
        models = {provider: model.model for provider, model in chat_models.items()}
        yield Container(
            settings=settings,
            clock=clock,
            engine=engine,
            sessionmaker=sessionmaker,
            redis=redis,
            qdrant=qdrant,
            index=index,
            retriever=retriever,
            chat_models=chat_models,
            rate_limiter=RateLimiter(redis),
            contracts=ContractService(
                sessionmaker=sessionmaker,
                retriever=retriever,
                queue=queue,
                models=models,
                default_provider=settings.llm_provider.value,
                max_upload_bytes=settings.max_upload_bytes,
                clock=clock,
            ),
            questions=QuestionService(
                sessionmaker=sessionmaker,
                retriever=retriever,
                chat=chat_models[settings.llm_provider.value],
                max_steps=settings.assistant_max_steps,
                max_output_tokens=settings.assistant_max_output_tokens,
                clock=clock,
            ),
            processor=ContractProcessor(
                sessionmaker=sessionmaker,
                retriever=retriever,
                chat_models=chat_models,
                queue=queue,
                limits=ExtractionLimits(
                    settings.extraction_max_input_tokens, settings.extraction_max_output_tokens
                ),
                clock=clock,
            ),
            webhook_endpoints=WebhookEndpoints(
                sessionmaker, secret_box, allow_private=settings.webhook_allow_private_urls
            ),
            webhook_sender=WebhookSender(
                webhook_http,
                sessionmaker,
                secret_box,
                max_attempts=settings.webhook_max_attempts,
                allow_private=settings.webhook_allow_private_urls,
                clock=clock,
            ),
        )


class ProviderClients:
    """One SDK client per provider, shared by chat and embeddings and closed on exit."""

    def __init__(self, settings: ProviderSettings, stack: AsyncExitStack) -> None:
        self._settings = settings
        self._stack = stack
        self._openai: AsyncOpenAI | None = None
        self._anthropic: AsyncAnthropic | None = None
        self._gemini: genai.Client | None = None

    def openai(self) -> AsyncOpenAI:
        if self._openai is None:
            key = self._settings.openai_api_key
            self._openai = AsyncOpenAI(
                api_key=key.get_secret_value() if key else None,
                base_url=self._settings.openai_base_url,
                max_retries=self._settings.llm_max_retries,
                timeout=self._settings.llm_timeout_s,
            )
            self._stack.push_async_callback(self._openai.close)
        return self._openai

    def anthropic(self) -> AsyncAnthropic:
        if self._anthropic is None:
            key = self._settings.anthropic_api_key
            self._anthropic = AsyncAnthropic(
                api_key=key.get_secret_value() if key else None,
                max_retries=self._settings.llm_max_retries,
                timeout=self._settings.llm_timeout_s,
            )
            self._stack.push_async_callback(self._anthropic.close)
        return self._anthropic

    def gemini(self) -> genai.Client:
        if self._gemini is None:
            key = self._settings.gemini_api_key
            self._gemini = genai.Client(
                api_key=key.get_secret_value() if key else None,
                http_options=genai_types.HttpOptions(
                    timeout=int(self._settings.llm_timeout_s * 1000),
                    retry_options=genai_types.HttpRetryOptions(
                        attempts=self._settings.llm_max_retries + 1
                    ),
                ),
            )
            self._stack.push_async_callback(self._gemini.aio.aclose)
        return self._gemini


def build_chat_models(settings: ProviderSettings, clients: ProviderClients) -> dict[str, ChatModel]:
    """A model per provider with an API key, each recording its latency."""
    models: dict[str, ChatModel] = {}
    for provider in settings.chat_providers:
        match provider:
            case ChatProvider.OPENAI:
                model: ChatModel = OpenAIChatModel(clients.openai(), settings.openai_model)
            case ChatProvider.ANTHROPIC:
                model = AnthropicChatModel(clients.anthropic(), settings.anthropic_model)
            case ChatProvider.GEMINI:
                model = GeminiChatModel(clients.gemini(), settings.gemini_model)
        models[provider.value] = InstrumentedChatModel(model)
    return models


def build_embedder(settings: ProviderSettings, clients: ProviderClients) -> Embedder:
    match settings.embedding_provider:
        case EmbeddingProvider.OPENAI:
            return OpenAIEmbedder(
                clients.openai(), settings.openai_embedding_model, settings.embedding_dimensions
            )
        case EmbeddingProvider.GEMINI:
            return GeminiEmbedder(
                clients.gemini(), settings.gemini_embedding_model, settings.embedding_dimensions
            )


def _qdrant(settings: Settings) -> AsyncQdrantClient:
    if settings.qdrant_url == ":memory:":
        return AsyncQdrantClient(location=":memory:")
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    return AsyncQdrantClient(
        url=settings.qdrant_url, api_key=api_key, timeout=10, check_compatibility=False
    )
