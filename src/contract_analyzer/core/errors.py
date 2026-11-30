from contract_analyzer.core.usage import Usage


class ContractAnalyzerError(Exception):
    """Base class for every error this package raises on purpose."""


class NotFoundError(ContractAnalyzerError):
    pass


class InvalidInputError(ContractAnalyzerError):
    pass


class ConflictError(ContractAnalyzerError):
    pass


class BudgetExceededError(ContractAnalyzerError):
    def __init__(self, message: str, *, retry_after_s: int) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class ServiceUnavailableError(ContractAnalyzerError):
    pass


class ProviderError(ContractAnalyzerError):
    """A model or embedding provider failed after the client's own retries.

    transient is true when trying again later may succeed (rate limits, timeouts, 5xx).
    """

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


class ProviderOutputError(ProviderError):
    """The provider answered, but the answer is unusable (invalid JSON, refusal, cut off).

    usage is what the answer cost, as the provider charges for it all the same.
    """

    def __init__(self, message: str, *, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage or Usage()
