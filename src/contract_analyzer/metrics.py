from prometheus_client import Counter, Histogram

HTTP_REQUEST_SECONDS = Histogram(
    "ca_http_request_duration_seconds",
    "HTTP request latency by route template and status.",
    ["method", "route", "status"],
)
LLM_REQUEST_SECONDS = Histogram(
    "ca_llm_request_duration_seconds",
    "Model call latency, including the client's own retries.",
    ["provider", "model", "operation", "outcome"],
    buckets=(0.5, 1, 2, 5, 10, 20, 40, 60, 120),
)
LLM_TOKENS = Counter(
    "ca_llm_tokens_total", "Tokens billed by providers.", ["provider", "model", "kind", "direction"]
)
LLM_COST_USD = Counter(
    "ca_llm_cost_usd_total", "Provider cost at list prices.", ["provider", "model", "kind"]
)
EXTRACTED_FIELDS = Counter(
    "ca_extracted_fields_total",
    "Extracted fields by outcome; a rising unverified share means the model is guessing.",
    ["field", "status"],
)
JOB_SECONDS = Histogram("ca_job_duration_seconds", "Background job duration.", ["job", "outcome"])
WEBHOOK_DELIVERIES = Counter(
    "ca_webhook_deliveries_total", "Webhook delivery attempts by outcome.", ["outcome"]
)
