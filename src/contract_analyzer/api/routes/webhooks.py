import uuid

from fastapi import APIRouter, status

from contract_analyzer.api.dependencies import ContainerDep, ManageWebhooks
from contract_analyzer.api.schemas import DeliveryOut, WebhookCreatedOut, WebhookIn, WebhookOut

router = APIRouter(prefix="/webhooks", tags=["webhooks"])


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_webhook(
    body: WebhookIn, container: ContainerDep, principal: ManageWebhooks
) -> WebhookCreatedOut:
    """Subscribe a URL to events. Deliveries are signed per the Standard Webhooks spec."""
    created = await container.webhook_endpoints.create(
        principal.tenant_id, body.url, list(dict.fromkeys(body.events))
    )
    endpoint = WebhookOut.model_validate(created.endpoint)
    return WebhookCreatedOut(**endpoint.model_dump(), secret=created.secret)


@router.get("")
async def list_webhooks(container: ContainerDep, principal: ManageWebhooks) -> list[WebhookOut]:
    endpoints = await container.webhook_endpoints.all(principal.tenant_id)
    return [WebhookOut.model_validate(endpoint) for endpoint in endpoints]


@router.delete("/{endpoint_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_webhook(
    endpoint_id: uuid.UUID, container: ContainerDep, principal: ManageWebhooks
) -> None:
    await container.webhook_endpoints.delete(principal.tenant_id, endpoint_id)


@router.get("/{endpoint_id}/deliveries")
async def list_deliveries(
    endpoint_id: uuid.UUID, container: ContainerDep, principal: ManageWebhooks
) -> list[DeliveryOut]:
    """The 50 most recent deliveries to this endpoint, newest first."""
    deliveries = await container.webhook_endpoints.deliveries(principal.tenant_id, endpoint_id)
    return [DeliveryOut.model_validate(delivery) for delivery in deliveries]
