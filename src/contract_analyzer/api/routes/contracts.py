import uuid
from typing import Annotated

from fastapi import APIRouter, Query, Request, Response, UploadFile, status

from contract_analyzer.api.dependencies import ContainerDep, ReadContracts, WriteContracts
from contract_analyzer.api.problems import ApiError
from contract_analyzer.api.schemas import (
    ContractDetailOut,
    ContractOut,
    ContractPageOut,
    CorrectionIn,
    CorrectionOut,
    ExtractionIn,
    ExtractionOut,
    TermsOut,
)
from contract_analyzer.core.enums import ContractStatus

router = APIRouter(prefix="/contracts", tags=["contracts"])

_READ_CHUNK = 1024 * 1024
_MULTIPART_OVERHEAD = 64 * 1024


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    responses={200: {"model": ContractOut, "description": "The same file was uploaded before."}},
)
async def upload_contract(
    file: UploadFile,
    request: Request,
    response: Response,
    container: ContainerDep,
    principal: WriteContracts,
) -> ContractOut:
    """Upload a PDF, DOCX or UTF-8 text contract; terms are extracted in the background."""
    max_bytes = container.settings.max_upload_bytes
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes + _MULTIPART_OVERHEAD:
        raise _too_large(max_bytes)
    data = await _read_limited(file, max_bytes)
    upload = await container.contracts.upload(
        principal.tenant_id, data, file.filename or "contract"
    )
    if not upload.created:
        response.status_code = status.HTTP_200_OK
    response.headers["Location"] = f"/v1/contracts/{upload.contract.id}"
    return ContractOut.model_validate(upload.contract)


@router.get("")
async def list_contracts(
    container: ContainerDep,
    principal: ReadContracts,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    cursor: Annotated[str | None, Query(max_length=200)] = None,
    contract_status: Annotated[ContractStatus | None, Query(alias="status")] = None,
) -> ContractPageOut:
    page = await container.contracts.page(
        principal.tenant_id, limit=limit, cursor=cursor, status=contract_status
    )
    return ContractPageOut(
        items=[ContractOut.model_validate(item) for item in page.items],
        next_cursor=page.next_cursor,
    )


@router.get("/{contract_id}")
async def get_contract(
    contract_id: uuid.UUID, container: ContainerDep, principal: ReadContracts
) -> ContractDetailOut:
    detail = await container.contracts.get(principal.tenant_id, contract_id)
    return ContractDetailOut.model_validate(
        {
            **ContractOut.model_validate(detail.contract).model_dump(),
            "terms": TermsOut.from_terms(detail.terms) if detail.terms else None,
            "extractions": [ExtractionOut.model_validate(item) for item in detail.extractions],
        }
    )


@router.delete("/{contract_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_contract(
    contract_id: uuid.UUID, container: ContainerDep, principal: WriteContracts
) -> None:
    """Delete the contract, its terms and its search index entries."""
    await container.contracts.delete(principal.tenant_id, contract_id)


@router.post("/{contract_id}/extractions", status_code=status.HTTP_202_ACCEPTED)
async def request_extraction(
    contract_id: uuid.UUID,
    body: ExtractionIn,
    container: ContainerDep,
    principal: WriteContracts,
) -> ExtractionOut:
    """Extract the terms again, optionally with another provider, to compare results."""
    extraction = await container.contracts.request_extraction(
        principal.tenant_id, contract_id, body.provider
    )
    return ExtractionOut.model_validate(extraction)


@router.get("/{contract_id}/extractions")
async def list_extractions(
    contract_id: uuid.UUID, container: ContainerDep, principal: ReadContracts
) -> list[ExtractionOut]:
    extractions = await container.contracts.list_extractions(principal.tenant_id, contract_id)
    return [ExtractionOut.model_validate(item) for item in extractions]


@router.post("/{contract_id}/corrections", status_code=status.HTTP_201_CREATED)
async def add_correction(
    contract_id: uuid.UUID,
    body: CorrectionIn,
    container: ContainerDep,
    principal: WriteContracts,
) -> CorrectionOut:
    """Record a reviewer's correction; corrections become evaluation cases."""
    correction = await container.contracts.add_correction(
        principal.tenant_id, contract_id, field=body.field, value=body.value, note=body.note
    )
    return CorrectionOut.model_validate(correction)


async def _read_limited(file: UploadFile, max_bytes: int) -> bytes:
    parts: list[bytes] = []
    size = 0
    while chunk := await file.read(_READ_CHUNK):
        size += len(chunk)
        if size > max_bytes:
            raise _too_large(max_bytes)
        parts.append(chunk)
    return b"".join(parts)


def _too_large(max_bytes: int) -> ApiError:
    return ApiError(
        status.HTTP_413_CONTENT_TOO_LARGE,
        "too_large",
        f"the file is larger than {max_bytes // (1024 * 1024)} MB",
    )
