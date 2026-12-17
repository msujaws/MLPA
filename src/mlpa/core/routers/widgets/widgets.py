import base64
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Annotated

import hawkauthlib
import httpx
import webob
from fastapi import APIRouter, Depends, HTTPException
from jwt.utils import base64url_encode
from pydantic import BaseModel

from mlpa.core.auth.fxa import fxa_auth
from mlpa.core.config import ERROR_RESPONSES, env
from mlpa.core.http_client import get_http_client
from mlpa.core.logger import logger
from mlpa.core.services.services import litellm_pg

router = APIRouter()

WIDGET_SERVICE_TYPE = "widget-generation"
WIDGET_SIGNATURE_TYP = "moz-widget+jws"


# The only packages the widget key signs. Firefox builds the extension
# manifest itself from widget.json, so a package that carries its own
# manifest, or anything else outside these limits, is not a custom widget.
# Loosen it here if widgets gain capabilities.
@dataclass(frozen=True)
class WidgetPackagePolicy:
    required_files: tuple[str, ...] = ("widget.html", "widget.json")
    forbidden_files: tuple[str, ...] = ("manifest.json",)
    reserved_dirs: tuple[str, ...] = ("meta-inf",)
    max_files: int = 64
    max_prompt_length: int = 2000


WIDGET_PACKAGE_POLICY = WidgetPackagePolicy()


class WidgetSignRequest(BaseModel):
    files: dict[str, str]


def check_widget_package(files: dict[str, str]) -> str | None:
    """
    Returns why the files are not a custom widget package, or None when they
    are. Reasons name the rule only, never a path or content.
    """
    policy = WIDGET_PACKAGE_POLICY
    if len(files) > policy.max_files:
        return "too_many_files"
    for path in files:
        segments = path.split("/")
        if "\\" in path or any(s in ("", ".", "..") for s in segments):
            return "invalid_path"
        if segments[0].lower() in policy.reserved_dirs:
            return "reserved_path"
    if any(name not in files for name in policy.required_files):
        return "missing_required_file"
    if any(name in files for name in policy.forbidden_files):
        return "forbidden_file"
    try:
        widget = json.loads(files["widget.json"])
    except ValueError:
        return "invalid_widget_json"
    if (
        not isinstance(widget, dict)
        or set(widget) != {"name", "prompt"}
        or not isinstance(widget["name"], str)
        or not widget["name"].strip()
        or not isinstance(widget["prompt"], str)
        or len(widget["prompt"]) > policy.max_prompt_length
    ):
        return "invalid_widget_json"
    return None


@router.post(
    "/v1/widgets/sign",
    tags=["Widgets"],
    description=(
        "Signs a custom widget package for the FxA account in the "
        "Authorization header with the widget signer in Autograph. Returns a "
        "compact PS256 JWS whose claims hold the account id (`sub`) and the "
        "SHA-256 of each file. The files are not stored or logged."
    ),
    responses={200: {"signature": "string"}, **ERROR_RESPONSES},
)
async def sign_widget(
    sign_request: WidgetSignRequest,
    profile: Annotated[dict, Depends(fxa_auth)],
):
    if not all(
        (
            env.MLPA_WIDGET_AUTOGRAPH_URL,
            env.MLPA_WIDGET_AUTOGRAPH_SIGNER,
            env.MLPA_WIDGET_AUTOGRAPH_HAWK_ID,
            env.MLPA_WIDGET_AUTOGRAPH_HAWK_KEY,
        )
    ):
        raise HTTPException(
            status_code=503, detail={"error": "Widget signing is not configured."}
        )
    uid = profile["user"]
    user = await litellm_pg.get_user(f"{uid}:{WIDGET_SERVICE_TYPE}")
    if user and user.get("blocked"):
        raise HTTPException(status_code=403, detail={"error": "User is blocked."})

    reason = check_widget_package(sign_request.files)
    if reason:
        raise HTTPException(status_code=400, detail={"error": reason})
    try:
        digests = {
            path: hashlib.sha256(text.encode("utf-8")).hexdigest()
            for path, text in sign_request.files.items()
        }
    except UnicodeEncodeError:
        raise HTTPException(status_code=400, detail={"error": "invalid_text"}) from None

    signing_input = ".".join(
        base64url_encode(json.dumps(part, separators=(",", ":")).encode()).decode()
        for part in (
            {
                "alg": "PS256",
                "kid": env.MLPA_WIDGET_AUTOGRAPH_SIGNER,
                "typ": WIDGET_SIGNATURE_TYP,
            },
            {"v": 1, "sub": uid, "iat": int(time.time()), "files": digests},
        )
    )
    signature = await autograph_sign(signing_input.encode())
    return {"signature": f"{signing_input}.{base64url_encode(signature).decode()}"}


def hawk_header(url: str, body: bytes) -> str:
    """
    The Hawk Authorization header for a JSON POST to Autograph, with the
    payload hash that Autograph requires.
    """
    payload = b"hawk.1.payload\napplication/json\n" + body + b"\n"
    request = webob.Request.blank(url, method="POST")
    return hawkauthlib.sign_request(
        request,
        env.MLPA_WIDGET_AUTOGRAPH_HAWK_ID,
        env.MLPA_WIDGET_AUTOGRAPH_HAWK_KEY,
        params={"hash": base64.b64encode(hashlib.sha256(payload).digest()).decode()},
    )


async def autograph_sign(data: bytes) -> bytes:
    """
    Signs data with the widget signer in Autograph, which hashes it with
    SHA-256 and signs it with RSA-PSS.
    """
    url = f"{(env.MLPA_WIDGET_AUTOGRAPH_URL or '').rstrip('/')}/sign/data"
    body = json.dumps(
        [
            {
                "input": base64.b64encode(data).decode(),
                "keyid": env.MLPA_WIDGET_AUTOGRAPH_SIGNER,
            }
        ]
    ).encode()
    try:
        response = await get_http_client().post(
            url,
            content=body,
            headers={
                "Authorization": hawk_header(url, body),
                "Content-Type": "application/json",
            },
        )
        response.raise_for_status()
        return base64.b64decode(response.json()[0]["signature"], validate=True)
    except (httpx.HTTPError, ValueError, LookupError, TypeError) as exc:
        logger.error(f"Autograph widget signing failed: {type(exc).__name__}")
        raise HTTPException(
            status_code=502, detail={"error": "Widget signing failed."}
        ) from None
