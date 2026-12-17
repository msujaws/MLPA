import base64
import hashlib
import json
from unittest.mock import AsyncMock

import hawkauthlib
import httpx
import jwt
import pytest
import webob
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from mlpa.core.config import env
from mlpa.core.logger import logger
from mlpa.core.routers.widgets.widgets import (
    WIDGET_PACKAGE_POLICY,
    check_widget_package,
)
from tests.consts import TEST_FXA_TOKEN, TEST_USER_ID

HEADERS = {"authorization": f"Bearer {TEST_FXA_TOKEN}"}
AUTOGRAPH_URL = "https://autograph.test"
SIGNER = "widget-signer-test"
HAWK_ID = "mlpa"
HAWK_KEY = "hawk-test-key"
PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def widget_json(**fields):
    return json.dumps({"name": "Habits", "prompt": "a habit tracker", **fields})


def widget_files(**extra):
    return {
        "widget.html": "<!doctype html><p>hi</p>",
        "widget.json": widget_json(),
        "lib/units.js": "export const x = 1;",
        **extra,
    }


def check_hawk(request: httpx.Request):
    """Checks the Hawk MAC and payload hash as Autograph does."""
    hawk_request = webob.Request.blank(str(request.url), method=request.method)
    hawk_request.headers["Authorization"] = request.headers["authorization"]
    params = hawkauthlib.utils.parse_authz_header(hawk_request)
    assert params["id"] == HAWK_ID
    assert params["mac"] == hawkauthlib.get_signature(
        hawk_request, HAWK_KEY, params=params
    )
    payload = b"hawk.1.payload\napplication/json\n" + request.content + b"\n"
    assert params["hash"] == base64.b64encode(hashlib.sha256(payload).digest()).decode()


def configure_autograph(mocker):
    mocker.patch.object(env, "MLPA_WIDGET_AUTOGRAPH_URL", AUTOGRAPH_URL)
    mocker.patch.object(env, "MLPA_WIDGET_AUTOGRAPH_SIGNER", SIGNER)
    mocker.patch.object(env, "MLPA_WIDGET_AUTOGRAPH_HAWK_ID", HAWK_ID)
    mocker.patch.object(env, "MLPA_WIDGET_AUTOGRAPH_HAWK_KEY", HAWK_KEY)


@pytest.fixture
def autograph(mocker, httpx_mock):
    """A mock Autograph genericrsa signer in pss mode with saltlength -1."""
    configure_autograph(mocker)
    requests = []

    def sign(request: httpx.Request):
        check_hawk(request)
        [signing_request] = json.loads(request.content)
        requests.append(signing_request)
        assert signing_request["keyid"] == SIGNER
        signature = PRIVATE_KEY.sign(
            base64.b64decode(signing_request["input"]),
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
        return httpx.Response(
            201,
            json=[
                {
                    "ref": "test",
                    "type": "genericrsa",
                    "mode": "pss",
                    "signer_id": SIGNER,
                    "signature": base64.b64encode(signature).decode(),
                }
            ],
        )

    httpx_mock.add_callback(
        sign,
        method="POST",
        url=f"{AUTOGRAPH_URL}/sign/data",
        is_optional=True,
        is_reusable=True,
    )
    return requests


def sign(client, files, headers=HEADERS):
    return client.post("/v1/widgets/sign", headers=headers, json={"files": files})


def test_signs_package_for_the_authenticated_account(
    mocked_client_integration, autograph
):
    files = widget_files()
    response = sign(mocked_client_integration, files)

    assert response.status_code == 200
    token = response.json()["signature"]
    assert jwt.get_unverified_header(token) == {
        "alg": "PS256",
        "kid": SIGNER,
        "typ": "moz-widget+jws",
    }
    claims = jwt.decode(token, PRIVATE_KEY.public_key(), algorithms=["PS256"])
    assert claims["v"] == 1
    assert claims["sub"] == TEST_USER_ID
    assert claims["files"] == {
        path: hashlib.sha256(text.encode()).hexdigest() for path, text in files.items()
    }
    [request] = autograph
    assert base64.b64decode(request["input"]).decode() == token.rsplit(".", 1)[0]


def test_signature_does_not_verify_under_another_key(
    mocked_client_integration, autograph
):
    token = sign(mocked_client_integration, widget_files()).json()["signature"]
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with pytest.raises(jwt.InvalidSignatureError):
        jwt.decode(token, other.public_key(), algorithms=["PS256"])


def test_rejects_missing_or_invalid_account(mocked_client_integration, autograph):
    files = widget_files()
    assert sign(mocked_client_integration, files, headers={}).status_code == 422
    bad = {"authorization": "Bearer not-the-token"}
    assert sign(mocked_client_integration, files, headers=bad).status_code == 401
    assert autograph == []


def test_rejects_blocked_account(mocked_client_integration, autograph, mocker):
    get_user = mocker.patch(
        "mlpa.core.routers.widgets.widgets.litellm_pg.get_user",
        AsyncMock(return_value={"blocked": True}),
    )
    response = sign(mocked_client_integration, widget_files())
    assert response.status_code == 403
    get_user.assert_awaited_once_with(f"{TEST_USER_ID}:widget-generation")
    assert autograph == []


@pytest.mark.parametrize(
    "setting",
    [
        "MLPA_WIDGET_AUTOGRAPH_URL",
        "MLPA_WIDGET_AUTOGRAPH_SIGNER",
        "MLPA_WIDGET_AUTOGRAPH_HAWK_ID",
        "MLPA_WIDGET_AUTOGRAPH_HAWK_KEY",
    ],
)
def test_unconfigured_signer_fails_closed(
    mocked_client_integration, autograph, mocker, setting
):
    mocker.patch.object(env, setting, None)
    assert sign(mocked_client_integration, widget_files()).status_code == 503
    assert autograph == []


@pytest.mark.parametrize(
    "status_code, content",
    [
        (401, b'{"error": "unauthorized"}'),
        (500, b""),
        (201, b"[]"),
        (201, b'[{"signature": "not base64!"}]'),
        (201, b"not json"),
    ],
)
def test_autograph_failure_fails_closed(
    mocked_client_integration, mocker, httpx_mock, status_code, content
):
    configure_autograph(mocker)
    httpx_mock.add_response(
        method="POST",
        url=f"{AUTOGRAPH_URL}/sign/data",
        status_code=status_code,
        content=content,
    )
    response = sign(mocked_client_integration, widget_files())
    assert response.status_code == 502
    assert response.json() == {"error": "Widget signing failed."}


@pytest.mark.parametrize(
    "files, reason",
    [
        ({"widget.json": widget_json()}, "missing_required_file"),
        ({"widget.html": "x"}, "missing_required_file"),
        (widget_files(**{"manifest.json": "{}"}), "forbidden_file"),
        (widget_files(**{"META-INF/widget.jws": "x"}), "reserved_path"),
        (widget_files(**{"meta-inf/mozilla.rsa": "x"}), "reserved_path"),
        (widget_files(**{"../escape.js": "x"}), "invalid_path"),
        (widget_files(**{"/abs.js": "x"}), "invalid_path"),
        (widget_files(**{"a\\b.js": "x"}), "invalid_path"),
        (widget_files(**{"widget.json": "not json"}), "invalid_widget_json"),
        (widget_files(**{"widget.json": widget_json(name="")}), "invalid_widget_json"),
        (
            widget_files(**{"widget.json": widget_json(permissions=["tabs"])}),
            "invalid_widget_json",
        ),
        (
            widget_files(
                **{
                    "widget.json": widget_json(
                        prompt="p" * (WIDGET_PACKAGE_POLICY.max_prompt_length + 1)
                    )
                }
            ),
            "invalid_widget_json",
        ),
        (
            widget_files(
                **{f"f{i}.js": "" for i in range(WIDGET_PACKAGE_POLICY.max_files)}
            ),
            "too_many_files",
        ),
    ],
)
def test_rejects_packages_outside_the_policy(
    mocked_client_integration, autograph, files, reason
):
    assert check_widget_package(files) == reason
    response = sign(mocked_client_integration, files)
    assert response.status_code == 400
    assert response.json() == {"error": reason}
    assert autograph == []


def test_rejects_text_that_is_not_utf8(mocked_client_integration, autograph):
    response = mocked_client_integration.post(
        "/v1/widgets/sign",
        headers={**HEADERS, "content-type": "application/json"},
        content=json.dumps({"files": widget_files(**{"a.js": "\ud800"})}),
    )
    assert response.status_code == 400
    assert response.json() == {"error": "invalid_text"}
    assert autograph == []


def test_files_are_not_logged_or_sent(mocked_client_integration, autograph):
    lines = []
    sink = logger.add(lines.append, level="DEBUG")
    try:
        secret = "my-private-prompt-4711"
        files = widget_files(**{"notes.js": secret, "manifest.json": secret})
        assert sign(mocked_client_integration, files).status_code == 400
        del files["manifest.json"]
        assert sign(mocked_client_integration, files).status_code == 200
    finally:
        logger.remove(sink)
    assert lines
    assert not any(secret in str(line) for line in lines)
    [request] = autograph
    assert secret not in base64.b64decode(request["input"]).decode()
