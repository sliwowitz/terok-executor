# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Public Kit metadata pulls are immutable, bounded, and never execute images."""

import hashlib
import json
from io import BytesIO
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

import pytest

from terok_executor.kits import _registry as registry

_HOST = "registry.example"
_REPO = "team/agent"
_REF = f"{_HOST}/{_REPO}:current"
_API = f"https://{_HOST}/v2/{_REPO}"
_AUTH = "https://auth.example/token"
_OTHER = "https://cdn.example/manifest"
_IMAGE_TYPE = "application/vnd.oci.image.manifest.v1+json"
_INDEX_TYPE = "application/vnd.oci.image.index.v1+json"
_CONFIG_TYPE = "application/vnd.oci.image.config.v1+json"
_ARCH = "arm64"


def _json(value: object) -> bytes:
    """Produce the exact payload whose content digest the registry advertises."""
    return json.dumps(value).encode()


def _digest(data: bytes) -> str:
    """Name the same bytes in descriptors and fake response routes."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _fixture(*, architecture: str = _ARCH, variant: str | None = None):
    """Return one image manifest, configuration, and their anonymous routes."""
    config = {"os": "linux", "architecture": architecture, "config": {"Labels": {"kit": "yes"}}}
    if variant is not None:
        config["variant"] = variant
    payload = _json(config)
    manifest = {
        "schemaVersion": 2,
        "mediaType": _IMAGE_TYPE,
        "layers": [],
        "config": {"mediaType": _CONFIG_TYPE, "digest": _digest(payload), "size": len(payload)},
    }
    image = _json(manifest)
    return (
        image,
        payload,
        {f"{_API}/manifests/current": image, f"{_API}/blobs/{_digest(payload)}": payload},
    )


def _serve(monkeypatch, routes: dict):
    """Record all network requests and provide only explicitly allowed fake responses."""
    calls = []

    def open_url(request, *, timeout):
        assert timeout == registry._TIMEOUT
        assert urlsplit(request.full_url).scheme == "https"
        calls.append(request)
        result = routes[request.full_url]
        if isinstance(result, list):
            result = result.pop(0)
        if isinstance(result, Exception):
            raise result
        return BytesIO(result)

    monkeypatch.setattr(registry, "_open_url", open_url)
    return calls


def test_tag_is_pinned_without_pulling_layers(monkeypatch) -> None:
    image, payload, routes = _fixture()
    calls = _serve(monkeypatch, routes)
    pinned, manifest, config = registry.read_image(_REF, None, _ARCH)
    assert pinned == f"{_HOST}/{_REPO}@{_digest(image)}"
    assert manifest == json.loads(image)
    assert config == json.loads(payload)
    assert len(calls) == 2
    assert all(not call.get_header("Authorization") for call in calls)


@pytest.mark.parametrize("embedded", [False, True])
def test_root_digest_is_checked(monkeypatch, embedded: bool) -> None:
    image, _, routes = _fixture()
    expected = _digest(image)
    routes[f"{_API}/manifests/{expected}"] = image
    _serve(monkeypatch, routes)
    ref = f"{_HOST}/{_REPO}@{expected}" if embedded else _REF
    pinned, _, _ = registry.read_image(ref, None if embedded else expected, _ARCH)
    assert pinned.endswith(f"@{expected}")
    routes[f"{_API}/manifests/{expected}"] = image + b" "
    with pytest.raises(ValueError, match="digest mismatch"):
        registry.read_image(ref, None if embedded else expected, _ARCH)


def test_index_selects_exact_supported_platform(monkeypatch) -> None:
    image, _, routes = _fixture(variant="v8")
    descriptor = {
        "mediaType": _IMAGE_TYPE,
        "digest": _digest(image),
        "size": len(image),
        "platform": {"os": "linux", "architecture": _ARCH, "variant": "v8"},
    }
    index = {
        "schemaVersion": 2,
        "mediaType": _INDEX_TYPE,
        "manifests": [
            descriptor,
            descriptor | {"platform": {"os": "unknown", "architecture": "unknown"}},
        ],
    }
    routes[f"{_API}/manifests/current"] = _json(index)
    routes[f"{_API}/manifests/{_digest(image)}"] = image
    _serve(monkeypatch, routes)
    pinned, _, _ = registry.read_image(_REF, None, _ARCH)
    assert pinned.endswith(f"@{_digest(image)}")
    index["manifests"].append(descriptor)
    routes[f"{_API}/manifests/current"] = _json(index)
    with pytest.raises(ValueError, match="found 2"):
        registry.read_image(_REF, None, _ARCH)


@pytest.mark.parametrize("variant", ["v9", "v7"])
def test_unsupported_arm_variant_is_not_guessed(monkeypatch, variant: str) -> None:
    _, _, routes = _fixture(variant=variant)
    _serve(monkeypatch, routes)
    with pytest.raises(ValueError, match="not linux/arm64"):
        registry.read_image(_REF, None, _ARCH)


def test_config_integrity_is_checked(monkeypatch) -> None:
    _, payload, routes = _fixture()
    routes[f"{_API}/blobs/{_digest(payload)}"] = payload + b" "
    _serve(monkeypatch, routes)
    with pytest.raises(ValueError, match="digest mismatch"):
        registry.read_image(_REF, None, _ARCH)


def test_anonymous_bearer_auth_uses_pull_scope_only(monkeypatch) -> None:
    image, payload, routes = _fixture()
    challenge = f'Bearer realm="{_AUTH}",service="registry.example",scope="repository:wrong:push"'
    unauthorized = HTTPError(
        f"{_API}/manifests/current", 401, "Unauthorized", {"WWW-Authenticate": challenge}, BytesIO()
    )
    routes[f"{_API}/manifests/current"] = [unauthorized, image]
    calls = []

    def open_url(request, *, timeout):
        calls.append(request)
        if request.full_url.startswith(_AUTH):
            assert request.get_header("Authorization") is None
            assert parse_qs(urlsplit(request.full_url).query)["scope"] == [
                f"repository:{_REPO}:pull"
            ]
            return BytesIO(_json({"token": "anonymous-pull-token"}))
        result = routes[request.full_url]
        if isinstance(result, list):
            result = result.pop(0)
        if isinstance(result, Exception):
            raise result
        return BytesIO(result)

    monkeypatch.setattr(registry, "_open_url", open_url)
    registry.read_image(_REF, None, _ARCH)
    assert len(calls) == 4
    assert calls[-1].full_url.endswith(_digest(payload))
    assert all(
        call.get_header("Authorization") == "Bearer anonymous-pull-token" for call in calls[2:]
    )


@pytest.mark.parametrize(
    "challenge", ['Basic realm="private"', 'Bearer realm="http://auth.example"']
)
def test_private_or_cleartext_auth_is_not_attempted(monkeypatch, challenge: str) -> None:
    failure = HTTPError(
        f"{_API}/manifests/current", 401, "Unauthorized", {"WWW-Authenticate": challenge}, BytesIO()
    )
    calls = _serve(monkeypatch, {f"{_API}/manifests/current": failure})
    with pytest.raises(ValueError):
        registry.read_image(_REF, None, _ARCH)
    assert len(calls) == 1


def test_redirects_refuse_http_and_strip_cross_host_tokens() -> None:
    request = Request(f"{_API}/manifests/current", headers={"Authorization": "Bearer token"})
    handler = registry._HTTPSRedirect()
    with pytest.raises(ValueError, match="HTTPS"):
        handler.redirect_request(request, None, 302, "Found", {}, "http://registry.example/blob")
    redirected = handler.redirect_request(request, None, 302, "Found", {}, _OTHER)
    assert redirected.get_header("Authorization") is None
    redirected = handler.redirect_request(
        request, None, 302, "Found", {}, f"{_API}/manifests/pinned"
    )
    assert redirected.get_header("Authorization") == "Bearer token"


@pytest.mark.parametrize("value", [b"[1]", b"not-json", b"{\xff}"])
def test_malformed_objects_fail_with_source(monkeypatch, value: bytes) -> None:
    _serve(monkeypatch, {f"{_API}/manifests/current": value})
    with pytest.raises(ValueError, match="OCI JSON"):
        registry.read_image(_REF, None, _ARCH)


def test_reads_are_bounded_and_network_errors_explained(monkeypatch) -> None:
    monkeypatch.setattr(registry, "_MAX_BYTES", 8)
    routes = {f"{_API}/manifests/current": b"a" * 9}
    _serve(monkeypatch, routes)
    with pytest.raises(ValueError, match="exceeds 8"):
        registry.read_image(_REF, None, _ARCH)
    routes[f"{_API}/manifests/current"] = URLError("offline")
    with pytest.raises(ValueError, match="offline"):
        registry.read_image(_REF, None, _ARCH)


@pytest.mark.parametrize(
    "ref",
    [
        "http://registry.example/image",
        "name@",
        "name@md5:bad",
        "registry.example/team/../bad",
        "registry.example?/image",
        " registry.example/image",
    ],
)
def test_invalid_references_fail_before_network(ref: str, monkeypatch) -> None:
    calls = _serve(monkeypatch, {})
    with pytest.raises(ValueError):
        registry.read_image(ref, None, _ARCH)
    assert not calls


def test_docker_hub_shorthand_uses_registry_api() -> None:
    assert registry._reference("ubuntu", None) == ("docker.io", "library/ubuntu", "latest", None)
    assert registry._reference("sbx/codex:latest", None) == (
        "docker.io",
        "sbx/codex",
        "latest",
        None,
    )
