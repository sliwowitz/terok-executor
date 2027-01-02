# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Read and pin public OCI image metadata without pulling layers or host credentials."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import SplitResult, parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    build_opener,
    parse_http_list,
    parse_keqv_list,
)

_DOCKER_REGISTRY = "docker.io"
_DOCKER_API = "registry-1.docker.io"
_MAX_BYTES = 16 * 1024 * 1024
_TIMEOUT = 30
_IMAGE_TYPES = {
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
}
_INDEX_TYPES = {
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
}
_CONFIG_TYPES = {
    "application/vnd.oci.image.config.v1+json",
    "application/vnd.docker.container.image.v1+json",
}
_ACCEPT = ", ".join(sorted(_IMAGE_TYPES | _INDEX_TYPES))
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
_REPOSITORY = re.compile(r"[a-z0-9]+(?:[._-]+[a-z0-9]+)*(?:/[a-z0-9]+(?:[._-]+[a-z0-9]+)*)*\Z")
_TAG = re.compile(r"[\w][\w.-]{0,127}\Z", re.ASCII)


def read_image(
    ref: str, digest: str | None, architecture: str
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Return a platform-pinned reference, image manifest and image configuration.

    Support anonymous HTTPS OCI/Docker schema-2 images, optionally behind one
    image index. Validate each supplied descriptor against its downloaded bytes.
    Only Linux amd64 and arm64 (absent/v8 variant) are selected; ambiguity fails.
    No image layers, Docker credentials, hooks or image code are accessed.
    """
    if architecture not in {"amd64", "arm64"}:
        raise ValueError(f"Unsupported Kit image architecture: {architecture!r}")
    registry, repository, selector, expected = _reference(ref, digest)
    client = _Registry(registry, repository)
    manifest, actual = client.object(f"manifests/{selector}", expected)
    if manifest.get("mediaType") in _INDEX_TYPES:
        if manifest.get("schemaVersion") != 2 or not isinstance(manifest.get("manifests"), list):
            raise ValueError(f"{ref}: malformed OCI image index")
        candidates = [
            entry
            for entry in manifest.get("manifests", [])
            if isinstance(entry, dict) and _platform(entry.get("platform"), architecture)
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"{ref}: expected one linux/{architecture} image, found {len(candidates)}"
            )
        descriptor = candidates[0]
        actual = _sha256(descriptor.get("digest"))
        manifest, actual = client.object(f"manifests/{actual}", actual, descriptor.get("size"))
    if manifest.get("schemaVersion") != 2 or manifest.get("mediaType") not in _IMAGE_TYPES:
        raise ValueError(f"{ref}: unsupported image manifest (nested indexes are not supported)")
    if not isinstance(manifest.get("layers"), list):
        raise ValueError(f"{ref}: image manifest has no layer descriptors")
    config_descriptor = manifest.get("config")
    if (
        not isinstance(config_descriptor, dict)
        or config_descriptor.get("mediaType") not in _CONFIG_TYPES
    ):
        raise ValueError(f"{ref}: unsupported image configuration descriptor")
    config_digest = _sha256(config_descriptor.get("digest"))
    config, _ = client.object(
        f"blobs/{config_digest}", config_digest, config_descriptor.get("size")
    )
    if not _platform(config, architecture):
        raise ValueError(f"{ref}: image configuration is not linux/{architecture}")
    return f"{registry}/{repository}@{actual}", manifest, config


def _reference(ref: str, digest: str | None) -> tuple[str, str, str, str | None]:
    """Resolve ordinary OCI references without accepting URLs or credential syntax."""
    if not ref or ref != ref.strip() or "://" in ref or ref.count("@") > 1:
        raise ValueError(f"Invalid OCI image reference: {ref!r}")
    name, _, embedded = ref.partition("@")
    expected = _sha256(digest) if digest is not None else None
    if embedded:
        if expected is not None and expected != _sha256(embedded):
            raise ValueError(f"Conflicting OCI image digests: {ref}")
        expected = _sha256(embedded)
    elif "@" in ref:
        raise ValueError(f"Missing OCI image digest: {ref}")
    first, sep, remainder = name.partition("/")
    if sep and ("." in first or ":" in first or first == "localhost"):
        registry, repository = first, remainder
    else:
        registry, repository = _DOCKER_REGISTRY, name
    repository, colon, tag = (
        repository.rpartition(":") if ":" in repository else (repository, "", "")
    )
    if not _REPOSITORY.fullmatch(repository) or (colon and not _TAG.fullmatch(tag)):
        raise ValueError(f"Invalid OCI repository or tag: {ref!r}")
    if registry == _DOCKER_REGISTRY and "/" not in repository:
        repository = f"library/{repository}"
    endpoint = _https_url(f"https://{registry}")
    if endpoint.netloc != registry or endpoint.path or endpoint.query:
        raise ValueError(f"Invalid OCI registry: {registry!r}")
    return registry, repository, expected or tag or "latest", expected


def _platform(value: Any, architecture: str) -> bool:
    """Match one supported platform without guessing from annotations or host paths."""
    return (
        isinstance(value, dict)
        and value.get("os") == "linux"
        and value.get("architecture") == architecture
        and value.get("variant", "") in ({"", "v8"} if architecture == "arm64" else {""})
    )


def _sha256(value: Any) -> str:
    """Require a concrete supported content digest."""
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ValueError(f"Expected a sha256 OCI digest, got {value!r}")
    return value


@dataclass
class _Registry:
    """One anonymous registry session, with any acquired token confined to this pull."""

    host: str
    repository: str
    token: str | None = field(default=None, repr=False)

    def object(
        self, path: str, expected: str | None, size: int | None = None
    ) -> tuple[dict[str, Any], str]:
        """Download a bounded JSON object and verify its content-addressed descriptor."""
        host = _DOCKER_API if self.host == _DOCKER_REGISTRY else self.host
        url = f"https://{host}/v2/{self.repository}/{path}"
        try:
            data = _download(url, self.token)
        except HTTPError as exc:
            challenge = exc.headers.get("WWW-Authenticate", "")
            exc.close()
            if exc.code != 401:
                raise ValueError(f"Cannot read OCI object {url}: HTTP {exc.code}") from exc
            self.token = _bearer_token(challenge, self.repository)
            try:
                data = _download(url, self.token)
            except HTTPError as retry:
                retry.close()
                raise ValueError(f"Cannot read OCI object {url}: HTTP {retry.code}") from retry
        actual = f"sha256:{hashlib.sha256(data).hexdigest()}"
        if expected is not None and actual != expected:
            raise ValueError(
                f"OCI digest mismatch for {url}: expected {expected}, received {actual}"
            )
        if size is not None and (type(size) is not int or size != len(data)):
            raise ValueError(f"OCI descriptor size mismatch for {url}")
        return _json_object(data, url), actual


def _bearer_token(challenge: str, repository: str) -> str:
    """Obtain a pull-only bearer anonymously; never consult the operator's auth files."""
    scheme, _, parameters = challenge.partition(" ")
    if scheme.lower() != "bearer":
        raise ValueError("OCI registry requires unsupported authentication (anonymous Bearer only)")
    fields = parse_keqv_list(parse_http_list(parameters))
    realm = _https_url(fields.get("realm", ""))
    query = [
        (key, value) for key, value in parse_qsl(realm.query) if key not in {"scope", "service"}
    ]
    query.append(("scope", f"repository:{repository}:pull"))
    if fields.get("service"):
        query.append(("service", fields["service"]))
    url = urlunsplit(realm._replace(query=urlencode(query)))
    try:
        result = _json_object(_download(url), realm.netloc)
    except HTTPError as exc:
        exc.close()
        raise ValueError(f"Anonymous OCI authentication failed: HTTP {exc.code}") from exc
    token = result.get("token") or result.get("access_token")
    if not isinstance(token, str) or not token or any(c in token for c in "\r\n"):
        raise ValueError("Anonymous OCI authentication returned no usable token")
    return token


def _download(url: str, token: str | None = None) -> bytes:
    """Read at most the metadata budget, retaining 401 challenges for the caller."""
    _https_url(url)
    headers = {"Accept": _ACCEPT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with _open_url(Request(url, headers=headers), timeout=_TIMEOUT) as response:
            data = response.read(_MAX_BYTES + 1)
    except HTTPError:
        raise
    except (OSError, URLError) as exc:
        raise ValueError(f"Cannot read OCI metadata from {url}: {exc}") from exc
    if len(data) > _MAX_BYTES:
        raise ValueError(f"OCI metadata exceeds {_MAX_BYTES} bytes: {url}")
    return data


def _json_object(data: bytes, source: str) -> dict[str, Any]:
    """Require an object rather than silently accepting a different JSON shape."""
    try:
        result = json.loads(data)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid OCI JSON from {source}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"OCI JSON must be an object: {source}")
    return result


def _https_url(url: str) -> SplitResult:
    """Require an HTTPS endpoint without embedded credentials or fragment syntax."""
    if any(character.isspace() or character == "\0" for character in url):
        raise ValueError(f"Invalid OCI endpoint: {url!r}")
    parsed = urlsplit(url)
    port = parsed.port  # Access validates a supplied port before opening a connection.
    if (
        port == 0
        or parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.fragment
    ):
        raise ValueError(f"OCI endpoints must use HTTPS without embedded credentials: {url!r}")
    return parsed


class _HTTPSRedirect(HTTPRedirectHandler):
    """Refuse downgrade redirects and do not forward a registry token to another host."""

    def redirect_request(
        self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Request | None:
        """Validate the redirect before urllib opens it."""
        target = _https_url(newurl)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and target.netloc != urlsplit(req.full_url).netloc:
            redirected.remove_header("Authorization")
        return redirected


def _open_url(request: Request, *, timeout: int) -> Any:
    """Open using the HTTPS-only redirect policy (a single mock seam for unit tests)."""
    return build_opener(_HTTPSRedirect()).open(request, timeout=timeout)
