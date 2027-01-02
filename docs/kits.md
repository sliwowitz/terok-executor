# Experimental Kit mixins

The experimental Kit path composes published **schema version 3 mixins** onto
an executor-owned workload image. It is not a Docker Sandbox replacement or a
Kit conformance claim: the resulting task follows terok's security and
credential model. Enable experimental features before building or launching a
Kit-backed task.

## Try Codex

After normal host setup, add this to the operator's `config.yml`:

```yaml
experimental: true
image:
  kit: codex
  agents: codex
```

In a disposable checkout, with a working broker:

```bash
terok-executor build
terok-executor auth codex             # skip if already configured
terok-executor run codex --interactive --no-gate --workspace "$PWD"
```

The workspace is a **live**, writable bind at `/workspace`; this example does
not clone or initialize Git. Omit the bind to keep the checkout out of the
container. Optional `--volume HOST:DEST:ro` binds are also operator choices,
not requests that an upstream Kit can make on a host path.

The included `resources/kits/codex.yaml` selects the published Codex CLI
0.180.0 and ACP 2.18.0 by digest. To try another revision, copy the file,
update the references and digests, and point `image.kit` at its absolute path.
An edit changes the build tag. If you track a floating tag instead, request
an explicit rebuild to fetch new metadata. Existing tasks keep their image's
resolved plan. Credentials and private settings do not belong in Kit arguments,
which can appear in the image.

## What stays native

The Kit supplies files, versions, declared capabilities and hooks. The
executor supplies L0, the L1 workload, launch and resume commands, agent
instrumentation and broker adapters. For an agent provided by the Kit, its
native installer is skipped, not run a second time. Other selected agents keep
their native installers (`image.agents` defaults to all). Generic mixins can
contribute tools, storage, lifecycle and ACP without a roster entry. That does
not automatically teach the task runner a new agent's headless CLI.

Codex requires the `agent` login at `/home/agent`, the default for Kit builds.
The installed executable lives under `~/.codex`. Mounting the native profile
there would hide it, so the shared profile uses `CODEX_HOME=/var/lib/terok/codex`
instead. Tasks get separate package and daemon directories, synthetic login
state and read-only routing settings. The CLI shim applies routing per
invocation, including ACP's app-server. It takes model and reasoning defaults
from the upstream hook only when not set by the user. It does not import the
publisher's unrestricted approval settings or desktop notification hooks.
For the published Codex ACP adapter, the guest passes instructions and the
selected provider through `CODEX_CONFIG`, not legacy command-line options.
The task's permission choice sets the initial ACP mode to `workspace-write`
or `agent-full-access`; it is not a permanent restriction on editor choices.
Other Kit agents do not inherit native profile mounts without a reviewed
layout. Sealed mode still isolates managed profile data.

The authorization boundary is the task, not the client binary. A Kit request
does not grant a provider account. Any client in a task can use the services
granted to that task. There is no automatic raw-secret fallback and no
intercepting HTTP proxy. Review the warnings below before trusting a publisher
or mounting data.

## Accepted sources

A local YAML set selects published mixins and their create-time arguments:

```yaml
schemaVersion: "3"
kind: set
displayName: My agent tools
kits:
  - ref: registry.example.org/tools/agent:1.0
    # Optional: pin the published index or manifest with a sha256 digest.
    args:
      model: small
```

The registry must permit anonymous HTTPS pulls. Docker Hub shorthand names are
accepted. The resolver selects the current Linux `amd64` or `arm64` image,
verifies index, selected manifest and config digests and descriptor sizes, and
returns an immutable selected-manifest reference for each source. It reads no
Docker credential files and executes no host commands. Image layers are fetched
later by the normal image builder, not by metadata resolution.

A local declaration-only `kind: mixin` can instead contribute capabilities,
arguments and explicit `provides`. Local Dockerfile/build recipes, workload
images, nested registry indexes, and private-registry authentication are not
implemented. Published recipe fields are retained provenance, not instructions
to fetch or rebuild their original inputs.

Sets form a closed dependency universe: `requires`, `integrates`, `conflicts`
and versions are checked before hooks can run. Dependency order determines
composition order. A requirement never installs a missing tool automatically.
For a custom native base, declare its actual available tools explicitly rather
than assuming a requirement is already satisfied.

## Resolution API

```python
from pathlib import Path

from terok_executor.kits import resolve_kit

plan = resolve_kit(
    Path("tools.yaml"),
    base_provides={"coreutils": "", "jq": "", "glibc": "2.39"},
    base_env={"HOME": "/home/agent", "PATH": "/usr/local/bin:/usr/bin:/bin"},
)
```

`base_provides` and `base_env` are caller-supplied facts about the chosen image,
not discovery from the host. A mixin that adds `PATH` requires the base's actual
`PATH`; entries are appended and deduplicated. Other conflicting image
environment values fail. Create-time argument exports may override image
defaults but must agree with one another. Standalone mixin `USER`, `CMD`,
`ENTRYPOINT` and working-directory settings do not replace the native workload
settings. OCI `VOLUME` metadata is rejected; use the supported Kit storage
requests instead. OCI exposed ports and labels are not copied as runtime
configuration.

The returned plan contains immutable image references, environment, providers,
ACP endpoints, lifecycle contributions, network requests and storage requests.
Every capability selection records its source, descriptor position, decision
and reason; skipped optional requests also produce warnings. Requested
credential service names are candidates for the native broker, **not evidence
that credentials were delivered**. Network grants similarly remain requests
for the caller to authorize.

Create arguments support literal strings, defaults, required values, enums,
environment exports and a conservative regex subset. Published build arguments
cannot be changed. `${{ kit.args.NAME }}` references resolve first; subsequent
`${{ kit.env.NAME }}` references use only the composed guest environment.
Shell variables such as `$HOME` remain untouched. Whole argument references
can become booleans or integers. Floating-point scalar conversion, templated
mapping keys and regex features outside the supported subset are not
implemented; these limits are not full Kit authoring-schema equivalence.

## Capability boundary

Names below omit the `com.docker.sandbox/` prefix. Optional groups are selected
atomically: one unsupported member skips the entire group. An unsupported
required request fails rather than being reported as functional support.

| Request | Experimental treatment |
| --- | --- |
| `lifecycle@1` | Preserve ordered install/startup commands, explicit users, environment allowlists and inline files. String commands become `sh -c`; argv commands remain argv. Background supervision and interactive launch tails are not implemented. |
| `acp@1` | Preserve complete commands and endpoint environment for protocol major 1. Endpoints without a composed agent provider are ignored with a warning. Attach uses the running task's image metadata and stdio transport. |
| `volume@1` | Task-scoped directory backing; no tmpfs or capacity guarantee. |
| `host-mount@1` | Operator-managed directory backing shared by consumed repository and guest destination, not arbitrary descriptor-selected host paths. |
| `network-policy@1`, `network-policy@2` | Union install/runtime allow-host requests using native wildcard matching. Deny rules, HTTP methods/paths and phase isolation are not enforced; an explicit warning marks this security adaptation. Localhost and global-wildcard requests are omitted with a warning, not translated into native host-service access. |
| `credential@1` | Not selected. Optional requests expose service candidates for native authentication; required stock delivery fails. |
| Context, skills, open-URL and other capabilities | Not implemented: optional requests/groups are skipped; required requests fail. |

This makes some Kits runnable under native facilities, not every published
agent self-authenticating. A skipped credential or context group can still be
essential to a particular agent's useful operation. There is no generic promise
that unknown provider authentication works merely because its name is recorded.
For example, the inspected Vibe mixin requires `agent-context@1` and is refused
by this first slice rather than accepted with its required behavior missing.

## Storage and lifecycle

Private volume backing belongs to the task. Host-mount backing is keyed by
repository plus destination, so changing a published version does not choose a
fresh directory. For local capability mixins, the canonical descriptor path is
the identity. Initial octal modes apply only when backing is first created;
existing permissions and contents are preserved. Storage requests cannot
replace the workspace, overlap its mounted backing, or obscure sandbox runtime
paths (including before those runtime mounts are added). A descendant of the
native unmounted workspace can hold Kit storage. Destinations containing mount
syntax delimiters such as `:` are unsupported. Nested Kit storage mounts are
ordered parent first.

Kit storage never bypasses native sealed isolation. Sealed mode copies backing
privately without write-back, so Kit host-sharing and persistence across task
recreation are not guaranteed there. Explicit warnings describe this mismatch
and any requested size that native directory backing cannot enforce. Required
tmpfs requests fail; optional ones are declined before claiming selection.

The resolver preserves install/startup boundaries and each hook's provenance;
the guest runner implements execution and readiness. These are guest programs
from the selected publisher, not host-side configuration callbacks. The
operator must trust the chosen content. The native image builder's flattened
filesystem copies also do not reproduce arbitrary OCI whiteout/deletion layer
composition; use additive mixins for this first implementation.
