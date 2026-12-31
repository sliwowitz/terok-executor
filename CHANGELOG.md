# Changelog

## v0.6.1 — Secondary Phase Modulator

* fix: start an agent on an exposed login without a provider handle in https://github.com/terok-ai/terok-executor/pull/632

**Full Changelog**: https://github.com/terok-ai/terok-executor/compare/v0.6.0...v0.6.1

## v0.6.0 — Babel

- **Breaking:** a container start never resets, cleans or clones again into a workspace that has content. A caller authorizes one initial clone into an empty workspace, and the Git reset mode is gone. Rebuild the agent and project images: images of earlier releases do not start ([#618](https://github.com/terok-ai/terok-executor/pull/618)).
- **Breaking:** new images install OpenCode 2, which has its own folders for settings, history and state. Nothing is copied from the folders of OpenCode 1. The build reports the agents whose folders have a version ([#615](https://github.com/terok-ai/terok-executor/pull/615), [#624](https://github.com/terok-ai/terok-executor/pull/624)).
- **Breaking:** the roster key `capabilities.add_dir` and `Agent.supports_add_dir` are gone. Remove the key from your own agent definitions. Claude gets its access to `/` through managed settings, so it no longer asks at each start, and only in unrestricted tasks ([#610](https://github.com/terok-ai/terok-executor/pull/610)).
- **Breaking:** the deprecated `--gpu` flag and `gpu=` argument are gone. Use `--gpus all`, or name the vendors ([#628](https://github.com/terok-ai/terok-executor/pull/628)).
- **Breaking:** terok-sandbox 0.8, with its rules for vault tokens over TCP and for ports, private ranges and DNS servers ([#622](https://github.com/terok-ai/terok-executor/pull/622)).
- A caller can give each project its own agent folders and keep one stored login. The login file that Claude and Codex read holds a token of the task, not a shared marker ([#622](https://github.com/terok-ai/terok-executor/pull/622)).
- The firewall opens the hosts of a provider whose login is exposed to the task. `vault clean --mounts DIR` cleans the folders under `DIR` ([#622](https://github.com/terok-ai/terok-executor/pull/622)).
- Vibe reads its account and plan through the vault, so it no longer raises a firewall prompt for `console.mistral.ai` ([#627](https://github.com/terok-ai/terok-executor/pull/627)).
- The bundled instructions tell an agent to put standalone files in the shared directory, when the task has one ([#619](https://github.com/terok-ai/terok-executor/pull/619)).
- The ACP proxy uses `agent-client-protocol` 1.1 and forwards `session/delete` and `logout` ([#608](https://github.com/terok-ai/terok-executor/pull/608)). With 1.2 it forwards the quota messages too ([#629](https://github.com/terok-ai/terok-executor/pull/629)).
- New images install yq 4.55.1 and SonarScanner 8.5.0 ([#629](https://github.com/terok-ai/terok-executor/pull/629)).
- A launch can set the size of `/dev/shm` ([#617](https://github.com/terok-ai/terok-executor/pull/617)).
- Fix: with a provider that has no stored credential, every task start after the first one failed with a `PermissionError` ([#614](https://github.com/terok-ai/terok-executor/pull/614)).
- The security guide says that a task can use the keys and logins that the vault serves to it, on its own upstream too ([#612](https://github.com/terok-ai/terok-executor/pull/612)).

**Full Changelog**: https://github.com/terok-ai/terok-executor/compare/v0.5.1...v0.6.0

## v0.5.1 — A Man Alone

- **Breaking:** the auth mode `oauth` is now `login`. The mode runs the vendor's own login
  in a container, and for Vibe that login is not OAuth. `AuthProvider.supports_login`,
  `Authenticator.prepare_login()` and `prepare_login_session()` replace the `oauth` names.
  A roster file that still says `oauth` keeps loading ([#581](https://github.com/terok-ai/terok-executor/pull/581)).
- **Breaking:** remove `image.user_snippet_inline` and `image.user_snippet_file` from the
  `config.yml` schema; a Dockerfile snippet is set per project. A `config.yml` that sets
  either key fails validation ([#577](https://github.com/terok-ai/terok-executor/pull/577)).
- **Breaking:** the desktop keyring names of terok-sandbox 0.7.0:
  `credentials.use_desktop_keyring`, the tiers `desktop-keyring` and `session-cache`, and
  `vault passphrase to-desktop-keyring`. The old names are not read ([#560](https://github.com/terok-ai/terok-executor/pull/560)).
- **Breaking:** headless runs have no turn limit; `--timeout` bounds them. `--max-turns`,
  the `max_turns` fields and `headless.max_turns_flag` in a roster file are gone. Streamed
  agent output is terminal-safe ([#593](https://github.com/terok-ai/terok-executor/pull/593)).
- Wayland desktop modes: `none`, `wl-mitm` and `wl-direct` pass through the launch pipeline
  to the sandbox, and `setup selinux` takes `--with-wayland` and `--with-wayland-direct`
  ([#595](https://github.com/terok-ai/terok-executor/pull/595)).
- Vibe: browser sign-in as its `login` mode ([#581](https://github.com/terok-ai/terok-executor/pull/581)); the native model catalog through the
  vault ([#579](https://github.com/terok-ai/terok-executor/pull/579)); sessions captured through Vibe's own hooks, with the transcripts left
  where Vibe keeps them ([#580](https://github.com/terok-ai/terok-executor/pull/580)); task instructions mounted read-only as Vibe's
  `AGENTS.md`, so they arrive as system context ([#588](https://github.com/terok-ai/terok-executor/pull/588)); and an installation for the task
  user with uv, which Vibe can update itself ([#576](https://github.com/terok-ai/terok-executor/pull/576)).
- `claude` and `terok-claude-acp` refuse to start without a credential and a route to the
  provider, and name `terok auth claude` ([#582](https://github.com/terok-ai/terok-executor/pull/582)).
- Add Opper (opper.ai) as a commercial LLM provider, driven through OpenCode ([#565](https://github.com/terok-ai/terok-executor/pull/565)).
- The shell greeter of a task lists the agents that ran in it before ([#575](https://github.com/terok-ai/terok-executor/pull/575)).
- `SharedMountStorageInfo.measure(path)` and `label_for(name)` measure one shared mount at
  a time ([#571](https://github.com/terok-ai/terok-executor/pull/571)).
- What the host writes for a task is separate from what the task may write: inputs are
  mounted read-only, credential files are snapshotted into host-owned inputs, and shared
  vendor files are read without following links ([#591](https://github.com/terok-ai/terok-executor/pull/591)). Task input mounts and the host
  paths of a roster file are validated ([#592](https://github.com/terok-ai/terok-executor/pull/592)).
- The L0 image creates `/home/dev/.config` before it sets the ownership of the home
  directory, so a nested configuration mount no longer leaves a root-owned parent
  ([#595](https://github.com/terok-ai/terok-executor/pull/595)).
- Python 3.15 is supported.

**Full Changelog**: https://github.com/terok-ai/terok-executor/compare/v0.5.0...v0.5.1

## v0.5.0 — At Your Service

- Own executor setup receipts and compose readiness checks downward.
- Resolve host tools from the current launch environment.
- Serialize setup and uninstall with the other packages.

## What's Changed
* feat(codex): reach the vault over its in-container TLS bridge in https://github.com/terok-ai/terok-executor/pull/552
* fix: complete host tool selection in executor in https://github.com/terok-ai/terok-executor/pull/555


**Full Changelog**: https://github.com/terok-ai/terok-executor/compare/v0.4.0...v0.5.0

## v0.4.0 — Past Prologue

## What's Changed
* fix(acp): migrate to agent-client-protocol 0.11 (ACP schema 1.16) in https://github.com/terok-ai/terok-executor/pull/460
* fix(vault): stop flagging glab's settings-only config.yml as a leaked credential in https://github.com/terok-ai/terok-executor/pull/464
* feat(instructions): render the bundled default per package family in https://github.com/terok-ai/terok-executor/pull/465
* feat(gpu): device-grant selectors pass through (sandbox gpu-device-grants chain) in https://github.com/terok-ai/terok-executor/pull/479
* feat(tmux): show the host-written review-lag warning in the container status line in https://github.com/terok-ai/terok-executor/pull/489
* feat!: simplify custom LLM providers in https://github.com/terok-ai/terok-executor/pull/525
* fix(l0): git over HTTP/1.1 on Ubuntu 24.04 bases in https://github.com/terok-ai/terok-executor/pull/538
* fix: route Codex Apps authentication through vault in https://github.com/terok-ai/terok-executor/pull/544


**Full Changelog**: https://github.com/terok-ai/terok-executor/compare/v0.3.1...v0.4.0

## v0.3.1 — You Exist Here

* Shared credential files permissions for glab, https://github.com/terok-ai/terok-executor/pull/437
* Resilient gate restart after upgrade, https://github.com/terok-ai/terok-executor/pull/440

**Full Changelog**: https://github.com/terok-ai/terok-executor/compare/v0.3.0...v0.3.1

## v0.3.0 — The Celestial Temple

* Codex device-code login, https://github.com/terok-ai/terok-executor/pull/410
* Mount glab's config writable, https://github.com/terok-ai/terok-executor/pull/412
* Dim unusable agents in `hilfe`, list candidate providers by protocol, https://github.com/terok-ai/terok-executor/pull/411
* Container workspace default, and start/stop/rm verbs, https://github.com/terok-ai/terok-executor/pull/421
* API-key extractor for OpenRouter, https://github.com/terok-ai/terok-executor/pull/428
* Expose --passphrase-tier and declare the setup invocation, https://github.com/terok-ai/terok-executor/pull/429

**Full Changelog**: https://github.com/terok-ai/terok-executor/compare/v0.2.1...v0.3.0

## v0.2.2 — We are constantly searching

## What's Changed
* Codex device-code login UI fix, https://github.com/terok-ai/terok-executor/pull/410
* Fix `glab` config permissions, https://github.com/terok-ai/terok-executor/pull/412
* Dim unusable agents, list candidate providers by protocol in `hilfe`, https://github.com/terok-ai/terok-executor/pull/411

**Full Changelog**: https://github.com/terok-ai/terok-executor/compare/v0.2.1...v0.2.2

## v0.2.1 — Locks and Hooks

Hotfix for supervisor restart [#406](https://github.com/terok-ai/terok-executor/pull/406)

**Full Changelog**: https://github.com/terok-ai/terok-executor/compare/v0.2.0...v0.2.1

## v0.2.0 — Emissary, Part II

## What's Changed
* Jinja-templated agent wrappers + instruction-injection, https://github.com/terok-ai/terok-executor/pull/392
* Suppor LLM providers × agents combinations, https://github.com/terok-ai/terok-executor/pull/393, https://github.com/terok-ai/terok-executor/pull/396
* Provider-aware Pi git identity, https://github.com/terok-ai/terok-executor/pull/397
* terok-sandbox vault lock and SSH routing, https://github.com/terok-ai/terok-executor/pull/403, https://github.com/terok-ai/terok-executor/pull/402

**Full Changelog**: https://github.com/terok-ai/terok-executor/compare/v0.1.0...v0.2.0

## v0.1.0 — The Emissary

**First public PyPi release**

## What's Changed

* rewrite proxy + probe on top of typed ACP SDK, https://github.com/terok-ai/terok-executor/pull/348
* add Pi coding agent to the roster, https://github.com/terok-ai/terok-executor/pull/370
* seed initial prompt through the right argv surface per provider, https://github.com/terok-ai/terok-executor/pull/380
* per-container supervisor sidecar; drop --root install path, https://github.com/terok-ai/terok-executor/pull/384


**Full Changelog**: https://github.com/terok-ai/terok-executor/compare/v0.0.148...v0.1.0
