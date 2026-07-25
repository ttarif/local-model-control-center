# Local Model Control Center

Local Model Control Center is a model-agnostic desktop control plane for one local OpenVINO GenAI model server. It provides:

- a GTK desktop app that auto-detects complete OpenVINO exports under `~/models`, exposes them in a model dropdown, and tunes server settings;
- a user-level `systemd` service;
- an OpenAI-compatible chat-completions API for OMP and other clients; and
- a small command-line helper for service operation and diagnostics.

Ornith 1.0 9B is the installed default, not a hard-coded application requirement. Complete exports under `~/models` are discovered at app startup. Selecting another export fills a derived API name that remains editable; save and explicitly restart the service to load it.

## Architecture

```text
Local Model Control Center (GJS/GTK)
        │ atomic JSON save                 explicit service action
        ▼                                  ▼
~/.config/local-model-control/       local-model-server.service
settings.json                              │
        │                                  ▼
        └──────────────────────► bin/local-model-server
                                           │ nightly Python + shared libraries
                                           ▼
                                  server/local_model_server.py
                                           │ OpenVINO GenAI VLMPipeline on GPU
                                           ▼
                                  selected model_dir (read-only)
                                           │
                         http://127.0.0.1:8011
                         ├── GET  /health
                         ├── GET  /v1/models
                         └── POST /v1/chat/completions
                                           ▲
                                           │ OpenAI chat-completions protocol
                                          OMP
```

The app and server are separate processes. Saving in the app atomically replaces the settings file; it does **not** hot-reload the model. Restart is a distinct, explicit action. The server reads settings and loads the model once at startup. Model weights and the nightly runtime live outside this repository and are never written by the app, installer, or uninstaller.

### Project layout

| Path | Purpose |
| --- | --- |
| `app/main.js` | GJS/GTK control-center entry point |
| `server/local_model_server.py` | OpenAI-compatible FastAPI server and OpenVINO pipeline |
| `bin/local-model-server` | Runtime environment and server launcher |
| `bin/local-modelctl` | `systemd`, health, and log helper |
| `config/default-settings.json` | Installed defaults and recovery reference |
| `config/settings-schema.json` | App field metadata and bounds |
| `packaging/*.in` | Per-user desktop and service templates |
| `install.sh`, `uninstall.sh` | Guarded per-user lifecycle scripts |

## Requirements

This checkout is configured for the established location:

```text
~/Projects/local-model-control-center
```

The install scripts refuse to operate from a different location, because the desktop entry and service contain absolute paths.

Runtime requirements:

1. A Linux desktop with a running user `systemd` manager.
2. GJS with GTK 4, libadwaita 1, and libsoup 3 introspection data for the control-center UI.
3. `curl` for `bin/local-modelctl health`.
4. An Intel GPU supported by the installed OpenVINO build.
5. The dated OpenVINO GenAI nightly bundle and Python environment described below.
6. A compatible OpenVINO GenAI model export. Put exports under `~/models` for automatic detection. An already configured compatible path elsewhere remains visible, and model files always remain outside this repository.

## Nightly OpenVINO runtime

The current server launcher deliberately targets this tested nightly build:

```text
~/openvino-nightly/openvino_genai_ubuntu24_2026.4.0.0.dev20260717_x86_64
~/openvino-nightly/venv/bin/python
```

`bin/local-model-server` exports the bundle's `python` directory through `PYTHONPATH`, exports `runtime/lib/intel64` through `LD_LIBRARY_PATH`, and then starts the server with the nightly virtual environment. The service depends on nightly OpenVINO GenAI scheduler, continuous-batching, compressed KV-cache, and sparse-attention APIs that may not exist or may have different behavior in a stable PyPI release. Do not silently substitute a stable `openvino-genai` package.

The virtual environment must provide the server's Python dependencies, including `fastapi` and `uvicorn`. The installer validates the configured bundle directory and Python executable but never downloads, upgrades, moves, or removes the runtime. To adopt another nightly, validate it against the selected model first and then deliberately update `bin/local-model-server`.

## Supported model contract

`model_dir` must identify a **complete local OpenVINO GenAI VLM export** loadable by:

```python
openvino_genai.VLMPipeline(model_dir, "GPU", ...)
```

A typical compatible export includes:

- `config.json`, `openvino_config.json`, and generation/preprocessor configuration;
- tokenizer metadata plus tokenizer and detokenizer OpenVINO IR files;
- `chat_template.jinja`;
- language-model and text-embedding `.xml`/`.bin` IR pairs; and
- the vision-embedding IR files required by that VLM architecture.

Use a single, internally consistent export produced by OpenVINO-supported conversion tooling. A directory containing only raw Hugging Face weights, only the language-model IR, a GGUF file, or an Ollama manifest does not satisfy this contract. The selected model must expose a chat template that accepts message arrays. Tool calling additionally requires a template that emits either JSON inside `<tool_call>...</tool_call>` or the supported `<function=...><parameter=...>...</parameter></function>` form. Reasoning separation expects `<think>...</think>` output.

`model_name` is the API identifier returned from `/v1/models` and response payloads. It is independent of the directory name. Keep it equal to the model ID configured in OMP. The server does not fetch models and never modifies the selected directory.

The API currently accepts text chat messages, streaming and non-streaming completions, sampling overrides, stop strings, OMP-style tools, and optional reasoning output. It serializes generation with a process lock, so it is optimized for one local interactive user rather than multi-tenant throughput.

## Install

From the established checkout:

```bash
cd ~/Projects/local-model-control-center
./install.sh
```

The default install enables the user service for future logins but does not start or restart it. To explicitly request a start after installation:

```bash
./install.sh --start
```

The installer is idempotent. Before replacing an existing service or desktop entry, it requires an exact generated match, the project's ownership marker, or the exact pre-marker service layout used by this installation. An unrelated file or symlink at a managed destination causes a safe failure. Symlinked components in the managed destination paths are also rejected rather than followed. Existing settings are always preserved.

### Installed artifacts

| Installed path | Behavior |
| --- | --- |
| `~/.local/share/applications/local-model-control-center.desktop` | Launches `gjs -m ~/Projects/local-model-control-center/app/main.js`; generated from the desktop template |
| `~/.config/systemd/user/local-model-server.service` | Runs `~/Projects/local-model-control-center/bin/local-model-server`; generated from the service template |
| `~/.config/systemd/user/default.target.wants/local-model-server.service` | Enablement symlink created and maintained by `systemctl --user enable` |
| `~/.config/local-model-control/settings.json` | Created mode `0600` from defaults only when absent; never overwritten by installation |
| Parent directories for the paths above | Created only when missing; not removed because they may contain unrelated user files |

No files are installed system-wide. The scripts must not be run with `sudo`. The project checkout, model directories, and `~/openvino-nightly` remain in place and are referenced rather than copied.

## Service and app usage

Launch **Local Model Control Center** from the application launcher, or run:

```bash
gjs -m ~/Projects/local-model-control-center/app/main.js
```

Use the app to choose an auto-detected model, edit its API name, select a profile, and tune generation or cache settings. Save first; then use the separate restart control when the new settings should take effect. Closing the app does not stop the server.

Service helper:

```bash
~/Projects/local-model-control-center/bin/local-modelctl status
~/Projects/local-model-control-center/bin/local-modelctl start
~/Projects/local-model-control-center/bin/local-modelctl stop
~/Projects/local-model-control-center/bin/local-modelctl restart
~/Projects/local-model-control-center/bin/local-modelctl health
~/Projects/local-model-control-center/bin/local-modelctl logs
```

Equivalent direct commands are `systemctl --user ... local-model-server.service` and `journalctl --user -u local-model-server.service`.

The server listens on `127.0.0.1:8011` by default. Keeping the host on loopback prevents other machines from reaching an unauthenticated API. Do not bind to a non-loopback address without adding a separately managed authentication and firewall layer.

## Settings and performance tradeoffs

The canonical settings file is:

```text
~/.config/local-model-control/settings.json
```

The app's controls and limits come from `config/settings-schema.json`; `config/default-settings.json` is the complete startup shape. Every setting is read at server startup, so even generation-default changes require an explicit restart to affect the running process. Request fields sent by a client override the corresponding generation defaults for that request.

### Identity and endpoint

| Setting | Tradeoff or rule |
| --- | --- |
| `model_name` | API/catalog identity only. Selecting a newly detected export derives an editable default; keep it equal to the OMP model ID. |
| `model_dir` | Complete local exports under `~/models` appear in the dropdown. A different selection triggers a full model unload/load on restart. |
| `host` | Keep `127.0.0.1` for an unauthenticated local service. |
| `port` | Defaults to `8011`; changing it also requires updating the OMP `baseUrl` and health checks. |
| `inference_precision` | Device inference precision hint. `f16` is the verified default; unsupported combinations fail during load. |

### Inference profiles

| Profile | Behavior |
| --- | --- |
| `fast` | Direct stateful `VLMPipeline`; favors short-prompt latency and does not create a scheduler config. Scheduler cache/chunk/prefix/sparse settings do not apply. |
| `long` | Continuous-batching scheduler with chunked prefill and optional prefix caching; the default for long coding conversations. |
| `sparse` | The `long` scheduler plus TriShape sparse attention. It can improve very-long-prompt prefill and reduce cache pressure, with a potential output-quality tradeoff. Use only with a nightly/model combination that supports it. |

### Cache and scheduler

| Setting | Tradeoff or rule |
| --- | --- |
| `kv_cache_precision` | `u8` favors measured short-context prefill; `u4` roughly halves KV storage and is preferred for long context; `f16` offers the most cache fidelity at much higher memory cost. |
| `dynamic_quantization_group_size` | `0` disables runtime activation quantization and is the measured default. Nonzero groups can reduce some memory traffic but substantially hurt prefill on this setup. |
| `prefill_chunk_tokens` | Larger chunks may improve short prefill but raise peak GPU memory. `2048` is the verified stable long-context value. |
| `cache_size_gb` | Scheduler KV/state budget. Too small terminates long requests; too large leaves less memory for the desktop and model. Four GiB is the verified single-request default. |
| `max_num_seqs` | Scheduler capacity. The HTTP server currently serializes generation, so values above `1` do not provide concurrent API execution and only reserve capacity. |
| `enable_prefix_caching` | Reuses matching system/conversation prefixes and improves repeated OMP turns at the cost of cache memory. |
| `dynamic_split_fuse` | Interleaves chunked prefill/decode work. Keep enabled for long prompts; it has little value in the `fast` profile. |
| `sparse_last_dense_tokens` | Dense tail retained during sparse prefill. More tokens can preserve quality while reducing sparse speed/memory gains. |
| `sparse_retained_start_tokens` | Keeps the beginning/system prompt visible in sparse cache. Too small can lose instruction context. |
| `sparse_retained_recent_tokens` | Keeps recent conversation tokens dense. Larger values improve local continuity while consuming more cache. |

### Generation defaults

| Setting | Tradeoff or rule |
| --- | --- |
| `max_tokens` | Default output cap when the client sends neither `max_tokens` nor `max_completion_tokens`. Higher values increase worst-case latency and cache occupancy. |
| `temperature` | `0` is greedy/deterministic. Higher values increase variety; `0.6` is the installed Ornith coding default. |
| `top_p` / `top_k` | Sampling truncation controls used only when temperature is above zero. They are model-specific tuning choices, not universal quality improvements. |
| `enable_thinking` | Passes `enable_thinking` into the chat template and exposes separated reasoning when the model uses `<think>` tags. Thinking consumes output tokens and latency; models without that template convention may ignore it. |

Change one resource-sensitive setting at a time and verify `/health` plus a representative prompt after restart. Export compatibility and available GPU memory matter more than a profile label.

### Evaluated optimizations not enabled

Every experimental optimization must beat the current profile without weakening deterministic output. The following candidates failed that gate on this workstation:

| Candidate | Measured or verified result | Decision |
| --- | --- | --- |
| OpenVINO `CACHE_DIR` with `CACHE_MODE=OPTIMIZE_SPEED` | Uncached service restart median was 11.84 seconds; warm cached restart median regressed to 55.53 seconds after a 30.07-second cache population load. | Reverted and deleted the generated cache. |
| Prompt lookup decoding (`5` assistant tokens, n-gram `3`) | Decode became faster, but greedy text was corrupted on both overlap-heavy code copying and a negative-control explanation prompt. | Removed rather than exposing an unsafe toggle. |
| Built-in MTP speculative decoding | The current GenAI implementation is Gemma4-specific and rejects linear-attention state; this Qwen3.5-derived model uses hybrid linear attention. | Unsupported for this export/runtime. |
| KV-cache eviction | OpenVINO documents decode-only gains for long generation, no prefill gain, and possible accuracy loss. | Not suitable as a correctness-preserving default. |

The retained profile already uses the measured winners: U4 KV for long context, disabled activation quantization, 2,048-token chunks, one active sequence, prefix caching, dynamic SplitFuse, and opt-in TriShape sparse prefill.

## OMP provider setup

OMP custom providers are stored separately from this project in `~/.omp/agent/models.yml`. Merge the following provider into any existing `providers:` map; do not replace other configured providers:

```yaml
providers:
  local-openvino:
    baseUrl: http://127.0.0.1:8011/v1
    api: openai-completions
    auth: none
    models:
      - id: ornith-1.0-9b
        name: Ornith 1.0 9B (Local OpenVINO)
        reasoning: true
        supportsTools: true
        input: [text]
        contextWindow: 65536
        maxTokens: 4096
        cost:
          input: 0
          output: 0
          cacheRead: 0
          cacheWrite: 0
```

For another export:

1. Select a detected model in the control center, confirm or edit `model_name`, and save.
2. Change the OMP model `id` to exactly the same `model_name`.
3. Set `contextWindow` to the export's real supported context and `maxTokens` to a safe output limit.
4. Set `reasoning` and `supportsTools` to `true` only when its chat template follows the contracts above.
5. Explicitly restart the service.

The local provider needs no API key because it is loopback-only and declares `auth: none`. Confirm registration and use it without changing global defaults:

```bash
omp models local-openvino
omp --model local-openvino/ornith-1.0-9b
```

To make it OMP's global default:

```bash
omp config set modelRoles.default local-openvino/ornith-1.0-9b
```

If the configured host or port changes, update `baseUrl`. OMP uses the `/v1` API prefix; the health endpoint remains `http://127.0.0.1:8011/health`.

## Troubleshooting

### Health check reports connection refused

Model loading happens before Uvicorn begins listening, so the port can refuse connections during a long startup rather than returning a `loading` status. Follow startup logs:

```bash
journalctl --user -u local-model-server.service -f
```

Then retry:

```bash
curl --fail http://127.0.0.1:8011/health
```

A ready response contains `"status":"ready"`, the selected model name, profile, load timestamp, and measured pipeline load duration.

### Service exits during startup

Inspect the complete error and service environment:

```bash
systemctl --user status local-model-server.service --no-pager
journalctl --user -u local-model-server.service -n 200 --no-pager
```

Common causes are an incomplete/incompatible model export, a misspelled `model_dir`, malformed JSON, a missing settings key, a nightly runtime moved away from the launcher path, missing Python packages, or an unsupported precision/scheduler property. Restore a valid settings file before restarting; the server intentionally fails rather than silently selecting another model or runtime.

### GPU allocation or long-context failure

Reduce `cache_size_gb` or `prefill_chunk_tokens`, keep `max_num_seqs` at `1`, and retry with `long` rather than `sparse`. If the model itself no longer fits, stop other GPU-heavy applications or select a smaller compatible export. Do not delete or requantize weights as a troubleshooting side effect.

### OMP cannot see the model

Check that the custom provider is under the existing top-level `providers:` map in `~/.omp/agent/models.yml`, uses `api: openai-completions`, declares `auth: none`, and that its `id` equals `model_name`. Then run:

```bash
omp models local-openvino
```

If the provider is listed but requests fail, verify service health and that `baseUrl` ends in `/v1`.

### Tool calls or reasoning are returned as plain text

Those features depend on the selected model's chat-template output format. Disable `supportsTools` or `reasoning` in OMP for models that do not follow the supported tags. This is a model/template compatibility issue, not a reason to rename the API model.

### The app does not launch

Run it from a terminal to expose GJS import errors:

```bash
gjs -m ~/Projects/local-model-control-center/app/main.js
```

Install the distribution packages that provide GJS, GTK 4, libadwaita 1, libsoup 3, and their GObject introspection data. Re-run `./install.sh` after the icon or desktop template changes; the installer will update only its marked desktop entry.

### Saved settings appear to have no effect

Saving and restarting are intentionally separate. Use the app's explicit restart action or:

```bash
~/Projects/local-model-control-center/bin/local-modelctl restart
```

## Uninstall

```bash
cd ~/Projects/local-model-control-center
./uninstall.sh
```

Uninstall stops/disables and removes only a recognized managed service and desktop entry. Unrecognized files at those paths are preserved. The following are always preserved:

- `~/.config/local-model-control/settings.json`;
- this project checkout;
- every model directory, including `~/models`; and
- the entire `~/openvino-nightly` runtime and virtual environment.

Remove preserved data manually only after independently confirming that nothing else uses it.

## License

Apache License 2.0. See [LICENSE](LICENSE).
