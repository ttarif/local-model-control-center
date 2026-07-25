#!/usr/bin/env python3
"""OpenAI-compatible local model server for OMP, backed by OpenVINO GenAI."""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import openvino_genai as ov_genai
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

DEFAULT_SETTINGS = Path.home() / ".config/local-model-control/settings.json"


def _is_plain_llm_export(model_dir: str) -> bool:
    """Distinguish a single-file text-only LLM export (e.g. Nanbeige: bare
    openvino_model.xml/.bin) from a VLM-shaped multi-component export (e.g. Ornith:
    openvino_language_model.xml/.bin + text/vision-embeddings IR). Both shapes pass
    through the same OpenAI-compatible API; only the OpenVINO GenAI pipeline class
    and generate() calling convention differ.
    """
    directory = Path(model_dir)
    has_language_model = (directory / "openvino_language_model.xml").is_file()
    has_plain_model = (directory / "openvino_model.xml").is_file()
    return has_plain_model and not has_language_model


class Runtime:
    def __init__(self, settings_path: Path):
        self.settings_path = settings_path
        self.settings = json.loads(settings_path.read_text())
        self.pipeline: ov_genai.VLMPipeline | ov_genai.LLMPipeline | None = None
        self.is_llm = False
        self.lock = threading.Lock()
        self.loaded_at = 0.0
        self.load_seconds = 0.0
        self.last_stats: dict[str, Any] | None = None
        self.total_requests = 0

    def generate_input(self, prompt: str) -> str | list[str]:
        # LLMPipeline.generate(str, **kwargs) takes an internal convenience path that
        # returns a bare decoded str with no .texts/.perf_metrics; wrapping in a list
        # forces the full DecodedResults object the rest of this server depends on.
        # VLMPipeline has no such short-circuit, so it keeps taking the plain string.
        return [prompt] if self.is_llm else prompt

    def load(self) -> None:
        started = time.perf_counter()
        settings = self.settings
        self.is_llm = _is_plain_llm_export(settings["model_dir"])
        pipeline_cls = ov_genai.LLMPipeline if self.is_llm else ov_genai.VLMPipeline
        properties: dict[str, Any] = {
            "PERFORMANCE_HINT": "LATENCY",
            "NUM_STREAMS": "1",
            "INFERENCE_PRECISION_HINT": settings["inference_precision"],
            "KV_CACHE_PRECISION": settings["kv_cache_precision"],
            "DYNAMIC_QUANTIZATION_GROUP_SIZE": str(settings["dynamic_quantization_group_size"]),
        }
        if settings.get("cache_dir"):
            properties["CACHE_DIR"] = settings["cache_dir"]
        profile = settings["profile"]
        if profile == "fast":
            self.pipeline = pipeline_cls(settings["model_dir"], "GPU", **properties)
        else:
            prompt_lookup = bool(settings.get("enable_prompt_lookup", False))
            scheduler = ov_genai.SchedulerConfig()
            scheduler.max_num_batched_tokens = settings["prefill_chunk_tokens"]
            scheduler.max_num_seqs = settings["max_num_seqs"]
            scheduler.cache_size = settings["cache_size_gb"]
            # Prompt-lookup speculative decoding and prefix caching now COMPOSE: the patched
            # openvino_genai reserves/promotes linear-attention (GatedDeltaNet) interval-checkpoint
            # snapshots per speculative round, verified lossless same-session (incl. checkpoint-
            # boundary crossings) and across multi-turn warm-restore. Prefix caching stays on when
            # requested, so multi-turn keeps its warm-TTFT win AND gains ~1.58x copy-heavy decode.
            scheduler.enable_prefix_caching = settings["enable_prefix_caching"]
            scheduler.dynamic_split_fuse = settings["dynamic_split_fuse"]
            if profile == "sparse":
                scheduler.use_sparse_attention = True
                scheduler.sparse_attention_config = ov_genai.SparseAttentionConfig(
                    ov_genai.SparseAttentionMode.TRISHAPE,
                    num_last_dense_tokens_in_prefill=settings["sparse_last_dense_tokens"],
                    num_retained_start_tokens_in_cache=settings["sparse_retained_start_tokens"],
                    num_retained_recent_tokens_in_cache=settings["sparse_retained_recent_tokens"],
                )
            pipeline_kwargs = dict(properties)
            if prompt_lookup:
                pipeline_kwargs["prompt_lookup"] = True
                # Linear-attention snapshot headroom for speculative rollback. With prefix caching
                # OFF the committed state is a single fixed block, so the pool defaults to
                # max_num_seqs and has NO room for the (num_assistant_tokens + 1) checkpoint slots
                # a round reserves -- size it explicitly. With prefix caching ON the committed
                # blocks grow with context (one per checkpoint interval); leave the count at 0 so
                # it auto-derives from cache_size (budget-sized, with slack for the temp slots).
                # Very long contexts + lookup may need a larger cache_size_gb.
                if not scheduler.enable_prefix_caching:
                    scheduler.num_linear_attention_blocks = (
                        settings["max_num_seqs"] * (int(settings["num_assistant_tokens"]) + 2)
                    )
            self.pipeline = pipeline_cls(
                settings["model_dir"],
                "GPU",
                scheduler_config=scheduler,
                **pipeline_kwargs,
            )
        self.loaded_at = time.time()
        self.load_seconds = time.perf_counter() - started

    async def prompt(self, body: dict[str, Any]) -> str:
        if self.pipeline is None:
            raise RuntimeError("pipeline is not loaded")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(400, "messages must be a non-empty array")
        tools = body.get("tools")
        thinking = body.get("chat_template_kwargs", {}).get(
            "enable_thinking", self.settings["enable_thinking"]
        )
        tokenizer = self.pipeline.get_tokenizer()
        return await asyncio.to_thread(
            tokenizer.apply_chat_template,
            messages,
            add_generation_prompt=True,
            tools=tools if tools else None,
            extra_context={"enable_thinking": thinking},
        )

    def generation_kwargs(self, body: dict[str, Any]) -> dict[str, Any]:
        max_tokens = body.get("max_completion_tokens", body.get("max_tokens", self.settings["max_tokens"]))
        temperature = body.get("temperature", self.settings["temperature"])
        kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "do_sample": float(temperature) > 0,
        }
        if kwargs["do_sample"]:
            kwargs.update(
                temperature=float(temperature),
                top_p=float(body.get("top_p", self.settings["top_p"])),
                top_k=int(body.get("top_k", self.settings["top_k"])),
            )
        stop = body.get("stop")
        if isinstance(stop, str):
            kwargs["stop_strings"] = {stop}
        elif isinstance(stop, list) and stop:
            kwargs["stop_strings"] = set(map(str, stop))
        if self.settings.get("enable_prompt_lookup", False):
            # Draftless n-gram speculation: propose num_assistant_tokens from the last
            # max_ngram_size-token suffix match, verify in one target forward. Verified lossless
            # on this hybrid model as of the 2026-07-23 linear-attention-checkpoint patch.
            kwargs["num_assistant_tokens"] = int(self.settings["num_assistant_tokens"])
            kwargs["max_ngram_size"] = int(self.settings["max_ngram_size"])
        return kwargs

    def record_metrics(self, metrics: Any) -> dict[str, Any]:
        def safe(getter: Any, default: float = 0.0) -> float:
            try:
                value = getter()
                return float(value.mean if hasattr(value, "mean") else value)
            except Exception:
                return default

        input_tokens = int(safe(metrics.get_num_input_tokens))
        generated_tokens = int(safe(metrics.get_num_generated_tokens))
        ttft_ms = safe(metrics.get_ttft)
        tpot_ms = safe(metrics.get_tpot)
        stats = {
            "prompt_tokens": input_tokens,
            "generated_tokens": generated_tokens,
            "total_tokens": input_tokens + generated_tokens,
            "prefill_tokens_per_second": (
                round(input_tokens / (ttft_ms / 1000.0), 2) if ttft_ms > 0 else 0.0
            ),
            "decode_tokens_per_second": round(1000.0 / tpot_ms, 2) if tpot_ms > 0 else 0.0,
            "throughput_tokens_per_second": round(safe(metrics.get_throughput), 2),
            "ttft_ms": round(ttft_ms, 1),
            "tpot_ms": round(tpot_ms, 2),
            "generate_seconds": round(safe(metrics.get_generate_duration) / 1000.0, 2),
            "at": time.time(),
        }
        self.last_stats = stats
        self.total_requests += 1
        return stats


runtime: Runtime | None = None
app = FastAPI(title="Local OpenVINO Model Server", version="1.0.0")


def split_reasoning(text: str, thinking: bool) -> tuple[str | None, str]:
    if "</think>" in text:
        reasoning, content = text.split("</think>", 1)
        if thinking:
            return reasoning.removeprefix("<think>").strip(), content.strip()
        return None, content.strip()
    if not thinking:
        return None, re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text.removeprefix("<think>").strip(), ""


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for match in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL):
        payload = match.group(1).strip()
        try:
            parsed = json.loads(payload)
            function = parsed.get("function", parsed)
            name = function["name"]
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                arguments_json = arguments
            else:
                arguments_json = json.dumps(arguments, separators=(",", ":"))
        except (json.JSONDecodeError, KeyError, TypeError):
            function_match = re.search(r"<function=([^>]+)>(.*?)</function>", payload, re.DOTALL)
            if not function_match:
                continue
            name = function_match.group(1).strip()
            arguments_dict: dict[str, str] = {}
            for parameter in re.finditer(
                r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", function_match.group(2), re.DOTALL
            ):
                arguments_dict[parameter.group(1).strip()] = parameter.group(2).strip()
            arguments_json = json.dumps(arguments_dict, separators=(",", ":"))
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": arguments_json},
        })
    return calls


def completion_chunk(request_id: str, delta: dict[str, Any], finish_reason: str | None = None) -> str:
    payload = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": runtime.settings["model_name"] if runtime else "local-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


@app.get("/health")
def health() -> dict[str, Any]:
    assert runtime is not None
    return {
        "status": "ready" if runtime.pipeline is not None else "loading",
        "model": runtime.settings["model_name"],
        "profile": runtime.settings["profile"],
        "loaded_at": runtime.loaded_at,
        "load_seconds": runtime.load_seconds,
    }


@app.get("/stats")
def stats() -> dict[str, Any]:
    assert runtime is not None
    return {
        "total_requests": runtime.total_requests,
        "last_request": runtime.last_stats,
    }


@app.get("/v1/models")
@app.get("/models")
def models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": runtime.settings["model_name"], "object": "model", "owned_by": "local"}],
    }


def run_generation(prompt: str, kwargs: dict[str, Any], output: queue.Queue, cancelled: threading.Event) -> None:
    assert runtime is not None and runtime.pipeline is not None

    def streamer(piece: str) -> bool:
        output.put(("piece", piece))
        return cancelled.is_set()

    try:
        with runtime.lock:
            result = runtime.pipeline.generate(runtime.generate_input(prompt), streamer=streamer, **kwargs)
        output.put(("done", result))
    except Exception as exc:
        output.put(("error", exc))


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    assert runtime is not None and runtime.pipeline is not None
    body = await request.json()
    prompt = await runtime.prompt(body)
    kwargs = runtime.generation_kwargs(body)
    thinking = body.get("chat_template_kwargs", {}).get(
        "enable_thinking", runtime.settings["enable_thinking"]
    )
    wants_tools = bool(body.get("tools"))
    request_id = f"chatcmpl-{uuid.uuid4().hex}"

    if not body.get("stream", False):
        with runtime.lock:
            result = await asyncio.to_thread(runtime.pipeline.generate, runtime.generate_input(prompt), **kwargs)
        raw = result.texts[0]
        calls = parse_tool_calls(raw) if wants_tools else []
        reasoning, content = split_reasoning(raw, thinking)
        message: dict[str, Any] = {"role": "assistant", "content": None if calls else content}
        if reasoning:
            message["reasoning_content"] = reasoning
        if calls:
            message["tool_calls"] = calls
        finish_reason = "tool_calls" if calls else "stop"
        metrics = result.perf_metrics
        runtime.record_metrics(metrics)
        return JSONResponse({
            "id": request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": runtime.settings["model_name"],
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": metrics.get_num_input_tokens(),
                "completion_tokens": metrics.get_num_generated_tokens(),
                "total_tokens": metrics.get_num_input_tokens() + metrics.get_num_generated_tokens(),
            },
        })

    async def event_stream():
        output: queue.Queue = queue.Queue()
        cancelled = threading.Event()
        worker = threading.Thread(target=run_generation, args=(prompt, kwargs, output, cancelled), daemon=True)
        worker.start()
        yield completion_chunk(request_id, {"role": "assistant", "content": None})
        buffered = ""
        reasoning_open = thinking
        try:
            while True:
                if await request.is_disconnected():
                    cancelled.set()
                    return
                kind, value = await asyncio.to_thread(output.get)
                if kind == "piece":
                    buffered += value
                    if wants_tools:
                        continue
                    piece = value
                    if reasoning_open:
                        if "</think>" in piece:
                            before, after = piece.split("</think>", 1)
                            if before:
                                yield completion_chunk(request_id, {"reasoning_content": before})
                            reasoning_open = False
                            if after:
                                yield completion_chunk(request_id, {"content": after})
                        else:
                            yield completion_chunk(request_id, {"reasoning_content": piece})
                    else:
                        yield completion_chunk(request_id, {"content": piece})
                elif kind == "error":
                    raise value
                else:
                    result = value
                    runtime.record_metrics(result.perf_metrics)
                    calls = parse_tool_calls(buffered) if wants_tools else []
                    if calls:
                        for index, call in enumerate(calls):
                            yield completion_chunk(request_id, {"tool_calls": [{"index": index, **call}]})
                        yield completion_chunk(request_id, {}, "tool_calls")
                    else:
                        if wants_tools:
                            reasoning, content = split_reasoning(buffered, thinking)
                            if reasoning:
                                yield completion_chunk(request_id, {"reasoning_content": reasoning})
                            if content:
                                yield completion_chunk(request_id, {"content": content})
                        yield completion_chunk(request_id, {}, "stop")
                    if body.get("stream_options", {}).get("include_usage"):
                        metrics = result.perf_metrics
                        usage = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": runtime.settings["model_name"],
                            "choices": [],
                            "usage": {
                                "prompt_tokens": metrics.get_num_input_tokens(),
                                "completion_tokens": metrics.get_num_generated_tokens(),
                                "total_tokens": metrics.get_num_input_tokens() + metrics.get_num_generated_tokens(),
                            },
                        }
                        yield f"data: {json.dumps(usage, separators=(',', ':'))}\n\n"
                    yield "data: [DONE]\n\n"
                    return
        finally:
            cancelled.set()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/chat/completions")
async def chat_completions_alias(request: Request):
    return await chat_completions(request)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    args = parser.parse_args()
    global runtime
    runtime = Runtime(args.settings)
    runtime.load()
    uvicorn.run(app, host=runtime.settings["host"], port=runtime.settings["port"], log_level="warning", loop="uvloop", http="httptools")


if __name__ == "__main__":
    main()
