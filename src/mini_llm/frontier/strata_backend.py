"""StrataBackend — Niko1221/Strata 3階層推論エンジン (VRAM / RAM / SSD) 連携バックエンド.

Strata が提供する OpenAI 互換ローカル API (`/v1/models`, `/v1/chat/completions`) を自動検出し、
SSE ストリーミング対応で Aether Frontier AI の司令塔（UniversalAgent: L1 検索・L3 記憶想起・
Spatial PHOTON v2 4K 視覚・Python 自動検算）の「超大型 MoE 頭脳」として融合接続する。
"""

from __future__ import annotations

import json
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from mini_llm.frontier.backends import GenerationResult, OpenAICompatBackend

DEFAULT_STRATA_URLS: tuple[str, ...] = (
    "http://127.0.0.1:8080/v1",
    "http://127.0.0.1:11435/v1",
    "http://127.0.0.1:8421/v1",
    "http://127.0.0.1:8000/v1",
)


def _get_system_ram_gb() -> float:
    """現在マシンの物理 RAM 容量 (GB) を軽量取得する."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemStatus()
            st.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return round(st.ullTotalPhys / (1024**3), 1)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_sz) / (1024**3), 1)
    except Exception:
        pass
    return 0.0


def probe_strata_endpoint(base_url: str, *, api_key: str = "strata-local", timeout_s: float = 0.5) -> dict[str, Any]:
    """指定 URL の OpenAI 互換 `/models` を軽量プローブし、稼働状態とロード済みモデル一覧を返す."""
    clean_url = base_url.rstrip("/")
    if not clean_url.endswith("/v1"):
        clean_url = clean_url + "/v1"
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{clean_url}/models",
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        models_raw = payload.get("data", []) if isinstance(payload, dict) else []
        model_ids = [str(m.get("id")) for m in models_raw if isinstance(m, dict) and m.get("id")]
        return {
            "online": True,
            "base_url": clean_url,
            "models": model_ids,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    except Exception as exc:
        return {
            "online": False,
            "base_url": clean_url,
            "models": [],
            "error": str(exc),
        }


def detect_local_qwen4_35b_gguf(extra_roots: tuple[Path, ...] = ()) -> Path | None:
    """ローカルディスク（D:\\models 等）に配置された Qwen4-35B-A3B GGUF を自動検出する."""
    candidates = [
        Path("D:/models/Qwen4-35B-A3B-GGUF"),
        Path("checkpoints/Qwen4-35B-A3B"),
        *extra_roots,
    ]
    for folder in candidates:
        if not folder.is_dir():
            continue
        # 分割 GGUF は 00001-of-xxxxx を代表パスとして返す
        parts = sorted(folder.glob("*00001-of-*.gguf"))
        if parts:
            return parts[0]
        singles = sorted(folder.glob("*.gguf"))
        if singles:
            return singles[0]
    return None


def detect_local_strata(
    candidate_urls: tuple[str, ...] | None = None,
    *,
    timeout_s: float = 0.35,
) -> dict[str, Any]:
    """稼働中の Strata サーバー・CLI 導入状態・RAM 推奨構成・手元 35B MoE 資産を一括診断する."""
    env_url = os.environ.get("STRATA_BASE_URL", "").strip()
    urls: list[str] = []
    if env_url:
        urls.append(env_url)
    for u in (candidate_urls if candidate_urls is not None else DEFAULT_STRATA_URLS):
        if u not in urls:
            urls.append(u)

    online_info: dict[str, Any] | None = None
    for u in urls:
        res = probe_strata_endpoint(u, timeout_s=timeout_s)
        if res.get("online"):
            online_info = res
            break

    ram_gb = _get_system_ram_gb()
    recommended_tier = (
        "125B MoE (Qwen3.8-Flash-Next) & 35B MoE 両対応"
        if ram_gb >= 56.0
        else "35B MoE (Qwen4-35B-A3B / Qwen3.6-35B) 推奨 (125Bは64GB RAM推奨)"
    )
    qwen4_path = detect_local_qwen4_35b_gguf()
    cli_path = shutil.which("strata")

    return {
        "online": online_info is not None,
        "base_url": online_info["base_url"] if online_info else (env_url or DEFAULT_STRATA_URLS[0]),
        "models": online_info["models"] if online_info else [],
        "latency_ms": online_info["latency_ms"] if online_info else None,
        "cli_installed": cli_path is not None,
        "cli_path": cli_path,
        "ram_gb": ram_gb,
        "recommended_tier": recommended_tier,
        "local_qwen4_35b_gguf": str(qwen4_path) if qwen4_path else None,
    }


class StrataBackend(OpenAICompatBackend):
    """Strata 3 階層推論エンジン (VRAM / RAM / SSD) 用の SSE ストリーミング対応バックエンド."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "auto",
        api_key: str = "strata-local",
        timeout_s: float = 300.0,
        use_stream: bool = True,
    ) -> None:
        clean_url = base_url.rstrip("/")
        if not clean_url.endswith("/v1"):
            clean_url = clean_url + "/v1"
        super().__init__(base_url=clean_url, model=model, api_key=api_key, timeout_s=timeout_s)
        self.use_stream = use_stream

    def resolve_model_name(self) -> str:
        """model='auto' のとき、Strata `/v1/models` から現在ロード中のモデル名を自動取得する."""
        if self.model and self.model != "auto":
            return self.model
        probe = probe_strata_endpoint(self.base_url, api_key=self.api_key, timeout_s=1.5)
        if probe.get("online") and probe.get("models"):
            self.model = probe["models"][0]
            return self.model
        return "qwen4-35b-a3b"

    def health_check(self) -> dict[str, Any]:
        return probe_strata_endpoint(self.base_url, api_key=self.api_key, timeout_s=1.5)

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 42,
        enable_thinking: bool = False,
        on_piece: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        model_name = self.resolve_model_name()
        if not self.use_stream:
            prev = self.model
            self.model = model_name
            try:
                return super().generate(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    enable_thinking=enable_thinking,
                    on_piece=on_piece,
                )
            finally:
                self.model = prev

        t0 = time.perf_counter()
        url = f"{self.base_url}/chat/completions"
        body: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "text/event-stream",
            },
            method="POST",
        )

        collected_body: list[str] = []
        collected_think: list[str] = []
        emitted_think_open = False
        emitted_think_close = False
        n_chunks = 0

        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            ctype = str(resp.headers.get("Content-Type", "")).lower()
            if "application/json" in ctype:
                # サーバーが非ストリーム JSON で返した場合も透過的にフォールバック
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                msg = data["choices"][0]["message"]
                text = msg.get("content") or ""
                reason = msg.get("reasoning_content") or ""
                full = f"<think>{reason}</think>\n{text}" if (enable_thinking and reason) else text
                if on_piece is not None and full:
                    on_piece(full)
                usage = data.get("usage", {})
                return GenerationResult(
                    text=full,
                    elapsed_s=time.perf_counter() - t0,
                    tokens=int(usage.get("completion_tokens", max(1, len(full) // 3))),
                    raw={"engine": "strata", "model": model_name, "streamed": False},
                )

            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                r_piece = delta.get("reasoning_content") or ""
                c_piece = delta.get("content") or ""

                if r_piece:
                    collected_think.append(r_piece)
                    if enable_thinking:
                        if not emitted_think_open:
                            emitted_think_open = True
                            if on_piece is not None:
                                on_piece("<think>")
                        if on_piece is not None:
                            on_piece(r_piece)
                        n_chunks += 1

                if c_piece:
                    if emitted_think_open and not emitted_think_close:
                        emitted_think_close = True
                        if on_piece is not None:
                            on_piece("</think>\n")
                    collected_body.append(c_piece)
                    if on_piece is not None:
                        on_piece(c_piece)
                    n_chunks += 1

        if emitted_think_open and not emitted_think_close:
            if on_piece is not None:
                on_piece("</think>\n")

        body_str = "".join(collected_body)
        think_str = "".join(collected_think)
        if enable_thinking and think_str:
            full_text = f"<think>{think_str}</think>\n{body_str}"
        elif body_str:
            full_text = body_str
        else:
            # サーバー側が thinking 強制で content を空にした場合の安全フォールバック
            full_text = think_str
        return GenerationResult(
            text=full_text,
            elapsed_s=time.perf_counter() - t0,
            tokens=max(n_chunks, len(full_text) // 3),
            raw={"engine": "strata", "model": model_name, "streamed": True},
        )
