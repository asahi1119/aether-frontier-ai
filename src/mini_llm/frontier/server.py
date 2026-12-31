"""万能ローカルフロンティアAI用の HTTP + SSE ストリーミング Web サーバー（mini-llm-app）.

追加パッケージ不要（Python 標準ライブラリの ThreadingHTTPServer のみ）で動作し、
手元の Qwen3.8-27B (PHOTON CUDA + q4_0) / OpenAI 互換 API / 自作 MiniLLM を
Claude / ChatGPT 風のブラウザ UI から快適に操作できます。

起動例:
    uv run mini-llm-app
    uv run mini-llm-app --host 0.0.0.0 --port 7860
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import socket
import subprocess
import sys
import threading
import webbrowser
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from mini_llm.frontier.agent import UniversalAgent
from mini_llm.frontier.backends import (
    AetherGGUFBackend,
    AetherLoRABackend,
    GraftedModelBackend,
    LLMBackend,
    MiniLLMBackend,
    OpenAICompatBackend,
    PhotonBackend,
    PhotonPulseBackend,
    detect_local_photon_assets,
)
from mini_llm.frontier.cartridge import CartridgeRegistry, ContinualOrthoSlotSession
from mini_llm.frontier.council import CouncilBackend, detect_local_27b_gguf, detect_local_35b_moe_gguf
from mini_llm.frontier.l3_worker import load_l3_knowledge_items, run_continual_queue_training
from mini_llm.frontier.memory import ConversationStore, MemoryStore
from mini_llm.frontier.native_backend import AetherNativeBackend
from mini_llm.frontier.overdrive import StrataOverdriveSolver
from mini_llm.frontier.playbook import SelfEvolvingPlaybook
from mini_llm.frontier.sandbox import run_python_sandbox
from mini_llm.frontier.sleep_evolution import SleepEvolutionEngine
from mini_llm.frontier.spatial_photon import QueryGuidedSpatialPhoton, SpatialPhotonEngine
from mini_llm.frontier.strata_backend import (
    StrataBackend,
    detect_local_qwen4_35b_gguf,
    detect_local_strata,
    probe_strata_endpoint,
)
from mini_llm.frontier.tools import ToolRegistry

WEB_INDEX_PATH = Path(__file__).resolve().parent / "web" / "index.html"


def list_available_models(base_dir: Path | None = None) -> list[dict]:
    """ローカルで即切替できる利用可能モデル一覧を自動検出する."""
    root = (base_dir or Path.cwd()).resolve()
    ckpt = root / "checkpoints"
    models: list[dict] = []

    q4 = ckpt / "Aether-Qwen3.5-9B-v1" / "gguf" / "Qwen3.5-9B-Q4_K_M.gguf"
    lora_v1 = ckpt / "Aether-Qwen3.5-9B-v1" / "Aether-Qwen3.5-9B-v1-lora-f16.gguf"
    llmjp42_cand = ckpt / "LLM-jp-4.2-8B-thinking" / "gguf" / "llm-jp-4.2-8b-thinking-Q4_K_M.gguf"
    if q4.is_file() and llmjp42_cand.is_file():
        has_35b = detect_local_35b_moe_gguf(root) is not None
        has_27b = detect_local_27b_gguf(root) is not None
        if has_35b:
            c_label = "👑 Frontier v6.5 Council (Spec分解 × Traceback修復 × 8B異系統Critic × 35B MoE)"
        elif has_27b:
            c_label = "👑 Frontier v6.5 Council (Spec分解 × Traceback修復 × 3-Tier: 9B × LLM-jp × 27B)"
        else:
            c_label = "👑 Frontier v6.5 Council (Spec分解 × Traceback修復 × 異系統合議: 9B × LLM-jp)"
        models.append(
            {
                "id": "frontier-v6-council",
                "label": c_label,
                "backend": "council",
                "quant": "q4km",
                "dflash2": False,
                "size_gib": round(max(q4.stat().st_size, llmjp42_cand.stat().st_size) / (1024**3), 2),
                "has_lora": lora_v1.is_file(),
            }
        )
    moe35 = detect_local_35b_moe_gguf(root)
    if moe35 is not None:
        models.append(
            {
                "id": "qwen36-35b-a3b",
                "label": f"🔥 {moe35.stem} (35B MoE/活性3B · {round(moe35.stat().st_size / (1024**3), 1)}GB)",
                "backend": "qwen36-35b-a3b",
                "quant": "iq3_s",
                "dflash2": False,
                "size_gib": round(moe35.stat().st_size / (1024**3), 2),
                "has_lora": False,
            }
        )
    qwen4_35b = detect_local_qwen4_35b_gguf(extra_roots=(ckpt / "Qwen4-35B-A3B",))
    if qwen4_35b is not None:
        part_files = sorted(qwen4_35b.parent.glob("*.gguf"))
        tot_sz = sum(f.stat().st_size for f in part_files) if part_files else qwen4_35b.stat().st_size
        models.append(
            {
                "id": "qwen4-35b-a3b",
                "label": f"🌟 Qwen4-35B-A3B (35B MoE/活性3B · {round(tot_sz / (1024**3), 1)}GB · ローカル配置済)",
                "backend": "qwen4-35b-a3b",
                "quant": "ud-iq3_s",
                "dflash2": False,
                "size_gib": round(tot_sz / (1024**3), 2),
                "has_lora": False,
            }
        )
    if q4.is_file():
        models.append(
            {
                "id": "aether-9b-q4km",
                "label": "★ Aether-9B 王者 (Q4_K_M + LoRA · 5.2GB · 23/24)",
                "backend": "aether-qwen35",
                "quant": "q4km",
                "dflash2": False,
                "size_gib": round(q4.stat().st_size / (1024**3), 2),
                "has_lora": lora_v1.is_file(),
            }
        )

    iq3 = ckpt / "Aether-Qwen3.5-9B-v1" / "gguf" / "Aether-Qwen3.5-9B-v1-AetherIQ3_M.gguf"
    if iq3.is_file():
        models.append(
            {
                "id": "aether-9b-iq3m",
                "label": "⚡ Aether-9B 4GB軽量 (IQ3_M · 4.2GB · 80 tok/s)",
                "backend": "aether-qwen35",
                "quant": "iq3m",
                "dflash2": False,
                "size_gib": round(iq3.stat().st_size / (1024**3), 2),
                "has_lora": False,
            }
        )

    dflash = ckpt / "Aether-Qwen3.5-9B-v1" / "dflash2" / "qwen3.5-9b-dflash2-Q4_K_M.gguf"
    if q4.is_file() and dflash.is_file():
        models.append(
            {
                "id": "aether-9b-dflash2",
                "label": "🚀 Aether-9B DFlash2 2.5倍速 (165 tok/s)",
                "backend": "aether-qwen35",
                "quant": "q4km",
                "dflash2": True,
                "size_gib": round((q4.stat().st_size + dflash.stat().st_size) / (1024**3), 2),
                "has_lora": lora_v1.is_file(),
            }
        )

    a4b = ckpt / "Aether-Qwen3.5-4B-v1" / "gguf" / "Qwen3.5-4B-Q6_K.gguf"
    a4b_lora = ckpt / "Aether-Qwen3.5-4B-v1" / "Aether-Qwen3.5-4B-v1-lora-f16.gguf"
    if a4b.is_file():
        tag = "Aether-4B-v1" if a4b_lora.is_file() else "Qwen3.5-4B"
        models.append(
            {
                "id": "aether-4b-q6k",
                "label": f"✨ {tag} 超小型無劣化 (Q6_K · 3.3GB · 102 tok/s)",
                "backend": "aether-4b",
                "quant": "q6k",
                "dflash2": False,
                "size_gib": round(a4b.stat().st_size / (1024**3), 2),
                "has_lora": a4b_lora.is_file(),
            }
        )

    v7_lora = ckpt / "Aether-Qwen3.5-9B-v7-TriSpec" / "Aether-Qwen3.5-9B-v7-lora-f16.gguf"
    if q4.is_file() and v7_lora.is_file():
        models.append(
            {
                "id": "aether-9b-v7",
                "label": "👑 Aether-9B-v7 3専門TIES統合 (Q4_K_M + v7 LoRA)",
                "backend": "aether-qwen35-v7",
                "quant": "q4km",
                "dflash2": False,
                "size_gib": round(q4.stat().st_size / (1024**3), 2),
                "has_lora": True,
            }
        )

    llmjp42 = ckpt / "LLM-jp-4.2-8B-thinking" / "gguf" / "llm-jp-4.2-8b-thinking-Q4_K_M.gguf"
    if llmjp42.is_file():
        models.append(
            {
                "id": "llm-jp-4.2-8b",
                "label": "🇯🇵 LLM-jp-4.2-8B-thinking (NII公式 Q4_K_M · 5.1GB)",
                "backend": "llm-jp-4.2",
                "quant": "q4km",
                "dflash2": False,
                "size_gib": round(llmjp42.stat().st_size / (1024**3), 2),
                "has_lora": False,
            }
        )

    photon_assets = detect_local_photon_assets()
    if photon_assets.get("worker") and photon_assets.get("photon_bundle"):
        pb = Path(photon_assets["photon_bundle"])
        models.append(
            {
                "id": "photon-27b",
                "label": f"🧠 {pb.stem} PHOTON (27B · 8.6GB)",
                "backend": "photon",
                "quant": "iq2_s",
                "dflash2": False,
                "size_gib": round(pb.stat().st_size / (1024**3), 2) if pb.is_file() else 8.6,
                "has_lora": False,
            }
        )

    mini_titan = ckpt / "aether_titan_v4" / "latest.pt"
    if mini_titan.is_file():
        models.append(
            {
                "id": "aether-titan-v4",
                "label": "🔥 自作 Aether-Titan-v4 全部盛り脳 (mHC × Engram × MIRAS-S² × WHT q4_0)",
                "backend": "mini",
                "quant": "q4_0",
                "dflash2": False,
                "size_gib": round(mini_titan.stat().st_size / (1024**3), 3),
                "has_lora": False,
            }
        )

    mini_pulse = ckpt / "photon_pulse_ja" / "latest.pt"
    if mini_pulse.is_file():
        models.append(
            {
                "id": "mini-photon-pulse",
                "label": "⚡ 自作 PHOTON-Pulse 脳 (動的マルチ解像度 + S²-Titans + WHT q4_0)",
                "backend": "photon-pulse",
                "quant": "q4_0",
                "dflash2": False,
                "size_gib": round(mini_pulse.stat().st_size / (1024**3), 3),
                "has_lora": False,
            }
        )

    mini_ja = ckpt / "mini_meta_s2_titans_ja" / "latest.pt"
    if mini_ja.is_file():
        models.append(
            {
                "id": "mini-meta-s2-ja",
                "label": "🧬 自作 Meta-S²-Titans 脳 v2 (15.25M · 14層 · PHOTON q4_0 + S²-Slot)",
                "backend": "mini",
                "quant": "q4_0",
                "dflash2": False,
                "size_gib": round(mini_ja.stat().st_size / (1024**3), 3),
                "has_lora": False,
            }
        )

    mini_rec = ckpt / "mini_recurrent_titans" / "latest.pt"
    if mini_rec.is_file():
        models.append(
            {
                "id": "mini-recurrent",
                "label": "🧬 自作 MiniLLM (Recurrent Depth + Titans)",
                "backend": "mini",
                "quant": "fp16",
                "dflash2": False,
                "size_gib": round(mini_rec.stat().st_size / (1024**3), 3),
                "has_lora": False,
            }
        )

    models.append(
        {
            "id": "aether-native-1.7b",
            "label": "🧪 Aether Native 統合脳 (L1 PHOTON × PulseKV v2 14.2× × L3 カートリッジ自動着脱)",
            "backend": "native",
            "quant": "fp16+wht_q4",
            "dflash2": False,
            "size_gib": 3.4,
            "has_lora": False,
        }
    )
    return models


def instantiate_model_by_id(model_id: str, base_dir: Path | None = None) -> tuple[LLMBackend, str]:
    """モデル ID からバックエンド実体と表示ラベルを生成する."""
    root = (base_dir or Path.cwd()).resolve()
    ckpt = root / "checkpoints"
    if model_id == "frontier-v6-council":
        return (
            CouncilBackend(base_dir=root, context=8192),
            "Frontier v6.4 Council (SWE-Fuzz × 8B異系統Critic × 35B MoE × ngram-k4v)",
        )
    if model_id == "qwen36-35b-a3b":
        m = detect_local_35b_moe_gguf(root)
        if m is None:
            raise FileNotFoundError("Qwen3.6-35B-A3B GGUF が見つかりません。")
        return (
            AetherGGUFBackend(model_gguf=m, lora_gguf=None, context=8192, kv_cache_type="q8_0", n_cpu_moe=28, timeout_s=300.0),
            f"{m.stem} (35B MoE / 活性3B · VRAM+RAMハイブリッド)",
        )
    if model_id == "qwen4-35b-a3b":
        m = detect_local_qwen4_35b_gguf(extra_roots=(ckpt / "Qwen4-35B-A3B",))
        if m is None:
            raise FileNotFoundError("Qwen4-35B-A3B GGUF が見つかりません。")
        return (
            AetherGGUFBackend(model_gguf=m, lora_gguf=None, context=8192, kv_cache_type="q8_0", n_cpu_moe=30, timeout_s=300.0),
            f"Qwen4-35B-A3B (35B MoE / 活性3B · VRAM+RAMハイブリッド)",
        )
    if model_id == "strata-live":
        st = detect_local_strata(timeout_s=0.5)
        if not st["online"]:
            raise RuntimeError(f"Strata サーバーが応答しません ({st['base_url']})。先に `strata launch` を起動してください。")
        m_name = st["models"][0] if st["models"] else "auto"
        return (
            StrataBackend(base_url=st["base_url"], model=m_name),
            f"Strata 3階層MoE ({m_name} @ {st['base_url']})",
        )
    if model_id == "aether-9b-q4km":
        m, l, desc = resolve_aether_qwen35_paths("q4km")
        return AetherGGUFBackend(model_gguf=m, lora_gguf=l, context=8192), f"Aether-Qwen3.5-9B-v1 ({desc})"
    if model_id == "aether-9b-iq3m":
        m, l, desc = resolve_aether_qwen35_paths("iq3m")
        return AetherGGUFBackend(model_gguf=m, lora_gguf=l, context=8192), f"Aether-Qwen3.5-9B-v1 ({desc})"
    if model_id == "aether-9b-dflash2":
        m, l, desc = resolve_aether_qwen35_paths("q4km")
        draft = ckpt / "Aether-Qwen3.5-9B-v1" / "dflash2" / "qwen3.5-9b-dflash2-Q4_K_M.gguf"
        return (
            AetherGGUFBackend(model_gguf=m, lora_gguf=l, draft_gguf=draft, spec_type="draft-dflash2", spec_draft_n_max=16, context=8192),
            f"Aether-Qwen3.5-9B-v1 ({desc} + DFlash2 Turbo)",
        )
    if model_id == "aether-4b-q6k":
        m = ckpt / "Aether-Qwen3.5-4B-v1" / "gguf" / "Qwen3.5-4B-Q6_K.gguf"
        l_cand = ckpt / "Aether-Qwen3.5-4B-v1" / "Aether-Qwen3.5-4B-v1-lora-f16.gguf"
        l = l_cand if l_cand.is_file() else None
        lbl = "Aether-Qwen3.5-4B-v1 (Q6_K + FP16 LoRA · 3.3GB)" if l else "Qwen3.5-4B (Q6_K · 3.3GB · 102 tok/s)"
        return AetherGGUFBackend(model_gguf=m, lora_gguf=l, context=8192), lbl
    if model_id == "aether-9b-v7":
        m = ckpt / "Aether-Qwen3.5-9B-v1" / "gguf" / "Qwen3.5-9B-Q4_K_M.gguf"
        l = ckpt / "Aether-Qwen3.5-9B-v7-TriSpec" / "Aether-Qwen3.5-9B-v7-lora-f16.gguf"
        return AetherGGUFBackend(model_gguf=m, lora_gguf=l, context=8192), "Aether-Qwen3.5-9B-v7-TriSpec (Q4_K_M + 3専門TIES LoRA)"
    if model_id == "llm-jp-4.2-8b":
        m = ckpt / "LLM-jp-4.2-8B-thinking" / "gguf" / "llm-jp-4.2-8b-thinking-Q4_K_M.gguf"
        return AetherGGUFBackend(model_gguf=m, lora_gguf=None, context=8192), "LLM-jp-4.2-8B-thinking (NII公式 Q4_K_M)"
    if model_id == "photon-27b":
        assets = detect_local_photon_assets()
        pb = Path(assets["photon_bundle"]) if assets.get("photon_bundle") else Path("PHOTON")
        return PhotonBackend(context=16384, exact_tokens=4096, kv_type="q4_0", device="cuda"), f"{pb.name} (PHOTON q4_0)"
    if model_id == "aether-titan-v4":
        p = ckpt / "aether_titan_v4" / "latest.pt"
        return MiniLLMBackend(checkpoint=str(p), kv_type="q4_0"), "Aether-Titan-v4 (mHC × Engram × MIRAS-S²-Titans × q4_0)"
    if model_id == "mini-photon-pulse":
        p = ckpt / "photon_pulse_ja" / "latest.pt"
        return PhotonPulseBackend(checkpoint=str(p), kv_type="q4_0"), "PHOTON-Pulse + S²-Titans (自作動的マルチ解像度脳)"
    if model_id == "mini-meta-s2-ja":
        p = ckpt / "mini_meta_s2_titans_ja" / "latest.pt"
        return MiniLLMBackend(checkpoint=str(p), kv_type="q4_0"), "MiniLLM Meta-S²-Titans v2 (自作15.25M · PHOTON q4_0)"
    if model_id == "mini-recurrent":
        p = ckpt / "mini_recurrent_titans" / "latest.pt"
        return MiniLLMBackend(checkpoint=str(p), kv_type="q4_0"), "MiniLLM-Recurrent-Titans (自作オリジナル)"
    if model_id == "aether-native-1.7b":
        return (
            AetherNativeBackend(model_id="Qwen/Qwen3-1.7B", cartridge_dir=ckpt / "cartridges"),
            "Aether Native 統合脳 (Qwen3-1.7B × PulseKV v2 × L3 カートリッジ自動着脱)",
        )
    raise ValueError(f"未知のモデルIDです: {model_id}")


def resolve_auto_backend(
    workspace_root: Path,
    *,
    kv_type: str = "q4_0",
) -> tuple[LLMBackend, str, str]:
    """ローカルに存在する最良の資産を自動検出し、クラッシュゼロでバックエンドを起動する."""
    avail_ids = [m["id"] for m in list_available_models(workspace_root)]
    preferred_order = (
        "aether-9b-q4km",
        "aether-4b-q6k",
        "photon-27b",
        "mini-photon-pulse",
        "mini-meta-s2-ja",
        "mini-recurrent",
        "aether-native-1.7b",
    )
    for mid in preferred_order:
        if mid in avail_ids:
            backend, label = instantiate_model_by_id(mid, workspace_root)
            return backend, label, mid
    backend, label = instantiate_model_by_id("aether-native-1.7b", workspace_root)
    return backend, label, "aether-native-1.7b"


def _detect_lan_ips() -> list[str]:
    """スマホ等から同一 Wi-Fi / LAN 経由で接続するためのローカル IPv4 アドレス一覧を取得する."""
    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            primary = s.getsockname()[0]
            if primary and not primary.startswith(("127.", "169.254.")):
                ips.append(primary)
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith(("127.", "169.254.")) and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    return ips


def _query_gpu_status() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        if out:
            name, used, free, total = [x.strip() for x in out.splitlines()[0].split(",")]
            return {
                "gpu": name,
                "used_mib": int(used),
                "free_mib": int(free),
                "total_mib": int(total),
            }
    except Exception:
        pass
    return {"gpu": "CPU / Unknown", "used_mib": 0, "free_mib": 0, "total_mib": 0}


class AppState:
    """Web サーバー全体で共有するバックエンド・エージェント・ストア状態."""

    def __init__(
        self,
        backend: LLMBackend,
        backend_label: str,
        data_dir: str | Path = "data/app",
        listen_port: int = 7860,
        active_model_id: str = "aether-9b-q4km",
    ) -> None:
        self.backend = backend
        self.backend_label = backend_label
        self.active_model_id = active_model_id
        self.listen_port = listen_port
        base = Path(data_dir)
        self.memory_store = MemoryStore(base / "memories.json")
        self.conv_store = ConversationStore(base / "conversations")
        self.playbook = SelfEvolvingPlaybook(base / "playbook.json")
        self._workspace_root = Path.cwd().resolve()
        self.cartridge_registry = CartridgeRegistry(self._workspace_root / "checkpoints" / "cartridges")
        # 起動時 Sleep-Time 初期化（軽量ファイル一覧＋既定ルールのみ、未登録時のみ実行）
        if not self.playbook.list_rules(status="active"):
            self.playbook.run_sleep_consolidation(
                workspace_root=self._workspace_root,
                conversations_dir=base / "conversations",
            )
        self.agent = UniversalAgent(
            backend=backend,
            memory_store=self.memory_store,
            workspace_root=self._workspace_root,
            playbook=self.playbook,
        )
        self.infer_lock = threading.Lock()

    @property
    def workspace_root(self) -> Path:
        return self._workspace_root

    @workspace_root.setter
    def workspace_root(self, value: Path | str) -> None:
        self._workspace_root = Path(value).resolve()
        self.agent.workspace_root = self._workspace_root
        self.cartridge_registry = CartridgeRegistry(self._workspace_root / "checkpoints" / "cartridges")


def make_handler(state: AppState):
    class FrontierHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            # アクセスログは簡潔に stderr へ
            sys.stderr.write(f"[Web] {self.address_string()} - {format % args}\n")

        def _send_json(self, payload: dict | list, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in {"/", "/index.html"}:
                html_bytes = WEB_INDEX_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/manifest.json":
                self._send_json(
                    {
                        "name": "Aether Frontier AI",
                        "short_name": "Aether AI",
                        "start_url": "/",
                        "display": "standalone",
                        "background_color": "#0f1117",
                        "theme_color": "#0f1117",
                    }
                )
                return

            if path == "/api/status":
                lan_urls = [f"http://{ip}:{state.listen_port}" for ip in _detect_lan_ips()]
                self._send_json(
                    {
                        "model": state.backend_label,
                        "active_model_id": state.active_model_id,
                        "gpu": _query_gpu_status(),
                        "memory_count": len(state.memory_store.list_all()),
                        "conversation_count": len(state.conv_store.list_summaries()),
                        "lan_urls": lan_urls,
                    }
                )
                return

            if path == "/api/models":
                self._send_json(
                    {
                        "active_model_id": state.active_model_id,
                        "active_label": state.backend_label,
                        "models": list_available_models(state.workspace_root),
                    }
                )
                return

            if path == "/api/conversations":
                self._send_json({"conversations": state.conv_store.list_summaries()})
                return

            if path.startswith("/api/conversations/"):
                conv_id = path.split("/")[-1]
                conv = state.conv_store.get(conv_id)
                if conv is None:
                    self._send_json({"error": "会話が見つかりません"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(conv)
                return

            if path == "/api/memories":
                self._send_json({"memories": [asdict(m) for m in state.memory_store.list_all()]})
                return

            if path == "/api/cartridges":
                state.cartridge_registry.refresh()
                self._send_json({"cartridges": state.cartridge_registry.list_cartridges()})
                return

            if path == "/api/playbook":
                self._send_json(
                    {
                        "rules": [asdict(r) for r in state.playbook.list_rules()],
                        "workspace_brief": state.playbook.workspace_brief,
                        "last_sleep_at": state.playbook.last_sleep_at,
                    }
                )
                return

            if path == "/api/continual/status":
                q_path = state.workspace_root / "data" / "app" / "continual_queue.jsonl"
                queue_items: list[dict] = []
                if q_path.is_file():
                    for ln in q_path.read_text(encoding="utf-8", errors="replace").splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            queue_items.append(json.loads(ln))
                        except Exception:
                            continue

                sessions: list[dict] = []
                ckpt_dir = state.workspace_root / "checkpoints"
                if ckpt_dir.is_dir():
                    for sp in sorted(ckpt_dir.rglob("*session*.pt"))[:12]:
                        try:
                            s = ContinualOrthoSlotSession.load_state(sp)
                            occ = round(
                                sum(float(m.float().mean().item()) for m in s.frozen_masks.values())
                                / max(1, len(s.frozen_masks)),
                                4,
                            )
                            sessions.append(
                                {
                                    "name": sp.parent.name + "/" + sp.name,
                                    "rounds": s.round_count,
                                    "slot_occupancy": occ,
                                    "adaptive_gate": s.adaptive_spectral_gate,
                                    "layers": len(s.layer_shapes),
                                }
                            )
                        except Exception:
                            continue

                state.cartridge_registry.refresh()
                archived_items = load_l3_knowledge_items(state.workspace_root, include_pending=False)
                self._send_json(
                    {
                        "queue_count": len(queue_items),
                        "archived_count": len(archived_items),
                        "queue_recent": queue_items[-8:],
                        "sessions": sessions,
                        "cartridges_count": len(state.cartridge_registry.list_cartridges()),
                    }
                )
                return

            if path == "/api/strata/status":
                st = detect_local_strata(timeout_s=0.35)
                strata_rep = state.workspace_root / "checkpoints" / "Strata-OrthoSlot-Fusion" / "strata_orthoslot_fusion_report.json"
                st["strata_orthoslot_report_ready"] = strata_rep.is_file()
                st["active"] = isinstance(state.backend, StrataBackend)
                self._send_json(st)
                return

            if path == "/api/sleep-evolve/status":
                eng = SleepEvolutionEngine(state.workspace_root)
                self._send_json(eng.get_status())
                return

            if path == "/api/cockpit/telemetry":
                gpu = _query_gpu_status()
                state.cartridge_registry.refresh()
                l3_items = load_l3_knowledge_items(state.workspace_root, include_pending=False)
                sleep_st = SleepEvolutionEngine(state.workspace_root).get_status()
                strata_active = isinstance(state.backend, StrataBackend)
                titan_ready = (state.workspace_root / "checkpoints" / "aether_titan_v4" / "latest.pt").is_file()
                self._send_json(
                    {
                        "version": "v5.0-overdrive",
                        "active_model_id": state.active_model_id,
                        "active_label": state.backend_label,
                        "gpu": gpu,
                        "strata_active": strata_active,
                        "titan_v4_ready": titan_ready,
                        "l3_trained_count": len(l3_items),
                        "cartridges_count": len(state.cartridge_registry.list_cartridges()),
                        "sleep_evolution": sleep_st,
                        "theories": [
                            {"id": "mHC", "active": True},
                            {"id": "Engram", "active": True},
                            {"id": "MIRAS", "active": True},
                            {"id": "EAT+MTI", "active": True},
                            {"id": "PulseKV", "active": True},
                            {"id": "Strata-Ortho", "active": True},
                        ],
                    }
                )
                return

            if path == "/api/photon/extensions":
                hier_ckpt = state.workspace_root / "checkpoints" / "Photon-Hierarchical-MiniLLM" / "photon_hier_s2_latest.pt"
                pulse_ckpt = state.workspace_root / "checkpoints" / "Photon-Pulse-Invention" / "photon_pulse_latest.pt"
                vlm_rep = state.workspace_root / "checkpoints" / "Spatial-PHOTON-VLM" / "spatial_photon_vlm_report.json"
                vlm_v2_rep = state.workspace_root / "checkpoints" / "Spatial-PHOTON-v2-Invention" / "spatial_photon_v2_report.json"
                pulse_kv_rep = state.workspace_root / "checkpoints" / "PulseKV-Invention" / "pulse_kv_showdown_report.json"
                strata_rep = state.workspace_root / "checkpoints" / "Strata-OrthoSlot-Fusion" / "strata_orthoslot_fusion_report.json"
                v4_rep = state.workspace_root / "checkpoints" / "Frontier-Theories-v4" / "frontier_theories_v4_report.json"
                self._send_json(
                    {
                        "spatial_photon": {
                            "enabled": True,
                            "zero_retrain": True,
                            "report_ready": vlm_rep.is_file(),
                        },
                        "spatial_photon_v2": {
                            "enabled": True,
                            "mode": "query_guided_scout_sniper",
                            "report_ready": vlm_v2_rep.is_file(),
                        },
                        "pulse_kv": {
                            "enabled": True,
                            "zero_retrain": True,
                            "flash_attn_compatible": True,
                            "wht_q4_ready": True,
                            "report_ready": pulse_kv_rep.is_file(),
                        },
                        "strata_orthoslot": {
                            "enabled": True,
                            "hot_expert_pinning": True,
                            "zero_replay_cold_l3": True,
                            "report_ready": strata_rep.is_file(),
                        },
                        "frontier_theories_v4": {
                            "enabled": True,
                            "mhc_birkhoff_sinkhorn": True,
                            "engram_o1_ngram_memory": True,
                            "miras_huber_attentional_bias": True,
                            "eat_mti_refrain_controller": True,
                            "report_ready": v4_rep.is_file(),
                        },
                        "hierarchical_decoder": {
                            "enabled": True,
                            "chunk_size": 4,
                            "checkpoint_ready": hier_ckpt.is_file(),
                            "checkpoint": str(hier_ckpt) if hier_ckpt.is_file() else None,
                        },
                        "photon_pulse": {
                            "enabled": True,
                            "dynamic_chunk_range": [1, 8],
                            "cross_readout": True,
                            "checkpoint_ready": pulse_ckpt.is_file(),
                            "checkpoint": str(pulse_ckpt) if pulse_ckpt.is_file() else None,
                        },
                    }
                )
                return

            self._send_json({"error": "Not Found"}, HTTPStatus.NOT_FOUND)

        def _is_remote_sensitive_blocked(self, path: str) -> bool:
            """LAN 公開 (`--host 0.0.0.0`) 時に、非ローカル端末からの無認証コード実行・学習・設定変更を遮断する."""
            import os

            sensitive_paths = {
                "/api/run-python",
                "/api/overdrive/solve",
                "/api/sleep-evolve/run",
                "/api/sleep-consolidate",
                "/api/continual/train",
                "/api/undo",
                "/api/strata/connect",
                "/api/switch-model",
            }
            if path not in sensitive_paths:
                return False
            client_ip = str(self.client_address[0] if self.client_address else "")
            if client_ip in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1"):
                return False
            expected = os.environ.get("AETHER_API_TOKEN", "").strip()
            if not expected:
                return True
            auth = str(self.headers.get("Authorization", "")).strip()
            x_tok = str(self.headers.get("X-Aether-Token", "")).strip()
            provided = auth[7:].strip() if auth.lower().startswith("bearer ") else x_tok
            return provided != expected

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if self._is_remote_sensitive_blocked(path):
                self._send_json(
                    {
                        "ok": False,
                        "error": (
                            "セキュリティ保護: ローカルホスト以外からのコード実行・学習・モデル切替 API は既定でブロックされます。"
                            "環境変数 AETHER_API_TOKEN を設定し Authorization: Bearer <token> で認証してください。"
                        ),
                    },
                    HTTPStatus.FORBIDDEN,
                )
                return

            try:
                data = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"JSON パースエラー: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/conversations":
                conv = state.conv_store.create(title=str(data.get("title", "新しいチャット")))
                self._send_json(conv, HTTPStatus.CREATED)
                return

            if path == "/api/memories":
                try:
                    item = state.memory_store.add(
                        content=str(data.get("content", "")),
                        category=str(data.get("category", "general")),
                    )
                    self._send_json(asdict(item), HTTPStatus.CREATED)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path.startswith("/api/conversations/") and path.endswith("/documents"):
                conv_id = path.split("/")[-2]
                conv = state.conv_store.get(conv_id)
                if conv is None:
                    self._send_json({"error": "会話が見つかりません"}, HTTPStatus.NOT_FOUND)
                    return
                name = str(data.get("name", "document.txt")).strip() or "document.txt"
                content = str(data.get("content", ""))
                if not content.strip():
                    self._send_json({"error": "文書が空です"}, HTTPStatus.BAD_REQUEST)
                    return
                docs = conv.setdefault("documents", [])
                docs.append({"name": name, "content": content, "chars": len(content)})
                state.conv_store.save(conv)
                self._send_json({"documents": [{"name": d["name"], "chars": d["chars"]} for d in docs]})
                return

            if path == "/api/sleep-consolidate":
                summary = state.playbook.run_sleep_consolidation(
                    workspace_root=state.workspace_root,
                    conversations_dir=state.conv_store.root,
                )
                self._send_json(summary)
                return

            if path == "/api/sleep-evolve/run":
                mode = str(data.get("mode", "fast_session")).strip() or "fast_session"
                if mode not in ("fast_session", "hf_1.7b"):
                    self._send_json({"ok": False, "error": f"不正な mode です: {mode}"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    with state.infer_lock:
                        eng = SleepEvolutionEngine(state.workspace_root)
                        res = eng.run_sleep_cycle(mode=mode)
                        state.cartridge_registry.refresh()
                    code = HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST
                    self._send_json(res, code)
                except Exception as exc:
                    self._send_json({"ok": False, "error": f"睡眠進化エラー: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if path == "/api/overdrive/solve":
                problem = str(data.get("problem", "")).strip()
                if not problem:
                    self._send_json({"ok": False, "error": "problem は必須です"}, HTTPStatus.BAD_REQUEST)
                    return
                max_repairs = max(0, min(5, int(data.get("max_repairs", 3))))
                problem_id = str(data.get("problem_id", "web_overdrive")).strip() or "web_overdrive"
                conv_id = str(data.get("conversation_id", "")).strip()
                ext_test = str(data.get("external_test", "")).strip() or None
                use_oracle = bool(data.get("use_external_as_oracle", False))
                try:
                    with state.infer_lock:
                        solver = StrataOverdriveSolver(
                            state.backend,
                            max_repairs=max_repairs,
                            sleep_workspace=state.workspace_root,
                        )
                        od = solver.solve(
                            problem,
                            external_test=ext_test,
                            problem_id=problem_id,
                            use_external_as_oracle=use_oracle,
                        )
                    payload = {"ok": True, **od.to_dict()}
                    if conv_id or bool(data.get("save_to_conversation", False)):
                        conv = state.conv_store.get(conv_id) if conv_id else None
                        if conv is None:
                            conv = state.conv_store.create(title=f"⚡ {problem[:22]}")
                        conv["messages"].append({"role": "user", "content": f"⚡ [Overdrive 自己修復] {problem}"})
                        badge = "✅ 自己テスト全通過" if od.self_tests_passed else "⚠️ 部分通過"
                        sleep_note = " · 💤 睡眠進化キュー自動登録済" if od.recorded_to_sleep else ""
                        conv["messages"].append(
                            {
                                "role": "assistant",
                                "content": (
                                    f"⚡ **Overdrive 完了** ({badge} · 修復 {od.repairs_used} 回 · {od.total_elapsed_s}s{sleep_note})\n\n"
                                    f"```python\n{od.code}\n```"
                                ),
                                "elapsed_s": od.total_elapsed_s,
                            }
                        )
                        state.conv_store.save(conv)
                        payload["conversation_id"] = conv["id"]
                    self._send_json(payload)
                except Exception as exc:
                    self._send_json({"ok": False, "error": f"Overdrive エラー: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if path == "/api/strata/connect":
                base_url = str(data.get("base_url", "http://127.0.0.1:8080/v1")).strip()
                model_name = str(data.get("model", "auto")).strip() or "auto"
                api_key = str(data.get("api_key", "strata-local")).strip() or "strata-local"
                probe = probe_strata_endpoint(base_url, api_key=api_key, timeout_s=1.5)
                if not probe.get("online"):
                    self._send_json(
                        {"ok": False, "error": f"Strata サーバーに接続できません ({probe['base_url']}): {probe.get('error', '')}"},
                        HTTPStatus.BAD_GATEWAY,
                    )
                    return
                resolved_model = model_name if model_name != "auto" else (probe["models"][0] if probe["models"] else "auto")
                with state.infer_lock:
                    try:
                        state.backend.close()
                    except Exception:
                        pass
                    new_backend = StrataBackend(base_url=probe["base_url"], model=resolved_model, api_key=api_key)
                    new_label = f"Strata 3階層MoE ({resolved_model} @ {probe['base_url']})"
                    state.backend = new_backend
                    state.backend_label = new_label
                    state.active_model_id = "strata-live"
                    state.agent.backend = new_backend
                self._send_json(
                    {
                        "ok": True,
                        "active_model_id": "strata-live",
                        "model": new_label,
                        "base_url": probe["base_url"],
                        "strata_models": probe["models"],
                        "latency_ms": probe["latency_ms"],
                    }
                )
                return

            if path == "/api/switch-model":
                model_id = str(data.get("model_id", "")).strip()
                if not model_id:
                    self._send_json({"error": "model_id は必須です"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    with state.infer_lock:
                        old_backend = state.backend
                        try:
                            old_backend.close()
                        except Exception:
                            pass
                        new_backend, new_label = instantiate_model_by_id(model_id, state.workspace_root)
                        state.backend = new_backend
                        state.backend_label = new_label
                        state.active_model_id = model_id
                        state.agent.backend = new_backend
                    self._send_json({"ok": True, "active_model_id": model_id, "model": new_label})
                except Exception as exc:
                    self._send_json({"error": f"モデル切替に失敗しました: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/run-python":
                code = str(data.get("code", "")).strip()
                if not code:
                    self._send_json({"error": "実行する Python コードが空です"}, HTTPStatus.BAD_REQUEST)
                    return
                res = run_python_sandbox(code, timeout_s=8.0)
                self._send_json(
                    {
                        "passed": res.passed,
                        "returncode": res.returncode,
                        "stdout": res.stdout,
                        "stderr": res.stderr,
                        "elapsed_s": round(res.elapsed_s, 3),
                    }
                )
                return

            if path == "/api/cartridges/route":
                q = str(data.get("query", "")).strip()
                state.cartridge_registry.refresh()
                best, score, ranking = state.cartridge_registry.route_query(q)
                self._send_json(
                    {
                        "query": q,
                        "selected": best.to_dict() if best is not None else None,
                        "score": score,
                        "ranking": ranking,
                    }
                )
                return

            if path == "/api/undo":
                # Local Claude Code の直前 file_edit / file_write を 1 クリック復元
                undo_tools = ToolRegistry(
                    memory_store=state.memory_store,
                    workspace_root=state.workspace_root,
                    enable_workspace=True,
                    enable_workspace_edit=True,
                )
                out = undo_tools.execute("file_undo", {})
                self._send_json({"ok": out.ok, "output": out.output})
                return

            if path == "/api/vision/spatial-photon":
                from PIL import Image

                img_b64 = str(data.get("image_base64", "")).strip()
                img_path_str = str(data.get("image_path", "")).strip()
                max_rois = max(1, min(6, int(data.get("max_rois", 3))))
                global_max_tokens = max(64, min(512, int(data.get("global_max_tokens", 192))))
                try:
                    if img_b64:
                        raw_b64 = img_b64.split(",", 1)[1] if "," in img_b64 else img_b64
                        img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
                    elif img_path_str:
                        p = Path(img_path_str)
                        if not p.is_absolute():
                            p = (state.workspace_root / p).resolve()
                        if not p.is_file():
                            self._send_json({"error": f"画像ファイルが見つかりません: {p}"}, HTTPStatus.NOT_FOUND)
                            return
                        img = Image.open(p).convert("RGB")
                    else:
                        self._send_json({"error": "image_base64 または image_path が必要です"}, HTTPStatus.BAD_REQUEST)
                        return

                    eng = SpatialPhotonEngine(global_max_tokens=global_max_tokens, max_rois=max_rois)
                    plan = eng.compress(img)
                    self._send_json({"ok": True, "plan": plan.summary_dict()})
                except Exception as exc:
                    self._send_json({"error": f"Spatial PHOTON 圧縮エラー: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/vision/spatial-photon-v2":
                from PIL import Image

                img_b64 = str(data.get("image_base64", "")).strip()
                question = str(data.get("question", "")).strip()
                cells_in = data.get("cells")
                grid_rows = max(2, min(6, int(data.get("grid_rows", 3))))
                grid_cols = max(2, min(6, int(data.get("grid_cols", 4))))
                try:
                    if not img_b64:
                        self._send_json({"error": "image_base64 は必須です"}, HTTPStatus.BAD_REQUEST)
                        return
                    raw_b64 = img_b64.split(",", 1)[1] if "," in img_b64 else img_b64
                    img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
                    v2 = QueryGuidedSpatialPhoton(grid_rows=grid_rows, grid_cols=grid_cols)
                    scout_img, scout_tok = v2.build_scout_image(img)
                    scout_prompt = v2.build_scout_prompt(question or "Inspect key details")
                    out_payload: dict = {
                        "ok": True,
                        "orig_size": [img.width, img.height],
                        "scout_size": [scout_img.width, scout_img.height],
                        "scout_visual_tokens": scout_tok,
                        "grid": [grid_rows, grid_cols],
                        "valid_cells": v2.valid_cells(),
                        "scout_prompt": scout_prompt,
                    }
                    if isinstance(cells_in, list) and cells_in:
                        picked = v2.parse_scout_cells(" ".join(str(c) for c in cells_in), max_cells=len(cells_in))
                        _, rois, sniper_tok = v2.crop_sniper_cells(img, picked)
                        out_payload["picked_cells"] = picked
                        out_payload["sniper_visual_tokens"] = sniper_tok
                        out_payload["total_visual_tokens"] = scout_tok + sniper_tok
                        out_payload["rois"] = [r.to_dict() for r in rois]
                    self._send_json(out_payload)
                except Exception as exc:
                    self._send_json({"error": f"Spatial PHOTON v2 エラー: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/vision/unload":
                with state.infer_lock:
                    freed = QueryGuidedSpatialPhoton.unload_cached_qwen35()
                self._send_json({"ok": True, "unloaded": freed})
                return

            if path == "/api/vision/ask":
                from PIL import Image

                img_b64 = str(data.get("image_base64", "")).strip()
                img_path_str = str(data.get("image_path", "")).strip()
                question = str(data.get("question", "")).strip()
                conv_id = str(data.get("conversation_id", "")).strip()
                dry_run = bool(data.get("dry_run", False))
                keep_loaded = bool(data.get("keep_loaded", False))
                max_cells = max(1, min(3, int(data.get("max_cells", 2))))
                if not question:
                    self._send_json({"error": "question は必須です"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    if img_b64:
                        raw_b64 = img_b64.split(",", 1)[1] if "," in img_b64 else img_b64
                        img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
                    elif img_path_str:
                        p = Path(img_path_str)
                        if not p.is_absolute():
                            p = (state.workspace_root / p).resolve()
                        if not p.is_file():
                            self._send_json({"error": f"画像ファイルが見つかりません: {p}"}, HTTPStatus.NOT_FOUND)
                            return
                        img = Image.open(p).convert("RGB")
                    else:
                        self._send_json({"error": "image_base64 または image_path が必要です"}, HTTPStatus.BAD_REQUEST)
                        return

                    v2 = QueryGuidedSpatialPhoton(grid_rows=3, grid_cols=4, scout_max_tokens=224, sniper_max_tokens_each=288)
                    if dry_run:
                        scout_img, scout_tok = v2.build_scout_image(img)
                        picked = v2.parse_scout_cells(str(data.get("cells_hint", "B3")), max_cells=max_cells)
                        _, rois, sniper_tok = v2.crop_sniper_cells(img, picked)
                        res = {
                            "ok": True,
                            "dry_run": True,
                            "question": question,
                            "answer": f"[DryRun] Scout 狙撃セル: {', '.join(picked)} ({scout_tok + sniper_tok} visual tokens)",
                            "picked_cells": picked,
                            "scout_tokens": scout_tok,
                            "sniper_tokens": sniper_tok,
                            "total_visual_tokens": scout_tok + sniper_tok,
                            "rois": [r.to_dict() for r in rois],
                        }
                    else:
                        with state.infer_lock:
                            res = v2.answer_with_qwen35(
                                img,
                                question,
                                max_cells=max_cells,
                                unload_after=(not keep_loaded),
                            )

                    # 会話履歴へ 4K 画像質問と狙撃回答を自動保存（conversation_id 指定または新規作成時）
                    if conv_id or bool(data.get("save_to_conversation", False)):
                        conv = state.conv_store.get(conv_id) if conv_id else None
                        if conv is None:
                            conv = state.conv_store.create(title=f"🖼️ {question[:24]}")
                        cells_str = ", ".join(res.get("picked_cells") or [])
                        ratio_str = f" · {res['token_reduction_ratio']}×省トークン" if res.get("token_reduction_ratio") else ""
                        conv["messages"].append({"role": "user", "content": f"🖼️ [4K画像質問] {question}"})
                        conv["messages"].append(
                            {
                                "role": "assistant",
                                "content": f"🎯 **Spatial PHOTON v2 狙撃** `[{cells_str}]` ({res.get('total_visual_tokens', 0)} tok{ratio_str})\n\n{res.get('answer', '')}",
                                "elapsed_s": res.get("elapsed_s", 0.0),
                            }
                        )
                        state.conv_store.save(conv)
                        res["conversation_id"] = conv["id"]
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": f"Spatial PHOTON v2 質問エラー: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/continual/train":
                mode = str(data.get("mode", "fast_session")).strip() or "fast_session"
                if mode not in ("fast_session", "hf_1.7b"):
                    self._send_json({"error": f"不正な mode です: {mode}"}, HTTPStatus.BAD_REQUEST)
                    return
                label = str(data.get("label", "")).strip() or None
                try:
                    with state.infer_lock:
                        res = run_continual_queue_training(
                            state.workspace_root,
                            mode=mode,
                            round_label=label,
                        )
                        state.cartridge_registry.refresh()
                    status_code = HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST
                    self._send_json(res, status_code)
                except Exception as exc:
                    self._send_json({"error": f"L3 学習エラー: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if path == "/api/continual/queue":
                q_txt = str(data.get("q", "")).strip()
                a_txt = str(data.get("a", "")).strip()
                label = str(data.get("label", "user_fact")).strip() or "user_fact"
                if not q_txt or not a_txt:
                    self._send_json({"error": "q と a は必須です"}, HTTPStatus.BAD_REQUEST)
                    return
                q_path = state.workspace_root / "data" / "app" / "continual_queue.jsonl"
                q_path.parent.mkdir(parents=True, exist_ok=True)
                entry = {"q": q_txt, "a": a_txt, "label": label}
                with q_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                self._send_json({"ok": True, "entry": entry}, HTTPStatus.CREATED)
                return

            if path == "/api/chat/stream":
                self._handle_chat_stream(data)
                return

            self._send_json({"error": "Not Found"}, HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path.startswith("/api/conversations/") and path.endswith("/documents"):
                conv_id = path.split("/")[-2]
                conv = state.conv_store.get(conv_id)
                if conv is None:
                    self._send_json({"error": "会話が見つかりません"}, HTTPStatus.NOT_FOUND)
                    return
                conv["documents"] = []
                state.conv_store.save(conv)
                self._send_json({"ok": True})
                return

            if path.startswith("/api/conversations/"):
                conv_id = path.split("/")[-1]
                ok = state.conv_store.delete(conv_id)
                self._send_json({"ok": ok})
                return

            if path.startswith("/api/memories/"):
                mem_id = path.split("/")[-1]
                ok = state.memory_store.delete(mem_id)
                self._send_json({"ok": ok})
                return

            self._send_json({"error": "Not Found"}, HTTPStatus.NOT_FOUND)

        def _handle_chat_stream(self, data: dict) -> None:
            conv_id = str(data.get("conversation_id", "")).strip()
            user_message = str(data.get("message", "")).strip()
            thinking_mode = str(data.get("thinking_mode", "auto"))
            enable_web = bool(data.get("enable_web", True))
            enable_python = bool(data.get("enable_python", True))
            enable_workspace = bool(data.get("enable_workspace", False))
            enable_workspace_edit = bool(data.get("enable_workspace_edit", False))

            if not user_message:
                self._send_json({"error": "メッセージが空です"}, HTTPStatus.BAD_REQUEST)
                return

            conv = state.conv_store.get(conv_id) if conv_id else None
            if conv is None:
                conv = state.conv_store.create(title=user_message[:28])

            if not conv["messages"] and conv.get("title") in {"新しいチャット", ""}:
                conv["title"] = user_message.replace("\n", " ")[:28]

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def emit(event: dict) -> None:
                chunk = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

            emit({"type": "meta", "conversation_id": conv["id"], "title": conv["title"]})

            history = [{"role": m["role"], "content": m["content"]} for m in conv.get("messages", [])]
            docs = conv.get("documents", [])

            final_event: dict | None = None
            try:
                with state.infer_lock:
                    for ev in state.agent.stream_turn(
                        history=history,
                        user_message=user_message,
                        documents=docs,
                        thinking_mode=thinking_mode,
                        enable_web=enable_web,
                        enable_python=enable_python,
                        enable_workspace=enable_workspace,
                        enable_workspace_edit=enable_workspace_edit,
                    ):
                        emit(ev)
                        if ev.get("type") == "done":
                            final_event = ev

                if final_event is not None:
                    conv["messages"].append({"role": "user", "content": user_message})
                    conv["messages"].append(
                        {
                            "role": "assistant",
                            "content": final_event.get("answer", ""),
                            "thinking": final_event.get("thinking", ""),
                            "tools_used": final_event.get("tools_used", []),
                            "elapsed_s": final_event.get("elapsed_s", 0.0),
                        }
                    )
                    state.conv_store.save(conv)
            except Exception as exc:
                try:
                    emit({"type": "error", "message": str(exc)})
                except Exception:
                    pass

    return FrontierHTTPHandler


def create_server(
    state: AppState,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> ThreadingHTTPServer:
    handler_cls = make_handler(state)
    return ThreadingHTTPServer((host, port), handler_cls)


def resolve_aether_qwen35_paths(
    quant: str = "q4km",
    aether_gguf: str | None = None,
    aether_lora_gguf: str = "checkpoints/Aether-8B-v2/Aether-8B-v2-lora-f16.gguf",
) -> tuple[Path, Path | None, str]:
    """Aether-Qwen3.5-9B-v1 の量子化プロファイル (q4km / iq4xs / iq3m) から GGUF / LoRA パスと表示名を解決する."""
    base_dir = Path("checkpoints/Aether-Qwen3.5-9B-v1")
    custom_lora = aether_lora_gguf != "checkpoints/Aether-8B-v2/Aether-8B-v2-lora-f16.gguf"
    if quant == "iq3m":
        model_p = Path(aether_gguf) if aether_gguf else (base_dir / "gguf" / "Aether-Qwen3.5-9B-v1-AetherIQ3_M.gguf")
        lora_p = Path(aether_lora_gguf) if custom_lora else None
        desc = "Merged Aether-IQ3_M 4GB級"
    elif quant == "iq4xs":
        model_p = Path(aether_gguf) if aether_gguf else (base_dir / "gguf" / "Aether-Qwen3.5-9B-v1-AetherIQ4_XS.gguf")
        lora_p = Path(aether_lora_gguf) if custom_lora else None
        desc = "Merged Aether-IQ4_XS"
    else:
        model_p = Path(aether_gguf) if aether_gguf else (base_dir / "gguf" / "Qwen3.5-9B-Q4_K_M.gguf")
        lora_p = Path(aether_lora_gguf) if custom_lora else (base_dir / "Aether-Qwen3.5-9B-v1-lora-f16.gguf")
        desc = "C++ CUDA Q4_K_M + FP16 LoRA"
    return model_p, lora_p, desc


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="万能ローカルフロンティアAI Web アプリ（Aether Frontier AI）")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="待受ホスト（0.0.0.0 でLAN内スマホからもアクセス可能）")
    parser.add_argument("--port", type=int, default=7860, help="ポート番号")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "strata", "photon", "native", "photon-pulse", "qwopus", "aether-qwen35", "aether-gguf", "aether", "grafted", "openai", "mini"])
    parser.add_argument("--strata-url", type=str, default=None, help="Strata ローカル OpenAI 互換 API URL (例: http://127.0.0.1:8080/v1)")
    parser.add_argument("--aether-dir", type=str, default="checkpoints/Aether-8B-v2/lora_adapter", help="自己進化済み Aether-8B-v2 LoRA アダプタのパス")
    parser.add_argument("--aether-gguf", type=str, default=None, help="Aether-8B ベース GGUF のパス")
    parser.add_argument("--aether-lora-gguf", type=str, default="checkpoints/Aether-8B-v2/Aether-8B-v2-lora-f16.gguf", help="Aether-8B LoRA GGUF のパス")
    parser.add_argument("--quant", type=str, default="q4km", choices=["q4km", "iq4xs", "iq3m"], help="Aether-Qwen3.5-9B-v1 の量子化サイズ選択 (q4km / iq4xs / iq3m=4GB級)")
    parser.add_argument("--dflash2", action="store_true", help="DFlash2 ブロック拡散投機デコードを有効化（2.5倍速・Opt-in）")
    parser.add_argument("--draft-gguf", type=str, default=None, help="DFlash2 等のドラフトヘッド GGUF のパス")
    parser.add_argument("--grafted-dir", type=str, default="checkpoints/aether_qwen_titans", help="改造済み Aether-Qwen-Titans モデルのパス")
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--photon-bundle", type=str, default=None)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--exact-tokens", type=int, default=4096)
    parser.add_argument("--kv-type", type=str, default="q4_0", choices=["f16", "q8_0", "q4_0"])
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", type=str, default="default")
    parser.add_argument("--api-key", type=str, default="local")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/hybrid_ja/latest.pt")
    parser.add_argument("--data-dir", type=str, default="data/app")
    parser.add_argument("--open", dest="open_browser", action="store_true", help="起動時に自動でブラウザを開く")
    args = parser.parse_args()

    active_id = "aether-9b-q4km"
    if args.backend == "auto":
        backend, label, active_id = resolve_auto_backend(Path.cwd().resolve(), kv_type=args.kv_type)
    elif args.backend == "strata":
        if args.strata_url:
            s_url = args.strata_url
            m_name = args.model if args.model != "default" else "auto"
        else:
            st = detect_local_strata(timeout_s=0.6)
            s_url = st["base_url"]
            m_name = (args.model if args.model != "default" else (st["models"][0] if st["models"] else "auto"))
        backend = StrataBackend(base_url=s_url, model=m_name, api_key=args.api_key)
        label = f"Strata 3階層MoE ({m_name} @ {s_url})"
        active_id = "strata-live"
    elif args.backend == "native":
        backend, label = instantiate_model_by_id("aether-native-1.7b", Path.cwd().resolve())
        active_id = "aether-native-1.7b"
    elif args.backend == "photon-pulse":
        backend, label = instantiate_model_by_id("mini-photon-pulse", Path.cwd().resolve())
        active_id = "mini-photon-pulse"
    elif args.backend == "photon":
        assets = detect_local_photon_assets()
        bundle_name = (Path(args.photon_bundle).name if args.photon_bundle else (assets["photon_bundle"].name if assets["photon_bundle"] else "PHOTON"))
        backend = PhotonBackend(
            worker=args.worker,
            photon_bundle=args.photon_bundle,
            context=args.context,
            exact_tokens=args.exact_tokens,
            kv_type=args.kv_type,
            device=args.device,
        )
        label = f"{bundle_name} (PHOTON {args.kv_type})"
        active_id = "photon-27b"
    elif args.backend == "qwopus":
        model_p = Path(args.aether_gguf) if args.aether_gguf else Path("checkpoints/Qwopus3.5-9B-v3/Qwopus3.5-9B-v3.Q4_K_M.gguf")
        lora_p = Path(args.aether_lora_gguf) if args.aether_lora_gguf != "checkpoints/Aether-8B-v2/Aether-8B-v2-lora-f16.gguf" else None
        backend = AetherGGUFBackend(
            model_gguf=model_p,
            lora_gguf=lora_p,
            context=min(args.context, 8192),
        )
        suffix = f" + {lora_p.parent.name}" if lora_p else ""
        label = f"Qwopus3.5-9B-v3{suffix} (Opus Distilled Q4_K_M)"
    elif args.backend == "aether-qwen35":
        model_p, lora_p, quant_desc = resolve_aether_qwen35_paths(
            quant=args.quant,
            aether_gguf=args.aether_gguf,
            aether_lora_gguf=args.aether_lora_gguf,
        )
        default_draft = Path("checkpoints/Aether-Qwen3.5-9B-v1/dflash2/qwen3.5-9b-dflash2-Q4_K_M.gguf")
        draft_p = Path(args.draft_gguf) if args.draft_gguf else (default_draft if args.dflash2 and default_draft.is_file() else None)
        backend = AetherGGUFBackend(
            model_gguf=model_p,
            lora_gguf=lora_p,
            draft_gguf=draft_p,
            spec_type="draft-dflash2",
            spec_draft_n_max=16,
            context=min(args.context, 8192),
        )
        turbo = " + DFlash2 Turbo" if draft_p else ""
        label = f"Aether-Qwen3.5-9B-v1 ({quant_desc}{turbo})"
    elif args.backend == "aether-gguf":
        backend = AetherGGUFBackend(
            model_gguf=args.aether_gguf,
            lora_gguf=args.aether_lora_gguf,
            context=min(args.context, 16384),
        )
        label = f"Aether-8B-v2 (C++ CUDA Q4_K_M + FP16 LoRA)"
    elif args.backend == "aether":
        backend = AetherLoRABackend(adapter_dir=args.aether_dir)
        label = f"{Path(args.aether_dir).parent.name} (4-bit LoRA)"
    elif args.backend == "grafted":
        backend = GraftedModelBackend(model_dir=args.grafted_dir, device="auto")
        label = f"Aether-Qwen-Titans ({Path(args.grafted_dir).name})"
    elif args.backend == "openai":
        backend = OpenAICompatBackend(base_url=args.base_url, model=args.model, api_key=args.api_key)
        label = f"OpenAI API ({args.model})"
    else:
        backend = MiniLLMBackend(checkpoint=args.checkpoint, kv_type=args.kv_type)
        label = f"MiniLLM ({Path(args.checkpoint).parent.name})"

    if args.backend == "aether-qwen35":
        active_id = "aether-9b-dflash2" if args.dflash2 else ("aether-9b-iq3m" if args.quant == "iq3m" else "aether-9b-q4km")
    elif args.backend == "mini":
        active_id = "mini-recurrent"

    state = AppState(
        backend=backend,
        backend_label=label,
        data_dir=args.data_dir,
        listen_port=args.port,
        active_model_id=active_id,
    )
    server = create_server(state, host=args.host, port=args.port)
    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    lan_urls = [f"http://{ip}:{args.port}" for ip in _detect_lan_ips()] if args.host == "0.0.0.0" else []
    print("=" * 68)
    print(f"Aether Frontier AI — 万能ローカルAIサーバー起動")
    print(f"PC URL    : {url}")
    if lan_urls:
        print(f"スマホURL : {', '.join(lan_urls)}  (同一Wi-Fiから接続)")
    print(f"モデル    : {label}")
    print(f"機能      : Opus思考 | ワークスペース読取 | Sleep-Time RSEA | Python自動検算 | Web検索")
    print("=" * 68)

    if args.open_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nサーバーを終了します...")
    finally:
        server.server_close()
        backend.close()


if __name__ == "__main__":
    main()
