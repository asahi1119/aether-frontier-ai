"""Frontier 思考エンジン用の統一 LLM バックエンド群.

以下の3種類のバックエンドを同一インターフェースで透過的に扱えます:
1. PhotonBackend: 手元の photon-core.exe + Qwen3.8-27B (.photon / 展開済みバンドル) を直接駆動
   （PHOTON 研究で実証した SHINO_KV_TYPE=q4_0 + exact_tokens + search_steps 対応）
2. OpenAICompatBackend: llama-server / Ollama / vLLM / LM Studio 等の OpenAI 互換 API
3. MiniLLMBackend: このリポジトリでゼロから学習した自作 MiniLLM チェックポイント
"""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import time
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from mini_llm.chat import load_model_and_tokenizer
from mini_llm.kv_cache import KVCacheConfig
from mini_llm.train import resolve_device


@dataclass
class GenerationResult:
    text: str
    elapsed_s: float
    tokens: int = 0
    raw: dict | None = None


class LLMBackend(ABC):
    """すべての推論バックエンドが実装する共通インターフェース."""

    @abstractmethod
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
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self) -> LLMBackend:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def render_chatml(messages: list[dict[str, str]], enable_thinking: bool = False) -> str:
    """Qwen3 / Qwen3.8 互換の ChatML テンプレートを描画する."""
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    if not enable_thinking:
        # Qwen3 系で思考トークンをスキップして直接回答させる標準フォーマット
        parts.append("<think>\n\n</think>\n\n")
    return "".join(parts)


def read_photon_bundle_config(photon_file: Path, bundles_cache_dir: Path | None = None) -> dict:
    """PHOTON v1 (.photon) ヘッダを読み取り、展開済みキャッシュへの runtime config を返す."""
    with photon_file.open("rb") as f:
        prefix = f.read(16)
        if len(prefix) != 16 or prefix[:8] != b"PHOTON1\n":
            raise ValueError(f"PHOTON v1 形式ではありません: {photon_file}")
        header_len = struct.unpack("<Q", prefix[8:])[0]
        raw = f.read(header_len)

    header = json.loads(raw.decode("utf-8"))
    key = hashlib.sha256(raw).hexdigest()
    runtime = header["runtime"]

    cache_root = bundles_cache_dir or (Path(os.environ.get("LOCALAPPDATA", "")) / "PHOTON-Rebuilt" / "bundles")
    folder = cache_root / key
    base_path = folder / "base.gguf"
    hier_path = folder / "hierarchy.gguf"

    if not (base_path.is_file() and hier_path.is_file()):
        # キャッシュ未展開の場合はそのまま展開する
        folder.mkdir(parents=True, exist_ok=True)
        origin = ((16 + header_len + 4095) // 4096) * 4096
        with photon_file.open("rb") as f:
            for entry in header["entries"]:
                f.seek(origin + int(entry["offset"]))
                remaining = int(entry["size"])
                with (folder / entry["name"]).open("wb") as out:
                    while remaining > 0:
                        chunk = f.read(min(remaining, 8 * 1024 * 1024))
                        if not chunk:
                            break
                        out.write(chunk)
                        remaining -= len(chunk)

    runtime["source"]["path"] = str(base_path.resolve())
    runtime["hierarchy"]["weights"] = str(hier_path.resolve())
    return runtime


def detect_local_photon_assets() -> dict[str, Path | None]:
    """手元 PC にすでにある PHOTON エンジンと .photon バンドルを自動検出する."""
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    photon_root = local_app / "PHOTON-Rebuilt"

    worker_candidates = [
        photon_root / "build-a14" / "photon-core.exe",
        photon_root / "build-cuda" / "photon-core.exe",
        Path.home() / "Documents" / "ChatGPT" / "PHOTON" / ".build" / "photon-core-cuda.exe",
        Path.home() / "Documents" / "ChatGPT" / "PHOTON" / ".build" / "photon-core.exe",
    ]
    worker = next((p for p in worker_candidates if p.is_file()), None)

    models_dir = photon_root / "models"
    photon_bundle: Path | None = None
    if models_dir.is_dir():
        # v2.photon があれば優先
        photons = sorted(models_dir.glob("*.photon"), key=lambda p: ("v2" not in p.name.lower(), p.name))
        if photons:
            photon_bundle = photons[0]

    bundles_dir = photon_root / "bundles"
    return {
        "worker": worker,
        "photon_bundle": photon_bundle,
        "bundles_dir": bundles_dir if bundles_dir.is_dir() else None,
    }


class PhotonBackend(LLMBackend):
    """PHOTON 研究の photon-core.exe (CUDA + q4_0 WHT KVキャッシュ) で Qwen3.8-27B 等を駆動."""

    def __init__(
        self,
        worker: str | Path | None = None,
        photon_bundle: str | Path | None = None,
        bundles_dir: str | Path | None = None,
        context: int = 32768,
        exact_tokens: int = 4096,
        search_steps: int = 0,
        kv_type: str = "q4_0",
        device: str = "cuda",
        threads: int = 8,
    ) -> None:
        detected = detect_local_photon_assets()
        self.worker = Path(worker) if worker else detected["worker"]
        self.photon_bundle = Path(photon_bundle) if photon_bundle else detected["photon_bundle"]
        self.bundles_dir = Path(bundles_dir) if bundles_dir else detected["bundles_dir"]

        if self.worker is None or not self.worker.is_file():
            raise FileNotFoundError(
                "photon-core.exe が見つかりません。--worker で指定するか --backend openai を使ってください。"
            )
        if self.photon_bundle is None or not self.photon_bundle.is_file():
            raise FileNotFoundError(".photon バンドルが見つかりません。--photon-bundle で指定してください。")

        self.context = context
        self.exact_tokens = exact_tokens
        self.search_steps = search_steps
        self.kv_type = kv_type
        self.device = device
        self.threads = threads
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_file = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        env = os.environ.copy()
        env["SHINO_KV_TYPE"] = self.kv_type
        env["PYTHONUTF8"] = "1"

        config = read_photon_bundle_config(self.photon_bundle, self.bundles_dir)
        if "hierarchy" in config:
            config["hierarchy"]["exact_tokens"] = self.exact_tokens
            if self.search_steps > 0:
                config["hierarchy"]["search_steps"] = self.search_steps

        # Windows の stderr パイプ 4KB バッファ満杯デッドロックを防ぐため一時ファイルへ出力
        self._stderr_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
        cmd = [str(self.worker.resolve()), "serve-internal", str(self.context), str(self.threads), self.device]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(config, ensure_ascii=False) + "\n")
        proc.stdin.flush()

        first = proc.stdout.readline()
        if not first:
            self._stderr_file.seek(0)
            err = self._stderr_file.read()
            proc.terminate()
            raise RuntimeError(f"photon-core の起動に失敗しました: {err.strip()}")
        ready_msg = json.loads(first)
        if not ready_msg.get("ready"):
            proc.terminate()
            raise RuntimeError(f"photon-core が ready を返しませんでした: {ready_msg}")

        self._proc = proc
        return proc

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
        proc = self._ensure_started()
        assert proc.stdin is not None and proc.stdout is not None

        t0 = time.perf_counter()
        prompt_text = render_chatml(messages, enable_thinking=enable_thinking)
        request = {
            "prompt": prompt_text,
            "budget": max_tokens,
            "stream": True,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
        }
        proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        proc.stdin.flush()

        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        collected: list[str] = []
        final_payload: dict | None = None

        for line in proc.stdout:
            if not line.strip():
                continue
            payload = json.loads(line)
            if "piece" in payload:
                piece = decoder.decode(bytes(payload["piece"]))
                collected.append(piece)
                if on_piece is not None and piece:
                    on_piece(piece)
                proc.stdin.write("continue\n")
                proc.stdin.flush()
            elif "error" in payload:
                raise RuntimeError(f"photon-core 生成エラー: {payload['error']}")
            elif "tokens" in payload or "text" in payload:
                tail = decoder.decode(b"", final=True)
                if tail:
                    collected.append(tail)
                    if on_piece is not None:
                        on_piece(tail)
                final_payload = payload
                break

        elapsed = time.perf_counter() - t0
        full_text = final_payload.get("text", "".join(collected)) if final_payload else "".join(collected)
        raw_tokens = final_payload.get("tokens", 0) if final_payload else 0
        tokens = len(raw_tokens) if isinstance(raw_tokens, list) else int(raw_tokens or 0)
        return GenerationResult(text=full_text, elapsed_s=elapsed, tokens=tokens, raw=final_payload)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except Exception:
                pass
            self._stderr_file = None


class OpenAICompatBackend(LLMBackend):
    """llama-server / Ollama / vLLM / LM Studio 等の OpenAI 互換 API バックエンド."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "default",
        api_key: str = "local",
        timeout_s: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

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
        t0 = time.perf_counter()
        url = f"{self.base_url}/chat/completions"
        body: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "stream": False,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        choice = data["choices"][0]["message"]
        text = choice.get("content") or ""
        if on_piece is not None and text:
            on_piece(text)
        usage = data.get("usage", {})
        return GenerationResult(
            text=text,
            elapsed_s=time.perf_counter() - t0,
            tokens=int(usage.get("completion_tokens", 0)),
            raw=data,
        )


class MiniLLMBackend(LLMBackend):
    """ゼロから自作した MiniLLM チェックポイントを Frontier エンジン上で動かすバックエンド."""

    def __init__(
        self,
        checkpoint: str | Path = "checkpoints/hybrid_ja/latest.pt",
        tokenizer: str | Path | None = None,
        kv_type: str = "q4_0",
        device: str = "auto",
    ) -> None:
        self.device = resolve_device(device)
        self.model, self.tokenizer = load_model_and_tokenizer(checkpoint, tokenizer, self.device)
        self.kv_config = KVCacheConfig(kv_type=kv_type, use_hadamard=True, sink_tokens=4)

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        seed: int = 42,
        enable_thinking: bool = False,
        on_piece: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        prompt = "\n".join(f"<|{m.get('role', 'user')}|>{m.get('content', '')}" for m in messages) + "\n<|assistant|>"
        ids = self.tokenizer.encode(prompt)
        max_prompt = max(16, self.model.config.context_length - min(max_tokens, self.model.config.context_length // 2))
        ids = ids[-max_prompt:]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)

        out = self.model.generate(
            inp,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=40,
            top_p=top_p,
            eos_token_id=self.tokenizer.eos_id,
            kv_config=self.kv_config,
            use_neural_memory=True,
        )
        new_ids = out[0, len(ids) :].tolist()
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        if on_piece is not None and text:
            on_piece(text)
        return GenerationResult(text=text, elapsed_s=time.perf_counter() - t0, tokens=len(new_ids))


class PhotonPulseBackend(LLMBackend):
    """新発明 PHOTON-Pulse（動的サプライズ境界 + パルス記憶バンク Cross-Readout + S²-Titans）用バックエンド."""

    def __init__(
        self,
        checkpoint: str | Path = "checkpoints/photon_pulse_ja/latest.pt",
        tokenizer: str | Path | None = None,
        kv_type: str = "q4_0",
        device: str = "auto",
    ) -> None:
        from mini_llm.photon_pulse import PhotonPulseConfig, PhotonPulseMiniLLM
        from mini_llm.tokenizer import ByteBPETokenizer

        self.device = resolve_device(device)
        ckpt_path = Path(checkpoint)
        payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cfg = PhotonPulseConfig.from_dict(payload["config"])
        self.model = PhotonPulseMiniLLM(cfg).to(self.device).eval()
        self.model.load_state_dict(payload["model_state_dict"])

        tok_path = Path(tokenizer) if tokenizer else Path(payload.get("tokenizer_path", ckpt_path.parent / "tokenizer.json"))
        if not tok_path.is_file():
            tok_path = ckpt_path.parent / "tokenizer.json"
        self.tokenizer = ByteBPETokenizer.load(tok_path)
        self.kv_config = KVCacheConfig(kv_type=kv_type, use_hadamard=True, sink_tokens=2)

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 192,
        temperature: float = 0.7,
        top_p: float = 0.9,
        seed: int = 42,
        enable_thinking: bool = False,
        on_piece: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant: "
        ids = self.tokenizer.encode(prompt)
        max_prompt = max(16, self.model.config.context_length - min(max_tokens, self.model.config.context_length // 2))
        ids = ids[-max_prompt:]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)

        stats: dict = {}
        out = self.model.generate_pulse_recgen(
            inp,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=40,
            eos_token_id=self.tokenizer.eos_id,
            kv_config=self.kv_config,
            use_neural_memory=True,
            return_stats=stats,
        )
        new_ids = out[0, len(ids) :].tolist()
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        if on_piece is not None and text:
            on_piece(text)
        return GenerationResult(text=text, elapsed_s=time.perf_counter() - t0, tokens=len(new_ids), raw=stats)


class GraftedModelBackend(LLMBackend):
    """Qwen 分解＋冗長層切除＋自作 Titans 層外科移植で構築したオリジナル改造モデル用バックエンド."""

    def __init__(
        self,
        model_dir: str | Path = "checkpoints/aether_qwen_titans",
        device: str = "auto",
        enable_titans_update: bool = True,
    ) -> None:
        from mini_llm.surgery.graft import load_grafted_model, set_titans_test_time_mode

        self.model_dir = Path(model_dir)
        self.model, self.tokenizer, self.meta = load_grafted_model(self.model_dir, device=device)
        self.device = next(self.model.parameters()).device
        self.enable_titans_update = enable_titans_update
        set_titans_test_time_mode(self.model, enabled=enable_titans_update, reset=True)

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.2,
        top_p: float = 0.95,
        seed: int = 42,
        enable_thinking: bool = False,
        on_piece: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        from mini_llm.surgery.graft import set_titans_test_time_mode

        t0 = time.perf_counter()
        torch.manual_seed(seed)
        set_titans_test_time_mode(self.model, enabled=self.enable_titans_update, reset=True)

        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = render_chatml(messages, enable_thinking=enable_thinking)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        gen_kwargs: dict = dict(
            max_new_tokens=max_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False)

        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)

        new_ids = out[0][inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        if on_piece is not None and text:
            on_piece(text)
        return GenerationResult(text=text, elapsed_s=time.perf_counter() - t0, tokens=int(len(new_ids)))


class AetherLoRABackend(LLMBackend):
    """自己蒸留 SFT + 検証可能報酬 GRPO で独自重みを育てた Aether-8B-v1 (4-bit + LoRA) 用バックエンド."""

    def __init__(
        self,
        adapter_dir: str | Path = "checkpoints/Aether-8B-v2/lora_adapter",
        base_model: str | None = None,
    ) -> None:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer

        self._streamer_cls = TextIteratorStreamer
        self.adapter_dir = Path(adapter_dir)
        cfg_path = self.adapter_dir / "adapter_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Aether LoRA アダプタが見つかりません: {self.adapter_dir}")
        adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.base_model_name = base_model or adapter_cfg.get("base_model_name_or_path", "unsloth/Qwen3-8B-bnb-4bit")

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.adapter_dir), trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: dict = {
            "device_map": {"": 0} if torch.cuda.is_available() else "cpu",
            "dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            "trust_remote_code": True,
            "use_kernels": False,
        }
        if torch.cuda.is_available() and "bnb-4bit" not in self.base_model_name.lower():
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        try:
            base = AutoModelForCausalLM.from_pretrained(self.base_model_name, **load_kwargs)
        except TypeError:
            load_kwargs.pop("use_kernels", None)
            base = AutoModelForCausalLM.from_pretrained(self.base_model_name, **load_kwargs)
        if hasattr(base, "set_use_kernels"):
            base.set_use_kernels(False)

        self.model = PeftModel.from_pretrained(base, str(self.adapter_dir))
        self.model.eval()
        self.model.config.use_cache = True
        if hasattr(self.model, "generation_config") and self.model.generation_config is not None:
            self.model.generation_config.max_length = None
        self.device = next(self.model.parameters()).device

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.2,
        top_p: float = 0.95,
        seed: int = 42,
        enable_thinking: bool = False,
        on_piece: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        import threading

        t0 = time.perf_counter()
        torch.manual_seed(seed)
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        gen_kwargs: dict = dict(
            **inputs,
            max_new_tokens=max_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False)

        if on_piece is not None:
            streamer = self._streamer_cls(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            gen_kwargs["streamer"] = streamer
            err_box: list[BaseException] = []

            def _run() -> None:
                try:
                    with torch.no_grad():
                        self.model.generate(**gen_kwargs)
                except BaseException as exc:
                    err_box.append(exc)

            th = threading.Thread(target=_run, daemon=True)
            th.start()
            chunks: list[str] = []
            for piece in streamer:
                if piece:
                    chunks.append(piece)
                    on_piece(piece)
            th.join()
            if err_box:
                raise err_box[0]
            text = "".join(chunks)
            tokens = len(self.tokenizer.encode(text, add_special_tokens=False))
            return GenerationResult(text=text, elapsed_s=time.perf_counter() - t0, tokens=tokens)

        with torch.no_grad():
            out = self.model.generate(**gen_kwargs)
        new_ids = out[0][inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return GenerationResult(text=text, elapsed_s=time.perf_counter() - t0, tokens=int(len(new_ids)))


class AetherGGUFBackend(LLMBackend):
    """C++ CUDA llama-server 上で Qwen3-8B Q4_K_M + Aether-8B-v2 FP16 LoRA GGUF を超高速駆動するバックエンド."""

    def __init__(
        self,
        model_gguf: str | Path | None = None,
        lora_gguf: str | Path | None = "checkpoints/Aether-8B-v2/Aether-8B-v2-lora-f16.gguf",
        llama_server: str | Path = "tools/llama-cpp/llama-server.exe",
        context: int = 8192,
        port: int = 0,
        kv_cache_type: str = "q8_0",
        batch_size: int = 512,
        ubatch_size: int = 256,
        draft_gguf: str | Path | None = None,
        spec_type: str = "draft-dflash2",
        spec_draft_n_max: int = 16,
        draftless_spec_type: str | None = None,
        timeout_s: float = 300.0,
        n_cpu_moe: int | None = None,
        cpu_moe: bool = False,
        parallel: int = 1,
        reasoning_budget: int | None = None,
    ) -> None:
        import socket

        self.llama_server = Path(llama_server).resolve()
        if not self.llama_server.is_file():
            raise FileNotFoundError(f"llama-server.exe が見つかりません: {self.llama_server}")

        if model_gguf is None:
            gguf_dir = Path("checkpoints/Aether-8B-v2/gguf")
            cands = sorted(gguf_dir.glob("*Q4_K_M*.gguf")) + sorted(gguf_dir.glob("*.gguf"))
            if not cands:
                raise FileNotFoundError(f"ベース GGUF が見つかりません: {gguf_dir}")
            self.model_gguf = cands[0].resolve()
        else:
            self.model_gguf = Path(model_gguf).resolve()

        self.lora_gguf = Path(lora_gguf).resolve() if lora_gguf else None
        if self.lora_gguf is not None and not self.lora_gguf.is_file():
            raise FileNotFoundError(f"LoRA GGUF が見つかりません: {self.lora_gguf}")

        self.draft_gguf = Path(draft_gguf).resolve() if draft_gguf else None
        if self.draft_gguf is not None and not self.draft_gguf.is_file():
            raise FileNotFoundError(f"Speculative draft GGUF が見つかりません: {self.draft_gguf}")
        self.spec_type = spec_type
        self.spec_draft_n_max = spec_draft_n_max
        self.draftless_spec_type = draftless_spec_type

        if port == 0:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                port = int(s.getsockname()[1])
        self.port = port
        self.context = context
        self.kv_cache_type = kv_cache_type
        self.batch_size = batch_size
        self.ubatch_size = ubatch_size
        self.timeout_s = timeout_s
        self.n_cpu_moe = n_cpu_moe
        self.cpu_moe = cpu_moe
        self.parallel = max(1, parallel)
        self.reasoning_budget = reasoning_budget
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file = None
        self._start_server()

    def _build_server_cmd(self) -> list[str]:
        cmd = [
            str(self.llama_server),
            "-m",
            str(self.model_gguf),
            "-ngl",
            "99",
            "-c",
            str(self.context * getattr(self, "parallel", 1)),
            "-np",
            str(getattr(self, "parallel", 1)),
            "-b",
            str(self.batch_size),
            "-ub",
            str(self.ubatch_size),
            "-fa",
            "on",
            "--cache-type-k",
            self.kv_cache_type,
            "--cache-type-v",
            self.kv_cache_type,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--jinja",
        ]
        if getattr(self, "parallel", 1) > 1:
            # 並列時は長い思考状態がプロンプトキャッシュ（既定 8GB）に溜まり RAM を枯渇させるため制限
            cmd.extend(["--cache-ram", "1024"])
        if getattr(self, "reasoning_budget", None) is not None:
            # 思考が予算を使い切ったら打ち切り、残りトークンで必ず最終コードを書かせる
            cmd.extend(
                [
                    "--reasoning-budget",
                    str(self.reasoning_budget),
                    "--reasoning-budget-message",
                    "\n\nTime is up. I will now write the final complete implementation.\n",
                ]
            )
        if self.lora_gguf is not None:
            cmd.extend(["--lora", str(self.lora_gguf)])
        if getattr(self, "cpu_moe", False):
            cmd.append("--cpu-moe")
        elif getattr(self, "n_cpu_moe", None) is not None:
            cmd.extend(["--n-cpu-moe", str(self.n_cpu_moe)])
        if self.draft_gguf is not None:
            cmd.extend(
                [
                    "--spec-type",
                    self.spec_type,
                    "--model-draft",
                    str(self.draft_gguf),
                    "-ngld",
                    "99",
                    "--spec-draft-n-max",
                    str(self.spec_draft_n_max),
                ]
            )
        elif getattr(self, "draftless_spec_type", None):
            cmd.extend(["--spec-type", str(self.draftless_spec_type)])
        return cmd

    def _start_server(self) -> None:
        cmd = self._build_server_cmd()

        self._log_file = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            cwd=str(self.llama_server.parent),
        )

        # /health が 200 を返すまで待機
        deadline = time.perf_counter() + 60.0
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                self._log_file.seek(0)
                tail = self._log_file.read().decode("utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"llama-server 起動失敗 (code={self._proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(0.4)
        self.close()
        raise TimeoutError("llama-server の起動がタイムアウトしました")

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 42,
        enable_thinking: bool = False,
        on_piece: Callable[[str], None] | None = None,
        presence_penalty: float = 0.0,
        top_k: int | None = None,
        min_p: float | None = None,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        use_stream = on_piece is not None
        body: dict = {
            "model": "Aether-8B-v2",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "stream": use_stream,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if presence_penalty:
            body["presence_penalty"] = presence_penalty
        if top_k is not None:
            body["top_k"] = top_k
        if min_p is not None:
            body["min_p"] = min_p
        if use_stream:
            body["stream_options"] = {"include_usage": True}

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        if not use_stream:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            reasoning = msg.get("reasoning_content") or ""
            content = msg.get("content") or ""
            if enable_thinking and reasoning:
                text = f"<think>\n{reasoning}\n</think>\n{content}"
            elif content:
                text = content
            elif reasoning:
                # enable_thinking=False でもテンプレート側が reasoning_content に本文を入れた場合の安全フォールバック
                text = reasoning
            else:
                text = ""
            usage = data.get("usage", {})
            return GenerationResult(
                text=text,
                elapsed_s=time.perf_counter() - t0,
                tokens=int(usage.get("completion_tokens", 0)),
                raw=data,
            )

        content_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        tokens = 0
        opened_think = False
        closed_think = False

        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if ev.get("usage") and ev["usage"].get("completion_tokens"):
                    tokens = int(ev["usage"]["completion_tokens"])
                choices = ev.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                r_piece = delta.get("reasoning_content") or ""
                c_piece = delta.get("content") or ""
                if enable_thinking and r_piece:
                    if not opened_think:
                        on_piece("<think>\n")
                        opened_think = True
                    reasoning_chunks.append(r_piece)
                    on_piece(r_piece)
                if c_piece:
                    if opened_think and not closed_think:
                        on_piece("\n</think>\n")
                        closed_think = True
                    content_chunks.append(c_piece)
                    on_piece(c_piece)

        if opened_think and not closed_think:
            on_piece("\n</think>\n")

        reasoning_full = "".join(reasoning_chunks)
        content_full = "".join(content_chunks)
        text = f"<think>\n{reasoning_full}\n</think>\n{content_full}" if (enable_thinking and reasoning_full) else content_full
        return GenerationResult(
            text=text,
            elapsed_s=time.perf_counter() - t0,
            tokens=tokens,
        )

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
