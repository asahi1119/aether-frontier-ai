"""オープンウェイト（Qwen3 等）を分解・冗長層切除し、自作 Titans 層を外科移植するエンジン.

アルゴリズム構成:
1. 分解 & 層重要度解析（Block Influence: ShortGPT / Minitron 方式）
   各層 l に対して BI(l) = 1 - cos_sim(h_in, h_out) を校正テキスト上で実測する。
   BI が小さい層ほど入力をあまり変換していない冗長層である。
2. 外科的層切除（Layer Pruning）
   先頭・末尾の重要層（protect_first / protect_last）を保護した上で、
   BI が最小の冗長層を切除し、残りの層インデックス（layer_idx）を再採番して結合する。
3. 自作 Titans NeuralMemory 層の外科移植（Zero-Init Gated Grafting）
   私たちがゼロから作った推論時重み学習層 NeuralMemory をゼロ初期化ゲート（mix_scale=0）で
   並列残差接続として埋め込む。移植直後は元モデルの出力を一切壊さず、
   回復学習（Healing）を通じてオリジナル層が機能し始める。
4. 回復学習（Healing SFT）
   本体重みを凍結したまま「切除境界の層＋移植した Titans 層」だけを集中的に学習し、
   切除によるつなぎ目のズレを滑らかに回復しつつ推論時記憶層を活性化させる。
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.model import RMSNorm
from mini_llm.neural_memory import LayerMemoryState, NeuralMemory


@dataclass
class LayerImportance:
    layer_idx: int
    block_influence: float  # 1 - cos_sim(in, out)。大きいほど重要、小さいほど冗長
    cosine_sim: float
    protected: bool = False


@dataclass
class SurgeryReport:
    source_model: str
    orig_layers: int
    final_layers: int
    dropped_layers: list[int]
    grafted_layers: list[int]
    orig_params: int
    final_params: int
    nll_before: float
    nll_after_prune: float
    nll_after_heal: float
    layer_scores: list[dict]
    elapsed_s: float


def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Qwen3 / Llama / Gemma 系の DecoderLayer リストを取得する."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError("モデルの DecoderLayer リスト (model.model.layers) が見つかりません。")


def _set_decoder_layers(model: nn.Module, new_layers: nn.ModuleList) -> None:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        model.model.layers = new_layers
    elif hasattr(model, "layers"):
        model.layers = new_layers
    else:
        raise AttributeError("モデルの DecoderLayer リストを設定できません。")
    if hasattr(model, "config") and hasattr(model.config, "num_hidden_layers"):
        model.config.num_hidden_layers = len(new_layers)


def _sync_layer_indices(layers: nn.ModuleList) -> None:
    """KV キャッシュ参照用の self_attn.layer_idx を新しい並び順に合わせて再採番する."""
    for new_idx, layer in enumerate(layers):
        inner = layer.base_layer if isinstance(layer, TitansGraftedLayer) else layer
        if hasattr(inner, "self_attn") and hasattr(inner.self_attn, "layer_idx"):
            inner.self_attn.layer_idx = new_idx
        if hasattr(inner, "layer_idx"):
            inner.layer_idx = new_idx
        if isinstance(layer, TitansGraftedLayer):
            layer.layer_idx = new_idx


class TitansGraftedLayer(nn.Module):
    """Qwen 等の既存 DecoderLayer に自作 Titans NeuralMemory をゼロ初期化ゲートで外科移植した層."""

    def __init__(
        self,
        base_layer: nn.Module,
        hidden_size: int,
        layer_idx: int,
        d_mem: int | None = None,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size

        self.titans_norm = RMSNorm(hidden_size)
        self.titans_memory = NeuralMemory(
            d_model=hidden_size,
            d_mem=d_mem or max(64, hidden_size // 8),
            base_lr=0.8,
            dropout=0.0,
        )
        # ゼロ初期化ゲート: 移植直後は完全に恒等写像（元モデルの知能を1ミリも壊さない）
        with torch.no_grad():
            self.titans_memory.mix_scale.zero_()

        # 推論時のオンライン記憶状態（任意で有効化）
        self._runtime_state: LayerMemoryState | None = None
        self.enable_test_time_update: bool = False

    def reset_memory_state(self) -> None:
        self._runtime_state = None

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any):
        # 1. Qwen 側の本来の DecoderLayer を実行
        outputs = self.base_layer(hidden_states, *args, **kwargs)
        is_tuple = isinstance(outputs, tuple)
        h = outputs[0] if is_tuple else outputs

        # 2. 自作 Titans NeuralMemory を並列残差接続として加算
        mem_in = self.titans_norm(h)
        state = None
        if not self.training and self.enable_test_time_update:
            if self._runtime_state is None or self._runtime_state.w1.size(0) != h.size(0):
                self._runtime_state = self.titans_memory.create_state(h.size(0), h.device, h.dtype)
            state = self._runtime_state
            # Prefill (seq_len > 1) 時のみ Fast Weights を更新、1トークン生成中は読み出し専用
            update_now = h.size(1) > 1
        else:
            update_now = False

        delta = self.titans_memory(mem_in, state=state, update_memory=update_now)
        h_out = h + delta.to(dtype=h.dtype)

        if is_tuple:
            return (h_out,) + outputs[1:]
        return h_out


@torch.no_grad()
def evaluate_causal_nll(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_length: int = 384,
) -> float:
    """テキスト群に対する平均 Cross-Entropy NLL を計測する."""
    model.eval()
    losses: list[float] = []
    for txt in texts:
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length)
        ids = enc["input_ids"].to(device)
        if ids.size(1) < 4:
            continue
        out = model(input_ids=ids, labels=ids, use_cache=False)
        losses.append(float(out.loss.item()))
    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def analyze_layer_importance(
    model: nn.Module,
    tokenizer: Any,
    calibration_texts: list[str],
    device: torch.device,
    protect_first: int = 2,
    protect_last: int = 2,
    max_length: int = 256,
) -> list[LayerImportance]:
    """全層の Block Influence (1 - cos_sim(h_in, h_out)) を実測し、冗長な層を特定する."""
    model.eval()
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    cos_sums = [0.0] * n_layers
    counts = [0] * n_layers

    handles = []
    for idx, layer in enumerate(layers):
        def make_hook(i: int):
            def hook(_mod, inputs, outputs):
                h_in = inputs[0].detach().float()
                h_out = (outputs[0] if isinstance(outputs, tuple) else outputs).detach().float()
                cos = F.cosine_similarity(h_in.reshape(-1, h_in.size(-1)), h_out.reshape(-1, h_out.size(-1)), dim=-1)
                cos_sums[i] += float(cos.mean().item())
                counts[i] += 1
            return hook
        handles.append(layer.register_forward_hook(make_hook(idx)))

    try:
        for txt in calibration_texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length)
            ids = enc["input_ids"].to(device)
            if ids.size(1) < 4:
                continue
            model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    results: list[LayerImportance] = []
    for i in range(n_layers):
        mean_cos = cos_sums[i] / max(1, counts[i])
        bi = 1.0 - mean_cos
        is_prot = (i < protect_first) or (i >= n_layers - protect_last)
        results.append(
            LayerImportance(
                layer_idx=i,
                block_influence=round(bi, 5),
                cosine_sim=round(mean_cos, 5),
                protected=is_prot,
            )
        )
    return results


def select_layers_to_drop(
    scores: list[LayerImportance],
    num_drop: int,
    avoid_adjacent: bool = True,
) -> list[int]:
    """保護層以外から Block Influence が最小（最も冗長）な層を num_drop 個選ぶ.

    avoid_adjacent=True の場合、連続する層をまとめて切除して表現が断絶するのを防ぐ。
    """
    if num_drop <= 0:
        return []
    candidates = [s for s in scores if not s.protected]
    candidates.sort(key=lambda s: (s.block_influence, s.layer_idx))
    chosen: list[int] = []
    for s in candidates:
        if len(chosen) >= num_drop:
            break
        if avoid_adjacent and any(abs(s.layer_idx - prev) <= 1 for prev in chosen):
            continue
        chosen.append(s.layer_idx)
    # 足りない場合のみ残りの冗長層から補充
    if len(chosen) < num_drop:
        for s in candidates:
            if len(chosen) >= num_drop:
                break
            if s.layer_idx not in chosen:
                chosen.append(s.layer_idx)
    return sorted(chosen)


def prune_layers(model: nn.Module, drop_indices: list[int]) -> list[int]:
    """指定インデックスの層を外科切除し、残り層と config.layer_types を再接続・再採番する."""
    drop_set = set(drop_indices)
    old_layers = _get_decoder_layers(model)
    kept = nn.ModuleList([layer for idx, layer in enumerate(old_layers) if idx not in drop_set])
    _set_decoder_layers(model, kept)
    # transformers 5.x (Qwen3 等) の config.layer_types も切除に合わせて同期する
    if hasattr(model, "config") and getattr(model.config, "layer_types", None) is not None:
        old_types = list(model.config.layer_types)
        if len(old_types) == len(old_layers):
            model.config.layer_types = [t for idx, t in enumerate(old_types) if idx not in drop_set]
    _sync_layer_indices(kept)
    return sorted(drop_set)


def graft_titans_layers(
    model: nn.Module,
    every_n: int = 4,
    d_mem: int | None = None,
) -> list[int]:
    """選別後の層に対して every_n 層ごとに自作 Titans NeuralMemory を外科移植する."""
    layers = _get_decoder_layers(model)
    hidden_size = int(model.config.hidden_size)
    first_param = next(model.parameters())
    device = first_param.device
    dtype = first_param.dtype

    grafted_indices: list[int] = []
    new_layers = nn.ModuleList()
    for idx, layer in enumerate(layers):
        # 最後から2番目の層付近と一定間隔に移植
        if (idx > 0) and (idx % max(1, every_n) == 0):
            wrapped = TitansGraftedLayer(layer, hidden_size=hidden_size, layer_idx=idx, d_mem=d_mem)
            wrapped.titans_norm.to(device=device, dtype=dtype)
            wrapped.titans_memory.to(device=device, dtype=dtype)
            new_layers.append(wrapped)
            grafted_indices.append(idx)
        else:
            new_layers.append(layer)

    _set_decoder_layers(model, new_layers)
    _sync_layer_indices(new_layers)
    return grafted_indices


def set_titans_test_time_mode(model: nn.Module, enabled: bool, reset: bool = True) -> None:
    """移植されたすべての Titans 層の推論時重み更新モードを切り替える."""
    for layer in _get_decoder_layers(model):
        if isinstance(layer, TitansGraftedLayer):
            layer.enable_test_time_update = enabled
            if reset:
                layer.reset_memory_state()


def heal_grafted_model(
    model: nn.Module,
    tokenizer: Any,
    train_texts: list[str],
    device: torch.device,
    steps: int = 40,
    lr: float = 2e-4,
    max_length: int = 384,
    unfreeze_norms: bool = True,
) -> list[float]:
    """切除・移植した改造モデルの回復学習（Healing SFT）.

    本体重みを凍結し、移植した Titans 層 +（任意で）全層の RMSNorm / 出力 Norm を
    集中学習することで、RTX 4070 12GB の省メモリでも高速につなぎ目を馴染ませる。
    """
    for p in model.parameters():
        p.requires_grad_(False)

    trainable: list[nn.Parameter] = []
    layers = _get_decoder_layers(model)
    for layer in layers:
        if isinstance(layer, TitansGraftedLayer):
            for p in layer.titans_norm.parameters():
                p.requires_grad_(True)
                trainable.append(p)
            for p in layer.titans_memory.parameters():
                p.requires_grad_(True)
                trainable.append(p)
            # 回復学習の開始時に微小なゲート値を設定して勾配が Titans 内部へ流れるようにする
            with torch.no_grad():
                if abs(layer.titans_memory.mix_scale.item()) < 1e-4:
                    layer.titans_memory.mix_scale.fill_(0.02)
        if unfreeze_norms:
            inner = layer.base_layer if isinstance(layer, TitansGraftedLayer) else layer
            for name, mod in inner.named_modules():
                if "norm" in name.lower():
                    for p in mod.parameters():
                        if not p.requires_grad:
                            p.requires_grad_(True)
                            trainable.append(p)

    # 最終 Norm も回復対象にする
    if unfreeze_norms and hasattr(model, "model") and hasattr(model.model, "norm"):
        for p in model.model.norm.parameters():
            if not p.requires_grad:
                p.requires_grad_(True)
                trainable.append(p)

    if not trainable:
        return []

    encoded = []
    for txt in train_texts:
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length)
        if enc["input_ids"].size(1) >= 8:
            encoded.append(enc["input_ids"].to(device))
    if not encoded:
        return []

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    # transformers 5.x の自動 hub kernels (triton依存) は Windows で落ちるため明示的に無効化
    if hasattr(model, "set_use_kernels"):
        try:
            model.set_use_kernels(False)
        except Exception:
            pass
    model.train()
    loss_curve: list[float] = []

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for step in range(steps):
        # Cosine 減衰で後半を滑らかに収束させ、元の言語流暢性を保つ
        progress = step / max(1, steps - 1)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for grp in optimizer.param_groups:
            grp["lr"] = cur_lr
        ids = encoded[step % len(encoded)]
        optimizer.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids, labels=ids, use_cache=False)
                loss = out.loss
        else:
            out = model(input_ids=ids, labels=ids, use_cache=False)
            loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        loss_curve.append(round(float(loss.item()), 4))

    model.eval()
    return loss_curve


def save_grafted_model(
    model: nn.Module,
    tokenizer: Any,
    out_dir: str | Path,
    report: SurgeryReport,
) -> Path:
    """改造済みモデル（切除済みベース重み + 移植した Titans 層重み + レポート）を保存する."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Titans 移植層の重みと配置メタデータを個別保存
    layers = _get_decoder_layers(model)
    titans_state: dict[str, dict] = {}
    grafted_indices: list[int] = []
    d_mem_val: int | None = None

    unwrapped_layers = nn.ModuleList()
    for idx, layer in enumerate(layers):
        if isinstance(layer, TitansGraftedLayer):
            grafted_indices.append(idx)
            d_mem_val = layer.titans_memory.d_mem
            titans_state[str(idx)] = {
                "norm": {k: v.detach().cpu() for k, v in layer.titans_norm.state_dict().items()},
                "memory": {k: v.detach().cpu() for k, v in layer.titans_memory.state_dict().items()},
            }
            unwrapped_layers.append(layer.base_layer)
        else:
            unwrapped_layers.append(layer)

    # 2. 標準 Hugging Face 形式で切除済みベース本体を保存（一時アンラップして互換性確保）
    _set_decoder_layers(model, unwrapped_layers)
    try:
        model.save_pretrained(out, safe_serialization=True)
        tokenizer.save_pretrained(out)
    finally:
        _set_decoder_layers(model, layers)
        _sync_layer_indices(layers)

    # 3. Titans 重みと手術メタデータを保存
    torch.save({"grafted_indices": grafted_indices, "d_mem": d_mem_val, "layers": titans_state}, out / "titans_graft.pt")
    (out / "surgery_report.json").write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_grafted_model(
    model_dir: str | Path,
    device: torch.device | str = "auto",
    dtype: torch.dtype | None = None,
) -> tuple[nn.Module, Any, dict]:
    """save_grafted_model で保存したオリジナル改造モデル（Aether-Qwen-Titans）を復元する."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(model_dir)
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    load_dtype = dtype or (torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(path)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=load_dtype, use_kernels=False).to(dev)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=load_dtype).to(dev)

    graft_file = path / "titans_graft.pt"
    meta = {}
    if graft_file.is_file():
        payload = torch.load(graft_file, map_location=dev, weights_only=True)
        grafted_indices = set(payload["grafted_indices"])
        d_mem = payload.get("d_mem")
        layers = _get_decoder_layers(model)
        hidden_size = int(model.config.hidden_size)
        new_layers = nn.ModuleList()
        for idx, layer in enumerate(layers):
            if idx in grafted_indices:
                wrapped = TitansGraftedLayer(layer, hidden_size=hidden_size, layer_idx=idx, d_mem=d_mem)
                st = payload["layers"][str(idx)]
                wrapped.titans_norm.load_state_dict(st["norm"])
                wrapped.titans_memory.load_state_dict(st["memory"])
                wrapped.titans_norm.to(device=dev, dtype=load_dtype)
                wrapped.titans_memory.to(device=dev, dtype=load_dtype)
                new_layers.append(wrapped)
            else:
                new_layers.append(layer)
        _set_decoder_layers(model, new_layers)
        _sync_layer_indices(new_layers)

    rep_file = path / "surgery_report.json"
    if rep_file.is_file():
        meta = json.loads(rep_file.read_text(encoding="utf-8"))

    model.eval()
    return model, tokenizer, meta
