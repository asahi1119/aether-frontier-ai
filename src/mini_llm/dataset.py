"""学習コーパスの読み込みとミニバッチ生成."""

from __future__ import annotations

from pathlib import Path

import torch

from mini_llm.tokenizer import ByteBPETokenizer


def load_corpus(path: str | Path) -> str:
    """単一テキストファイルまたはディレクトリ配下の .txt / .md を読み込んで結合する."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"データパスが見つかりません: {target}")

    if target.is_file():
        return target.read_text(encoding="utf-8")

    files = sorted(
        p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md"}
    )
    if not files:
        raise ValueError(f"ディレクトリ内に .txt または .md ファイルが見つかりません: {target}")

    parts = [f.read_text(encoding="utf-8").strip() for f in files]
    return "\n\n".join(p for p in parts if p)


class TokenDataset:
    """トークン化されたコーパスを train / val に分けて保持する軽量データセット."""

    def __init__(self, token_ids: list[int], val_ratio: float = 0.1) -> None:
        if len(token_ids) < 32:
            raise ValueError(f"トークン数が少なすぎます ({len(token_ids)})。もう少し長いテキストを用意してください。")

        data = torch.tensor(token_ids, dtype=torch.long)
        split_idx = int(len(data) * (1.0 - val_ratio))
        # val が極端に小さくならないように最低限の確保
        split_idx = max(16, min(split_idx, len(data) - 16))
        self.train_data = data[:split_idx]
        self.val_data = data[split_idx:]

    @classmethod
    def from_text(
        cls,
        text: str,
        tokenizer: ByteBPETokenizer,
        val_ratio: float = 0.1,
    ) -> TokenDataset:
        token_ids = tokenizer.encode(text)
        return cls(token_ids=token_ids, val_ratio=val_ratio)

    def max_context_length(self, split: str) -> int:
        buf = self.train_data if split == "train" else self.val_data
        return max(1, len(buf) - 1)

    def sample_batch(
        self,
        split: str,
        batch_size: int,
        context_length: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ランダムな開始位置から (入力 x, 正解 y) のミニバッチを切り出す."""
        buf = self.train_data if split == "train" else self.val_data
        eff_len = min(context_length, len(buf) - 1)
        if eff_len < 1:
            raise ValueError(f"{split} データが短すぎます (len={len(buf)})。")

        max_start = len(buf) - eff_len
        starts = torch.randint(0, max_start, (batch_size,))
        offsets = torch.arange(eff_len)
        idx = starts.unsqueeze(1) + offsets.unsqueeze(0)

        x = buf[idx].to(device, non_blocking=True)
        y = buf[idx + 1].to(device, non_blocking=True)
        return x, y
