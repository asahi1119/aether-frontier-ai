"""ゼロから学ぶ・動かすモダン小型LLM（mini-llm — PHOTON × Titans × Doc-to-LoRA × Theta Hybrid）."""

from mini_llm.hyper_lora import HyperLoRA, LoRAPatch, train_hyper_lora
from mini_llm.kv_cache import KVCacheConfig, ModelKVCache, hadamard_transform
from mini_llm.model import MiniLLM, ModelConfig
from mini_llm.neural_memory import ModelMemoryState, NeuralMemory
from mini_llm.retrieval import DocumentIndex, extract_question_block, run_self_search
from mini_llm.tokenizer import ByteBPETokenizer
from mini_llm.weight_space import WeightSpaceVAE, train_weight_vae
from mini_llm.weight_surgery import apply_outlier_smoothing_patch, diagnose_model

__all__ = [
    "ByteBPETokenizer",
    "DocumentIndex",
    "HyperLoRA",
    "KVCacheConfig",
    "LoRAPatch",
    "MiniLLM",
    "ModelConfig",
    "ModelKVCache",
    "ModelMemoryState",
    "NeuralMemory",
    "WeightSpaceVAE",
    "apply_outlier_smoothing_patch",
    "diagnose_model",
    "extract_question_block",
    "hadamard_transform",
    "run_self_search",
    "train_hyper_lora",
    "train_weight_vae",
]
