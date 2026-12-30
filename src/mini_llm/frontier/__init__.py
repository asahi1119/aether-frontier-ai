"""Frontier 思考エンジン（Test-Time Compute × 実行検証ループ × PHOTON長文検索）."""

from mini_llm.frontier.backends import (
    GenerationResult,
    LLMBackend,
    MiniLLMBackend,
    OpenAICompatBackend,
    PhotonBackend,
    detect_local_photon_assets,
)
from mini_llm.frontier.cartridge import (
    CartridgeMeta,
    CartridgeRegistry,
    InPlaceFastWeightInjector,
    apply_s2_ternary_transform,
    pack_memory_cartridge_1bit,
    pack_s2_ternary_cartridge,
    read_cartridge_meta,
    unpack_memory_cartridge_1bit,
)
from mini_llm.frontier.engine import FrontierEngine, FrontierResult
from mini_llm.frontier.sandbox import SandboxResult, extract_python_blocks, run_python_sandbox

__all__ = [
    "CartridgeMeta",
    "CartridgeRegistry",
    "FrontierEngine",
    "FrontierResult",
    "GenerationResult",
    "InPlaceFastWeightInjector",
    "LLMBackend",
    "MiniLLMBackend",
    "OpenAICompatBackend",
    "PhotonBackend",
    "SandboxResult",
    "apply_s2_ternary_transform",
    "detect_local_photon_assets",
    "extract_python_blocks",
    "pack_memory_cartridge_1bit",
    "pack_s2_ternary_cartridge",
    "read_cartridge_meta",
    "run_python_sandbox",
    "unpack_memory_cartridge_1bit",
]
