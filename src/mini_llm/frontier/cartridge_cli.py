"""CLI for Aether 1-Bit Memory Cartridges (.aether1b).

Examples:
    python -m mini_llm.frontier.cartridge_cli list
    python -m mini_llm.frontier.cartridge_cli route "What alloy is used in Helios-Valkyrie?"
    python -m mini_llm.frontier.cartridge_cli inspect checkpoints/cartridges/docA.aether1b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mini_llm.frontier.cartridge import CartridgeRegistry, ContinualOrthoSlotSession, read_cartridge_meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aether 1-Bit Memory Cartridge (.aether1b) & S^2-OrthoSlot CLI")
    parser.add_argument("--dir", default="checkpoints/cartridges", help="Cartridge directory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List installed .aether1b memory cartridges")

    p_route = sub.add_parser("route", help="Test 1-of-N query routing against installed cartridges")
    p_route.add_argument("query", help="Query string to route")
    p_route.add_argument("--min-score", type=float, default=0.20, help="Minimum activation threshold")

    p_insp = sub.add_parser("inspect", help="Inspect header metadata of a .aether1b file")
    p_insp.add_argument("path", help="Path to .aether1b file")

    p_st = sub.add_parser("session-status", help="Inspect a saved ContinualOrthoSlotSession (.pt)")
    p_st.add_argument("session_path", help="Path to saved session .pt")

    p_exp = sub.add_parser("session-export", help="Export a saved ContinualOrthoSlotSession to .aether1b")
    p_exp.add_argument("session_path", help="Path to saved session .pt")
    p_exp.add_argument("out_path", help="Output .aether1b file path")
    p_exp.add_argument("--id", default="continual_orthoslot", help="Cartridge ID")
    p_exp.add_argument("--title", default="Continual S^2-OrthoSlot Cartridge", help="Cartridge title")
    p_exp.add_argument("--model-id", default="Qwen/Qwen3.5-4B", help="Base model ID")

    args = parser.parse_args(argv)

    if args.cmd == "inspect":
        meta = read_cartridge_meta(Path(args.path))
        print(json.dumps(meta.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "session-status":
        sess = ContinualOrthoSlotSession.load_state(Path(args.session_path))
        occ = round(
            sum(float(m.float().mean().item()) for m in sess.frozen_masks.values()) / max(1, len(sess.frozen_masks)),
            4,
        )
        print(
            json.dumps(
                {
                    "session_path": str(Path(args.session_path).resolve()),
                    "rounds": sess.round_count,
                    "adaptive_spectral_gate": sess.adaptive_spectral_gate,
                    "keep_frac": sess.keep_frac,
                    "iso_gain": sess.iso_gain,
                    "cum_slot_occupancy": occ,
                    "layers": sorted(sess.layer_shapes.keys()),
                    "history": sess.round_history,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.cmd == "session-export":
        sess = ContinualOrthoSlotSession.load_state(Path(args.session_path))
        meta = sess.export_cartridge(
            Path(args.out_path),
            cartridge_id=args.id,
            title=args.title,
            model_id=args.model_id,
        )
        print(json.dumps(meta.to_dict(), ensure_ascii=False, indent=2))
        return 0

    reg = CartridgeRegistry(args.dir)
    if args.cmd == "list":
        print(json.dumps({"directory": str(reg.directory), "cartridges": reg.list_cartridges()}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "route":
        best, score, ranking = reg.route_query(args.query, min_score=args.min_score)
        print(
            json.dumps(
                {
                    "query": args.query,
                    "selected": best.to_dict() if best is not None else None,
                    "score": score,
                    "ranking": ranking,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
