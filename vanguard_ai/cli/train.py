"""CLI entrypoint for training Vanguard AI locally or on Google Colab."""

from __future__ import annotations

import argparse
from pathlib import Path

from vanguard_ai.training.trainer import TrainConfig, VanguardTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Cardfight!! Vanguard Superhuman AI (R-NaD + PPO + PFSP)")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON TrainConfig file")
    parser.add_argument("--preset", type=str, default=None, choices=["tiny", "small", "base", "large"])
    parser.add_argument("--focus-deck", type=str, default=None, help="Specialist deck name (e.g. impauldio) so learner masters that deck across all matchups")
    parser.add_argument("--iterations", type=int, default=None, help="Override total RL iterations")
    parser.add_argument("--bc-games", type=int, default=None, help="Override BC warm-start games")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Directory for checkpoints (use Google Drive on Colab!)")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto-detected by default)")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming latest checkpoint")
    args = parser.parse_args()

    cfg = TrainConfig.from_json(args.config) if args.config else TrainConfig()
    if args.preset is not None:
        cfg.model_preset = args.preset
    if args.focus_deck is not None:
        cfg.focus_deck = args.focus_deck
    if args.iterations is not None:
        cfg.total_iterations = args.iterations
    if args.bc_games is not None:
        cfg.bc_games = args.bc_games
    if args.checkpoint_dir is not None:
        cfg.checkpoint_dir = args.checkpoint_dir

    trainer = VanguardTrainer(cfg, device=args.device)
    trainer.train(resume=not args.no_resume, verbose=True)
    print(f"Training complete! Best checkpoint saved in: {Path(cfg.checkpoint_dir).resolve()}")


if __name__ == "__main__":
    main()
