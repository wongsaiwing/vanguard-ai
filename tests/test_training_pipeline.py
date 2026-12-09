"""End-to-end tests for BC warm-start, R-NaD+PPO self-play training, PFSP league, and checkpoint resume."""

from __future__ import annotations

from pathlib import Path

from vanguard_ai.agents import HeuristicProAgent, NeuralAgent, RandomAgent
from vanguard_ai.training import (
    TrainConfig,
    VanguardTrainer,
    load_trained_model,
    run_round_robin_tournament,
)


def test_end_to_end_training_and_checkpoint_resume(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "run_smoke"
    cfg = TrainConfig(
        model_preset="tiny",
        bc_games=12,
        bc_epochs=2,
        bc_batch_size=64,
        total_iterations=3,
        num_parallel_envs=4,
        episodes_per_iter=6,
        ppo_epochs=2,
        minibatch_size=64,
        snapshot_interval=2,
        eval_interval=3,
        eval_games=6,
        checkpoint_dir=str(ckpt_dir),
        use_amp=False,
    )

    trainer = VanguardTrainer(cfg, device="cpu")
    history = trainer.train(resume=False, verbose=False)
    assert len(history) == 4  # iter 0 (BC) + 3 RL iters
    assert (ckpt_dir / "latest_checkpoint.pt").exists()
    assert (ckpt_dir / "best_model.pt").exists()
    assert (ckpt_dir / "metrics.json").exists()

    # Verify seamless resume from checkpoint for 2 more iterations
    cfg2 = TrainConfig(**{**cfg.to_dict(), "total_iterations": 5, "eval_interval": 2})
    cfg2.deck_pool = cfg.deck_pool
    trainer2 = VanguardTrainer(cfg2, device="cpu")
    history2 = trainer2.train(resume=True, verbose=False)
    assert trainer2.iteration == 5
    assert len(history2) == 6

    # Verify loading saved best_model.pt and running a round-robin tournament
    model, meta = load_trained_model(ckpt_dir / "best_model.pt", device="cpu")
    assert "iteration" in meta
    agents = [
        RandomAgent("Random"),
        HeuristicProAgent("ProHeuristic"),
        NeuralAgent(model, device="cpu", temperature=0.0, name="TrainedNet"),
    ]
    elos, matches = run_round_robin_tournament(agents, games_per_pair=4)
    assert len(matches) == 3
    assert set(elos.keys()) == {"Random", "ProHeuristic", "TrainedNet"}
