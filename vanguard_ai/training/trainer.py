"""Complete R-NaD + PPO Asymmetric Actor-Critic + Belief + PFSP League Trainer (Colab GPU & CPU ready)."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vanguard_ai.agents.heuristic_agent import HeuristicProAgent
from vanguard_ai.agents.neural_agent import NeuralAgent
from vanguard_ai.agents.random_agent import RandomAgent
from vanguard_ai.engine.cards import DEFAULT_REGISTRY
from vanguard_ai.engine.decks import DECK_NAMES
from vanguard_ai.engine.env import EncodedObs, encode_observation
from vanguard_ai.engine.game import VanguardEngine
from vanguard_ai.engine.state import GameState
from vanguard_ai.models.config import ModelConfig
from vanguard_ai.models.network import VanguardTransformerNet

from .buffer import RolloutBuffer, StepRecord
from .evaluator import evaluate_match
from .league import LeagueMember, PFSPLeague, elo_diff_from_winrate


@dataclass
class TrainConfig:
    # Architecture
    model_preset: str = "base"
    deck_pool: Tuple[str, ...] = DECK_NAMES
    focus_deck: Optional[str] = None  # If set (e.g. "impauldio"), learner always plays this deck across all matchups!
    seed: int = 42

    # Stage 1: Behavior Cloning Warm-Start
    bc_games: int = 200
    bc_epochs: int = 6
    bc_batch_size: int = 256
    bc_lr: float = 1e-3
    bc_epsilon: float = 0.05

    # Stage 2: R-NaD + PPO Self-Play RL
    total_iterations: int = 200
    num_parallel_envs: int = 16
    episodes_per_iter: int = 48
    ppo_epochs: int = 4
    minibatch_size: int = 256
    lr: float = 1.5e-4
    min_lr: float = 2e-5
    weight_decay: float = 1e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.15
    value_clip_eps: float = 0.25
    ent_coef_start: float = 0.006
    ent_coef_end: float = 0.002
    oracle_vf_coef: float = 0.50
    info_vf_coef: float = 0.50
    belief_coef: float = 0.25
    critic_warmup_iters: int = 2
    max_grad_norm: float = 0.5

    # R-NaD (Regularized Nash Dynamics)
    rnad_eta: float = 0.015       # KL reward shaping coefficient
    rnad_kl_coef: float = 0.10    # Strong KL(pi || pi_reg) Nash anchor prevents BC forgetting & cycling
    rnad_ema_tau: float = 0.04    # Soft EMA update of reference policy per iteration

    # PFSP League
    self_play_ratio: float = 0.50
    heuristic_ratio: float = 0.15
    snapshot_interval: int = 10
    max_snapshots: int = 12

    # Evaluation & Checkpointing (Colab Google Drive friendly!)
    eval_interval: int = 10
    eval_games: int = 30
    checkpoint_dir: str = "checkpoints/default"
    use_amp: bool = True

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["deck_pool"] = list(self.deck_pool)
        return d

    @classmethod
    def from_json(cls, path: str | Path) -> TrainConfig:
        data = json.loads(Path(path).read_text())
        if "deck_pool" in data:
            data["deck_pool"] = tuple(data["deck_pool"])
        return cls(**data)


def _collate_obs(obs_list: List[EncodedObs], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "entity_ids": torch.from_numpy(np.stack([o.entity_ids for o in obs_list])).to(device),
        "entity_feats": torch.from_numpy(np.stack([o.entity_feats for o in obs_list])).to(device),
        "entity_mask": torch.from_numpy(np.stack([o.entity_mask for o in obs_list])).to(device),
        "global_feats": torch.from_numpy(np.stack([o.global_feats for o in obs_list])).to(device),
        "legal_mask": torch.from_numpy(np.stack([o.legal_mask for o in obs_list])).to(device),
        "priv_feats": torch.from_numpy(np.stack([o.priv_feats for o in obs_list])).to(device),
    }


def _masked_log_softmax_and_entropy(
    logits: torch.Tensor, legal_mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute numerically stable masked log_probs, probs, and entropy."""
    safe_logits = logits.masked_fill(~legal_mask, -1e9)
    log_probs = F.log_softmax(safe_logits, dim=-1)
    probs = torch.exp(log_probs) * legal_mask.float()
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    entropy = -(probs * log_probs.masked_fill(~legal_mask, 0.0)).sum(dim=-1)
    return log_probs, probs, entropy


def _atomic_torch_save(payload: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class VanguardTrainer:
    """End-to-end trainer: Behavior Cloning Warm-Start -> R-NaD + PPO PFSP Self-Play."""

    def __init__(
        self,
        config: TrainConfig,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.cfg = config
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.amp_enabled = bool(self.cfg.use_amp and self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.amp_enabled and self.amp_dtype == torch.float16))

        self.rng = random.Random(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

        self.engine = VanguardEngine(DEFAULT_REGISTRY)
        self.model_cfg = ModelConfig.from_preset(config.model_preset, num_cards=len(DEFAULT_REGISTRY))
        self.model = VanguardTransformerNet(self.model_cfg).to(self.device)
        self.ref_model = copy.deepcopy(self.model).to(self.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
            eps=1e-5,
        )

        self.league = PFSPLeague(
            max_snapshots=config.max_snapshots,
            self_play_ratio=config.self_play_ratio,
            heuristic_ratio=config.heuristic_ratio,
        )
        self.heuristic = HeuristicProAgent(name="ProHeuristic")
        self.random_agent = RandomAgent(name="Random")

        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.iteration: int = 0
        self.total_env_steps: int = 0
        self.total_games: int = 0
        self.best_vs_heuristic: float = -1.0
        self.history: List[Dict] = []

    # =========================================================================
    # STAGE 1: BEHAVIOR CLONING WARM-START
    # =========================================================================

    def train_bc_warmstart(self, verbose: bool = True) -> Dict[str, float]:
        """Generate ProHeuristic games and warm-start policy, value, and belief heads."""
        if self.cfg.bc_games <= 0 or self.cfg.bc_epochs <= 0:
            return {}

        t0 = time.perf_counter()
        teacher = HeuristicProAgent(epsilon=self.cfg.bc_epsilon)
        decks = list(self.cfg.deck_pool)

        entity_ids_l, entity_feats_l, entity_mask_l = [], [], []
        global_feats_l, legal_mask_l, priv_feats_l, belief_l = [], [], [], []
        actions_l, outcomes_l = [], []

        for g_idx in range(self.cfg.bc_games):
            if self.cfg.focus_deck:
                opp_d = decks[g_idx % len(decks)]
                if g_idx % 2 == 0:
                    d0, d1 = self.cfg.focus_deck, opp_d
                else:
                    d0, d1 = opp_d, self.cfg.focus_deck
            else:
                d0 = decks[g_idx % len(decks)]
                d1 = decks[(g_idx // len(decks) + g_idx) % len(decks)]
            state = self.engine.new_game(d0, d1, rng=self.rng, first_player=g_idx % 2)
            seat_records: List[List[Tuple[EncodedObs, int]]] = [[], []]

            while not state.is_terminal:
                pid = state.decision_player
                obs = encode_observation(self.engine, state, pid, include_privileged=True)
                act = teacher.select_action(self.engine, state, rng=self.rng)
                seat_records[pid].append((obs, act))
                self.engine.step(state, act, rng=self.rng)

            for pid in (0, 1):
                if self.cfg.focus_deck and state.players[pid].deck_name != self.cfg.focus_deck:
                    continue
                recs = seat_records[pid]
                T = len(recs)
                if T == 0:
                    continue
                base_out = 0.0 if state.winner == 2 else (1.0 if state.winner == pid else -1.0)
                for t, (obs, act) in enumerate(recs):
                    disc_v = base_out * (self.cfg.gamma ** (T - 1 - t))
                    entity_ids_l.append(obs.entity_ids)
                    entity_feats_l.append(obs.entity_feats)
                    entity_mask_l.append(obs.entity_mask)
                    global_feats_l.append(obs.global_feats)
                    legal_mask_l.append(obs.legal_mask)
                    priv_feats_l.append(obs.priv_feats)
                    belief_l.append(obs.belief_targets)
                    actions_l.append(act)
                    outcomes_l.append(disc_v)

        n_samples = len(actions_l)
        t_gen = time.perf_counter() - t0
        if verbose:
            print(
                f"[BC Warm-Start] Generated {self.cfg.bc_games} games ({n_samples:,} decisions) "
                f"in {t_gen:.1f}s ({n_samples / max(1e-3, t_gen):.0f} samples/s)"
            )

        ds = {
            "entity_ids": torch.from_numpy(np.stack(entity_ids_l)),
            "entity_feats": torch.from_numpy(np.stack(entity_feats_l)),
            "entity_mask": torch.from_numpy(np.stack(entity_mask_l)),
            "global_feats": torch.from_numpy(np.stack(global_feats_l)),
            "legal_mask": torch.from_numpy(np.stack(legal_mask_l)),
            "priv_feats": torch.from_numpy(np.stack(priv_feats_l)),
            "belief_targets": torch.from_numpy(np.stack(belief_l)),
            "actions": torch.tensor(actions_l, dtype=torch.long),
            "outcomes": torch.tensor(outcomes_l, dtype=torch.float32),
        }

        bc_opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.bc_lr, weight_decay=1e-4)
        self.model.train()
        last_metrics: Dict[str, float] = {}

        for epoch in range(1, self.cfg.bc_epochs + 1):
            perm = torch.randperm(n_samples)
            tot_pi = tot_v = tot_b = 0.0
            correct = 0
            batches = 0

            for start in range(0, n_samples, self.cfg.bc_batch_size):
                idx = perm[start : start + self.cfg.bc_batch_size]
                batch = {k: v[idx].to(self.device) for k, v in ds.items()}

                bc_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
                    out = self.model(
                        batch["entity_ids"],
                        batch["entity_feats"],
                        batch["entity_mask"],
                        batch["global_feats"],
                        batch["legal_mask"],
                        priv_feats=batch["priv_feats"],
                    )
                    pi_loss = F.cross_entropy(out.logits, batch["actions"])
                    v_loss = (
                        F.smooth_l1_loss(out.info_value, batch["outcomes"])
                        + F.smooth_l1_loss(out.oracle_value, batch["outcomes"])
                    )
                    b_loss = F.smooth_l1_loss(out.belief_pred, batch["belief_targets"])
                    loss = pi_loss + 0.5 * v_loss + 0.3 * b_loss

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(bc_opt)
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(bc_opt)
                self.scaler.update()

                tot_pi += float(pi_loss.item())
                tot_v += float(v_loss.item())
                tot_b += float(b_loss.item())
                correct += int((out.logits.argmax(dim=-1) == batch["actions"]).sum().item())
                batches += 1

            acc = correct / max(1, n_samples)
            last_metrics = {
                "bc_pi_loss": tot_pi / max(1, batches),
                "bc_v_loss": tot_v / max(1, batches),
                "bc_belief_loss": tot_b / max(1, batches),
                "bc_top1_acc": acc,
            }
            if verbose:
                print(
                    f"  [BC Epoch {epoch}/{self.cfg.bc_epochs}] "
                    f"pi_loss={last_metrics['bc_pi_loss']:.3f} | "
                    f"v_loss={last_metrics['bc_v_loss']:.3f} | "
                    f"belief_loss={last_metrics['bc_belief_loss']:.4f} | "
                    f"top1_acc={acc:.1%}"
                )

        # Anchor R-NaD reference policy and add initial league snapshot!
        self._hard_sync_ref_model()
        self.league.add_snapshot(self.model, iteration=0, elo=1300.0)
        return last_metrics

    # =========================================================================
    # BATCHED LOCKSTEP SELF-PLAY ROLLOUT COLLECTOR
    # =========================================================================

    @torch.inference_mode()
    def _collect_rollouts(self, target_episodes: int) -> Tuple[RolloutBuffer, Dict[str, float]]:
        self.model.eval()
        self.ref_model.eval()
        buf = RolloutBuffer(
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
            rnad_eta=self.cfg.rnad_eta,
        )

        # Sample one cached snapshot model per iteration for ultra-fast batched GPU inference
        snapshot_model: Optional[VanguardTransformerNet] = None
        snapshot_member: Optional[LeagueMember] = None
        if self.league.snapshots:
            # Sample weighted PFSP snapshot
            _, cand_m = self.league.sample_opponent(self.rng)
            if cand_m is None:
                cand_m = self.rng.choice(self.league.snapshots)
            snapshot_member = cand_m
            snapshot_model = self.league.load_member_model(cand_m, self.model_cfg, self.device)

        decks = list(self.cfg.deck_pool)
        n_envs = min(self.cfg.num_parallel_envs, target_episodes)

        def _spawn_slot() -> Dict:
            opp_kind, _ = self.league.sample_opponent(self.rng)
            if opp_kind == "snapshot" and snapshot_model is None:
                opp_kind = "self"
            learner_seat = self.rng.randint(0, 1)
            if self.cfg.focus_deck:
                if opp_kind in ("self", "snapshot"):
                    # Mirror self-play & PFSP league snapshots on focus_deck!
                    d0 = self.cfg.focus_deck
                    d1 = self.cfg.focus_deck
                else:
                    # HeuristicProAgent pilots the entire meta deck_pool against our focus_deck!
                    opp_d = self.rng.choice(decks)
                    if learner_seat == 0:
                        d0, d1 = self.cfg.focus_deck, opp_d
                    else:
                        d0, d1 = opp_d, self.cfg.focus_deck
            else:
                d0 = self.rng.choice(decks)
                d1 = self.rng.choice(decks)
            fp = self.rng.randint(0, 1)
            st = self.engine.new_game(d0, d1, rng=self.rng, first_player=fp)
            return {
                "state": st,
                "opp_kind": opp_kind,
                "learner_seat": learner_seat,
                "traj": [[], []],  # per-seat StepRecords
            }

        slots = [_spawn_slot() for _ in range(n_envs)]
        completed = 0
        steps_collected = 0
        learner_wins_vs_opp = 0
        learner_games_vs_opp = 0
        t0 = time.perf_counter()

        while completed < target_episodes:
            learner_batch_idx: List[int] = []
            learner_obs: List[EncodedObs] = []
            snap_batch_idx: List[int] = []
            snap_obs: List[EncodedObs] = []

            # Partition active environments by whose turn it is to decide
            for i, sl in enumerate(slots):
                st: GameState = sl["state"]
                pid = st.decision_player
                opp_kind = sl["opp_kind"]
                is_learner_turn = (opp_kind == "self") or (pid == sl["learner_seat"])

                if is_learner_turn:
                    learner_batch_idx.append(i)
                    learner_obs.append(encode_observation(self.engine, st, pid, include_privileged=True))
                elif opp_kind == "snapshot":
                    snap_batch_idx.append(i)
                    snap_obs.append(encode_observation(self.engine, st, pid, include_privileged=False))
                else:
                    # Fast CPU ProHeuristic opponent
                    act = self.heuristic.select_action(self.engine, st, rng=self.rng)
                    self.engine.step(st, act, rng=self.rng)
                    steps_collected += 1

            # 1. Batched GPU forward pass for all learner decisions (+ R-NaD ref log_prob!)
            if learner_batch_idx:
                batch = _collate_obs(learner_obs, self.device)
                with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
                    out = self.model(
                        batch["entity_ids"],
                        batch["entity_feats"],
                        batch["entity_mask"],
                        batch["global_feats"],
                        batch["legal_mask"],
                        priv_feats=batch["priv_feats"],
                    )
                    ref_out = self.ref_model(
                        batch["entity_ids"],
                        batch["entity_feats"],
                        batch["entity_mask"],
                        batch["global_feats"],
                        batch["legal_mask"],
                        priv_feats=None,
                    )

                log_probs, probs, _ = _masked_log_softmax_and_entropy(out.logits, batch["legal_mask"])
                ref_log_probs, _, _ = _masked_log_softmax_and_entropy(ref_out.logits, batch["legal_mask"])

                actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
                act_lp = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
                reg_lp = ref_log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)

                acts_cpu = actions.cpu().tolist()
                lp_cpu = act_lp.cpu().tolist()
                rlp_cpu = reg_lp.cpu().tolist()
                ov_cpu = out.oracle_value.cpu().tolist()
                iv_cpu = out.info_value.cpu().tolist()

                for b_i, slot_i in enumerate(learner_batch_idx):
                    sl = slots[slot_i]
                    st = sl["state"]
                    pid = st.decision_player
                    act = int(acts_cpu[b_i])
                    sl["traj"][pid].append(
                        StepRecord(
                            obs=learner_obs[b_i],
                            action=act,
                            log_prob=float(lp_cpu[b_i]),
                            reg_log_prob=float(rlp_cpu[b_i]),
                            oracle_value=float(ov_cpu[b_i]),
                            info_value=float(iv_cpu[b_i]),
                        )
                    )
                    self.engine.step(st, act, rng=self.rng)
                    steps_collected += 1

            # 2. Batched GPU forward pass for snapshot league opponents
            if snap_batch_idx and snapshot_model is not None:
                s_batch = _collate_obs(snap_obs, self.device)
                with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
                    s_out = snapshot_model(
                        s_batch["entity_ids"],
                        s_batch["entity_feats"],
                        s_batch["entity_mask"],
                        s_batch["global_feats"],
                        s_batch["legal_mask"],
                        priv_feats=None,
                    )
                _, s_probs, _ = _masked_log_softmax_and_entropy(s_out.logits, s_batch["legal_mask"])
                s_acts = torch.multinomial(s_probs, num_samples=1).squeeze(-1).cpu().tolist()
                for b_i, slot_i in enumerate(snap_batch_idx):
                    st = slots[slot_i]["state"]
                    self.engine.step(st, int(s_acts[b_i]), rng=self.rng)
                    steps_collected += 1

            # 3. Harvest finished episodes & respawn slots
            for i, sl in enumerate(slots):
                st = sl["state"]
                if not st.is_terminal:
                    continue
                completed += 1
                self.total_games += 1
                opp_kind = sl["opp_kind"]

                if opp_kind == "self":
                    for seat in (0, 1):
                        r_seat = 0.0 if st.winner == 2 else (1.0 if st.winner == seat else -1.0)
                        buf.add_trajectory(sl["traj"][seat], r_seat)
                else:
                    l_seat = sl["learner_seat"]
                    r_seat = 0.0 if st.winner == 2 else (1.0 if st.winner == l_seat else -1.0)
                    buf.add_trajectory(sl["traj"][l_seat], r_seat)
                    win_score = 0.5 * (r_seat + 1.0)
                    self.league.record_result(opp_kind, snapshot_member if opp_kind == "snapshot" else None, win_score)
                    learner_games_vs_opp += 1
                    if st.winner == l_seat:
                        learner_wins_vs_opp += 1

                if completed < target_episodes:
                    slots[i] = _spawn_slot()

        dt = time.perf_counter() - t0
        self.total_env_steps += steps_collected
        rollout_stats = {
            "rollout_steps": steps_collected,
            "buffer_samples": len(buf),
            "steps_per_sec": steps_collected / max(1e-3, dt),
            "rollout_sec": dt,
            "opp_wr": (learner_wins_vs_opp / learner_games_vs_opp) if learner_games_vs_opp > 0 else 0.5,
        }
        return buf, rollout_stats

    # =========================================================================
    # PPO + R-NaD + ASYMMETRIC ORACLE CRITIC + BELIEF UPDATE
    # =========================================================================

    def _ppo_rnad_update(self, buf: RolloutBuffer, progress: float) -> Dict[str, float]:
        self.model.train()
        self.ref_model.eval()
        data = buf.to_tensors(self.device)

        # Cosine LR & entropy schedule
        lr = self.cfg.min_lr + 0.5 * (self.cfg.lr - self.cfg.min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        ent_coef = self.cfg.ent_coef_end + (self.cfg.ent_coef_start - self.cfg.ent_coef_end) * (1.0 - progress)

        tot_pg = tot_ov = tot_iv = tot_b = tot_kl = tot_ent = 0.0
        n_mb = 0

        for _ in range(self.cfg.ppo_epochs):
            for mb in buf.iter_minibatches(data, self.cfg.minibatch_size):
                self.optimizer.zero_grad(set_to_none=True)

                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
                        ref_out = self.ref_model(
                            mb["entity_ids"],
                            mb["entity_feats"],
                            mb["entity_mask"],
                            mb["global_feats"],
                            mb["legal_mask"],
                            priv_feats=None,
                        )
                    ref_lp_all, _, _ = _masked_log_softmax_and_entropy(ref_out.logits, mb["legal_mask"])

                with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
                    out = self.model(
                        mb["entity_ids"],
                        mb["entity_feats"],
                        mb["entity_mask"],
                        mb["global_feats"],
                        mb["legal_mask"],
                        priv_feats=mb["priv_feats"],
                    )
                    lp_all, probs_all, entropy = _masked_log_softmax_and_entropy(out.logits, mb["legal_mask"])
                    new_lp = lp_all.gather(1, mb["actions"].unsqueeze(-1)).squeeze(-1)

                    # PPO Clipped Surrogate
                    ratio = torch.exp((new_lp - mb["old_log_probs"]).clamp(-10.0, 10.0))
                    surr1 = ratio * mb["advantages"]
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb["advantages"]
                    pg_loss = -torch.min(surr1, surr2).mean()

                    # Exact R-NaD KL(pi_theta || pi_reg) over legal actions
                    kl_vec = (probs_all * (lp_all - ref_lp_all).masked_fill(~mb["legal_mask"], 0.0)).sum(dim=-1)
                    kl_loss = kl_vec.clamp(min=0.0).mean()

                    # Asymmetric Oracle Critic loss (with PPO value clipping)
                    ov_pred = out.oracle_value
                    assert ov_pred is not None
                    ov_clipped = mb["old_oracle_values"] + torch.clamp(
                        ov_pred - mb["old_oracle_values"],
                        -self.cfg.value_clip_eps,
                        self.cfg.value_clip_eps,
                    )
                    ov_loss1 = F.smooth_l1_loss(ov_pred, mb["oracle_returns"], reduction="none")
                    ov_loss2 = F.smooth_l1_loss(ov_clipped, mb["oracle_returns"], reduction="none")
                    oracle_vf_loss = torch.max(ov_loss1, ov_loss2).mean()

                    # Info-State Value Head loss (distilled from true MC return + low-variance Oracle!)
                    info_vf_loss = (
                        0.5 * F.smooth_l1_loss(out.info_value, mb["mc_returns"])
                        + 0.5 * F.smooth_l1_loss(out.info_value, ov_pred.detach())
                    )

                    # Auxiliary Opponent-Hand Belief Loss
                    belief_loss = F.smooth_l1_loss(out.belief_pred, mb["belief_targets"])

                    ent_mean = entropy.mean()
                    # Smooth BC->RL handoff: calibrate Oracle & Info critics before full policy steps
                    pg_scale = 0.25 if (self.cfg.bc_games > 0 and self.iteration <= self.cfg.critic_warmup_iters) else 1.0
                    total_loss = (
                        pg_scale * pg_loss
                        + self.cfg.rnad_kl_coef * kl_loss
                        + self.cfg.oracle_vf_coef * oracle_vf_loss
                        + self.cfg.info_vf_coef * info_vf_loss
                        + self.cfg.belief_coef * belief_loss
                        - (pg_scale * ent_coef) * ent_mean
                    )

                self.scaler.scale(total_loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                tot_pg += float(pg_loss.item())
                tot_ov += float(oracle_vf_loss.item())
                tot_iv += float(info_vf_loss.item())
                tot_b += float(belief_loss.item())
                tot_kl += float(kl_loss.item())
                tot_ent += float(ent_mean.item())
                n_mb += 1

        # Soft EMA update of R-NaD reference policy pi_reg
        self._ema_update_ref_model(self.cfg.rnad_ema_tau)

        denom = max(1, n_mb)
        return {
            "lr": lr,
            "pg_loss": tot_pg / denom,
            "oracle_vf_loss": tot_ov / denom,
            "info_vf_loss": tot_iv / denom,
            "belief_loss": tot_b / denom,
            "rnad_kl": tot_kl / denom,
            "entropy": tot_ent / denom,
        }

    def _hard_sync_ref_model(self) -> None:
        self.ref_model.load_state_dict(self.model.state_dict())
        self.ref_model.eval()

    @torch.no_grad()
    def _ema_update_ref_model(self, tau: float) -> None:
        for p_ref, p_cur in zip(self.ref_model.parameters(), self.model.parameters()):
            p_ref.data.mul_(1.0 - tau).add_(p_cur.data, alpha=tau)

    # =========================================================================
    # CHECKPOINTING & RESUME (GOOGLE DRIVE / COLAB SAFE!)
    # =========================================================================

    def save_checkpoint(self, filename: str = "latest_checkpoint.pt", is_best: bool = False) -> Path:
        payload = {
            "model_config": self.model_cfg.to_dict(),
            "train_config": self.cfg.to_dict(),
            "model_state": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "ref_model_state": {k: v.detach().cpu() for k, v in self.ref_model.state_dict().items()},
            "optimizer_state": self.optimizer.state_dict(),
            "iteration": self.iteration,
            "total_env_steps": self.total_env_steps,
            "total_games": self.total_games,
            "best_vs_heuristic": self.best_vs_heuristic,
            "learner_elo": self.league.learner_elo,
            "history": self.history,
        }
        ckpt_path = self.checkpoint_dir / filename
        _atomic_torch_save(payload, ckpt_path)

        if is_best:
            best_payload = {
                "model_config": self.model_cfg.to_dict(),
                "model_state": payload["model_state"],
                "iteration": self.iteration,
                "best_vs_heuristic": self.best_vs_heuristic,
                "learner_elo": self.league.learner_elo,
            }
            _atomic_torch_save(best_payload, self.checkpoint_dir / "best_model.pt")

        (self.checkpoint_dir / "metrics.json").write_text(json.dumps(self.history, indent=2))
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        ckpt = torch.load(p, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        if "ref_model_state" in ckpt:
            self.ref_model.load_state_dict(ckpt["ref_model_state"])
        else:
            self._hard_sync_ref_model()
        if "optimizer_state" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.iteration = int(ckpt.get("iteration", 0))
        self.total_env_steps = int(ckpt.get("total_env_steps", 0))
        self.total_games = int(ckpt.get("total_games", 0))
        self.best_vs_heuristic = float(ckpt.get("best_vs_heuristic", -1.0))
        self.league.learner_elo = float(ckpt.get("learner_elo", 1200.0))
        self.history = list(ckpt.get("history", []))
        return True

    # =========================================================================
    # FULL TRAINING LOOP
    # =========================================================================

    def train(self, resume: bool = True, verbose: bool = True) -> List[Dict]:
        latest = self.checkpoint_dir / "latest_checkpoint.pt"
        resumed = False
        if resume and latest.exists():
            resumed = self.load_checkpoint(latest)
            if verbose and resumed:
                print(
                    f"[Resume] Loaded checkpoint at iter {self.iteration} "
                    f"(games={self.total_games:,}, best_vs_Pro={self.best_vs_heuristic:.1%}, "
                    f"Elo={self.league.learner_elo:.0f})"
                )

        if not resumed and self.iteration == 0:
            if verbose:
                print(
                    f"[Init] Device={self.device} | AMP={self.amp_enabled} | "
                    f"Model={self.cfg.model_preset} ({self.model.count_parameters():,} params)"
                )
            bc_stats = self.train_bc_warmstart(verbose=verbose)
            if bc_stats:
                eval_res = self.evaluate_now(verbose=verbose)
                self.best_vs_heuristic = eval_res["vs_pro_wr"]
                row = {"iteration": 0, "stage": "bc_warmstart", **bc_stats, **eval_res}
                self.history.append(row)
                self.save_checkpoint(is_best=True)

        start_iter = self.iteration + 1
        for it in range(start_iter, self.cfg.total_iterations + 1):
            self.iteration = it
            progress = min(1.0, it / max(1, self.cfg.total_iterations))

            buf, r_stats = self._collect_rollouts(self.cfg.episodes_per_iter)
            u_stats = self._ppo_rnad_update(buf, progress=progress)

            if it % self.cfg.snapshot_interval == 0:
                self.league.add_snapshot(self.model, iteration=it, elo=self.league.learner_elo)

            row = {
                "iteration": it,
                "stage": "rl_rnad_ppo",
                "total_games": self.total_games,
                "total_env_steps": self.total_env_steps,
                **r_stats,
                **u_stats,
            }

            is_best = False
            should_save = (it % self.cfg.eval_interval == 0) or (it == self.cfg.total_iterations)
            if should_save:
                eval_res = self.evaluate_now(verbose=verbose)
                row.update(eval_res)
                if eval_res["vs_pro_wr"] > self.best_vs_heuristic:
                    self.best_vs_heuristic = eval_res["vs_pro_wr"]
                    is_best = True
            elif verbose and (it == start_iter or it % max(1, self.cfg.eval_interval // 2) == 0):
                print(
                    f"[Iter {it:04d}/{self.cfg.total_iterations}] "
                    f"steps/s={r_stats['steps_per_sec']:.0f} | "
                    f"pg={u_stats['pg_loss']:.4f} | "
                    f"ovf={u_stats['oracle_vf_loss']:.3f} | "
                    f"ivf={u_stats['info_vf_loss']:.3f} | "
                    f"belief={u_stats['belief_loss']:.4f} | "
                    f"kl={u_stats['rnad_kl']:.4f} | "
                    f"ent={u_stats['entropy']:.3f}"
                )

            self.history.append(row)
            if should_save:
                self.save_checkpoint(is_best=is_best)

        return self.history

    def evaluate_now(self, verbose: bool = True) -> Dict[str, float]:
        agent = NeuralAgent(self.model, device=self.device, temperature=0.0, name=f"VanguardAI_it{self.iteration}")
        vs_pro = evaluate_match(
            agent,
            self.heuristic,
            num_games=self.cfg.eval_games,
            deck_pool=list(self.cfg.deck_pool),
            seed=5000 + self.iteration * 37,
            engine=self.engine,
            focus_deck_a=self.cfg.focus_deck,
        )
        vs_rnd = evaluate_match(
            agent,
            self.random_agent,
            num_games=min(16, self.cfg.eval_games),
            deck_pool=list(self.cfg.deck_pool),
            seed=9000 + self.iteration * 37,
            engine=self.engine,
            focus_deck_a=self.cfg.focus_deck,
        )
        # Ground Elo relative to ProHeuristic = 1400
        est_elo = 1400.0 + elo_diff_from_winrate(vs_pro.winrate_a)
        self.league.learner_elo = est_elo

        if verbose:
            print(
                f"  >>> [Eval @ Iter {self.iteration:04d}] "
                f"vs ProHeuristic: {vs_pro.wins_a}/{vs_pro.games} ({vs_pro.winrate_a:.1%}, "
                f"95% CI [{vs_pro.ci95_low:.0%}, {vs_pro.ci95_high:.0%}]) | "
                f"vs Random: {vs_rnd.wins_a}/{vs_rnd.games} ({vs_rnd.winrate_a:.1%}) | "
                f"Est Elo: {est_elo:.0f}"
            )
        return {
            "vs_pro_wr": vs_pro.winrate_a,
            "vs_pro_ci_lo": vs_pro.ci95_low,
            "vs_pro_ci_hi": vs_pro.ci95_high,
            "vs_rnd_wr": vs_rnd.winrate_a,
            "est_elo": est_elo,
        }


def load_trained_model(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> Tuple[VanguardTransformerNet, Dict]:
    """Load a saved best_model.pt or latest_checkpoint.pt for inference, evaluation, or ISMCTS."""
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt["model_config"])
    model = VanguardTransformerNet(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt
