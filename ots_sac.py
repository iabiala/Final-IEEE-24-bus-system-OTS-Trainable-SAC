"""
Custom SAC algorithm for IEEE RTS-96 Optimal Transmission Switching (OTS).

Exports
-------
COMPONENT_KEYS         : list[str]   — penalty keys stored per transition
ComponentSamples       : NamedTuple  — batch returned by the replay buffer
ComponentReplayBuffer  : ReplayBuffer subclass storing raw penalty components
OTSPolicy              : SACPolicy subclass with 3 trainable log-weights
OTSTrainableSAC        : SAC subclass whose actor loss includes trainable
                         constraint-penalty weights (w_balance, w_flow, w_gen_cap)

Usage
-----
    from ots_sac import OTSTrainableSAC
    model = OTSTrainableSAC("MlpPolicy", env, weight_reg=0.1, ...)
    model.learn(total_timesteps=1_000_000)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import NamedTuple

from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.sac.policies import SACPolicy


# ── Component keys stored per transition ─────────────────────────────
COMPONENT_KEYS = ["balance_penalty", "flow_penalty", "gen_cap_penalty"]
N_COMPONENTS   = len(COMPONENT_KEYS)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. Replay buffer storing 3 raw penalty components per transition
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ComponentSamples(NamedTuple):
    observations:      torch.Tensor
    actions:           torch.Tensor
    next_observations: torch.Tensor
    dones:             torch.Tensor
    rewards:           torch.Tensor
    components:        torch.Tensor   # (batch, N_COMPONENTS)


class ComponentReplayBuffer(ReplayBuffer):

    def __init__(self, buffer_size, observation_space, action_space,
                 device="cpu", n_envs=1, **kwargs):
        super().__init__(buffer_size, observation_space, action_space,
                         device=device, n_envs=n_envs, **kwargs)
        self.components = np.zeros(
            (self.buffer_size, self.n_envs, N_COMPONENTS), dtype=np.float32
        )

    def add(self, obs, next_obs, action, reward, done, infos):
        for i, info in enumerate(infos):
            for j, key in enumerate(COMPONENT_KEYS):
                self.components[self.pos, i, j] = info.get(key, 0.0)
        super().add(obs, next_obs, action, reward, done, infos)

    def sample(self, batch_size, env=None):
        upper = self.buffer_size if self.full else self.pos
        idx   = np.random.randint(0, upper, size=batch_size)
        data  = self._get_samples(idx, env)
        comps = torch.as_tensor(self.components[idx, 0], device=self.device)
        return ComponentSamples(
            observations=data.observations,
            actions=data.actions,
            next_observations=data.next_observations,
            dones=data.dones,
            rewards=data.rewards,
            components=comps,
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. Policy with 3 trainable penalty weights
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class OTSPolicy(SACPolicy):
    """SACPolicy extended with three trainable constraint-penalty log-weights."""

    def __init__(self, *args, **kwargs):
        kwargs.pop("n_components", None)
        super().__init__(*args, **kwargs)
        # Stored in log-space so weights are always positive; exp(0) = 1 at init
        self.log_w_balance = nn.Parameter(torch.zeros(1))
        self.log_w_flow    = nn.Parameter(torch.zeros(1))
        self.log_w_gen_cap = nn.Parameter(torch.zeros(1))

    @property
    def w_balance(self) -> torch.Tensor:
        return torch.exp(self.log_w_balance)

    @property
    def w_flow(self) -> torch.Tensor:
        return torch.exp(self.log_w_flow)

    @property
    def w_gen_cap(self) -> torch.Tensor:
        return torch.exp(self.log_w_gen_cap)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. SAC with trainable constraint weights
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class OTSTrainableSAC(SAC):
    """
    SAC variant whose actor loss includes three trainable penalty weights:

      L_actor = E[alpha * log_pi - Q_pi]
              + w_balance  * mean(balance_penalty)
              + w_flow     * mean(flow_penalty)
              + w_gen_cap  * mean(gen_cap_penalty)
              - weight_reg * (log_w_balance + log_w_flow + log_w_gen_cap)

    Parameters
    ----------
    weight_reg : float
        L2 regularisation coefficient on the log-weights.  Prevents the
        penalty weights from growing without bound.  Default: 0.1.
    """

    def __init__(self, policy="MlpPolicy", env=None, *,
                 weight_reg: float = 0.1,
                 **kwargs):
        self.weight_reg = weight_reg

        if policy == "MlpPolicy":
            policy = OTSPolicy

        kwargs.setdefault("replay_buffer_class", ComponentReplayBuffer)
        super().__init__(policy=policy, env=env, **kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()
        # Register the three trainable log-weights with the actor optimiser
        self.actor.optimizer.add_param_group({
            "params": [
                self.policy.log_w_balance,
                self.policy.log_w_flow,
                self.policy.log_w_gen_cap,
            ]
        })

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        for step in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            # ── entropy coefficient ───────────────────────────────────
            actions_pi, log_prob = self.actor.action_log_prob(data.observations)
            log_prob = log_prob.reshape(-1, 1)

            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = torch.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(
                    self.log_ent_coef * (log_prob + self.target_entropy).detach()
                ).mean()
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()
            else:
                ent_coef = self.ent_coef_tensor

            # ── critic loss ───────────────────────────────────────────
            with torch.no_grad():
                next_act, next_logp = self.actor.action_log_prob(data.next_observations)
                next_q = torch.cat(
                    self.critic_target(data.next_observations, next_act), dim=1
                )
                next_q, _ = torch.min(next_q, dim=1, keepdim=True)
                target_q  = data.rewards + (1 - data.dones) * self.gamma * (
                    next_q - ent_coef * next_logp.reshape(-1, 1)
                )

            current_q   = self.critic(data.observations, data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in current_q)

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # ── actor loss ────────────────────────────────────────────
            q_pi = torch.cat(self.critic(data.observations, actions_pi), dim=1)
            min_q_pi, _ = torch.min(q_pi, dim=1, keepdim=True)

            actor_loss = (ent_coef * log_prob - min_q_pi).mean()

            # data.components columns: [balance_penalty, flow_penalty, gen_cap_penalty]
            comp_means   = data.components.mean(dim=0)
            balance_mean = comp_means[0]
            flow_mean    = comp_means[1]
            gen_cap_mean = comp_means[2]

            w_balance = self.policy.w_balance
            w_flow    = self.policy.w_flow
            w_gen_cap = self.policy.w_gen_cap

            actor_loss = (
                actor_loss
                + w_balance  * balance_mean
                + w_flow     * flow_mean
                + w_gen_cap  * gen_cap_mean
                - self.weight_reg * (
                    self.policy.log_w_balance.sum()
                    + self.policy.log_w_flow.sum()
                    + self.policy.log_w_gen_cap.sum()
                )
            )

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # ── polyak update ─────────────────────────────────────────
            if step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(),
                              self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats,
                              self.batch_norm_stats_target, 1.0)

        # ── logging ──────────────────────────────────────────────────
        self._n_updates += gradient_steps
        self.logger.record("train/critic_loss", critic_loss.item())
        self.logger.record("train/actor_loss",  actor_loss.item())
        self.logger.record("train/w_balance",   float(w_balance.item()))
        self.logger.record("train/w_flow",      float(w_flow.item()))
        self.logger.record("train/w_gen_cap",   float(w_gen_cap.item()))
