"""
Custom action distribution for the MNT agent.

Implements independent Bernoulli sampling over `m_max * X_max = 400` outputs,
with two extra plumbing hooks pulled out of the Dict observation:
- `action_mask`: zero out invalid (i >= m or k >= X) positions in the sampled action.
- `force_mask`: OR forced-corrective positions into the sampled action.

See Notes_Agent_Maintenance_v4.docx §3.1 and §3.5.4.
"""
import numpy as np
import torch
from ray.rllib.models.torch.torch_action_dist import TorchDistributionWrapper
from ray.rllib.utils.framework import try_import_torch

torch, _ = try_import_torch()


class BernoulliMNT(TorchDistributionWrapper):
    """Independent Bernoulli over `num_outputs` logits with action/force masks."""

    @staticmethod
    def required_model_output_shape(action_space, model_config):
        # MultiBinary(n) has shape (n,). Return a scalar int (NOT a 1-tuple) so
        # RLlib passes it as `num_outputs=400` to the model, not `num_outputs=(400,)`.
        return int(np.prod(action_space.shape))

    def __init__(self, inputs, model):
        super().__init__(inputs, model)
        # Pull the two masks out of the Dict obs that the model received.
        obs = model._last_obs_dict
        self.action_mask = obs["action_mask"].float()
        self.force_mask = obs["force_mask"].float()
        # Bake the masks into the effective probabilities. Forced positions -> p=1
        # (logit = +inf surrogate). Invalid positions -> p=0 (logit = -inf surrogate).
        # The action_mask trumps logits but NOT force_mask (force wins; the action
        # mask is only over the (i, k) couples we declared valid for this instance).
        effective_logits = inputs.clone()
        effective_logits = effective_logits.masked_fill(self.force_mask.bool(), 1e9)
        effective_logits = effective_logits.masked_fill((self.action_mask == 0) & (self.force_mask == 0), -1e9)
        self.effective_logits = effective_logits
        self.dist = torch.distributions.Bernoulli(logits=effective_logits)

    def sample(self):
        sampled = self.dist.sample()
        self.last_sample = sampled
        return sampled

    def deterministic_sample(self):
        # Mode: 1 iff sigmoid(logit) > 0.5 (i.e. logit > 0).
        sampled = (self.effective_logits > 0.0).float()
        self.last_sample = sampled
        return sampled

    def logp(self, actions):
        # Sum of per-bit log-probabilities. Forced/invalid bits contribute ~0 log-prob
        # because their probabilities are saturated near 1 or 0 respectively.
        return self.dist.log_prob(actions.float()).sum(dim=-1)

    def sampled_action_logp(self):
        return self.logp(self.last_sample)

    def entropy(self):
        return self.dist.entropy().sum(dim=-1)

    def kl(self, other):
        return torch.distributions.kl.kl_divergence(self.dist, other.dist).sum(dim=-1)
