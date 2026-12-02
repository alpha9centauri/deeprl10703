"""V3, decoupled decision credit, as defined in prereg/PREREG_DEEP.md.

GRPO gives every token of a completion the same advantage: its reward against the other
completions of the same prompt. For a handoff that mixes two questions. "Was handing off
right?" should be judged against all 8 completions; "was this answer good?" only against
the other answers, since a self-answer that beats a handoff on reward says nothing about
the answer's quality. V3 separates them:

  decision term  each completion's decision tokens (its first token, and every marker
                 token if it handed off) carry the usual group-normalized advantage,
                 averaged per sequence so every completion's decision counts equally
  answer term    the remaining tokens of self-answers carry the reward normalized among
                 the group's self-answers only (zero with fewer than two), averaged over
                 tokens

It runs under TRL's per-sequence loss (loss_type="grpo"), which averages each sequence's
per-token loss and then averages sequences. The per-token advantages below are scaled so
that this aggregation yields exactly the two terms above, and the KL term is untouched,
so V3 differs from V2 in the advantages alone.
"""
import numpy as np


def token_advantages(adv, rewards, handoff, lengths, group, n_marker):
    """Per-token advantages for one generation batch, as a list of 1-D arrays.

    adv      TRL's group-normalized advantage per completion
    rewards  the raw reward per completion, in the same order
    handoff  whether each completion handed off
    lengths  each completion's token count (its completion mask's sum)
    group    completions per prompt; groups are contiguous
    n_marker tokens in the handoff marker
    """
    adv, rewards = np.asarray(adv, float), np.asarray(rewards, float)
    handoff, lengths = np.asarray(handoff, bool), np.asarray(lengths, int)
    n = len(adv)

    answer_adv = np.zeros(n)
    for g in range(0, n, group):
        idx = np.arange(g, g + group)
        own = idx[~handoff[idx]]
        if len(own) >= 2:
            r = rewards[own]
            answer_adv[own] = (r - r.mean()) / (r.std(ddof=1) + 1e-4)

    decision = []
    for i in range(n):
        pos = {0} if lengths[i] > 0 else set()
        if handoff[i]:
            pos |= set(range(max(0, lengths[i] - n_marker), lengths[i]))
        decision.append(sorted(pos))
    answer_tokens = sum(lengths[i] - len(decision[i]) for i in range(n) if not handoff[i])

    out = []
    for i in range(n):
        a = np.zeros(lengths[i])
        if lengths[i] == 0:
            out.append(a)
            continue
        # under the per-sequence loss each token weighs 1 / length; these factors turn
        # that into a per-sequence mean over decision tokens and a batch token-mean
        # over answer tokens
        a[decision[i]] = adv[i] * lengths[i] / len(decision[i])
        if not handoff[i] and answer_tokens:
            rest = np.setdiff1d(np.arange(lengths[i]), decision[i])
            a[rest] = answer_adv[i] * lengths[i] * n / answer_tokens
        out.append(a)
    return out


def decoupled_trainer(n_marker):
    """GRPOTrainer with V3's per-token advantages. Imported lazily: the GPU image has TRL."""
    import torch
    from trl import GRPOTrainer

    class DecoupledGRPOTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs):
            out = super()._generate_and_score_completions(inputs)
            batch = self._handoff_batch
            mask = out["completion_mask"]
            lengths = mask.sum(1).tolist()
            per_token = token_advantages(out["advantages"].tolist(), batch["rewards"],
                                         batch["handoff"], lengths, self.num_generations,
                                         n_marker)
            # a (batch, tokens) advantage passes straight through TRL's loss, which only
            # unsqueezes one that is one-dimensional
            full = torch.zeros_like(mask, dtype=out["advantages"].dtype)
            for i, a in enumerate(per_token):
                full[i, :len(a)] = torch.as_tensor(a, dtype=full.dtype)
            out["advantages"] = full
            return out

    return DecoupledGRPOTrainer
