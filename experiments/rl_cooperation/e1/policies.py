"""E1's policies. Each maps an Env (and its question priors) to a stopping vector.

At-start, one decision from the question alone:
  A1  supervised plug-in: predicted P(correct) for each model, act on expected reward
  A2  REINFORCE on the reward at a fixed lambda, bandit feedback only
  A3  A2 with lambda learned by dual ascent to hit a cost budget

Stopping, may hand off at any decision point:
  S1  A1 at the start, then a fixed threshold on recent logprob (the gateway's rule)
  S2  A1 at the start, then a myopic supervised comparison of handing off now vs finishing
  S3  regression-based optimal stopping, Longstaff-Schwartz backward induction
  S4  a logistic stopping hazard trained by REINFORCE over the whole episode

Everything is fitted on train. Hyperparameters are chosen on dev by run.py.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from env import NEVER, STEP


class QuestionModel:
    """PCA of the prompt hidden state, and P(correct) for each model from it."""

    def __init__(self, dims=32, C=1.0, seed=0):
        self.pca = PCA(dims, random_state=seed)
        self.scale = StandardScaler()
        self.small = LogisticRegression(C=C, max_iter=5000)
        self.large = LogisticRegression(C=C, max_iter=5000)

    def fit(self, emb, env):
        x = self.scale.fit_transform(self.pca.fit_transform(emb.astype(np.float32)))
        # out-of-fold on train, so the stopping policies see honest priors there
        self.train_prior = np.stack([
            cross_val_predict(m, x, y, cv=5, method="predict_proba")[:, 1]
            for m, y in ((self.small, env.small_correct), (self.large, env.large_correct))], 1)
        self.small.fit(x, env.small_correct)
        self.large.fit(x, env.large_correct)
        self.train_x = x
        return self

    def features(self, emb):
        return self.scale.transform(self.pca.transform(emb.astype(np.float32)))

    def prior(self, emb):
        x = self.features(emb)
        return np.stack([self.small.predict_proba(x)[:, 1],
                         self.large.predict_proba(x)[:, 1]], 1)


def length_means(train):
    """E[T_small], E[T_large], and E[T_small | still running at t] from train."""
    ts = train.small_tokens
    still = [ts[ts > t].mean() if (ts > t).any() else ts.mean() for t in train.times]
    return ts.mean(), train.large_tokens.mean(), np.array(still)


class Adam:
    def __init__(self, dim, lr):
        self.lr, self.m, self.v, self.t = lr, np.zeros(dim), np.zeros(dim), 0

    def step(self, w, grad):
        """Gradient ascent."""
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad ** 2
        mhat, vhat = self.m / (1 - 0.9 ** self.t), self.v / (1 - 0.999 ** self.t)
        return w + self.lr * mhat / (np.sqrt(vhat) + 1e-8)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# ---------------------------------------------------------------- at the start

def a1_plugin(prior, lam, c_big, means):
    """Hand off at the start when the 7B's expected reward beats the 1.5B's."""
    ts, tl, _ = means
    hand = prior[:, 1] - lam * 5 * tl / c_big > prior[:, 0] - lam * ts / c_big
    return np.where(hand, 0, NEVER)


def train_start_reinforce(x, env, lam, seed, lr=0.05, l2=1e-3, iters=3000,
                          budget=None, dual_lr=0.5):
    """Bernoulli policy over {answer, hand off} on question features.

    Only the chosen action's reward is used, as an agent acting in the world would see
    it. With a budget, lambda becomes a dual variable updated toward that mean cost.
    """
    rng = np.random.default_rng(seed)
    xb = np.hstack([np.ones((len(x), 1)), x])
    w, opt = np.zeros(xb.shape[1]), Adam(xb.shape[1], lr)
    hand_cost = 5.0 * env.large_tokens
    for _ in range(iters):
        p = sigmoid(xb @ w)
        a = rng.random(len(p)) < p
        correct = np.where(a, env.large_correct, env.small_correct)
        cost = np.where(a, hand_cost, env.small_tokens)
        r = correct - lam * cost / env.c_big
        grad = xb.T @ ((r - r.mean()) * (a - p)) / len(p) - l2 * w
        w = opt.step(w, grad)
        if budget is not None:
            lam = max(0.0, lam + dual_lr * (cost.mean() - budget) / env.c_big)
    return w, lam


def start_policy(w, x):
    xb = np.hstack([np.ones((len(x), 1)), x])
    return np.where(sigmoid(xb @ w) > 0.5, 0, NEVER)


# ---------------------------------------------------------------- stopping

class TrajScaler:
    """Standardises trajectory features on train; unavailable points become 0."""

    def fit(self, env):
        f = env.traj[:, 1:][env.available[:, 1:]]
        self.mu, self.sd = f.mean(0), f.std(0) + 1e-8
        return self

    def __call__(self, env):
        z = (env.traj - self.mu) / self.sd
        return np.nan_to_num(z, nan=0.0)


def hazard_features(env, prior, scaler):
    """(n, K, d): bias, start flag, the two priors, and the scaled attempt features."""
    n, k_max = env.available.shape
    traj = scaler(env)
    start = np.zeros((n, k_max, 1))
    start[:, 0] = 1.0
    pri = np.repeat(prior[:, None, :], k_max, 1)
    return np.concatenate([np.ones((n, k_max, 1)), start, pri, traj], 2)


def first_stop(stop_mask, env):
    """Index of the first available point where stop_mask holds, else NEVER."""
    m = stop_mask & env.available
    return np.where(m.any(1), m.argmax(1), NEVER)


def s1_threshold(env, prior, lam, means, tau):
    start = a1_plugin(prior, lam, env.c_big, means)
    window = np.nan_to_num(env.traj[:, :, 4], nan=np.inf)
    late = first_stop(window < tau, env)
    return np.where(start == 0, 0, late)


def fit_s1_tau(env, prior, lam, means):
    window = env.traj[:, 1:, 4][env.available[:, 1:]]
    grid = np.unique(np.quantile(window, np.linspace(0.0, 0.5, 41)))
    rewards = [env.outcome(s1_threshold(env, prior, lam, means, t), lam)[2].mean()
               for t in grid]
    return float(grid[int(np.argmax(rewards))])


class S2Myopic:
    """Predict P(1.5B correct | attempt so far); hand off when that makes it pay."""

    def fit(self, env, prior, scaler, C=1.0):
        self.scaler, self.model = scaler, LogisticRegression(C=C, max_iter=5000)
        x = hazard_features(env, prior, scaler)[:, 1:][env.available[:, 1:]]
        y = np.repeat(env.small_correct[:, None], env.available.shape[1] - 1, 1)
        self.model.fit(x, y[env.available[:, 1:]])
        return self

    def __call__(self, env, prior, lam, means):
        _, tl, still = means
        x = hazard_features(env, prior, self.scaler)
        n, k_max, d = x.shape
        p_small = self.model.predict_proba(x.reshape(-1, d))[:, 1].reshape(n, k_max)
        hand_now = prior[:, 1:2] - lam * (env.times[None] + 5 * tl) / env.c_big
        finish = p_small - lam * still[None] / env.c_big
        late = first_stop((hand_now > finish) & (np.arange(k_max) > 0)[None], env)
        start = a1_plugin(prior, lam, env.c_big, means)
        return np.where(start == 0, 0, late)


class S3LongstaffSchwartz:
    """Backward induction with fitted continuation and stopping values per decision point.

    Walking back from the last point, the realised value of continuing is regressed on
    what the policy can see there, and so is the realised payoff of handing off, since
    the 7B's correctness is not known at decision time. The policy stops where the
    fitted payoff beats the fitted continuation. Using realised rather than fitted
    values downstream is what keeps the backward pass from compounding its errors.
    """

    def __init__(self, alpha=1.0, degree=1, min_n=40):
        self.alpha, self.degree, self.min_n = alpha, degree, min_n

    def _design(self, x):
        return PolynomialFeatures(self.degree, include_bias=False).fit_transform(x)

    def fit(self, env, prior, scaler, lam):
        x = hazard_features(env, prior, scaler)[:, :, 1:]       # drop the bias column
        hand = env.handoff_payoff(lam)
        value = env.answer_payoff(lam).copy()
        self.models = {}
        for k in range(env.available.shape[1] - 1, -1, -1):
            a = env.available[:, k]
            if a.sum() < self.min_n:
                continue
            z = self._design(x[a, k])
            cont = Ridge(self.alpha).fit(z, value[a])
            pay = Ridge(self.alpha).fit(z, hand[a, k])
            self.models[k] = (cont, pay)
            stop = pay.predict(z) > cont.predict(z)
            idx = np.flatnonzero(a)[stop]
            value[idx] = hand[idx, k]
        self.scaler = scaler
        return self

    def __call__(self, env, prior):
        x = hazard_features(env, prior, self.scaler)[:, :, 1:]
        stop = np.zeros(env.available.shape, bool)
        for k, (cont, pay) in self.models.items():
            z = self._design(x[:, k])
            stop[:, k] = pay.predict(z) > cont.predict(z)
        return first_stop(stop, env)


def train_stop_reinforce(env, prior, scaler, lam, seed, lr=0.05, l2=1e-3, iters=3000,
                         h_start=0.3, h_late=0.03):
    """A logistic hazard over every decision point, trained on whole-episode reward.

    The hazard starts at h_start at t = 0 and h_late afterwards, not at 0.5 everywhere.
    With 0.5 at each of the ten or so points a typical answer passes, an episode almost
    never reaches the end, so answering is never experienced and the policy learns only
    that handing off earlier is cheaper. It collapsed to the 7B alone on the smoke test.
    """
    rng = np.random.default_rng(seed)
    x = hazard_features(env, prior, scaler)
    n, k_max, d = x.shape
    hand, ans = env.handoff_payoff(lam), env.answer_payoff(lam)
    w, opt = np.zeros(d), Adam(d, lr)
    logit = lambda p: np.log(p / (1 - p))
    w[0], w[1] = logit(h_late), logit(h_start) - logit(h_late)   # bias, start flag
    ks = np.arange(k_max)[None]
    for _ in range(iters):
        h = sigmoid(x @ w)
        stop = first_stop(rng.random((n, k_max)) < h, env)
        r = np.where(stop == NEVER, ans, hand[np.arange(n), np.maximum(stop, 0)])
        # d log pi: -h at every point passed, (1 - h) at the point where it stopped
        horizon = np.where(stop == NEVER, k_max, stop)[:, None]
        passed = env.available & (ks < horizon)
        at_stop = (ks == stop[:, None]) & (stop[:, None] != NEVER)
        coef = np.where(at_stop, 1 - h, 0.0) - np.where(passed, h, 0.0)
        adv = (r - r.mean())[:, None, None]
        grad = (adv * coef[:, :, None] * x).sum((0, 1)) / n - l2 * w
        w = opt.step(w, grad)
    return w


def stop_policy(w, env, prior, scaler):
    return first_stop(sigmoid(hazard_features(env, prior, scaler) @ w) > 0.5, env)
