"""Reference anomaly detectors, including a NumPy LSTM and AccessGraph."""

from dataclasses import dataclass
import json

import numpy as np
from scipy.special import expit
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .features import ACTION_NAMES, BASE_NAMES

DEFAULT_MODELS = ("ueba", "isolation_forest", "role_isolation_forest", "autoencoder",
                  "lstm", "accessgraph", "accessgraph_pooled", "accessgraph_no_edges")
TRANSFER_MODELS = ("ueba", "role_isolation_forest", "accessgraph")


@dataclass
class Profile:
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, vectors):
        q25, center, q75 = np.quantile(vectors, [.25, .50, .75], axis=0)
        return cls(center, np.maximum(.25, (q75 - q25) / 1.349))

    def apply(self, vectors):
        return (vectors - self.center) / self.scale


def role_normalize(x, rows, idx=None, separate=True, state=None):
    roles = np.asarray([row["role"] for row in rows])
    kinds = np.asarray([row["kind"] for row in rows])
    groups = np.asarray([f"{r}/{k}" for r, k in zip(roles, kinds)]) if separate else roles
    if state is None:
        population = Profile.fit(x[idx])
        state = {"profile_default_center": population.center, "profile_default_scale": population.scale}
        for label, selector in (("role", roles), ("group", groups)):
            if label == "group" and not separate:
                continue
            for name in np.unique(selector):
                subset = idx[selector[idx] == name]
                if len(subset) >= 10:
                    profile = Profile.fit(x[subset])
                    state[f"profile_{label}_{name}_center"] = profile.center
                    state[f"profile_{label}_{name}_scale"] = profile.scale
    population = Profile(state["profile_default_center"], state["profile_default_scale"])
    output = population.apply(x)
    for label, selector in (("role", roles), ("group", groups)):
        for name in np.unique(selector):
            prefix = f"profile_{label}_{name}"
            if f"{prefix}_center" in state:
                mask = selector == name
                output[mask] = Profile(state[f"{prefix}_center"], state[f"{prefix}_scale"]).apply(x[mask])
    return output, state


class SequenceLSTM:
    """One-layer LSTM predicting the next 4-hour activity bin."""

    def __init__(self, width=14, epochs=18, learning_rate=.012, seed=1):
        self.width, self.epochs, self.learning_rate = width, epochs, learning_rate
        self.rng = np.random.default_rng(seed)

    def _forward(self, x, capture=False):
        n, ticks, _ = x.shape
        w = self.width
        params = self.params
        hidden, cell = np.zeros((n, w)), np.zeros((n, w))
        output, tape = [], []
        for tick in range(ticks):
            past_hidden, past_cell = hidden, cell
            gates = x[:, tick] @ params["input"] + hidden @ params["hidden"] + params["bias"]
            ingate, forget, outgate, candidate = np.split(gates, 4, axis=1)
            ingate, forget, outgate, candidate = expit(ingate), expit(forget), expit(outgate), np.tanh(candidate)
            cell = forget * cell + ingate * candidate
            cell_output = np.tanh(cell)
            hidden = outgate * cell_output
            output.append(hidden @ params["output"] + params["offset"])
            if capture:
                tape.append((past_hidden, past_cell, ingate, forget, outgate, candidate, hidden, cell_output))
        return np.stack(output, axis=1), tape

    def _update(self, batch, expected, moments, step):
        prediction, tape = self._forward(batch, capture=True)
        dp = (prediction - expected) * (2.0 / expected.size)
        grad = {key: np.zeros_like(value) for key, value in self.params.items()}
        h_next = np.zeros((len(batch), self.width))
        c_next = np.zeros_like(h_next)
        for tick in reversed(range(batch.shape[1])):
            previous_h, previous_c, ig, fg, og, candidate, hidden, cell_output = tape[tick]
            grad["output"] += hidden.T @ dp[:, tick]
            grad["offset"] += dp[:, tick].sum(axis=0)
            d_hidden = h_next + dp[:, tick] @ self.params["output"].T
            d_cell = c_next + d_hidden * og * (1 - cell_output**2)
            dg = np.concatenate((
                d_cell * candidate * ig * (1 - ig),
                d_cell * previous_c * fg * (1 - fg),
                d_hidden * cell_output * og * (1 - og),
                d_cell * ig * (1 - candidate**2),
            ), axis=1)
            grad["input"] += batch[:, tick].T @ dg
            grad["hidden"] += previous_h.T @ dg
            grad["bias"] += dg.sum(axis=0)
            h_next = dg @ self.params["hidden"].T
            c_next = d_cell * fg
        for key, update in grad.items():
            update = np.clip(update, -5, 5)
            first, second = moments[key]
            first *= .9
            first += .1 * update
            second *= .999
            second += .001 * update**2
            self.params[key] -= self.learning_rate * (first / (1 - .9**step)) / (
                np.sqrt(second / (1 - .999**step)) + 1e-8)

    def fit(self, x):
        self.mean = x.mean(axis=(0, 1))
        self.scale = np.maximum(.25, x.std(axis=(0, 1)))
        x = (x - self.mean) / self.scale
        f, w = x.shape[2], self.width
        self.params = {
            "input": self.rng.normal(0, .18, (f, 4 * w)),
            "hidden": self.rng.normal(0, .13, (w, 4 * w)),
            "bias": np.r_[np.zeros(w), np.ones(w), np.zeros(2 * w)],
            "output": self.rng.normal(0, .08, (w, f)),
            "offset": np.zeros(f),
        }
        moments = {key: (np.zeros_like(value), np.zeros_like(value)) for key, value in self.params.items()}
        previous = np.concatenate((np.zeros_like(x[:, :1]), x[:, :-1]), axis=1)
        step = 0
        for _ in range(self.epochs):
            shuffled = self.rng.permutation(len(x))
            for offset in range(0, len(x), 64):
                idx = shuffled[offset:offset + 64]
                step += 1
                self._update(previous[idx], x[idx], moments, step)
        return self

    def score(self, x):
        x = (x - self.mean) / self.scale
        previous = np.concatenate((np.zeros_like(x[:, :1]), x[:, :-1]), axis=1)
        predicted, _ = self._forward(previous)
        return np.mean((predicted - x)**2, axis=(1, 2))


def _neural_fit(x, idx, seed, layers):
    model = MLPRegressor(hidden_layer_sizes=layers, random_state=seed, alpha=.025,
                         max_iter=85, learning_rate_init=.005, tol=.002, n_iter_no_change=8)
    model.fit(np.clip(x[idx], -10, 10), np.clip(x[idx], -10, 10))
    predicted = model.predict(np.clip(x, -10, 10))
    raw = np.mean((predicted - x)**2, axis=1)
    state = {f"weight_{i}": weight for i, weight in enumerate(model.coefs_)}
    state.update({f"bias_{i}": weight for i, weight in enumerate(model.intercepts_)})
    return raw, state


def score_model(model, data, idx, seed, calibration=None):
    """Fit only the supplied clean training indices and score account-days."""
    table = data.tabular
    state = {}
    if len(idx) < 20:
        raise ValueError(f"{model} requires at least 20 eligible training account-days")
    with threadpool_limits(limits=1):
        if model == "ueba":
            frame = Profile.fit(table[idx]).apply(table)
            used = [BASE_NAMES.index(k) for k in ("rows", "offhours", "foreign_region", "refund_cents")]
            used += [len(BASE_NAMES) + ACTION_NAMES.index("action_permission_change")]
            raw = np.max(np.maximum(0, frame[:, used]), axis=1)
        elif model in {"isolation_forest", "role_isolation_forest"}:
            if model == "role_isolation_forest":
                table, _ = role_normalize(table, data.rows, idx)
            detector = IsolationForest(n_estimators=85, max_samples=min(400, len(idx)),
                                       random_state=seed, n_jobs=1).fit(table[idx])
            raw = -detector.score_samples(table)
        elif model == "autoencoder":
            scaler = StandardScaler().fit(table[idx])
            raw, state = _neural_fit(scaler.transform(table), idx, seed, (24, 9, 24))
            state.update({"mean": scaler.mean_, "scale": scaler.scale_})
        elif model == "lstm":
            detector = SequenceLSTM(seed=seed).fit(data.sequence[idx])
            raw = detector.score(data.sequence)
            state = {**detector.params, "mean": detector.mean, "scale": detector.scale}
        elif model in {"accessgraph", "accessgraph_pooled", "accessgraph_no_edges"}:
            pooled = model == "accessgraph_pooled"
            vertex = table if model == "accessgraph_no_edges" else np.hstack((table, data.graph))
            neighbors, profiles = role_normalize(vertex, data.rows, idx, separate=not pooled)
            raw, state = _neural_fit(neighbors, idx, seed, (30, 12, 24))
            state.update(profiles)
        else:
            raise ValueError(f"Unknown detector {model}")
    if not np.isfinite(raw).all():
        raise ValueError(f"Nonfinite scores produced by {model}")
    reference = raw[idx if calibration is None or len(calibration) < 10 else calibration, None]
    profile = Profile.fit(reference)
    # Preserve rankings; calibration lets diagnostics use a defined reference scale.
    score = (raw - profile.center[0]) / profile.scale[0]
    state.update({"score_center": profile.center, "score_scale": profile.scale})
    return score, state


def replay_accessgraph(data, path):
    """Replay the native AccessGraph reference weights on compatible features."""
    with np.load(path, allow_pickle=False) as archive:
        state = {key: archive[key] for key in archive.files}
    vertex = np.hstack((data.tabular, data.graph))
    normalized, _ = role_normalize(vertex, data.rows, state=state)
    x = np.clip(normalized, -10, 10)
    layers = sum(key.startswith("weight_") for key in state)
    for i in range(layers):
        x = x @ state[f"weight_{i}"] + state[f"bias_{i}"]
        if i < layers - 1:
            x = np.maximum(x, 0)
    raw = np.mean((x - normalized)**2, axis=1)
    return (raw - state["score_center"][0]) / state["score_scale"][0]


def score_llm(client, data, indices):
    """Score anonymized synthetic account-day feature summaries."""
    result = np.full(len(data.rows), np.nan, dtype=float)
    tokens = 0
    keys = BASE_NAMES + ACTION_NAMES
    for idx in indices:
        row = data.rows[idx]
        values = np.rint(np.expm1(data.tabular[idx, :len(keys)])).astype(int).tolist()
        prompt = {"kind": row["kind"], "role": row["role"], "counts": dict(zip(keys, values))}
        text, used = client.complete(
            "You review synthetic CRM audit summaries. Return one JSON object with an integer risk "
            "score from 0 to 100 under the key score. Higher means more unusual account behavior.",
            json.dumps(prompt, separators=(",", ":")), max_tokens=40,
        )
        tokens += used
        # A valid score is required for every selected account-day to preserve a fair queue.
        try:
            value = json.loads(text)["score"]
        except (json.JSONDecodeError, TypeError, KeyError) as exc:
            raise ValueError("LLM detector did not return a JSON score") from exc
        if type(value) is not int or not 0 <= value <= 100:
            raise ValueError("LLM score must be an integer in [0, 100]")
        result[idx] = value
    return result, {"tokens": tokens, "calls": len(indices)}
