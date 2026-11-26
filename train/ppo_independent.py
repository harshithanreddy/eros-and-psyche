"""Independent PPO, shared team reward, two heterogeneous agents (Psyche, Eros).

Single-file, CleanRL-style. Each agent has its own actor-critic MLP because
their observation and action spaces differ (so SuperSuit's parameter-sharing
wrappers don't apply). Runs fine on CPU: the nets are tiny and the env is the
bottleneck, so you do NOT need the GPU on the RTX 4050 for this project.

  python -m train.ppo_independent --level dark_palace_clean --seed 0 --steps 600000
  python -m train.ppo_independent --level dark_palace_clean --curriculum   # easier start

Outputs (results/<level>/seed<k>/): curve.csv, psyche.pt, eros.pt, summary.json
"""
import argparse, csv, json, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from envs.registry import make_env, guide_action


def mlp(i, o, h=128, std=np.sqrt(2)):
    l1, l2, l3 = nn.Linear(i, h), nn.Linear(h, h), nn.Linear(h, o)
    for l in (l1, l2):
        nn.init.orthogonal_(l.weight, std); nn.init.zeros_(l.bias)
    nn.init.orthogonal_(l3.weight, 0.01 if o > 1 else 1.0); nn.init.zeros_(l3.bias)
    return nn.Sequential(l1, nn.Tanh(), l2, nn.Tanh(), l3)


class Agent(nn.Module):
    def __init__(self, obs_dim, n_act, critic_dim=None):
        super().__init__()
        self.actor, self.critic = mlp(obs_dim, n_act), mlp(critic_dim or obs_dim, 1)

    def act(self, x, a=None, cx=None):
        """x = own observation (actor). cx = critic input (own obs, or joint obs for MAPPO)."""
        d = Categorical(logits=self.actor(x))
        a = d.sample() if a is None else a
        return a, d.log_prob(a), d.entropy(), self.critic(x if cx is None else cx).squeeze(-1)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--level", default="dark_palace_clean")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=600_000, help="env steps per agent")
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--rollout", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.02)
    p.add_argument("--shaping", type=float, default=1.0, help="potential shaping weight (0 = sparse)")
    p.add_argument("--curriculum-frac", type=float, default=0.4,
                   help="ramp pit density 0 -> full over this fraction of training (0 = no curriculum)")
    p.add_argument("--central-critic", action="store_true",
                   help="MAPPO-style: each critic sees both agents' observations (actors stay decentralized)")
    p.add_argument("--warmstart-frac", type=float, default=0.0,
                   help="first fraction of training: scripted Eros guides Psyche; Eros net learns by imitation. "
                        "Then both train with PPO. 0 = fully independent PPO.")
    p.add_argument("--psyche-alone", action="store_true",
                   help="solo-solvability baseline: Eros is inert, goal = Psyche reaches an exit")
    p.add_argument("--explore-starts", type=float, default=0.0,
                   help="Level 2 only: fraction of episodes that begin after a short random walk, so agents learn to "
                        "act from off-path states (makes the softlock recovery test fair)")
    p.add_argument("--box-disabled", action="store_true",
                   help="Level 3 counterfactual: the box is inert, so the pair is trained as if it did not exist")
    p.add_argument("--out", default="results")
    return p.parse_args()


def main():
    a = parse()
    if a.psyche_alone:
        a.warmstart_frac = 0.0
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(1)
    envs = [make_env(a.level, shaping=a.shaping, gamma=a.gamma, psyche_alone=a.psyche_alone) for _ in range(a.n_envs)]
    names = ["psyche", "eros"]
    if a.box_disabled:
        if not hasattr(envs[0], "box_enabled"):
            raise SystemExit("--box-disabled only applies to the box levels")
        for e in envs:
            e.box_enabled = False
    if a.explore_starts > 0 and not hasattr(envs[0], "random_walk_reset"):
        raise SystemExit("--explore-starts is only implemented for the plate levels")
    rng_np = np.random.default_rng(a.seed + 12345)

    def reset_env(e):
        if a.explore_starts > 0 and rng_np.random() < a.explore_starts:
            for _try in range(20):
                o = e.random_walk_reset(rng_np)
                if o is not None:
                    return o
        return e.reset()[0]
    obs = {n: np.zeros((a.n_envs, envs[0].observation_space(n).shape[0]), np.float32) for n in names}
    for i, e in enumerate(envs):
        o, _ = e.reset(seed=a.seed * 1000 + i)
        for n in names: obs[n][i] = o[n]
    cdim = sum(envs[0].observation_space(n).shape[0] for n in names) if a.central_critic else None
    agents = {n: Agent(envs[0].observation_space(n).shape[0], envs[0].action_space(n).n, cdim) for n in names}
    opts = {n: torch.optim.Adam(agents[n].parameters(), lr=a.lr, eps=1e-5) for n in names}

    T, N = a.rollout, a.n_envs
    n_updates = a.steps // (T * N)
    outdir = os.path.join(a.out, a.level + ("__alone" if a.psyche_alone else "") + ("__nobox" if a.box_disabled else ""), f"seed{a.seed}")
    os.makedirs(outdir, exist_ok=True)
    f = open(os.path.join(outdir, "curve.csv"), "w", newline="")
    w = csv.writer(f); w.writerow(["env_steps", "success_rate", "pit_rate", "timeout_rate", "mean_len", "first_success", "pit_prob", "box_rate"])
    recent = []          # (outcome, length) of finished episodes
    first_success = None
    gstep, t0 = 0, time.time()

    for upd in range(n_updates):
        warm = upd < a.warmstart_frac * n_updates
        ramp = 1.0 if a.curriculum_frac <= 0 else min(1.0, upd / (a.curriculum_frac * n_updates))
        for e in envs:
            e.pit_prob = e.spec_.pit_prob * ramp
        for n in names:
            for g in opts[n].param_groups:
                g["lr"] = a.lr * (1 - upd / n_updates)
        buf = {n: {k: [] for k in ("obs", "cobs", "act", "logp", "val", "rew", "done")} for n in names}
        for _step in range(T):
            acts = {}
            joint = np.concatenate([obs[n] for n in names], axis=1)
            if warm:
                sa = torch.tensor([guide_action(e) for e in envs], dtype=torch.long)
            for n in names:
                with torch.no_grad():
                    # .clone()/torch.tensor copy: obs[] is overwritten in place below, so stored
                    # observations must NOT share memory with it (this was a bug in v1).
                    x = torch.tensor(obs[n])
                    cx = torch.tensor(joint) if a.central_critic else x
                    if warm and n == "eros":
                        act = sa
                        _, logp, _, val = agents[n].act(x, a=act, cx=cx)
                    else:
                        act, logp, _, val = agents[n].act(x, cx=cx)
                b = buf[n]; b["obs"].append(x); b["cobs"].append(cx); b["act"].append(act); b["logp"].append(logp); b["val"].append(val)
                acts[n] = act.numpy()
            rew = {n: np.zeros(N, np.float32) for n in names}; done = np.zeros(N, np.float32)
            for i, e in enumerate(envs):
                ob, r, term, trunc, info = e.step({n: int(acts[n][i]) for n in names})
                for n in names: rew[n][i] = r[n]   # per-agent reward (Level 2 shapes only Psyche)
                if term["psyche"] or trunc["psyche"]:
                    done[i] = 1.0
                    recent.append((info["psyche"]["outcome"], info["psyche"]["t"]))
                    if info["psyche"]["outcome"] == "success" and first_success is None:
                        first_success = gstep + N * 1
                    o = reset_env(e)
                else:
                    o = ob
                for n in names: obs[n][i] = o[n]
            for n in names:
                buf[n]["rew"].append(torch.as_tensor(rew[n])); buf[n]["done"].append(torch.as_tensor(done))
            gstep += N

        for n in names:   # GAE + PPO update, each agent independently
            b = {k: torch.stack(v) for k, v in buf[n].items()}
            with torch.no_grad():
                jn = np.concatenate([obs[m] for m in names], axis=1)
                nv = agents[n].critic(torch.tensor(jn if a.central_critic else obs[n])).squeeze(-1)
            adv = torch.zeros_like(b["rew"]); last = 0
            for t in reversed(range(T)):
                nxt = nv if t == T - 1 else b["val"][t + 1]
                nonterm = 1.0 - b["done"][t]
                delta = b["rew"][t] + a.gamma * nxt * nonterm - b["val"][t]
                last = delta + a.gamma * a.lam * nonterm * last
                adv[t] = last
            ret = adv + b["val"]
            fl = {k: v.reshape(T * N, *v.shape[2:]) for k, v in b.items()}
            adv, ret = adv.reshape(-1), ret.reshape(-1)
            idx = np.arange(T * N); mb = T * N // a.minibatches
            for _epoch in range(a.epochs):
                np.random.shuffle(idx)
                for s in range(0, T * N, mb):
                    j = idx[s:s + mb]
                    _a, lp, ent, v = agents[n].act(fl["obs"][j], fl["act"][j], cx=fl["cobs"][j])
                    ratio = (lp - fl["logp"][j]).exp()
                    ad = adv[j]; ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                    pl = torch.max(-ad * ratio, -ad * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                    vl = 0.5 * ((v - ret[j]) ** 2).mean()
                    loss = pl + 0.5 * vl - a.ent * ent.mean()
                    if warm and n == "eros":   # behaviour cloning of the scripted guide
                        bc = nn.functional.cross_entropy(agents[n].actor(fl["obs"][j]), fl["act"][j])
                        loss = bc + 0.5 * vl
                    opts[n].zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(agents[n].parameters(), 0.5); opts[n].step()

        if (upd + 1) % 5 == 0 or upd == n_updates - 1:
            last_eps = recent[-200:]
            if last_eps:
                sr = np.mean([o == "success" for o, _ in last_eps])
                pr = np.mean([o == "pit" for o, _ in last_eps])
                tr = np.mean([o == "timeout" for o, _ in last_eps])
                ml = np.mean([l for _, l in last_eps])
                w.writerow([gstep, sr, pr, tr, ml, first_success or "", round(envs[0].pit_prob, 3), round(float(np.mean([o == "box" for o, _ in last_eps])), 3)]); f.flush()
                if (upd + 1) % 25 == 0:
                    print(f"[{a.level} s{a.seed}] steps={gstep:>8} succ={sr:.2f} pit={pr:.2f} "
                          f"timeout={tr:.2f} len={ml:.1f} pit_p={envs[0].pit_prob:.2f} warm={int(warm)} ({time.time() - t0:.0f}s)", flush=True)

    for n in names: torch.save(agents[n].state_dict(), os.path.join(outdir, f"{n}.pt"))
    last_eps = recent[-500:]
    summary = {"level": a.level, "seed": a.seed, "env_steps": gstep, "first_success_step": first_success,
               "final_success_rate": float(np.mean([o == "success" for o, _ in last_eps])) if last_eps else 0.0,
               "args": vars(a)}
    json.dump(summary, open(os.path.join(outdir, "summary.json"), "w"), indent=2)
    print("done", summary["final_success_rate"])


if __name__ == "__main__":
    main()
