"""
Stage 7c: user-level DP fine-tuning of GPT-Neo 125M with LoRA, on the real Enron users plus synthetic canary users,
then the same scoring as Stage 2 (real users) and canary scoring.

Why (7b result): with all 125M weights trained, the DP noise norm sigma*C*sqrt(d) was ~1,000x the summed clipped user
gradients and nothing was learned. LoRA (default rank 8 on q_proj, v_proj: d ~ 0.3M) cuts sqrt(d) ~20x; the canaries
add users (signal) and give worst-case-like users to audit the bound with.

User-level DP-Adam on the LoRA parameters only (the base model is frozen and public):
  every step t = 1..T:
    each member user (real or canary) is sampled independently with probability q (Poisson sampling over users);
    for each sampled user u: draw `docs_per_user` of u's train docs, g_u = grad of u's mean token NLL on them,
        clip the WHOLE user gradient: g_u <- g_u * min(1, C / ||g_u||)   (non-finite g_u -> contributes 0);
    g = (sum_u g_u + N(0, sigma^2 C^2 I)) / (q * n_members)          (fixed denominator)
    Adam step on g, linear learning-rate decay to 0 over T.
  Per-user gradients are computed exactly for many users in ONE backward pass: each LoRA layer z = s * (x A^T) B^T
  records, in a backward hook, the per-sequence gradients of A and B from its input x, h = x A^T and dL/dz, and sums
  them per user. (No cross-sequence interaction in GPT-Neo: no batch norm, right padding, causal attention.)
  --check-grads (on in smoke runs) compares them with one ordinary backward pass per user before training.
  Adding or removing one user changes sum_u g_u by at most C, so the Poisson-subsampled Gaussian mechanism analysis
  applies with users as the unit (add/remove adjacency); sigma from Opacus' RDP accountant, as in 7b.

Settings (--eps): numbers = target eps; "inf" = clipping only (sigma = 0); "nodp" = no clipping and no noise (the
non-DP LoRA baseline: the same sampling, batches, optimizer and steps, so every setting differs only in clip/noise).
No model selection: the model after step T is scored. Validation losses at steps 0, T/2, T are for reporting only.
Real members = Stage 2's main-run members for the same seed. Canary members = canaries.canary_coins(seed).

Outputs per model in <ckpt>/<label>_s<seed>/: scores.csv.gz (real + canary held-out docs), history.json,
lora_final.pt (the trained LoRA weights, ~1 MB), DONE. Resume: last.pt every --ckpt-every steps and before the
deadline (exit 75); the sampling and noise RNGs are keyed by (seed, label, step), so a resumed run is identical.

    python train_lora.py --seeds "0 1 2" --eps "1 2 4 8 inf nodp" --out OUT --ckpt CKPT [--smoke] [--tiny]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import zlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "Stage1"), ROOT]
from common.enron_data import load_splits, members                                   # noqa: E402
import lm                                                                              # noqa: E402
from train_score import (EXIT_RESUME, atomic_torch_save, deadline_left, load_model,   # noqa: E402
                         log, set_seed)
from train_dp import calibrate                                                         # noqa: E402
import canaries as CAN                                                                 # noqa: E402


# ------------------------------------------------------------------ LoRA with per-user gradients
class LoRALinear(nn.Module):
    """y = base(x) + s * (x A^T) B^T, base frozen; A: (r, in) Kaiming-uniform, B: (out, r) zeros, s = alpha / r.
    With .owner set (LongTensor: user index of each sequence) and .n_owner users, the backward pass fills
    .gA (n_owner, r, in) and .gB (n_owner, out, r) with the per-user gradients (fp32, still multiplied by the loss
    scale)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r, self.s = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.owner, self.n_owner, self.gA, self.gB = None, 0, None, None

    def forward(self, x):
        h = F.linear(x, self.A)
        z = F.linear(h, self.B) * self.s
        if self.owner is not None and z.requires_grad:
            xs, hs = x.detach(), h.detach()
            z.register_hook(lambda gz: self._per_user(xs, hs, gz))
        return self.base(x) + z

    @torch.no_grad()
    def _per_user(self, x, h, gz):
        x, h, gz = x.float(), h.float(), gz.float()
        gB = torch.einsum("bto,btr->bor", gz, h) * self.s                    # dL/dB per sequence
        gh = torch.matmul(gz, self.B.float()) * self.s                      # dL/dh
        gA = torch.einsum("btr,bti->bri", gh, x)                             # dL/dA per sequence
        self.gA = torch.zeros((self.n_owner,) + gA.shape[1:], device=gA.device).index_add_(0, self.owner, gA)
        self.gB = torch.zeros((self.n_owner,) + gB.shape[1:], device=gB.device).index_add_(0, self.owner, gB)


def add_lora(model, targets, r, alpha):
    for p in model.parameters():
        p.requires_grad_(False)
    layers = []
    for name, mod in list(model.named_modules()):
        for child, sub in list(mod.named_children()):
            if child in targets and isinstance(sub, nn.Linear):
                lo = LoRALinear(sub, r, alpha)
                setattr(mod, child, lo)
                layers.append((f"{name}.{child}", lo))
    if not layers:
        raise RuntimeError(f"no nn.Linear named {targets} in the model")
    return layers


def lora_state(layers):
    return {n: {"A": lo.A.detach().cpu(), "B": lo.B.detach().cpu()} for n, lo in layers}


def load_lora_state(layers, st):
    for n, lo in layers:
        lo.A.data.copy_(st[n]["A"])
        lo.B.data.copy_(st[n]["B"])


def per_user_grads(model, layers, ids, mask, owner, n_owner, scale, amp):
    """One forward/backward over a batch of sequences from n_owner users. The loss is sum_u (mean token NLL of u),
    so the per-user sums of per-sequence gradients are the gradients of each user's own loss.
    Returns ([(gA, gB) per layer] with the loss scale removed, per-user L2 norms over all LoRA parameters)."""
    dev = ids.device
    for _, lo in layers:
        lo.owner, lo.n_owner = owner, n_owner
    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
        s, n = lm.token_logprobs(model, ids, mask)
    ntok = torch.zeros(n_owner, device=dev).index_add_(0, owner, n.float())
    loss = -(s.float() / ntok[owner]).sum()
    (loss * scale).backward()
    out, sq = [], torch.zeros(n_owner, device=dev, dtype=torch.float64)
    for _, lo in layers:
        gA, gB = lo.gA / scale, lo.gB / scale
        sq += gA.double().pow(2).sum((1, 2)) + gB.double().pow(2).sum((1, 2))
        out.append((gA, gB))
        lo.owner, lo.gA, lo.gB = None, None, None
        lo.A.grad, lo.B.grad = None, None          # the summed autograd gradients are not used
    return out, sq.sqrt()


def check_grads(model, layers, user_seqs, users, device, amp):
    """Per-user gradients from the hooks vs one ordinary backward pass per user (fp32, random B so that A gets a
    gradient). Raises if the max relative error exceeds 1e-3. The model is restored afterwards."""
    saved = [lo.B.detach().clone() for _, lo in layers]
    g = torch.Generator(device="cpu").manual_seed(0)
    for _, lo in layers:
        lo.B.data.copy_(torch.randn(lo.B.shape, generator=g) * 0.02)
    seqs, owner = [], []
    for i, u in enumerate(users):
        seqs += user_seqs[u][:3]
        owner += [i] * len(user_seqs[u][:3])
    _, ids, mask = next(lm.batches(seqs, len(seqs), list(range(len(seqs)))))
    ids, mask = ids.to(device), mask.to(device)
    own = torch.tensor(owner, device=device)
    got, _ = per_user_grads(model, layers, ids, mask, own, len(users), 1.0, amp=False)
    worst = 0.0
    for i in range(len(users)):
        sel = own == i
        model.zero_grad(set_to_none=True)
        lm.lm_loss(model, ids[sel], mask[sel]).backward()
        for (gA, gB), (_, lo) in zip(got, layers):
            for mine, ref in ((gA[i], lo.A.grad), (gB[i], lo.B.grad)):
                worst = max(worst, float((mine - ref).norm() / (ref.norm() + 1e-12)))
    model.zero_grad(set_to_none=True)
    for (_, lo), b in zip(layers, saved):
        lo.B.data.copy_(b)
    log(f"check-grads: per-user hook gradients vs per-user backward, {len(users)} users, max relative error "
        f"{worst:.2e}")
    if worst > 1e-3:
        raise RuntimeError(f"per-user gradient check failed (max relative error {worst:.2e})")


def pack(work, budget):
    """work: list of (user index, [seq, ...]) in a fixed order. Greedy batches of whole users, the padded size
    (n_seqs * longest seq) kept <= budget unless a single user is larger."""
    out, cur, n, L = [], [], 0, 0
    for ui, seqs in work:
        n2, L2 = n + len(seqs), max(L, max(map(len, seqs)))
        if cur and n2 * L2 > budget:
            out.append(cur)
            cur, n2, L2 = [], len(seqs), max(map(len, seqs))
        cur.append((ui, seqs))
        n, L = n2, L2
    if cur:
        out.append(cur)
    return out


# ------------------------------------------------------------------ settings
def parse_settings(spec):
    out = []
    for x in spec.split():
        x = x.lower()
        if x == "nodp":
            out.append({"label": "lora_nodp", "eps": math.inf, "clip": False})
        elif x == "inf":
            out.append({"label": "lora_clip", "eps": math.inf, "clip": True})
        else:
            e = float(x)
            if not e > 0:
                raise SystemExit(f"--eps: positive numbers, inf or nodp (got {x!r})")
            out.append({"label": f"lora_dp{e:g}", "eps": e, "clip": True})
    if not out:
        raise SystemExit("--eps is empty")
    return out


# ------------------------------------------------------------------ one model
def run_model(a, seed, st, docs, users, can_docs, tok, device, ref_cache):
    label, eps = st["label"], st["eps"]
    tag = f"{label}_s{seed}"
    cdir = os.path.join(a.ckpt, tag)
    os.makedirs(cdir, exist_ok=True)
    done = os.path.join(cdir, "DONE")
    if os.path.exists(done):
        log(f"{tag}: already done, reusing its score table")
        return pd.read_csv(os.path.join(cdir, "scores.csv.gz"), keep_default_na=False, na_values=[""])

    # ---- users: real members (Stage 2 main run of this seed) + canary members (their own coins) ----
    n_can = len({d["user"] for d in can_docs})
    coins = CAN.canary_coins(n_can, seed)
    can_b = {f"canary_{c:04d}": int(coins[c]) for c in range(n_can)}
    real_mem = members(users, seed, "main")
    real_all = set(users)
    if a.smoke:   # a few users per class: exercises every code path in minutes
        r0 = np.random.default_rng(seed)
        keep = set(r0.choice(sorted(real_mem), a.smoke_users, replace=False)) | \
            set(r0.choice(sorted(real_all - real_mem), a.smoke_users, replace=False))
        real_mem, real_all = real_mem & keep, keep
        docs = [d for d in docs if d["user"] in keep]
    can_mem = {u for u, b in can_b.items() if b == 1}
    mem_list = sorted(real_mem) + sorted(can_mem)      # fixed order: the per-step sampling draws over it
    n_mem = len(mem_list)
    T, q, C = a.steps, a.q, a.clip
    sigma, eps_ach = calibrate(eps, a.delta, q, T)

    enc = lambda ds: lm.encode(tok, [d["text"] for d in ds], a.max_len)
    by_user = {u: [] for u in mem_list}
    for d in docs + can_docs:
        if d["role"] == "train" and d["user"] in by_user:
            by_user[d["user"]].append(d)
    user_seqs = {u: enc(sorted(ds, key=lambda d: d["doc_id"])) for u, ds in by_user.items()}
    val_in = enc([d for d in docs if d["role"] == "val" and d["user"] in real_mem])
    val_out = enc([d for d in docs if d["role"] == "val" and d["user"] not in real_mem])
    can_held = [d for d in can_docs if d["role"] == "heldout"]
    can_in = enc([d for d in can_held if d["user"] in can_mem])
    can_out = enc([d for d in can_held if d["user"] not in can_mem])
    held = [d for d in docs if d["role"] == "heldout"] + can_held

    set_seed(1000 * seed + 17)
    model = load_model(a.model, device, a.tiny, tok)
    torch.manual_seed(1000 * seed + 23)              # LoRA init: same for every setting of a seed
    layers = add_lora(model, a.lora_targets.split(","), a.lora_r, a.lora_alpha)
    params = [p for _, lo in layers for p in (lo.A, lo.B)]
    d = sum(p.numel() for p in params)
    log(f"{tag}: {len(real_mem)} real + {len(can_mem)} canary members ({n_mem} users, "
        f"{sum(map(len, user_seqs.values()))} train docs); LoRA r={a.lora_r} alpha={a.lora_alpha} on "
        f"{a.lora_targets}: {len(layers)} layers, d={d:,} trainable; q={q}, T={T}, "
        + (f"C={C}" if st["clip"] else "no clipping") + f", sigma={sigma:.4f}, eps target {eps:g} achieved "
        f"{eps_ach:.4f} (delta={a.delta:g}, RDP, user-level add/remove); noise/signal norm sigma*sqrt(d)/(q*n) = "
        f"{sigma * math.sqrt(d) / (q * n_mem):.2f}; val {len(val_in)} in / {len(val_out)} out")

    amp = device.type == "cuda" and not a.fp32
    if a.check_grads:
        chk = sorted(real_mem)[:2] + sorted(can_mem)[:2]
        check_grads(model, layers, user_seqs, chk, device, amp)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1.0 - s / T))
    scale = 1024.0 if amp else 1.0        # static loss scale: fp16 activations' grads, unscaled before the norm
    key = zlib.crc32(label.encode())
    hist, start = [], 0
    stats = {"users_sampled": [], "canaries_sampled": [], "nonfinite_users": 0, "clipped_frac": [],
             "norm_median_real": [], "norm_median_canary": [], "batches": [], "s_per_step": []}

    last = os.path.join(cdir, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        load_lora_state(layers, ck["lora"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        hist, stats, start = ck["hist"], ck["stats"], ck["step"]
        log(f"{tag}: resumed at step {start}/{T}")

    def save_last(step):
        atomic_torch_save({"lora": lora_state(layers), "opt": opt.state_dict(), "sched": sched.state_dict(),
                           "hist": hist, "stats": stats, "step": step}, last)

    def evaluate(step):
        model.eval()
        r = {"step": step}
        for k, v in (("val_in", val_in), ("val_out", val_out), ("canary_in", can_in), ("canary_out", can_out)):
            r[k] = lm.mean_nll(model, v, device, amp=amp)
        model.train()
        hist.append(r)
        log(f"{tag}: step {step}/{T} val in {r['val_in']:.4f} out {r['val_out']:.4f} | canary held-out NLL "
            f"in {r['canary_in']:.4f} out {r['canary_out']:.4f} (reporting only)")

    if not any(h["step"] == 0 for h in hist):
        evaluate(0)
    evals = {T // 2, T}
    acc = [torch.zeros_like(p) for p in params]
    is_can = np.array([u.startswith("canary_") for u in mem_list])
    model.train()
    t0, t_steps, n_timed, tok_timed = time.time(), 0.0, 0, 0
    for step in range(start, T):
        avg = t_steps / max(n_timed, 1)
        if deadline_left() < max(300.0, 3 * avg + 60):
            save_last(step)
            log(f"{tag}: {deadline_left():.0f}s left; checkpoint at step {step}, stopping to resume later")
            sys.exit(EXIT_RESUME)
        ts = time.time()
        rng = np.random.default_rng([seed, key, step])
        sampled = np.flatnonzero(rng.random(n_mem) < q)
        work = []
        for i in sampled:
            seqs = user_seqs[mem_list[i]]
            idx = sorted(rng.choice(len(seqs), min(a.docs_per_user, len(seqs)), replace=False).tolist())
            work.append((int(i), [seqs[j] for j in idx]))
        work.sort(key=lambda w: (max(map(len, w[1])), w[0]))    # similar lengths together: less padding
        for x in acc:
            x.zero_()
        norms, clipped, nb = [], [], 0
        for batch in pack(work, a.tokens_per_batch):
            seqs = [s for _, ss in batch for s in ss]
            owner = torch.tensor([k for k, (_, ss) in enumerate(batch) for _ in ss], device=device)
            _, ids, mask = next(lm.batches(seqs, len(seqs), list(range(len(seqs)))))
            tok_timed += ids.numel()
            g, nrm = per_user_grads(model, layers, ids.to(device), mask.to(device), owner, len(batch), scale, amp)
            nrm = nrm.cpu().numpy()
            ok = np.isfinite(nrm)
            stats["nonfinite_users"] += int((~ok).sum())       # non-finite users contribute 0: sensitivity <= C
            f = np.where(ok, np.minimum(1.0, C / (nrm + 1e-6)) if st["clip"] else 1.0, 0.0)
            fw = torch.tensor(f, device=device, dtype=torch.float32)
            for (gA, gB), (xA, xB) in zip(g, zip(acc[0::2], acc[1::2])):
                xA.add_(torch.einsum("u,uri->ri", fw, torch.nan_to_num(gA)))
                xB.add_(torch.einsum("u,uor->or", fw, torch.nan_to_num(gB)))
            norms += [(is_can[ui], v) for (ui, _), v in zip(batch, nrm) if np.isfinite(v)]
            clipped += [bool(v > C) and st["clip"] for v in nrm[ok]]    # nodp: nothing is clipped
            nb += 1
        gen = torch.Generator(device=device)
        gen.manual_seed(int(np.random.default_rng([seed, key, step, 1]).integers(2**62)))
        denom = q * n_mem
        for p, x in zip(params, acc):
            if sigma > 0:
                x.add_(torch.randn(x.shape, generator=gen, device=device, dtype=x.dtype), alpha=sigma * C)
            p.grad = x / denom
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        nr = [v for c, v in norms if not c]
        nc = [v for c, v in norms if c]
        stats["users_sampled"].append(int(len(sampled)))
        stats["canaries_sampled"].append(int(is_can[sampled].sum()))
        stats["clipped_frac"].append(float(np.mean(clipped)) if clipped else float("nan"))
        stats["norm_median_real"].append(float(np.median(nr)) if nr else float("nan"))
        stats["norm_median_canary"].append(float(np.median(nc)) if nc else float("nan"))
        stats["batches"].append(nb)
        dt = time.time() - ts
        stats["s_per_step"].append(dt)
        t_steps += dt
        n_timed += 1
        if step % 10 == 0 or step + 1 == T or os.environ.get("S7_LOG_EVERY_STEP"):
            log(f"{tag}: step {step + 1}/{T} users {len(sampled)} ({stats['canaries_sampled'][-1]} canaries) in {nb} "
                f"batches, median ||g_u|| real {stats['norm_median_real'][-1]:.3f} canary "
                f"{stats['norm_median_canary'][-1]:.3f}, clipped {stats['clipped_frac'][-1]:.2f} "
                f"({t_steps / n_timed:.2f} s/step, this step {dt:.1f} s)" + (
                    f", GPU memory {torch.cuda.memory_allocated() / 2**30:.2f} GB allocated, "
                    f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB peak, "
                    f"{torch.cuda.memory_reserved() / 2**30:.2f} GB reserved" if device.type == "cuda" else ""))
        if step + 1 in evals and not any(h["step"] == step + 1 for h in hist):
            evaluate(step + 1)
        if (step + 1) % a.ckpt_every == 0 and step + 1 < T:
            save_last(step + 1)
        if a.smoke and step + 1 - start >= a.smoke_steps:
            break

    if a.smoke and n_timed:   # extrapolate the full run from the measured time per padded token
        full = a.q * a.full_steps * a.full_tokens_per_step
        log(f"{tag}: SMOKE speed {t_steps / tok_timed * 1e6:.1f} s per 1M padded tokens -> full model about "
            f"{t_steps / tok_timed * full / 3600:.2f} h of training ({a.full_tokens_per_step * a.q / 1e3:.0f}K tokens "
            f"per step, {a.full_steps} steps), plus 3 evaluations and scoring")

    # ---- score held-out docs (real + canary) with the FINAL model and the reference ----
    log(f"{tag}: scoring {len(held)} held-out docs with the final model")
    model.eval()
    h_seqs = enc(held)
    lp_t, nt = lm.score(model, h_seqs, device)
    ids = [d["doc_id"] for d in held]
    ref = ref_cache(h_seqs, ids)
    lp_r = ref.loc[ids, "logp_ref"].to_numpy()
    assert (ref.loc[ids, "n_tokens"].to_numpy() == nt).all()
    k = {u: len(ds) for u, ds in by_user.items()}
    ktot = sum(k.values())
    can_idx = lambda u: int(u.split("_")[1])
    rows_user = [d["user"] for d in held]
    canary = [u.startswith("canary_") for u in rows_user]
    b = [can_b[u] if c else users[u][f"b_s{seed}"] for u, c in zip(rows_user, canary)]
    trained = [int(u in by_user) for u in rows_user]
    assert b == trained, "membership coin and training set disagree"
    df = pd.DataFrame({
        "run": label, "seed": seed, "doc_id": ids, "user": rows_user, "canary": [int(c) for c in canary],
        "b": b, "trained": trained,
        "half": [CAN.canary_half(can_idx(u)) if c else users[u]["half"] for u, c in zip(rows_user, canary)],
        "k_u": [len(CAN.STYLES[a.canary_style][0]) if c else users[u]["n_train"] for u, c in zip(rows_user, canary)],
        "alpha_u": [k[u] / ktot if u in k else 0.0 for u in rows_user],
        "date": [d["date"] for d in held], "n_tokens": nt,
        "logp_theta": lp_t, "logp_ref": lp_r, "s": lp_t - lp_r,
        "eps_target": eps, "eps_achieved": eps_ach, "clipped": int(st["clip"]), "delta": a.delta, "sigma": sigma,
        "q": q, "steps": T, "clip": C if st["clip"] else math.inf, "docs_per_user": a.docs_per_user, "lr": a.lr,
        "lora_r": a.lora_r, "lora_alpha": a.lora_alpha, "lora_targets": a.lora_targets, "n_trainable": d,
        "n_members": n_mem, "n_canaries": n_can, "canary_style": a.canary_style, "model": a.model if not a.tiny else "tiny-random",
        "max_len": a.max_len,
    })
    df.to_csv(os.path.join(cdir, "scores.csv.gz"), index=False)
    json.dump({"hist": hist, "stats": stats, "n_members": n_mem, "n_real_members": len(real_mem),
               "n_canary_members": len(can_mem), "n_trainable": d, "sigma": sigma, "eps_target": eps,
               "eps_achieved": eps_ach, "clipped": st["clip"], "args": vars(a)},
              open(os.path.join(cdir, "history.json"), "w"), indent=1)
    torch.save(lora_state(layers), os.path.join(cdir, "lora_final.pt"))
    if os.path.exists(last):
        os.remove(last)
    open(done, "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
    gap = df.groupby(["canary", "trained"]).s.mean()
    log(f"{tag}: done in {(time.time() - t0) / 60:.1f} min. mean s(x): real trained {gap.get((0, 1), np.nan):.3f} "
        f"untrained {gap.get((0, 0), np.nan):.3f} | canary trained {gap.get((1, 1), np.nan):.3f} "
        f"untrained {gap.get((1, 0), np.nan):.3f}")
    del model, opt, acc
    torch.cuda.empty_cache() if device.type == "cuda" else None
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--eps", default="1 2 4 8 inf nodp",
                    help='target epsilons; "inf" = clipping only (sigma = 0); "nodp" = no clipping, no noise')
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--q", type=float, default=0.5, help="per-step sampling probability of each member user")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--clip", type=float, default=0.1, help="L2 clip norm C of each user's gradient")
    ap.add_argument("--docs-per-user", type=int, default=8, help="docs drawn from a sampled user per step")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-targets", default="q_proj,v_proj", help="comma-separated nn.Linear child names")
    ap.add_argument("--canaries", type=int, default=500, help="number of synthetic canary users (0 = none)")
    ap.add_argument("--canary-style", default="template", choices=sorted(CAN.STYLES),
                    help="template: e-mail templates around the secret; secret: docs are (almost) only the secret")
    ap.add_argument("--tokens-per-batch", type=int, default=4096, help="padded tokens per forward/backward pass")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="EleutherAI/gpt-neo-125m")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--fp32", action="store_true", help="disable fp16 autocast")
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--check-grads", action="store_true", help="verify the per-user gradients before training")
    ap.add_argument("--smoke", action="store_true", help="few users and steps; prints a runtime estimate per model")
    ap.add_argument("--smoke-steps", type=int, default=6)
    ap.add_argument("--smoke-users", type=int, default=6, help="smoke: real users per class")
    ap.add_argument("--smoke-canaries", type=int, default=40)
    ap.add_argument("--tiny", action="store_true", help="random 2-layer model (local CPU test only)")
    a = ap.parse_args()
    a.full_steps = a.steps
    settings = parse_settings(a.eps)
    if not (0 < a.q <= 1) or a.steps < 1 or a.clip <= 0 or a.lora_r < 1 or a.canaries < 0:
        raise SystemExit("need 0 < q <= 1, steps >= 1, clip > 0, lora-r >= 1, canaries >= 0")
    if a.smoke:   # smoke runs never mix with real checkpoints
        a.ckpt = os.path.join(a.ckpt, "smoke")
        a.check_grads = True
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.ckpt, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
        + f", torch {torch.__version__}")
    docs, users, sdir = load_splits()
    log(f"splits from {sdir}: {len(docs)} docs, {len(users)} users (sha256 checked)")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    can_docs, secrets = CAN.make_canaries(tok, a.canaries, a.canary_style)
    log(f"{a.canaries} canary users (style {a.canary_style}), {len(CAN.STYLES[a.canary_style][0])} train + "
        f"{len(CAN.STYLES[a.canary_style][1])} held-out docs "
        f"each" + (f"; e.g. secret of canary_0000: '{secrets['canary_0000']}'" if secrets else ""))
    json.dump(secrets, open(os.path.join(a.out, "canary_secrets.json"), "w"), indent=0)

    seeds = [int(x) for x in a.seeds.split()]
    # expected padded tokens per step of the FULL run (for the smoke estimate): seed 0's members, no padding
    lens = {}
    for d in docs + can_docs:
        if d["role"] == "train":
            lens.setdefault(d["user"], []).append(min(len(d["text"]) // 4 + 1, a.max_len) + 1)
    full_mem = members(users, seeds[0], "main") | {f"canary_{c:04d}" for c, b in
                                                   enumerate(CAN.canary_coins(a.canaries, seeds[0])) if b}
    a.full_tokens_per_step = sum(min(a.docs_per_user, len(lens[u])) * float(np.mean(lens[u])) for u in full_mem)
    for st in settings:
        s_, ea = calibrate(st["eps"], a.delta, a.q, a.steps)
        log(f"calibration {st['label']}: sigma {s_:.4f}, achieved eps {ea:.4f} (delta {a.delta:g}, q {a.q}, "
            f"T {a.steps})" + ("" if st["clip"] else ", no clipping (non-DP baseline)"))
    if a.smoke:
        can_docs = [d for d in can_docs if int(d["user"].split("_")[1]) < a.smoke_canaries]

    def ref_cache(h_seqs, ids):
        p = os.path.join(a.ckpt, f"ref_scores_lora_{a.max_len}_{a.canary_style}{'_tiny' if a.tiny else ''}.csv.gz")   # canary doc ids are
        # the same in both styles, their texts are not: one reference cache per style
        if os.path.exists(p):
            r = pd.read_csv(p).set_index("doc_id")
            if set(ids) <= set(r.index):
                return r
        log(f"scoring {len(h_seqs)} held-out docs with the reference (pretrained) model")
        m = load_model(a.model, device, a.tiny, tok)
        lp, nt = lm.score(m, h_seqs, device)
        del m
        r = pd.DataFrame({"doc_id": ids, "logp_ref": lp, "n_tokens": nt}).set_index("doc_id")
        r.to_csv(p)
        return r

    frames = []
    for s in seeds:                       # seed-major: a partial run has every setting for its finished seeds
        for st in settings:
            frames.append(run_model(a, s, st, docs, users, can_docs, tok, device, ref_cache))
            pd.concat(frames).to_csv(os.path.join(a.out, "scores.csv.gz"), index=False)
            tag = f"{st['label']}_s{s}"
            shutil.copy(os.path.join(a.ckpt, tag, "history.json"), os.path.join(a.out, f"history_{tag}.json"))
    log(f"all models done: {os.path.join(a.out, 'scores.csv.gz')}")


if __name__ == "__main__":
    main()
