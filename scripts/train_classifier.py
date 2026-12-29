"""Train a selected MLP scope or the nested 80/160-epoch experiment suite."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from net import Net
from paired_stats import cm, macro

STAGES = ("AB", "ABR", "Full")
LEARNED = {"SetTop32": "Set", "AttentionTop32": "Attention"}
ACTIVE_PREFIX = {"AB": 71, "AB+S4": 75, "ABR": 83, "Full": 146, "Q24": 107,
                 "Q24T6": 107, "QS48": 131, "S24": 131, "Top32": 83,
                 "SetTop32": 83, "AttentionTop32": 83}


def design(scope, arm):
    # The scope already contains fit-standardized coordinates. Mask afterward.
    x = np.r_[scope["x_fit"], scope["x_eval"]].astype(np.float32)
    x[:, ACTIVE_PREFIX[arm]:] = 0
    if arm == "S24":
        x[:, 83:107] = 0
    if arm == "Q24T6":
        t6 = np.r_[scope["T6_fit"], scope["T6_eval"]]
        if t6.shape != (len(x), 6) or not np.isfinite(t6).all():
            raise ValueError("Expected six finite, fit-scaled T6 coordinates per row")
        x[:, 131:137] = t6
    if arm == "Top32":
        top = scope["top32_Q63"]
        if top.shape != (len(x), 63) or not np.isfinite(top).all():
            raise ValueError("Expected 63 fit-scaled Top32 coordinates per row")
        x[:, 83:] = top
    return x

def load(p):
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def trajectory(scope, arm, lr, epochs, seed, device="cpu", validation=False):
    if not 1 <= epochs <= 160:
        raise ValueError("This frozen reproduction supports budgets through160 only")
    if (
        len(np.unique(scope["fit_rows"])) != len(scope["fit_rows"])
        or len(set(scope["y_fit"])) != 4
    ):
        raise ValueError("Invalid fit identity/class support")
    if scope["x_fit"].shape[1] != 146 or scope["x_eval"].shape[1] != 146:
        raise ValueError("Expected146 coordinates")
    if not np.isfinite(scope["x_fit"]).all() or not np.isfinite(scope["x_eval"]).all():
        raise ValueError("Nonfinite input")
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    n = len(scope["y_fit"])
    x = design(scope, arm)
    tokens = mask = None
    if arm in LEARNED:
        token_array, mask_array = scope["top32_tokens"], scope["top32_mask"]
        if token_array.shape != (len(x), 2, 32, 6) or mask_array.shape != (len(x), 2, 32):
            raise ValueError("Top32 token or mask dimensions do not match the scope")
        tokens = torch.as_tensor(token_array, device=device)
        mask = torch.as_tensor(mask_array, device=device)

    def logits(indices):
        return net(xx[indices], tokens[indices] if tokens is not None else None,
                   mask[indices] if mask is not None else None, None)
    xx = torch.from_numpy(x).to(device)
    yy = torch.as_tensor(scope["y_fit"], device=device)
    net_arm = {"AB+S4": "AB_S4", "ABR": "R1"}.get(arm, arm)
    net = Net(LEARNED.get(arm, net_arm)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.001)
    curves = []
    started = time.perf_counter()
    prob = None
    for ep in range(1, epochs + 1):
        net.train()
        order = np.random.default_rng(np.random.SeedSequence([seed, ep])).permutation(n)
        for j in range(0, n, 4096):
            ix = torch.as_tensor(order[j : j + 4096], device=device)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                logits(ix), yy[ix]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
        if ep % 5 == 0 or ep == epochs:
            net.eval()
            with torch.inference_mode():
                batches = (logits(slice(j, j + 4096)) for j in range(n, len(x), 4096))
                if arm in STAGES or arm == "AB+S4":
                    prob = torch.softmax(torch.cat(list(batches)), 1).cpu().numpy()
                else:
                    prob = np.concatenate([torch.softmax(batch, 1).cpu().numpy()
                                           for batch in batches])
            curves.append(
                dict(
                    epoch=ep,
                    macro=(
                        float(macro(cm(scope["y_eval"], prob.argmax(1))))
                        if validation
                        else None
                    ),
                    updates=ep * math.ceil(n / 4096),
                )
            )
    op = prob.astype(np.float64)
    zero = scope["degree_eval"].sum(1) == 0
    if "fallback_probability" not in scope:
        raise ValueError(
            "An explicitly bound common fallback probability array is required"
        )
    op[zero] = scope["fallback_probability"][zero]
    return (
        dict(rows=scope["eval_rows"], probabilities=op, raw_probabilities=prob),
        curves,
        {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
        time.perf_counter() - started,
    )


def main():
    p = argparse.ArgumentParser(
        description="Fit one common-layout MLP or the nested five-outer-fold suite.",
        epilog="Outputs prediction.npz (raw/operational), weights.npz and run.json; "
        "suite runs also write selection.json. Use --budget for suite selection; "
        "--epochs applies to --input. Configuration JSONs are recipe records.",
    )
    p.add_argument("--input", type=Path, help='One prepared outer scope; uses --arm/--lr/--epochs/--seed.')
    p.add_argument("--suite", type=Path, help='Directory containing TASK_oO.npz and TASK_oOiI.npz for 5 outer/15 inner scopes.')
    p.add_argument("--task", default="E")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--arm", choices=ACTIVE_PREFIX, default="Full")
    p.add_argument("--suite-arm", choices=ACTIVE_PREFIX,
                   help="Run only the specified arm in the nested suite.")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--epochs", type=int, default=80, help='Single-scope epochs (default: 80); not the suite selection ceiling.')
    p.add_argument("--budget", type=int, choices=[80, 160], default=160, help='Suite epoch ceiling: 80 or 160 (default: 160).')
    p.add_argument("--seed", type=int, default=2026111601)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help='Execution device (default: cpu).')
    a = p.parse_args()
    if a.suite_arm == "AB+S4" and a.suite and a.budget != 160:
        p.error("The reported AB+S4 comparison uses the 160-epoch suite.")
    if a.suite_arm == "Q24T6" and a.suite and a.budget != 160:
        p.error("The reported Q24T6 comparison uses the 160-epoch suite.")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA was requested but is unavailable.")
    a.out.mkdir(parents=True, exist_ok=True)

    def run(inp, out, arm, lr, ep, seed, val=False):
        out.mkdir(parents=True, exist_ok=True)
        scope = load(inp)
        requires = ({"T6_fit", "T6_eval"} if arm == "Q24T6" else
                    {"top32_Q63"} if arm == "Top32" else
                    {"top32_tokens", "top32_mask"} if arm in LEARNED else set())
        if missing := requires.difference(scope):
            raise ValueError(f"{inp} is missing {', '.join(sorted(missing))}; rebuild with the corresponding feature flag")
        pred, curve, weights, seconds = trajectory(
            scope, arm, lr, ep, seed, a.device, val
        )
        np.savez_compressed(out / "prediction.npz", **pred)
        np.savez_compressed(out / "weights.npz", **weights)
        (out / "run.json").write_text(
            json.dumps(
                dict(
                    curves=curve, seconds=seconds, arm=arm, lr=lr, epochs=ep, seed=seed
                )
            ),
            encoding="utf-8",
        )
        return curve

    if a.suite:
        for o in range(5):
            for arm in (a.suite_arm,) if a.suite_arm else STAGES:
                trials = []
                for lr in [0.0003, 0.001]:
                    ll = [
                        run(
                            a.suite / f"{a.task}_o{o}i{i}.npz",
                            a.out / f"{a.task}_o{o}_{arm}" / f"inner_{lr}_{i}",
                            arm,
                            lr,
                            a.budget,
                            2026111601,
                            True,
                        )
                        for i in range(3)
                    ]
                    for j, ep in enumerate(range(5, a.budget + 1, 5)):
                        trials.append(
                            dict(
                                lr=lr,
                                epochs=ep,
                                mean=float(np.mean([r[j]["macro"] for r in ll])),
                            )
                        )
                best = max(trials, key=lambda r: (r["mean"], -r["lr"], -r["epochs"]))
                (a.out / f"{a.task}_o{o}_{arm}" / "selection.json").write_text(
                    json.dumps(best), encoding="utf-8"
                )
                for seed in [2026111601, 2026111602, 2026111603]:
                    run(
                        a.suite / f"{a.task}_o{o}.npz",
                        a.out / f"{a.task}_o{o}_{arm}" / f"seed{seed}",
                        arm,
                        best["lr"],
                        best["epochs"],
                        seed,
                    )
    elif a.input:
        run(a.input, a.out, a.arm, a.lr, a.epochs, a.seed)
    else:
        p.error("--input or --suite is required")


if __name__ == "__main__":
    main()
