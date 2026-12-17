import argparse
import json
import os
import torch
import torch.nn as nn

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="final.pt written by main.py")
    p.add_argument("--fractions", type=float, nargs="+", default=[0, .1, .2, .3, .4, .5, .6, .7, .8])
    p.add_argument("--seeds", type=int, default=5, help="number of repeats for the random order")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    args = SimpleNamespace(**ck["args"])
    args.pretrained = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader, _ = get_loaders(args)
    model = build_model(args).to(device)
    model.load_state_dict(ck["model"])
    base_state = {k: v.clone() for k, v in model.state_dict().items()}

    layers = get_prunable_layers(model, "neuron")  
    bn = pair_batchnorm(model, layers)
    ds = ck["ds"]
    crit = nn.CrossEntropyLoss()

    def run(order_fn, frac):
        model.load_state_dict(base_state)
        mm = MaskManager(layers, "neuron", bn)
        for n, m in layers.items():
            alive = (m.weight.detach().flatten(1) != 0).any(dim=1).cpu()
            order = order_fn(n) 
            order = order[alive[order]]
            k = int(round(frac * order.numel()))
            mask = torch.ones_like(alive)
            mask[order[:k]] = False
            mm.masks[n] = mask.to(m.weight.device)
        mm.apply()
        return evaluate(model, test_loader, crit, device)[1]

    res = {"fractions": a.fractions, "highest_first": [], "lowest_first": [], "random_mean": [], "random_std": []}
    for f in a.fractions:
        res["highest_first"].append(run(lambda n: ds[n]["order"], f))
        res["lowest_first"].append(run(lambda n: ds[n]["order"].flip(0), f))
        accs = []
        for s in range(a.seeds):
            g = torch.Generator().manual_seed(s)
            accs.append(run(lambda n: torch.randperm(ds[n]["order"].numel(), generator=g), f))
        t = torch.tensor(accs)
        res["random_mean"].append(t.mean().item())
        res["random_std"].append(t.std().item() if len(accs) > 1 else 0.0)
        print(f"p={f:.2f} | highest-DS first {res['highest_first'][-1]:.2f} | random {res['random_mean'][-1]:.2f}"
              f"+-{res['random_std'][-1]:.2f} | lowest-DS first {res['lowest_first'][-1]:.2f}")

    out = a.out or os.path.join(os.path.dirname(a.ckpt), "ablation")
    with open(out + ".json", "w") as fh:
        json.dump(res, fh, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = [100 * f for f in a.fractions]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(x, res["highest_first"], "o-", label="Highest DS first")
        m, s = torch.tensor(res["random_mean"]), torch.tensor(res["random_std"])
        ax.plot(x, m, "s-", label="Random")
        ax.fill_between(x, m - s, m + s, alpha=0.2)
        ax.plot(x, res["lowest_first"], "^-", label="Lowest DS first")
        ax.axhline(res["lowest_first"][0], color="red", ls="--", lw=1, label="Baseline")
        ax.set_xlabel("Channels removed per layer (%)")
        ax.set_ylabel("Test accuracy (%)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out + ".png", dpi=200)
    except ImportError:
        pass
    print(f"Results saved to {out}.json / .png")


if __name__ == "__main__":
    main()
