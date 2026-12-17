import warnings

import torch

METRICS = ("NDE", "AGC", "NAS")

class DarwinianScorer:
    def __init__(self, model, layers, args):
        self.model = model
        self.layers = layers  
        self.a = args
        self.agc_active = False
        self._capture = None  
        self._hooks = [m.register_forward_hook(self._make_hook(n)) for n, m in layers.items()]
        self.reset()

    def reset(self):
        self.agc_sum, self.agc_cnt = {}, {}
        self.w_first, self.w_prev = {}, {}
        self.v_sum, self.v_sq, self.step_sum, self.n_ckpt = {}, {}, {}, 0

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()

    def _make_hook(self, name):
        def hook(mod, inp, out):
            if self._capture is not None:  
                self._capture(name, out.detach())
                return
            if not (self.agc_active and out.requires_grad):
                return
            a = out.detach()

            def grad_hook(g):  
                prod = (a * g).abs()
                if self.a.alpha != 1:
                    prod = prod.pow(self.a.alpha)
                dims = [0, 2, 3] if prod.dim() == 4 else [0]
                s = prod.sum(dim=dims).double()
                self.agc_sum[name] = self.agc_sum.get(name, 0) + s
                self.agc_cnt[name] = self.agc_cnt.get(name, 0) + prod.numel() // prod.shape[1]

            out.register_hook(grad_hook)
        return hook

    def agc(self, name):
        if name not in self.agc_sum:
            return None
        return (self.agc_sum[name] / self.agc_cnt[name]).pow(1.0 / self.a.alpha).float()

    @torch.no_grad()
    def nas_checkpoint(self):
        dev = self.a.nas_device
        for name, m in self.layers.items():
            w = m.weight.detach().flatten(1).to(dev, copy=True).float()
            if name not in self.w_first:
                self.w_first[name] = w.clone()
                self.w_prev[name] = w
                continue
            prev = self.w_prev[name]
            step = (w - prev).norm(dim=1)
            v = step / (prev.norm(dim=1) + self.a.eps)
            self.v_sum[name] = self.v_sum.get(name, 0) + v
            self.v_sq[name] = self.v_sq.get(name, 0) + v * v
            self.step_sum[name] = self.step_sum.get(name, 0) + step
            self.w_prev[name] = w
        if self.w_first and self.v_sum:
            self.n_ckpt += 1

    def nas(self, name):
        if self.n_ckpt == 0 or name not in self.v_sum:
            return None
        T = self.n_ckpt
        mean = self.v_sum[name] / T
        var = (self.v_sq[name] / T - mean ** 2).clamp_min(0)
        r = (self.w_prev[name] - self.w_first[name]).norm(dim=1) / (self.step_sum[name] + self.a.eps)
        return r * (mean + self.a.sigma * var)

    @torch.no_grad()
    def compute_nde(self, loader, device, q_lo=0.001, q_hi=0.999):
        was_training = self.model.training
        self.model.eval()
        B = self.a.bins
        samples = {n: [] for n in self.layers}

        def sample(name, out):
            flat = out.flatten()
            k = min(flat.numel(), 20000)
            samples[name].append(flat[torch.randint(0, flat.numel(), (k,), device=flat.device)].float().cpu())

        self._run(loader, device, sample)
        ranges = {}
        for n, lst in samples.items():
            x = torch.cat(lst)
            lo, hi = torch.quantile(x, q_lo).item(), torch.quantile(x, q_hi).item()
            ranges[n] = (lo, hi if hi > lo else lo + 1e-6)

        counts = {}

        def hist(name, out):
            C = out.shape[1]
            x = out.transpose(0, 1).reshape(C, -1) if out.dim() == 4 else out.t()
            lo, hi = ranges[name]
            idx = ((x - lo) / (hi - lo) * B).floor().long().clamp_(0, B - 1)
            idx += torch.arange(C, device=x.device).unsqueeze(1) * B
            c = torch.bincount(idx.flatten(), minlength=C * B).view(C, B).double()
            counts[name] = counts.get(name, 0) + c

        self._run(loader, device, hist)
        self.model.train(was_training)

        nde = {}
        for n, c in counts.items():
            p = c + self.a.eps_counts  
            p = p / p.sum(dim=1, keepdim=True)  
            pbar = p.mean(dim=0, keepdim=True)  
            H = -(p * p.log()).sum(dim=1)
            m = 0.5 * (p + pbar)
            js = 0.5 * (p * (p / m).log()).sum(1) + 0.5 * (pbar * (pbar / m).log()).sum(1)
            nde[n] = (H + self.a.mu * js).float()
        return nde

    def _run(self, loader, device, fn):
        self._capture = fn
        try:
            for x, _ in loader:
                self.model(x.to(device, non_blocking=True))
        finally:
            self._capture = None

    def raw_scores(self, loader, device):
        nde = self.compute_nde(loader, device)
        out = {}
        for n in self.layers:
            agc, nas = self.agc(n), self.nas(n)
            out[n] = {"NDE": nde[n].cpu(),
                      "AGC": None if agc is None else agc.cpu(),
                      "NAS": None if nas is None else nas.cpu()}
        return out


def _robust_normalize(x, eps):
    x = x.double()
    med = torch.quantile(x, 0.5)
    iqr = torch.quantile(x, 0.75) - torch.quantile(x, 0.25)
    return (x - med) / (iqr + eps)


def darwinian_score(raw, args):
    result, warned = {}, set()
    for name, metrics in raw.items():
        log_I = tie = None
        for s in METRICS:
            w = args.metric_weights[s]
            if w == 0:
                continue
            x = metrics[s]
            if x is None:
                if s not in warned:
                    warnings.warn(f"{s} has no data yet (too few training steps); skipping it for this score")
                    warned.add(s)
                continue
            S_t = _robust_normalize(x, args.eps)
            S_h = S_t.clamp_min(args.delta_floor) + args.eps_pos
            term = args.eta * w * S_h.log()
            log_I = term if log_I is None else log_I + term
            tie = w * S_t if tie is None else tie + w * S_t
        if log_I is None:
            raise RuntimeError("no Darwinian component is available")
        o1 = torch.argsort(tie, descending=True, stable=True)
        order = o1[torch.argsort(log_I[o1], descending=True, stable=True)]
        result[name] = {"I": log_I.exp().float(), "log_I": log_I.float(), "order": order}
    return result


def schedule_targets(prune_epochs, final, kind="cubic"):
    K = len(prune_epochs)
    out = {}
    for k, e in enumerate(sorted(prune_epochs)):
        f = (k + 1) / K
        out[e] = final * (1 - (1 - f) ** 3) if kind == "cubic" else final * f
    return out
