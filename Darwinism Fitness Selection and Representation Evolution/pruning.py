import torch

class MaskManager:
    def __init__(self, layers, mode, bn_pairs=None):
        self.layers, self.mode, self.bn = layers, mode, bn_pairs or {}
        self.masks = {}
        for n, m in layers.items():
            shape = (m.weight.shape[0],) if mode == "neuron" else tuple(m.weight.shape)
            self.masks[n] = torch.ones(shape, dtype=torch.bool, device=m.weight.device)

    @torch.no_grad()
    def apply(self):
        for n, m in self.layers.items():
            mk = self.masks[n]
            if self.mode == "neuron":
                f = mk.to(m.weight.dtype)
                m.weight.mul_(f.view(-1, *([1] * (m.weight.dim() - 1))))
                if m.bias is not None:
                    m.bias.mul_(f)
                bn = self.bn.get(n)
                if bn is not None:
                    bn.weight.mul_(f)
                    bn.bias.mul_(f)
            else:
                m.weight.mul_(mk.to(m.weight.dtype))

    @torch.no_grad()
    def prune(self, ds, target, weight_ds_power=1.0):
        for n, m in self.layers.items():
            if self.mode == "neuron":
                self._prune_neurons(n, ds[n]["order"], target)
            else:
                self._prune_weights(n, m, ds[n]["I"], target, weight_ds_power)
        self.apply()

    def _prune_neurons(self, n, order, target):
        mk = self.masks[n]
        C = mk.numel()
        keep_n = max(1, int(round((1 - target) * C)))
        order = order.to(mk.device)
        alive = order[mk[order]]  
        new = torch.zeros_like(mk)
        new[alive[:keep_n]] = True
        self.masks[n] = new

    def _prune_weights(self, n, m, I, target, power):
        mk = self.masks[n]
        I = I.to(m.weight.device)
        rel = (I / I.mean().clamp_min(1e-12)).pow(power)
        score = m.weight.detach().abs() * rel.view(-1, *([1] * (m.weight.dim() - 1)))
        score = score.masked_fill(~mk, float("-inf")).flatten()
        keep_n = max(1, int(round((1 - target) * score.numel())))
        new = torch.zeros(score.numel(), dtype=torch.bool, device=mk.device)
        new[torch.topk(score, keep_n).indices] = True
        self.masks[n] = new.view_as(mk)

    def report(self):
        tot_n = pr_n = tot_w = pr_w = 0
        per_layer = {}
        for n, m in self.layers.items():
            w = m.weight.detach()
            rows = w.flatten(1)
            dead_rows = (rows == 0).all(dim=1)
            zeros = int((w == 0).sum())
            per_layer[n] = {"neurons": rows.shape[0], "pruned_neurons": int(dead_rows.sum()),
                            "weights": w.numel(), "zero_weights": zeros}
            tot_n += rows.shape[0]; pr_n += int(dead_rows.sum())
            tot_w += w.numel(); pr_w += zeros
        return pr_n / max(tot_n, 1), pr_w / max(tot_w, 1), per_layer

    def state_dict(self):
        return {n: m.cpu() for n, m in self.masks.items()}

    def load_state_dict(self, sd):
        for n, m in sd.items():
            self.masks[n] = m.to(self.masks[n].device)


def count_flops(model, layers, input_size=(1, 3, 32, 32)):
    flops, hooks = {}, []

    def mk(name):
        def h(mod, inp, out):
            nz = int((mod.weight != 0).sum())
            spatial = out.shape[2] * out.shape[3] if out.dim() == 4 else 1
            flops[name] = nz * spatial
        return h

    for n, m in layers.items():
        hooks.append(m.register_forward_hook(mk(n)))
    dev = next(model.parameters()).device
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_size, device=dev))
    model.train(was)
    for h in hooks:
        h.remove()
    return sum(flops.values())
