import json
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(argv=None):
    args = get_args(argv)
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        args.nas_device = "cpu"

    train_loader, test_loader, score_loader = get_loaders(args)
    model = build_model(args).to(device)
    layers = get_prunable_layers(model, args.mode)
    masks = MaskManager(layers, args.mode, pair_batchnorm(model, layers))
    scorer = DarwinianScorer(model, layers, args)
    all_layers = get_prunable_layers(model, "weight")
    dense_flops = count_flops(model, all_layers)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    targets = schedule_targets(args.prune_epochs, args.sparsity, args.schedule)
    final_prune_epoch = max(targets)
    print(f"mode={args.mode}  target sparsity={args.sparsity}  "
          f"pruning schedule={ {e: round(t, 4) for e, t in targets.items()} }")
    print(f"{len(layers)} prunable layers; DS component weights {args.metric_weights}")

    history, best_acc, step = [], 0.0, 0
    scorer.nas_checkpoint()  
    for epoch in range(args.epochs):
        t0 = time.time()
        event = None
        if epoch in targets:
            raw = scorer.raw_scores(score_loader, device)
            ds = darwinian_score(raw, args)
            masks.prune(ds, targets[epoch], args.weight_ds_power)
            n_sp, w_sp, _ = masks.report()
            print(f"\n[Epoch {epoch}] NDC pruning -> target {targets[epoch]:.4f} | "
                  f"neuron sparsity {n_sp:.4f} | weight sparsity {w_sp:.4f}")
            event = {"target": targets[epoch], "neuron_sparsity": n_sp, "weight_sparsity": w_sp}
            scorer.reset()
            scorer.nas_checkpoint()

        tr_loss, tr_acc, step = train_one_epoch(model, train_loader, optimizer, criterion, device,
                                                scorer, masks, args, step)
        scheduler.step()
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        if epoch >= final_prune_epoch and te_acc > best_acc:  
            best_acc = te_acc
            torch.save({"model": model.state_dict(), "masks": masks.state_dict(),
                        "args": vars(args), "epoch": epoch, "test_acc": te_acc},
                       os.path.join(args.out_dir, "best.pt"))
        print(f"Epoch {epoch + 1}/{args.epochs} | train {tr_loss:.4f}/{tr_acc:.2f}% | "
              f"test {te_loss:.4f}/{te_acc:.2f}% | lr {optimizer.param_groups[0]['lr']:.5f} | {time.time() - t0:.0f}s")
        history.append({"epoch": epoch + 1, "train_loss": tr_loss, "train_acc": tr_acc,
                        "test_loss": te_loss, "test_acc": te_acc, "prune": event})

    raw = scorer.raw_scores(score_loader, device)
    ds = darwinian_score(raw, args)
    n_sp, w_sp, per_layer = masks.report()
    flops = count_flops(model, all_layers)
    torch.save({"model": model.state_dict(), "masks": masks.state_dict(), "args": vars(args),
                "ds": {n: {k: v.cpu() for k, v in d.items()} for n, d in ds.items()},
                "raw": raw}, os.path.join(args.out_dir, "final.pt"))
    summary = {"best_test_acc_after_final_prune": best_acc, "final_test_acc": history[-1]["test_acc"],
               "neuron_sparsity": n_sp, "weight_sparsity": w_sp,
               "flops_dense": dense_flops, "flops_pruned": flops, "per_layer": per_layer, "history": history}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nFinished Training")
    print(f"Final sparsity: neurons {n_sp * 100:.2f}% | weights {w_sp * 100:.2f}%")
    print(f"FLOPs (Conv/Linear, non-zero weights): {dense_flops / 1e8:.3f}e8 -> {flops / 1e8:.3f}e8")
    print(f"Best Test Accuracy (after reaching final sparsity): {best_acc:.2f}%")
    scorer.remove_hooks()
    return summary


if __name__ == "__main__":
    main()
