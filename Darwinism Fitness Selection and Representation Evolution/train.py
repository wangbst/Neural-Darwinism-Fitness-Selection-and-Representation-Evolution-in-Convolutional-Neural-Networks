import torch

def train_one_epoch(model, loader, optimizer, criterion, device, scorer, masks, args, step):
    model.train()
    loss_sum = correct = total = 0
    for i, (x, y) in enumerate(loader):
        if args.max_train_batches and i >= args.max_train_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        scorer.agc_active = (step % args.agc_every == 0)  
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        masks.apply()  
        scorer.agc_active = False

        step += 1
        if step % args.nas_every == 0:
            scorer.nas_checkpoint()

        loss_sum += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
        if i % 200 == 199:
            print(f"  [batch {i + 1:5d}] loss {loss_sum / total:.4f} | acc {100 * correct / total:.2f}%")
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1), step


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        loss_sum += criterion(out, y).item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    model.train()
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)
