import numpy as np
import torch
import torchvision
import torchvision.transforms as T

MEAN = [0.485, 0.456, 0.406]  
STD = [0.229, 0.224, 0.225]


class Cutout:
    def __init__(self, n_holes=1, length=16):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        mask = np.ones((h, w), np.float32)
        for _ in range(self.n_holes):
            y, x = np.random.randint(h), np.random.randint(w)
            y1, y2 = np.clip(y - self.length // 2, 0, h), np.clip(y + self.length // 2, 0, h)
            x1, x2 = np.clip(x - self.length // 2, 0, w), np.clip(x + self.length // 2, 0, w)
            mask[y1:y2, x1:x2] = 0.0
        return img * torch.from_numpy(mask).expand_as(img)


def build_transforms():
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
        Cutout(n_holes=1, length=16),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    return train_tf, test_tf


def get_loaders(args):
    train_tf, test_tf = build_transforms()
    if args.fake_data:
        mk = lambda n, tf, off: torchvision.datasets.FakeData(
            size=n, image_size=(3, 32, 32), num_classes=args.num_classes, transform=tf, random_offset=off)
        train_set = mk(args.fake_size, train_tf, 0)
        score_base = mk(args.fake_size, test_tf, 0)
        test_set = mk(max(args.fake_size // 4, 64), test_tf, 10_000)
    else:
        C10 = torchvision.datasets.CIFAR10
        train_set = C10(args.data_path, train=True, download=True, transform=train_tf)
        score_base = C10(args.data_path, train=True, download=True, transform=test_tf)
        test_set = C10(args.data_path, train=False, download=True, transform=test_tf)

    g = torch.Generator().manual_seed(args.seed)
    n = min(args.score_samples, len(score_base))
    score_set = Subset(score_base, torch.randperm(len(score_base), generator=g)[:n].tolist())

    kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(train_set, shuffle=True, drop_last=False, **kw),
            DataLoader(test_set, shuffle=False, **kw),
            DataLoader(score_set, shuffle=False, **kw))
