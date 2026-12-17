def _disable_inplace_relu(model):
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False


def build_model(args):
    if args.arch in ("vgg16", "vgg16_bn"):
        if args.arch == "vgg16":
            w = models.VGG16_Weights.IMAGENET1K_V1 if args.pretrained else None
            model = models.vgg16(weights=w)
        else:
            w = models.VGG16_BN_Weights.IMAGENET1K_V1 if args.pretrained else None
            model = models.vgg16_bn(weights=w)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, args.num_classes)
    elif args.arch == "resnet18":
        w = models.ResNet18_Weights.IMAGENET1K_V1 if args.pretrained else None
        model = models.resnet18(weights=w)
        model.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, args.num_classes)
    else:
        raise ValueError(args.arch)
    _disable_inplace_relu(model)
    return model


def get_prunable_layers(model, mode):
    layers = OrderedDict((n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear)))
    if mode == "neuron":
        last_linear = [n for n, m in layers.items() if isinstance(m, nn.Linear)][-1]
        layers.pop(last_linear)
    return layers


def pair_batchnorm(model, layers):
    pairs, prev_name, prev_mod = {}, None, None
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d) and prev_name in layers and \
                isinstance(prev_mod, nn.Conv2d) and prev_mod.out_channels == m.num_features:
            pairs[prev_name] = m
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            prev_name, prev_mod = name, m
    return pairs
