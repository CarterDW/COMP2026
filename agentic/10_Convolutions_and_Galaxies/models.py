"""Networks and the training loop (notebook 10's loop, on the GPU)."""
import torch

DEVICE = "cuda"
torch.backends.cudnn.deterministic = True    # same seed, same numbers
torch.backends.cudnn.benchmark = False


def cnn(in_ch=3, n_out=2, size=120, blocks=3):
    """Conv(5x5) -> ReLU -> MaxPool2d(2) blocks with 8, 16, 32 channels, then one Linear.

    blocks=2 is notebook 10's CNN. The last Linear's input comes from the size formula:
    conv5 (no padding): H -> H - 4;  MaxPool2d(2): H -> floor(H / 2).
    At 120: 120 -> 116 -> 58 -> 54 -> 27 -> 23 -> 11.
    """
    channels = [in_ch, 8, 16, 32][:blocks + 1]
    layers, h = [], size
    for c_in, c_out in zip(channels[:-1], channels[1:]):
        layers += [torch.nn.Conv2d(c_in, c_out, 5), torch.nn.ReLU(), torch.nn.MaxPool2d(2)]
        h = (h - 4) // 2
    return torch.nn.Sequential(*layers, torch.nn.Flatten(),
                               torch.nn.Linear(channels[-1] * h * h, n_out))


class TwoHead(torch.nn.Module):
    """A shared conv trunk (the cnn() blocks, flattened) with two 2-way heads."""

    def __init__(self, in_ch=3, size=120, blocks=3):
        super().__init__()
        full = cnn(in_ch=in_ch, size=size, blocks=blocks)
        self.trunk = torch.nn.Sequential(*list(full)[:-1])           # everything but the Linear
        n_feat = full[-1].in_features
        self.morph = torch.nn.Linear(n_feat, 2)
        self.color = torch.nn.Linear(n_feat, 2)

    def forward(self, x):
        h = self.trunk(x)
        return self.morph(h), self.color(h)


def train_two_head(model, x, y_morph, y_color, n_epochs=15, batch_size=64, lr=1e-3, seed=0):
    """Both heads trained together: loss = CE(morphology) + CE(color)."""
    torch.manual_seed(seed)
    model.to(DEVICE)
    x, ym, yc = x.to(DEVICE), y_morph.to(DEVICE), y_color.to(DEVICE)
    ce = torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(n_epochs):
        order = torch.randperm(len(x), device=DEVICE)
        for s in range(0, len(x), batch_size):
            b = order[s:s + batch_size]
            opt.zero_grad()
            pm, pc = model(x[b])
            (ce(pm, ym[b]) + ce(pc, yc[b])).backward()
            opt.step()
    return model


def predict_two_head(model, x, batch=500, d4=False):
    """Softmax P(class 1) for both heads. d4=True averages the logits over the 8
    rotations and reflections of the square, which makes the output exactly D4-invariant."""
    model.eval()
    outs_m, outs_c = [], []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = x[i:i + batch].to(DEVICE)
            views = [xb] if not d4 else [torch.rot90(v, k, dims=(2, 3)) for v in (xb, xb.flip(3))
                                         for k in range(4)]
            lm = torch.stack([model(v)[0] for v in views]).mean(0)
            lc = torch.stack([model(v)[1] for v in views]).mean(0)
            outs_m.append(torch.softmax(lm, 1)[:, 1].cpu())
            outs_c.append(torch.softmax(lc, 1)[:, 1].cpu())
    model.train()
    return torch.cat(outs_m).numpy(), torch.cat(outs_c).numpy()


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def accuracy(model, x, y, batch=1000):
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(x[i:i + batch].to(DEVICE)).argmax(1).cpu()
                          for i in range(0, len(x), batch)])
    model.train()
    return (pred == y).float().mean().item()


def train(model, x_train, y_train, x_test, y_test, n_epochs=15, batch_size=64, lr=1e-3, seed=0):
    """Shuffled minibatches with Adam; returns test accuracy after every epoch."""
    torch.manual_seed(seed)
    model.to(DEVICE)
    xt, yt = x_train.to(DEVICE), y_train.to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(n_epochs):
        order = torch.randperm(len(xt), device=DEVICE)
        for start in range(0, len(xt), batch_size):
            b = order[start:start + batch_size]
            optimizer.zero_grad()
            criterion(model(xt[b]), yt[b]).backward()
            optimizer.step()
        history.append(accuracy(model, x_test, y_test))
        print(f"epoch {epoch + 1:2d}: test accuracy {100 * history[-1]:.1f}%")
    return history


def d4(x, k, flip):
    """One of the 8 rotations/reflections of the square, on (B, C, H, W). The 120 px frame
    is 15 JPEG blocks across, so the 8x8 block grid maps onto itself."""
    x = torch.rot90(x, k, dims=(2, 3))
    return x.flip(3) if flip else x


def train_stable(model, x_train, y_train, x_val, y_val, n_epochs, batch_size, lr, seed, augment):
    """Adam with a cosine learning-rate decay to 0 over n_epochs; after every epoch the
    validation loss is measured and the weights of the best epoch are restored at the end.
    augment=True applies a random D4 transform to each minibatch. x_val must come from the
    training distribution (never from the test set). Returns (best epoch, val-loss history)."""
    torch.manual_seed(seed)
    model.to(DEVICE)
    xt, yt = x_train.to(DEVICE), y_train.to(DEVICE)
    xv, yv = x_val.to(DEVICE), y_val.to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    steps = n_epochs * ((len(xt) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    best, best_state, history = None, None, []
    for epoch in range(n_epochs):
        order = torch.randperm(len(xt), device=DEVICE)
        for start in range(0, len(xt), batch_size):
            b = order[start:start + batch_size]
            xb = xt[b]
            if augment:
                k, f = torch.randint(0, 4, (1,)).item(), torch.randint(0, 2, (1,)).item()
                xb = d4(xb, k, f)
            optimizer.zero_grad()
            criterion(model(xb), yt[b]).backward()
            optimizer.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            vl = sum(criterion(model(xv[i:i + 500]), yv[i:i + 500]).item() * len(yv[i:i + 500])
                     for i in range(0, len(xv), 500)) / len(xv)
        model.train()
        history.append(vl)
        if best is None or vl < history[best]:
            best, best_state = epoch, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best, history
