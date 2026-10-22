import json, math, re, random, zlib
from pathlib import Path
import torch
import torch.nn as nn

DIM = 4096
SEED = {
    "chat":       ["hi", "how are you", "tell me a joke", "who are you", "what can you do"],
    "code":       ["write a python function to sort a list", "fix this bug in my react component",
                   "explain this javascript error", "create a fastapi endpoint", "refactor this class"],
    "math":       ["solve x^2 + 3x - 4 = 0", "integrate sin(x)", "what is 15% of 2300",
                   "differentiate x^3 * e^x", "simplify this expression"],
    "file_op":    ["read the file config.json", "list files in my downloads folder",
                   "create a new folder called reports", "delete old logs", "open main.py"],
    "web_search": ["search the web for latest python release", "what is the news today",
                   "find the price of rtx 4060", "look up this company online", "google this for me"],
    "ui_design":  ["design a login screen", "make a dashboard layout", "create a landing page mockup",
                   "suggest a color palette for my app", "build a figma style card component"],
    "memory":     ["remember that my name is abdullah", "what did i tell you yesterday",
                   "save this note", "recall my last project", "forget that"],
    "job_search": ["find ui ux designer jobs in bengaluru", "match my cv to this job",
                   "write a cover letter", "track my applications", "improve my resume"],
    "image_gen":  ["generate an image of a sunset over mountains", "draw a logo for my brand",
                   "create a poster for a music festival", "make a picture of a cyberpunk city",
                   "generate app icon art"],
}

def featurize(text: str) -> torch.Tensor:
    t = text.lower().strip()
    words = re.findall(r"\w+", t)
    feats = ["w:" + w for w in words]
    feats += ["b:" + a + " " + b for a, b in zip(words, words[1:])]
    p = f" {t} "
    for n in (3, 4):
        feats += ["c:" + p[i:i + n] for i in range(len(p) - n + 1)]
    v = torch.zeros(DIM)
    for f in feats:
        v[zlib.crc32(f.encode()) % DIM] += 1.0   # crc32 = stable across runs
    v = torch.log1p(v)
    return v / (v.norm() + 1e-8)

class Net(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(DIM, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, n_out))
    def forward(self, x): return self.f(x)

class AxenBrain:
    def __init__(self, path="axen_brain.pt", threshold=0.55, device="auto"):
        self.path, self.threshold = Path(path), threshold
        self.labels, self.net = [], None
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.history = {"train_loss": [], "val_loss": [], "val_acc": [], "lr": []}
        if self.path.exists():
            self.load()

    # Complete training cycle: Input Data -> Forward Pass -> Calculate Loss -> Backprop -> Gradient Clipping -> AdamW Update
    def train(
        self,
        data,
        epochs=60,
        lr=0.0003,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        grad_clip=1.0,
        warmup_epochs=5,
        min_lr=0.00003,
        batch_size=32,
        device=None,
        verbose=True,
    ):
        """
        Train AxenBrain with PyTorch built-in AdamW:
        - lr: 0.0003 (or custom)
        - betas: (0.9, 0.999)
        - eps: 1e-8
        - weight_decay: 0.01 (decoupled)
        - Gradient clipping to grad_clip
        - Learning rate warmup & cosine scheduling
        - Full loss & accuracy monitoring
        """
        if device is not None:
            self.device = torch.device(device)

        self.labels = sorted({y for _, y in data})
        idx = {l: i for i, l in enumerate(self.labels)}
        data_copy = list(data)
        random.shuffle(data_copy)
        cut = max(1, int(len(data_copy) * 0.85))
        tr, va = data_copy[:cut], data_copy[cut:] or data_copy[:cut]

        X = torch.stack([featurize(t) for t, _ in tr]).to(self.device)
        Y = torch.tensor([idx[y] for _, y in tr], dtype=torch.long, device=self.device)
        Xv = torch.stack([featurize(t) for t, _ in va]).to(self.device)
        Yv = torch.tensor([idx[y] for _, y in va], dtype=torch.long, device=self.device)

        self.net = Net(len(self.labels)).to(self.device)
        # Built-in PyTorch AdamW optimizer
        opt = torch.optim.AdamW(
            self.net.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

        # Learning rate schedule with warmup and cosine decay
        def lr_lambda(ep: int) -> float:
            if warmup_epochs > 0 and ep < warmup_epochs:
                return float(ep + 1) / float(max(1, warmup_epochs))
            decay_ratio = min(1.0, max(0.0, float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))))
            coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
            target_lr = min_lr + coeff * (lr - min_lr)
            return target_lr / max(lr, 1e-12)

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        lossf = nn.CrossEntropyLoss(label_smoothing=0.05)

        self.history = {"train_loss": [], "val_loss": [], "val_acc": [], "lr": []}

        for ep in range(epochs):
            self.net.train()
            perm = torch.randperm(len(X))
            epoch_loss = 0.0
            batches = 0

            for i in range(0, len(X), batch_size):
                b = perm[i:i + batch_size]
                # 1. Forward Pass
                preds = self.net(X[b])
                # 2. Calculate Loss
                loss = lossf(preds, Y[b])
                # 3. Backpropagation
                opt.zero_grad(set_to_none=True)
                loss.backward()
                # 4. Gradient Clipping
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), grad_clip)
                # 5. AdamW Weight Update
                opt.step()
                epoch_loss += loss.item()
                batches += 1

            # 6. Learning Rate Step
            current_lr = opt.param_groups[0]["lr"]
            scheduler.step()

            avg_train_loss = epoch_loss / max(batches, 1)
            self.history["train_loss"].append(round(avg_train_loss, 4))
            self.history["lr"].append(current_lr)

            # Periodic validation evaluation
            if ep % 10 == 9 or ep == epochs - 1:
                self.net.eval()
                with torch.no_grad():
                    val_preds = self.net(Xv)
                    v_loss = lossf(val_preds, Yv).item()
                    acc = (val_preds.argmax(1) == Yv).float().mean().item()
                self.history["val_loss"].append(round(v_loss, 4))
                self.history["val_acc"].append(round(acc, 4))
                if verbose:
                    print(f"epoch {ep+1:3d}/{epochs:3d}: train loss {avg_train_loss:.4f} | val loss {v_loss:.4f} | val accuracy {acc:.2%} | lr {current_lr:.6f}")

        self.save(optimizer=opt, scheduler=scheduler, step=epochs)
        return self.history

    @torch.no_grad()
    def predict(self, text):
        if self.net is None:
            return {"intent": "unknown", "confidence": 0.0}
        self.net.eval()
        feat = featurize(text).to(self.device)
        logits = self.net(feat.unsqueeze(0))[0]
        p = torch.softmax(logits, 0)
        conf, i = p.max(0)
        intent = self.labels[i] if conf >= self.threshold else "unknown"
        return {"intent": intent, "confidence": round(conf.item(), 3)}

    def evaluate(self, data):
        """Evaluate validation loss and accuracy on arbitrary (text, intent) dataset."""
        if self.net is None:
            return {"accuracy": 0.0, "loss": 0.0}
        self.net.eval()
        idx = {l: i for i, l in enumerate(self.labels)}
        known_data = [(t, y) for t, y in data if y in idx]
        if not known_data:
            return {"accuracy": 0.0, "loss": 0.0}
        X = torch.stack([featurize(t) for t, _ in known_data]).to(self.device)
        Y = torch.tensor([idx[y] for _, y in known_data], dtype=torch.long, device=self.device)
        lossf = nn.CrossEntropyLoss()
        with torch.no_grad():
            preds = self.net(X)
            loss = lossf(preds, Y).item()
            acc = (preds.argmax(1) == Y).float().mean().item()
        return {"accuracy": round(acc, 4), "loss": round(loss, 4), "samples": len(known_data)}

    def save(self, path=None, optimizer=None, scheduler=None, step=None):
        """Save model checkpoint including AdamW optimizer state and metadata."""
        if self.net is not None:
            save_path = Path(path) if path else self.path
            save_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "labels": self.labels,
                "state": self.net.state_dict(),
                "history": getattr(self, "history", {}),
            }
            if optimizer is not None:
                payload["optimizer_state"] = optimizer.state_dict()
            if scheduler is not None:
                payload["scheduler_state"] = scheduler.state_dict()
            if step is not None:
                payload["step"] = step
            torch.save(payload, save_path)

    def load(self, path=None, optimizer=None, scheduler=None):
        """Load model checkpoint with backward compatibility for legacy checkpoints and optional optimizer state."""
        load_path = Path(path) if path else self.path
        if not load_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {load_path}")
        ck = torch.load(load_path, map_location=self.device)
        self.labels = ck["labels"]
        self.net = Net(len(self.labels)).to(self.device)
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        if optimizer is not None and "optimizer_state" in ck and ck["optimizer_state"] is not None:
            optimizer.load_state_dict(ck["optimizer_state"])
        if scheduler is not None and "scheduler_state" in ck and ck["scheduler_state"] is not None:
            scheduler.load_state_dict(ck["scheduler_state"])
        if "history" in ck and isinstance(ck["history"], dict):
            self.history = ck["history"]
        return ck

    def train_on_validated_dataset(self, jsonl_path="training/intents.jsonl", **kwargs):
        """Train and self-improve on validated dataset file and report metrics."""
        dataset = load_data(jsonl_path)
        print(f"Loaded {len(dataset)} verified samples from {jsonl_path}. Starting AdamW training...")
        history = self.train(dataset, **kwargs)
        eval_metrics = self.evaluate(dataset)
        print(f"Self-improvement complete. Final accuracy: {eval_metrics['accuracy']:.2%}")
        return {"history": history, "evaluation": eval_metrics}

def load_data(jsonl="training/intents.jsonl"):
    data = [(t, y) for y, ts in SEED.items() for t in ts]
    p = Path(jsonl)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                r = json.loads(line)
                data.append((r["text"], r["intent"]))
    return data

if __name__ == "__main__":
    brain = AxenBrain()
    brain.train(load_data())
    for q in ["write me a react navbar", "integrate x^2", "find jobs for product designer",
              "make a pricing page layout", "open notes.txt"]:
        print(q, "->", brain.predict(q))
