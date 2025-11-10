import argparse, os, torch
from torch import nn, optim
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from .dataset import make_loaders
from .models import get_model

os.makedirs("checkpoints", exist_ok=True)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        prob_fake = torch.softmax(logits, dim=1)[:,1].cpu()
        ys.extend(y.tolist()); ps.extend(prob_fake.tolist())
    import numpy as np
    y_true, y_prob = map(lambda a: np.array(a), (ys, ps))
    y_pred = (y_prob >= 0.5).astype(int)
    return dict(
        auc=roc_auc_score(y_true, y_prob),
        acc=accuracy_score(y_true, y_pred),
        f1 =f1_score(y_true, y_pred),
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=0)  # Windows safe
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tl, vl, te, classes = make_loaders(args.data_root, args.batch_size, args.workers, args.img_size)

    model = get_model(args.model, num_classes=len(classes), pretrained=True).to(device)
    crit = nn.CrossEntropyLoss()
    opt  = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_auc = 0.0
    for epoch in range(1, args.epochs+1):
        model.train(); running = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); logits = model(x)
            loss = crit(logits, y); loss.backward(); opt.step()
            running += loss.item()*x.size(0)

        train_loss = running/len(tl.dataset)
        val = evaluate(model, vl, device)
        print(f"Epoch {epoch:02d} | loss {train_loss:.4f} | Val AUC {val['auc']:.4f} ACC {val['acc']:.4f} F1 {val['f1']:.4f}")

        if val["auc"] > best_auc:
            best_auc = val["auc"]
            ckpt = f"checkpoints/best_auc_{best_auc:.4f}.pt"
            torch.save(model.state_dict(), ckpt)
            print(f"✅ Saved checkpoint: {ckpt}")

    test = evaluate(model, te, device)
    print("TEST:", test)

if __name__ == "__main__":
    main()
