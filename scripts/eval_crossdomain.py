import sys, torch, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, ".")

from src.models import create_model

device = torch.device("cuda")
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3,1,1)
std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3,1,1)

def load_model(ckpt_path):
    m = create_model({"pretrained": True, "num_classes": 2}, device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m

def predict_dir(model, img_dir, label):
    all_probs = []
    all_labels = []
    batch = []
    paths = sorted(Path(img_dir).glob("*.jpg"))
    for p in paths:
        img = cv2.imread(str(p))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = np.transpose(img, (2,0,1))
        img = (img - mean) / std
        batch.append(img)
        all_labels.append(label)
        if len(batch) == 64:
            t = torch.from_numpy(np.stack(batch)).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(t), dim=1)[:, 1]
            all_probs.append(probs.cpu().numpy())
            batch = []
    if batch:
        t = torch.from_numpy(np.stack(batch)).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(t), dim=1)[:, 1]
        all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs), np.array(all_labels)

# Load both models
sup_model = load_model("checkpoints/best.pt")
unsup_model = load_model("checkpoints/unsupervised/best.pt")

data_root = "data/processed/celeb_df"

# Get predictions
sp_real, sl_real = predict_dir(sup_model, data_root + "/real", 0)
sp_fake, sl_fake = predict_dir(sup_model, data_root + "/fake", 1)
up_real, ul_real = predict_dir(unsup_model, data_root + "/real", 0)
up_fake, ul_fake = predict_dir(unsup_model, data_root + "/fake", 1)

s_probs = np.concatenate([sp_real, sp_fake])
s_labels = np.concatenate([sl_real, sl_fake])
u_probs = np.concatenate([up_real, up_fake])
u_labels = np.concatenate([ul_real, ul_fake])

# Compute metrics
from sklearn.metrics import roc_auc_score, accuracy_score

print("="*50)
print("CROSS-DOMAIN EVALUATION")
print("Train: FF++ C23  ->  Test: Celeb-DF v2")
print("="*50)
print(f"Test samples: {len(s_labels)} ({len(sl_real)} real + {len(sl_fake)} fake)")
print()

print("Supervised model (checkpoints/best.pt):")
s_acc = accuracy_score(s_labels, (s_probs >= 0.5).astype(int))
s_auc = roc_auc_score(s_labels, s_probs)
print(f"  Accuracy: {s_acc*100:.1f}%")
print(f"  AUC:      {s_auc:.4f}")
print()

print("Unsupervised model (checkpoints/unsupervised/best.pt):")
u_acc = accuracy_score(u_labels, (u_probs >= 0.5).astype(int))
u_auc = roc_auc_score(u_labels, u_probs)
print(f"  Accuracy: {u_acc*100:.1f}%")
print(f"  AUC:      {u_auc:.4f}")
print()

print("M4 threshold: AUC > 0.70")
print(f"Supervised:   {'PASS' if s_auc > 0.70 else 'FAIL'} ({s_auc:.4f})")
print(f"Unsupervised: {'PASS' if u_auc > 0.70 else 'FAIL'} ({u_auc:.4f})")
