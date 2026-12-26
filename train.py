# Run in a Kaggle notebook (GPU on) with the "asl-signs" competition data attached.
# Outputs: model.onnx, labels.json
import glob, json, numpy as np, pandas as pd, torch, torch.nn as nn
from joblib import Parallel, delayed

ROOT = glob.glob('/kaggle/input/**/train.csv', recursive=True)[0].rsplit('/', 1)[0]
T, POSE = 32, [0, 11, 12, 13, 14, 15, 16]
df = pd.read_csv(f'{ROOT}/train.csv')
lab = json.load(open(f'{ROOT}/sign_to_prediction_index_map.json'))

def load(path):
    d = pd.read_parquet(f'{ROOT}/{path}', columns=['frame','type','landmark_index','x','y'])
    frames = np.sort(d.frame.unique())
    out = np.zeros((len(frames), 49, 2), np.float32)
    for kind, start, ids in [('left_hand',0,range(21)), ('right_hand',21,range(21)), ('pose',42,POSE)]:
        s = d[d.type == kind]
        for j, i in enumerate(ids):
            p = s[s.landmark_index == i]
            out[np.searchsorted(frames, p.frame), start+j] = np.nan_to_num(p[['x','y']].values)
    out[..., 0] *= 0.75   # assumes portrait 3:4 recordings; scale augmentation covers error
    return out[np.linspace(0, len(out)-1, T).round().astype(int)]

X = torch.from_numpy(np.stack(Parallel(n_jobs=-1)(delayed(load)(p) for p in df.path)))
y = torch.tensor(df.sign.map(lab).values)

# Split by signer so that test people are never seen in training
ids = np.random.RandomState(0).permutation(df.participant_id.unique())
test = df.participant_id.isin(ids[:3]).values
val = df.participant_id.isin(ids[3:5]).values
tr = np.where(~(test | val))[0]

MIRROR = list(range(21,42)) + list(range(21)) + [42,44,43,46,45,48,47]

def augment(x):
    present = (x.abs().sum(-1, keepdim=True) > 0)
    n = len(x); dev = x.device
    if np.random.rand() < 0.5:
        x = x[:, :, MIRROR] * torch.tensor([-1., 1.], device=dev)
        present = present[:, :, MIRROR]
    x = x * (1 + 0.2*(2*torch.rand(n,1,1,2, device=dev)-1))
    x = x + 0.05*torch.randn(n,1,1,2, device=dev) + 0.003*torch.randn_like(x)
    x = x * present
    # random speed / trimming
    a = torch.rand(n, device=dev)*0.15; b = 1 - torch.rand(n, device=dev)*0.15
    idx = (a[:,None] + (b-a)[:,None]*torch.linspace(0,1,T,device=dev)) * (T-1)
    return x[torch.arange(n, device=dev)[:,None], idx.round().long()]

class Block(nn.Module):
    def __init__(s, d=192, h=4):
        super().__init__(); s.h = h
        s.n1, s.n2, s.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        s.conv = nn.Conv1d(d, d, 7, padding=3, groups=d)
        s.qkv, s.proj = nn.Linear(d, 3*d), nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d,2*d), nn.GELU(), nn.Dropout(0.2), nn.Linear(2*d,d))
        s.drop = nn.Dropout(0.2)
    def forward(s, x):
        x = x + s.drop(s.conv(s.n1(x).transpose(1,2)).transpose(1,2))
        B, L, D = x.shape
        q, k, v = s.qkv(s.n2(x)).reshape(B, L, 3, s.h, D//s.h).permute(2,0,3,1,4)
        att = (q @ k.transpose(-1,-2) / (D//s.h)**0.5).softmax(-1)
        x = x + s.drop(s.proj((att @ v).transpose(1,2).reshape(B, L, D)))
        return x + s.drop(s.ff(s.n3(x)))

class Net(nn.Module):
    def __init__(s, d=192):
        super().__init__()
        s.stem = nn.Linear(49*2*2, d)
        s.pos = nn.Parameter(torch.zeros(1, T, d))
        s.blocks = nn.Sequential(*[Block(d) for _ in range(4)])
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, len(lab)))
    def forward(s, x):   # normalisation lives in the model, so the website can't drift from it
        present = (x.abs().sum(-1, keepdim=True) > 0).float()
        sh = x[:, :, 43:45]
        center = sh.mean((1,2), keepdim=True)
        scale = (sh[:, :, 0] - sh[:, :, 1]).norm(dim=-1).mean(1).clamp(min=0.05)
        x = (x - center) / scale[:, None, None, None] * present
        v = torch.cat([x[:, 1:] - x[:, :-1], x[:, :1]*0], 1)
        f = torch.cat([x, v], -1).flatten(2)
        return s.head(s.blocks(s.stem(f) + s.pos).mean(1))

dev = 'cuda'
net = Net().to(dev)
EPOCHS, BS = 60, 256
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, epochs=EPOCHS, steps_per_epoch=len(tr)//BS)

@torch.no_grad()
def accuracy(mask):
    net.eval(); i = np.where(mask)[0]
    return sum((net(X[b].to(dev)).argmax(1).cpu() == y[b]).sum().item()
               for b in np.array_split(i, len(i)//BS + 1)) / len(i)

best = 0
for ep in range(EPOCHS):
    net.train(); np.random.shuffle(tr)
    for k in range(len(tr)//BS):
        b = tr[k*BS:(k+1)*BS]
        loss = nn.functional.cross_entropy(net(augment(X[b].to(dev))), y[b].to(dev), label_smoothing=0.1)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    a = accuracy(val); print(ep, round(a, 4))
    if a > best: best = a; torch.save(net.state_dict(), 'best.pt')

net.load_state_dict(torch.load('best.pt'))
print('Accuracy on unseen signers:', accuracy(test))
torch.onnx.export(net.cpu().eval(), torch.zeros(1,T,49,2), 'model.onnx',
                  input_names=['x'], output_names=['logits'], opset_version=17, dynamo=False)
json.dump([w for w, _ in sorted(lab.items(), key=lambda t: t[1])], open('labels.json','w'))