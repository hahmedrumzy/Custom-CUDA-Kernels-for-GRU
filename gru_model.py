from sklearn.preprocessing import StandardScaler   # rescales data to mean 0, standard deviation 1
from data_features import feature_table, tickers   # the per-ETF feature tables built in data_features.py
import numpy                                        # (unused — numpy is imported again as np further down)
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split   # (random_split is unused — good: it would shuffle time)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # use the GPU if there is one

seq_len = 20    # each training example = a window of 20 consecutive trading days


# ---------------------------------------------------------------------------
# Dataset: turns one long table of days into overlapping 20-day windows
# ---------------------------------------------------------------------------
class GRUDataset(Dataset):
    def __init__(self, features, target, seq_len):
        self.X = torch.tensor(features, dtype=torch.float32)
        # all days' features → (days, features)  e.g. (~800, 22)
        self.y = torch.tensor(target, dtype=torch.float32).unsqueeze(1)
        # all days' targets → (days, 1)  (unsqueeze adds the "1" column)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len + 1
        # number of complete 20-day windows that fit, e.g. 100 days → 81 windows

    def __getitem__(self, i):
        x = self.X[i : i + self.seq_len]     # window i: days i … i+19 → (20, features)
        y = self.y[i + self.seq_len - 1]     # target = Amihud on the LAST day of the window → (1,)
        return x, y


# ---------------------------------------------------------------------------
# Data: one ETF, features vs target
# ---------------------------------------------------------------------------
table = feature_table["GLD"].dropna()
# GLD's feature table, dropping days with any missing value
# (the first ~100 days are dropped because the 100-day rolling features aren't defined yet)

feature_cols = [c for c in table.columns if c not in ("amihud", "cs_spread")]
# inputs = every column EXCEPT the two raw same-day values → 22 feature columns

X = table[feature_cols].to_numpy()     # inputs  → (days, 22)
y = table["amihud"].to_numpy()         # target  → (days,): that day's Amihud illiquidity

# ---------------------------------------------------------------------------
# Chronological split (no shuffling across time → no peeking at the future)
# ---------------------------------------------------------------------------
n = len(table)                          # total number of days
test_start = int(n * 0.8)               # last 20% of days = test set
val_start  = int(test_start * 0.85)     # last 15% of the remaining 80% = validation (~12% of all days)
                                        # → roughly 68% train / 12% validation / 20% test

X_train, y_train = X[:val_start],           y[:val_start]            # oldest days
X_val,   y_val   = X[val_start:test_start], y[val_start:test_start]  # middle days
X_test,  y_test  = X[test_start:],          y[test_start:]           # most recent days

# ---------------------------------------------------------------------------
# Scaling, using TRAIN statistics only (so validation/test info doesn't leak in)
# ---------------------------------------------------------------------------
x_scaler = StandardScaler().fit(X_train)                  # learns each feature's train mean and std
y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))   # same for the target (needs a 2D column)

X_train, X_val, X_test = (x_scaler.transform(a) for a in (X_train, X_val, X_test))
# apply the SAME train-based scaling to all three splits

y_train, y_val, y_test = (y_scaler.transform(a.reshape(-1, 1)).ravel()
                          for a in (y_train, y_val, y_test))
# scale the targets too; .reshape(-1, 1) → column for the scaler, .ravel() → back to 1D

# ---------------------------------------------------------------------------
# Datasets and loaders
# ---------------------------------------------------------------------------
train_ds = GRUDataset(X_train, y_train, seq_len)   # windows from the train days only
val_ds   = GRUDataset(X_val,   y_val,   seq_len)   # windows from the validation days only
test_ds  = GRUDataset(X_test,  y_test,  seq_len)   # windows from the test days only
# (windows never cross split boundaries, so each split loses its first 19 days as targets)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
# serves 32 windows at a time; shuffling WINDOWS is fine — each window keeps its days in order
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False)   # keep order so predictions line up with dates


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class TimeSeriesGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        # reads (batch size, time steps, features) and keeps a memory of size hidden_size
        self.out = nn.Linear(hidden_size, output_size)
        # turns the final memory into the prediction

    def forward(self, x):
        # x: (batch size, time steps, features)  e.g. (32, 20, 22)

        outputs, h_final = self.gru(x)
        # outputs: memory after EVERY day   → (batch size, time steps, hidden size)  e.g. (32, 20, 16)
        # h_final: memory after the last day → (layers, batch size, hidden size)    e.g. (1, 32, 16)  (unused)

        last = outputs[:, -1]
        # memory after day 20, for every window → (batch size, hidden size)  e.g. (32, 16)

        return self.out(last)
        # weighted sum of the 16 memory numbers + bias → (batch size, 1)  e.g. (32, 1)


xb, yb = next(iter(train_loader))   # grab one batch to check shapes
print(xb.shape, yb.shape)           # expect torch.Size([32, 20, 22]) and torch.Size([32, 1])


# ---------------------------------------------------------------------------
# Training with early stopping
# ---------------------------------------------------------------------------
import copy

torch.manual_seed(0)    # same random starting weights every run → reproducible results
model = TimeSeriesGRU(input_size=xb.shape[2],    # 22 features per day
                      hidden_size=16,            # 16-number memory
                      num_layers=1,
                      output_size=1).to(DEVICE)  # one prediction per window; move model to GPU/CPU
loss_fn = nn.MSELoss()                                       # mean squared error between prediction and target
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)    # updates the weights; learning rate 0.001

best_val, best_state, patience, bad_epochs = float("inf"), None, 10, 0
# best validation loss so far, the weights that achieved it,
# how many bad epochs to tolerate, and the current count of bad epochs

for epoch in range(200):                 # at most 200 passes over the training data
    model.train()                        # training mode
    train_loss = 0.0
    for xb, yb in train_loader:          # one batch of 32 windows at a time
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        pred = model(xb)                 # forward pass → (32, 1)
        loss = loss_fn(pred, yb)         # how wrong this batch was
        optimizer.zero_grad()            # clear last batch's gradients
        loss.backward()                  # backprop through time: compute gradients for every weight
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # cap gradient size → guards against exploding gradients
        optimizer.step()                 # update the weights
        train_loss += loss.item() * len(xb)   # add up loss weighted by batch size (last batch can be smaller)
    train_loss /= len(train_ds)          # average loss per training window

    model.eval()                         # evaluation mode
    val_loss = 0.0
    with torch.no_grad():                # no gradients needed → faster, less memory
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            val_loss += loss_fn(model(xb), yb).item() * len(xb)
    val_loss /= len(val_ds)              # average loss per validation window

    print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}")

    if val_loss < best_val:              # new best on validation → remember these weights
        best_val, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
    else:                                # no improvement
        bad_epochs += 1
        if bad_epochs >= patience:       # 10 epochs in a row without improvement → stop (early stopping)
            break

model.load_state_dict(best_state)
torch.save(model.state_dict(), "liquidity_gru.pt")  


# ---------------------------------------------------------------------------
# Test evaluation
# ---------------------------------------------------------------------------
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

model.eval()
preds = []
with torch.no_grad():
    for xb, yb in test_loader:                           # in date order (shuffle=False)
        preds.append(model(xb.to(DEVICE)).cpu().numpy())  # predictions back to the CPU as NumPy
preds = np.vstack(preds)                 # stack all batches → (test windows, 1)

pred_real = y_scaler.inverse_transform(preds).ravel()
# undo the target scaling → predictions in real Amihud units

true_real = y_scaler.inverse_transform(
    y_test[seq_len - 1:].reshape(-1, 1)).ravel()
# the true targets that line up with each test window (each window's last day),
# also converted back to real units

rmse = np.sqrt(mean_squared_error(true_real, pred_real))   # typical size of the error, in real units
r2 = r2_score(true_real, pred_real)                        # 1 = perfect, 0 = no better than predicting the average

# naive baseline: predict that today's value equals yesterday's
persist = np.sqrt(mean_squared_error(true_real[1:], true_real[:-1]))
print(f"GRU    RMSE {rmse:.3e}  R2 {r2:.3f}")
print(f"Naive  RMSE {persist:.3e}")
