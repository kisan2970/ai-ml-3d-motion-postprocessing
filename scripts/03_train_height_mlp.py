# scripts/03_train_height_mlp.py
# 강의 Week 9, 53쪽: Raw 데이터 -> MLP -> Height 수정 데이터
# 입력: data/processed/{base}_raw.npy (T,33,3),  정답: data/processed/{base}_target.npy (T,33,3)
# 프레임 1개(33관절 x 3 = 99값)를 넣으면 보정된 99값을 출력하는 MLP. (p3_train_mlp.py 와 같은 구성)

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "output"
MODEL_DIR = ROOT / "checkpoints"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BASE = "mixkit_725"
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
VAL_RATIO = 0.2


class HeightMLP(nn.Module):
    def __init__(self, input_size=33 * 3, output_size=33 * 3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_size)
        )

    def forward(self, x):
        return self.network(x)


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset (같은 프레임끼리 입력/정답이 대응)
    raw = np.load(DATA_DIR / f"{BASE}_raw.npy").astype(np.float32)        # (T,33,3)
    target = np.load(DATA_DIR / f"{BASE}_target.npy").astype(np.float32)  # (T,33,3)
    T = len(raw)
    X = raw.reshape(T, 99)
    Y = target.reshape(T, 99)

    # 동영상 1개 → 시간 순서로 나눈다: 앞 80% 학습, 뒤 20% 검증 (프레임이 섞이지 않음)
    split = int(T * (1 - VAL_RATIO))
    X_train, Y_train = X[:split], Y[:split]
    X_val, Y_val = X[split:], Y[split:]
    print(f"Frames: {T}  Train: {X_train.shape}  Val: {X_val.shape}")

    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train))
    val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(Y_val))

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    model = HeightMLP().to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()

            pred = model(x)
            loss = criterion(pred, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)

        # Validation
        model.eval()
        val_loss = 0.0
        val_abs = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)

                pred = model(x)
                loss = criterion(pred, y)

                val_loss += loss.item() * len(y)
                val_abs += (pred - y).abs().sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)
        val_mae_cm = val_abs / Y_val.size * 100

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Val MAE: {val_mae_cm:.2f} cm"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_height_mlp.pth"
            )

    print("\nTraining completed.")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Raw as-is (no correction) Val MAE: {np.abs(X_val - Y_val).mean() * 100:.2f} cm")

    # 전체 프레임 예측 저장 → 04_visualize_height.py 에서 사용
    model.load_state_dict(torch.load(MODEL_DIR / "best_height_mlp.pth", map_location=device, weights_only=True))
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X).to(device)).cpu().numpy().reshape(T, 33, 3)
    np.save(OUTPUT_DIR / f"{BASE}_pred.npy", pred)
    print(f"Saved prediction: {OUTPUT_DIR / f'{BASE}_pred.npy'}  {pred.shape}")


if __name__ == "__main__":
    main()
