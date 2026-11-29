import os

from sakura.config import load_config
from sakura.train import train


def main():
    cfg = load_config("configs/sakura_19x19.yaml")
    device = "cuda" if os.environ.get("SMOKE_CUDA") else "cpu"
    cfg["run"].update(data_dir="runs/traintest/data", model_dir="runs/traintest/models",
                      log_dir="runs/traintest/logs", device=device)
    cfg["train"].update(batch_size=2, num_workers=0, steps=1)
    os.makedirs("runs/traintest/models", exist_ok=True)
    print(train(cfg, "runs/sakura19/data/manifest.json",
                "runs/sakura19/models/best.pt", 1, 0, device=device))


if __name__ == "__main__":
    main()
