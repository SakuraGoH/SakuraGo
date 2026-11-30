import shutil

from sakura.config import load_config
from sakura.selfplay import run_selfplay


def main():
    cfg = load_config("configs/sakura_19x19.yaml")
    cfg["run"]["data_dir"] = "/root/autodl-tmp/test_sp_engine"
    cfg["selfplay"].update(workers=1, nn_servers=1, max_batch=16, games=1,
                           board_sizes={"19x19": 1.0}, handicap_prob=0.0,
                           sgf_games_per_file=10)
    cfg["search"].update(visit_center=2, visit_radius=1, visit_decay=2.0, noise_prob=0.0)
    shutil.rmtree(cfg["run"]["data_dir"], ignore_errors=True)
    print(run_selfplay(cfg, "runs/sakura19/models/best.pt", 1, 0, workers=1, device="cuda"))


if __name__ == "__main__":
    main()
