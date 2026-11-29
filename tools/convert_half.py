import shutil
import sys

import torch


def main(path: str) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ckpt["model"] = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
                     for k, v in ckpt["model"].items()}
    shutil.copyfile(path, path + ".fp32.bak")
    torch.save(ckpt, path)
    print("converted", path, "to fp16")


if __name__ == "__main__":
    main(sys.argv[1])
