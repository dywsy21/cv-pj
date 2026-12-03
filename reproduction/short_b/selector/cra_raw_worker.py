"""Use the released CRA model in the isolated Backbone CUDA runtime."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    sys.path.insert(0, str(args.backbone.resolve(strict=True)))
    from predict_raw_batches import predict, read_request, write_result
    from reproduce import load_model

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with redirect_stdout(sys.stderr):
        model, _ = load_model("cra")

    for line in sys.stdin:
        try:
            request = json.loads(line)
            raw, tokens = read_request(Path(request["input"]))
            points = predict(model, raw, tokens, device="cuda", seed=args.seed,
                             batch_size=8, pad_anchor_batch=True)
            output = Path(request["output"])
            write_result(output, points)
            reply = {"output": str(output), "objects": len(points)}
        except (OSError, ValueError, KeyError, TypeError) as error:
            reply = {"error": str(error)}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
