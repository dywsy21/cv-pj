"""Train a fixed-budget spatial residual CFM with one of two prepared displacement targets."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from frontier_fm import objective as matched
from frontier_fm.geometry import build_geometry
from frontier_fm.model import integrate
from pair_data import (
    CHECKPOINT, CLEAN, WIDE, arm_file, bound_array, emit_json, file_sha, leaf, load_context, original_complete,
    original_raw, ready_file, source_xyz, xyz_sha,
)
from pcn_experiment.data import sample_partial
from pcn_experiment.runtime import autocast_context
from spatial_fm.model import SpatialConfig, SpatialVelocity
from spatial_fm.objective import BoundObservation


SEED = 17
BATCH = 8
STEPS = 1280
RECIPE = Path("STUDENT-RECIPE.json")


class PairData(Dataset):
    def __init__(self, root, keys, metadata, sources, role):
        self.root, self.keys, self.metadata, self.sources, self.role = root, keys, metadata, sources, role

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        token = self.keys[index]
        loc = leaf(self.root,token)
        qi = json.loads(ready_file(loc,"qstar").read_text())
        li = json.loads(ready_file(loc,"labels").read_text())
        identity = self.metadata[token]
        assert qi["checkpoint"] == li["checkpoint"] == CHECKPOINT and qi["token"] == li["token"] == token
        assert qi["qstar_xyz_sha256"] == li["qstar_xyz_sha256"]
        assert qi["raw_pcd_sha256"] == li["raw_pcd_sha256"] == identity["partial_file_sha256"]
        assert li["gt_pcd_sha256"] == identity["complete_file_sha256"]
        q = bound_array(arm_file(loc,"qstar"),qi["array_file_sha256"])
        labels = bound_array(arm_file(loc,"labels"),li["array_file_sha256"])
        label = labels[self.role]
        assert q.shape == label.shape == (16384,3) and q.dtype == label.dtype == np.float32
        assert xyz_sha(q) == qi["qstar_xyz_sha256"] and xyz_sha(label) == li["labels_xyz_sha256"]["AB"[self.role]]
        p = original_raw(token,identity)
        g = original_complete(token,identity)
        cloud = source_xyz(token,self.sources,qi["source_xyz_sha256"])
        values = tuple(cloud[name] for name in ("symm","x","z","xz","simba"))
        rng = np.random.default_rng(np.random.SeedSequence([SEED,int(qi["raw_pcd_sha256"][:16],16)]))
        x, mask, _ = sample_partial(p,rng)
        return q,x,mask,values,g,label


def state_sha(state):
    h = hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode()+b"\0")
        h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def atomic_save(path, payload):
    tmp = path.with_name(f".{path.name}.pending")
    with tmp.open("wb") as stream:
        torch.save(payload,stream)
        stream.flush()
    tmp.replace(path)


def to_device(batch, device):
    q,x,m,sources,gt,target = batch
    copied = [value.to(device,non_blocking=True) for value in (q,x,m,gt,target,*sources)]
    return (*copied[:5],tuple(copied[5:]))


def initialize(device):
    profile = json.loads((WIDE/"field-profile.json").read_text())
    spec = profile["checkpoints"]["17"]
    weight = Path(spec["path"])
    assert file_sha(weight) == CHECKPOINT == spec["sha256"]
    state = torch.load(weight,map_location="cpu",weights_only=True)
    assert state["step"] == 36200 and state["metadata"]["seed"] == SEED
    config = SpatialConfig(**state["metadata"]["field"])
    net = SpatialVelocity(config).to(device)
    net.load_state_dict(state["model"],strict=True)
    with torch.no_grad():
        for head in (net.velocity,net.added_velocity):
            if head is not None:
                for parameter in head.parameters():
                    parameter.zero_()
    return net,state_sha(net.state_dict())


@torch.inference_mode()
def test_zero(student,data,device):
    q,x,m,gt,y,s = to_device(torch.utils.data.default_collate([data[0]]),device)
    geometry = build_geometry(q,x,m,s,"triton",1024)
    with autocast_context(device,"bfloat16"):
        field = student.condition(geometry,q,x,m,s)
        count = 0

        def observe(position,t,source,condition):
            nonlocal count
            count += 1
            return student(position,t,source,condition)

        pulled = integrate(observe,q,field,nfe=4,solver="euler",gain=0.)
    assert count == 4 and torch.equal(pulled.view(torch.int32),q.view(torch.int32))
    return {"qstar_sha256":xyz_sha(q[0].cpu().numpy()),"zero_sha256":xyz_sha(pulled[0].cpu().numpy()),
            "zero_velocity_actual_calls":count}


def main(args):
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected exactly one assigned GPU")
    if args.stop_after is not None and not args.smoke:
        raise ValueError("Production uses its fixed 1,280 steps")
    keylist,meta,sources = load_context()
    receipt_hashes = {}
    if not args.smoke:
        for name in ("qstar","labels"):
            path = args.input/f"{name}-complete.json"
            value = json.loads(path.read_text())
            assert value["objects"] == 5120 and value["manifest_sha256"] == CLEAN and value["checkpoint"] == CHECKPOINT
            assert [r["token"] for r in value["records"]] == keylist
            receipt_hashes[name] = file_sha(path)
    else:
        keylist = keylist[:8]
        assert all(ready_file(leaf(args.input,t),"labels").is_file() for t in keylist)
    args.output.mkdir(exist_ok=True)
    config = json.loads(RECIPE.read_text())
    assert config["carrier"].endswith(CHECKPOINT)
    device = torch.device("cuda")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model, init_hash = initialize(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.000085,weight_decay=.01,fused=True)
    env = {"role":args.role,"seed":SEED,"identity":file_sha(RECIPE),"source":file_sha(Path(__file__)),
           "frozen_carrier_sha256":CHECKPOINT,"common_initialized_state_sha256":init_hash,
           "regime":"smoke" if args.smoke else "production","objects":len(keylist),"cache_receipts":receipt_hashes,
           "torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(0)}
    output = args.output/"last.pt"
    step = 0
    if args.resume:
        state = torch.load(output,map_location=device,weights_only=True)
        assert state["identity"] == env
        model.load_state_dict(state["model"],strict=True)
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        torch.set_rng_state(state["cpu_rng"].cpu())
        torch.cuda.set_rng_state(state["cuda_rng"].cpu())
    elif output.exists():
        raise FileExistsError(output)
    total_steps = 4 if args.smoke else STEPS
    boundary = min(total_steps,args.stop_after) if args.stop_after is not None else total_steps
    if step >= boundary:
        raise ValueError("Requested stopping step must advance the optimizer")
    dataset = PairData(args.input,keylist,meta,sources,"AB".index(args.role))
    recipe = argparse.Namespace(**config["objective"])
    lines = (args.output/"train-events.jsonl").open("a",buffering=1)
    began = monotonic()

    def record(row):
        row = {**row,"wall_seconds_this_process":monotonic()-began}
        text = json.dumps(row,allow_nan=False)
        lines.write(text+"\n")
        print(text,flush=True)

    record({"event":"resume" if args.resume else "fresh","starting_step":step,"identity":env})
    generator = torch.Generator(device=device)
    while step < boundary:
        epoch,width = divmod(step,len(dataset)//BATCH)
        order = np.random.default_rng(SEED+epoch).permutation(len(dataset))[width*BATCH:]
        loader = DataLoader(dataset,batch_size=BATCH,sampler=order.tolist(),num_workers=args.workers,
                            pin_memory=True,persistent_workers=args.workers>0)
        for batch in loader:
            sample_ids = order[:8]
            order = order[8:]
            q,x,m,gt,target,s = to_device(batch,device)
            generator.manual_seed(SEED*1000003+step)
            lr = .0000085+(.000085-.0000085)*.5*(1+math.cos(math.pi*step/total_steps))
            opt.param_groups[0]["lr"] = lr
            wrapped = BoundObservation(model,q,x,m,s)
            opt.zero_grad(set_to_none=True)
            # Keep upstream endpoint and random-time terms identical. Only the
            # prepared velocity target for this arm replaces short_displacement.
            with patch.object(matched,"short_displacement",return_value=target):
                loss, stats = matched.training_loss(wrapped,q,x,m,s,gt,recipe,generator,
                                                    f_temperature=config["f_temperature"])
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Nonfinite loss at optimizer step {step}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.)
            if not bool(torch.isfinite(grad)):
                raise RuntimeError(f"Nonfinite gradient at optimizer step {step}")
            opt.step()
            step += 1
            if step <= 4 or step % 32 == 0 or step == boundary:
                record({"event":"step","step":step,"epoch_index":epoch,"batch_roster_indices":sample_ids.tolist(),
                    "time_seed":SEED*1000003+step-1,"lr":lr,
                    "metrics":dict(zip(("total","cfm","cd","f_miss","smooth","target_rms","other","far_band"),stats.tolist(),strict=True)),
                    "gradient_norm":float(grad.detach()),"gpu_max_allocated":torch.cuda.max_memory_allocated()})
            if step % 160 == 0 or step == boundary:
                atomic_save(output,{"identity":env,"model":model.state_dict(),"optimizer":opt.state_dict(),
                                    "step":step,"field_config":config,"cpu_rng":torch.get_rng_state(),
                                    "cuda_rng":torch.cuda.get_rng_state()})
            if step >= boundary:
                break
        del loader
    zero = test_zero(model.eval(),dataset,device)
    result = {"identity":env,"actual_step":step,"checkpoint_sha256":file_sha(output),"zero_proof":zero,
              "complete":step == total_steps,"wall_seconds_this_process":monotonic()-began}
    path = args.output/f"completed-step-{step:04d}.json"
    emit_json(path,result)
    record({"event":"finish",**result})
    lines.close()


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--role",choices=("A","B"),required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--stop-after",type=int)
    main(p.parse_args())
