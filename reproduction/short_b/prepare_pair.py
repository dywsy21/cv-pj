"""Export strong Q* and generate the two matched supervision caches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from deformation import Lattice, SHORT, Target, fit
from pair_data import (
    CLEAN, CHECKPOINT, ORACLE, PROFILE, WIDE, WORKER, arm_file, bound_array, emit, emit_json, file_sha,
    leaf, load_context, original_complete, original_raw, ready_file, source_xyz, xyz_sha,
)
from public_worker import Predictor, exclusive, points32


def check_ready(root, name, token):
    meta, file = ready_file(root,name),arm_file(root,name)
    if not meta.exists():
        return None
    data = json.loads(meta.read_text())
    assert data["token"] == token and data["checkpoint"] == CHECKPOINT
    assert file_sha(file) == data["array_file_sha256"]
    return data


def export(root, keys, metadata, sources):
    since = time.perf_counter()
    profile = WIDE/"field-profile.json"
    assert file_sha(profile) == PROFILE and file_sha(WIDE/"source/public_worker.py") == WORKER
    predictor = Predictor(profile)
    result = []
    for index, token in enumerate(keys,1):
        loc = leaf(root,token)
        with exclusive(loc/"qstar.lock"):
            reused = check_ready(loc,"qstar",token)
            if reused is not None:
                result.append(reused)
                continue
            start = time.perf_counter()
            bound = metadata[token]
            raw = original_raw(token,bound)
            all_clouds = source_xyz(token,sources)
            initial_parents = {k:xyz_sha(v) for k,v in all_clouds.items()}
            key = bound["partial_file_sha256"]
            loaded = time.perf_counter()
            roles = ("flow","zero_velocity") if index in (1,8) else ("flow",)
            generated = predictor.field_outputs(17,roles,raw,key,all_clouds)
            after = time.perf_counter()
            cloud = generated["flow"]
            digest = emit(arm_file(loc,"qstar"),cloud)
            row = {"token":token,"raw_pcd_sha256":key,"raw_xyz_sha256":bound["partial_xyz_sha256"],
                   "complete_sha256":bound["complete_file_sha256"],
                   "source_xyz_sha256": initial_parents,
                   "qstar_xyz_sha256":xyz_sha(cloud),"array_file_sha256":digest,"checkpoint":CHECKPOINT,
                   "zero_checked": "zero_velocity" in generated,"seconds_field":after-loaded,"seconds":time.perf_counter()-start}
            emit_json(ready_file(loc,"qstar"),row)
            result.append(row)
        if index in (1,8,32,64,128) or index % 128 == 0:
            print(json.dumps({"objects":index,"stage":"export","seconds":time.perf_counter()-since}),flush=True)
    receipt = {"objects":len(result),"elapsed":time.perf_counter()-since,"checkpoint":CHECKPOINT,
               "manifest_sha256":CLEAN,"gate_sha256":ORACLE,"records":result}
    emit_json(root/"qstar-complete.json",receipt)


def labels_one(job):
    from short_oracle import pointwise
    import torch

    torch.set_num_threads(1)
    origin,token,meta = job
    target = leaf(origin,token)
    path = ready_file(target,"qstar")
    deadline = time.monotonic()+1000
    while not path.exists():
        if (origin/"qstar.failed").exists() or time.monotonic()>=deadline:
            raise RuntimeError(f"Q* not provided for {token}")
        time.sleep(.25)
    with exclusive(target/"labels.lock"):
        ready = check_ready(target,"labels",token)
        if ready is not None:
            return ready
        start = time.perf_counter()
        baseline = check_ready(target,"qstar",token)
        initial = points32(bound_array(arm_file(target,"qstar"),baseline["array_file_sha256"]))
        raw = original_raw(token,meta)
        gt = original_complete(token,meta)
        a = pointwise(initial,gt)
        a_time = time.perf_counter()
        skeleton = Lattice(initial,raw)
        b, info = fit(skeleton,Target(skeleton,gt),SHORT)
        end = time.perf_counter()
        labels = np.ascontiguousarray(np.stack((a-initial,b-initial)),dtype=np.float32)
        assert labels.shape == (2,16384,3) and np.isfinite(labels).all()
        assert np.linalg.norm(labels[0],axis=1).max() < .028801 and np.linalg.norm(labels[1],axis=1).max() < .032001
        digest = emit(arm_file(target,"labels"),labels)
        meta_out = {
            "token":token, "checkpoint":CHECKPOINT, "qstar_xyz_sha256":baseline["qstar_xyz_sha256"],
            "gt_pcd_sha256":meta["complete_file_sha256"],"raw_pcd_sha256":meta["partial_file_sha256"],
            "array_file_sha256":digest,"labels_xyz_sha256":{r:xyz_sha(d) for r,d in zip(("A","B"),labels,strict=True)},
            "a_seconds_from_start":a_time-start,"b_seconds":end-a_time,
            "max_delta":np.linalg.norm(labels,axis=2).max(axis=1).tolist(),
            "fit_nodes":info["nodes"],"b_preserved_PCD_neighbors":info["protected_pre_mls_rows"]
        }
        emit_json(ready_file(target,"labels"),meta_out)
        return meta_out


def teach(root,keys,meta,workers):
    since = time.perf_counter()
    jobs=((root,t,meta[t]) for t in keys)
    result=[]
    with ProcessPoolExecutor(workers) as pool:
        for index,row in enumerate(pool.map(labels_one,jobs),1):
            result.append(row)
            if index in (1,8,32,64,128) or index%128==0:
                print(json.dumps({"objects":index,"stage":"labels","seconds":time.perf_counter()-since}),flush=True)
    receipt={"objects":len(result),"elapsed":time.perf_counter()-since,"manifest_sha256":CLEAN,
             "checkpoint":CHECKPOINT,"gate_sha256":ORACLE,"records":result}
    emit_json(root/"labels-complete.json",receipt)


def main(args):
    root=args.output.resolve()
    root.mkdir(exist_ok=True)
    keys, meta, source = load_context()
    if args.phase=="export":
        export(root,keys,meta,source)
    else:
        teach(root,keys,meta,args.workers)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("export","labels"),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    main(p.parse_args())
