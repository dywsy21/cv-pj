"""Run fixed public-track point completion from opaque PCD names and raw content hashes."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np


SEEDS = (17, 29, 43)
ROLES = ('prior', 'zero_velocity', 'flow')
TARGETS = tuple(f'{role}-s{seed}' for seed in SEEDS for role in ROLES)
SOURCE_ORDER = ('q', 'symm', 'x', 'z', 'xz', 'simba')
INPUT_KEY = 'deployment/raw-pcd-sha256'
SHA = re.compile(r'[0-9a-f]{64}\Z')
ALIAS = re.compile(r'scan-[0-9]{4}\.pcd\Z')


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def xyz_sha(points):
    return hashlib.sha256(points.tobytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def encode_json(payload):
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def require_plain(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected a regular file: {path.name}')


def atomic_file(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix='.pending-', delete=False) as stream:
            pending = Path(stream.name)
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def bind_json(path, payload):
    value = encode_json(payload)
    if not path.exists():
        atomic_file(path, lambda stream: stream.write(value))
    require_plain(path)
    if path.read_bytes() != value:
        raise ValueError(f'Receipt changed: {path.name}')


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def points32(array):
    if (array.dtype != np.dtype('<f4') or array.shape != (16384, 3)
            or not array.flags.c_contiguous or not np.isfinite(array).all()):
        raise ValueError('Expected a finite C-contiguous FP32 [16384,3] cloud')
    return array


def exact(first, second):
    return np.array_equal(first.view(np.uint32), second.view(np.uint32))


def input_rows(path):
    require_plain(path)
    with path.open(newline='', encoding='utf-8') as stream:
        manifest = csv.DictReader(stream)
        if manifest.fieldnames != ['file', 'raw_pcd_sha256']:
            raise ValueError('Supply an anonymous two-column manifest')
        rows = []
        for row in manifest:
            if set(row) != {'file', 'raw_pcd_sha256'}:
                raise ValueError('Each anonymous row must have exactly two columns')
            rows.append((row['file'], row['raw_pcd_sha256']))
    if not rows or len({name for name, _ in rows}) != len(rows):
        raise ValueError('Input aliases must be unique and the manifest must be nonempty')
    for name, digest in rows:
        if not isinstance(name, str) or not isinstance(digest, str) or not ALIAS.fullmatch(name) or not SHA.fullmatch(digest):
            raise ValueError('Malformed anonymous input alias or SHA-256')
        raw = path.parent / name
        require_plain(raw)
        if file_sha(raw) != digest:
            raise ValueError(f'Raw bytes changed for {name}')
    return rows


def verify_file(record):
    path = Path(record['path'])
    if not path.is_absolute() or not SHA.fullmatch(record['sha256']) or file_sha(path) != record['sha256']:
        raise ValueError(f'Frozen file changed: {path.name}')
    return path


def stable_function_hash(function):
    return file_sha(inspect.getsourcefile(inspect.unwrap(function)))


def read_bundle(path, expected):
    require_plain(path)
    with np.load(path, allow_pickle=False) as archive:
        stamp = json.loads(archive['receipt'].item())
        if any(stamp[key] != value for key, value in expected.items()):
            raise ValueError(f'Cache identity changed at {path.name}')
        if set(archive.files) != set(stamp['cloud_sha256']) | {'receipt'}:
            raise ValueError(f'Unexpected point arrays at {path.name}')
        clouds = {key: points32(archive[key]) for key in stamp['cloud_sha256']}
    if {key: xyz_sha(value) for key, value in clouds.items()} != stamp['cloud_sha256']:
        raise ValueError(f'Cached coordinate hash changed at {path.name}')
    return clouds, stamp


def write_bundle(path, clouds, stamp):
    payload = {**stamp, 'cloud_sha256': {key: xyz_sha(points32(value)) for key, value in clouds.items()}}
    atomic_file(path, lambda stream: np.savez(stream, **clouds, receipt=np.asarray(encode_json(payload).decode())))
    return clouds, payload


class Predictor:
    def __init__(self, profile_path):
        self.profile = read_json(profile_path)
        profile = self.profile
        if (profile['schema'] != 1 or profile['input_key'] != INPUT_KEY or profile['sampling_seed'] != 17
                or tuple(profile['source_order']) != SOURCE_ORDER or profile['nfe'] != 4
                or profile['solver'] != 'euler' or profile['postprocessing']['steps'] != 3
                or profile['precision'] != 'bfloat16' or set(profile['checkpoints']) != set(map(str, SEEDS))):
            raise ValueError('Profile does not identify the registered public six-source recipe')
        self.identity = file_sha(profile_path)
        self.provider_path = verify_file(profile['provider'])
        self.profile_source = profile['code']
        self.parent_snapshot = profile.get('validation_parent_snapshot')
        if self.parent_snapshot is not None and profile.get('scope') != 'validation-rehearsal':
            raise ValueError('Published inventory snapshots are scoped to validation rehearsal')
        self.post_path = verify_file(profile['postprocessing'])
        self.weights = {seed: verify_file(profile['checkpoints'][str(seed)]) for seed in SEEDS}
        if len({profile['checkpoints'][str(seed)]['sha256'] for seed in SEEDS}) != 3:
            raise ValueError('Each training seed requires a separate frozen checkpoint')
        root = Path(profile['cache_root'])
        if not root.is_absolute():
            raise ValueError('Content cache root must be absolute')
        self.cache = root / self.identity
        self.models = {}
        self.provider = None
        self.device = None
        self.stats = {'native_parent_builds': 0, 'verified_validation_parents': 0, 'parent_cache_hits': 0,
                      'velocity_calls': 0, 'role_cache_hits': 0}

    def gpu(self):
        import torch

        if self.device is None:
            torch.set_num_threads(1)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            if not torch.cuda.is_available():
                raise RuntimeError('A cold native request needs the allocated CUDA runtime')
            self.device = torch.device('cuda')
            if torch.cuda.get_device_name(self.device) != self.profile['runtime']['gpu'] or torch.__version__ != self.profile['runtime']['torch']:
                raise ValueError('CUDA runtime differs from the frozen profile')
        return torch

    def mls(self, prior):
        from redistribute import redistribute

        if stable_function_hash(redistribute) != self.profile['postprocessing']['sha256']:
            raise ValueError('The imported MLS source differs from the frozen file')
        return points32(redistribute(prior, steps=3))

    def native_clouds(self, key, raw):
        torch = self.gpu()
        from frontier_fm.providers import create

        if stable_function_hash(create) != self.profile_source['provider_composer_sha256']:
            raise ValueError('The imported native provider composer changed')
        with torch.inference_mode():
            if self.provider is None:
                self.provider = create(read_json(self.provider_path), self.device)
            values = self.provider((raw,), (f'deployment/{key}',))
        if len(values) != len(SOURCE_ORDER) or any(value.shape != (1, 16384, 3) for value in values):
            raise ValueError('Expected one set of six native condition clouds')
        self.stats['native_parent_builds'] += 1
        return {name: points32(value[0]) for name, value in zip(SOURCE_ORDER, values, strict=True)}

    def validation_clouds(self, key, raw):
        archive_path = verify_file(self.parent_snapshot[key])
        with np.load(archive_path, allow_pickle=False) as archive:
            if archive['raw_xyz_sha256'].item() != xyz_sha(raw):
                raise ValueError('Signed validation parents use different raw XYZ')
            clouds = {name: points32(archive[name]) for name in SOURCE_ORDER}
            if tuple(archive['clouds_sha256'].tolist()) != tuple(map(xyz_sha, clouds.values())):
                raise ValueError('Signed validation parent coordinates changed')
        self.stats['verified_validation_parents'] += 1
        return clouds

    def parents(self, key, raw_path):
        identity = {'profile_sha256': self.identity, 'raw_pcd_sha256': key,
                    'provider_sha256': self.profile['provider']['sha256']}
        target = self.cache / 'parents' / f'{key}.npz'
        with exclusive(self.cache / 'locks' / f'parents-{key}.lock'):
            from pcn_experiment.data import read_cloud
            raw = read_cloud(raw_path)
            if file_sha(raw_path) != key:
                raise ValueError('Raw PCD changed during point parsing')
            stamp = {**identity, 'raw_xyz_sha256': xyz_sha(raw)}
            if target.exists():
                clouds, proof = read_bundle(target, stamp)
                self.stats['parent_cache_hits'] += 1
                return clouds, proof, raw
            if self.parent_snapshot is None:
                clouds = self.native_clouds(key, raw)
            else:
                clouds = self.validation_clouds(key, raw)
                stamp['validation_parent_archive_sha256'] = self.parent_snapshot[key]['sha256']
            clouds['g_q'] = self.mls(clouds['q'])
            saved, proof = write_bundle(target, clouds, stamp)
            return saved, proof, raw

    def model(self, seed):
        torch = self.gpu()
        from spatial_fm.model import SpatialConfig, SpatialVelocity

        if seed not in self.models:
            if stable_function_hash(SpatialVelocity.forward) != self.profile_source['field_sha256']:
                raise ValueError('The imported spatial field source changed')
            state = torch.load(self.weights[seed], map_location='cpu', weights_only=True)
            record = self.profile['checkpoints'][str(seed)]
            if state['metadata']['seed'] != seed or state['step'] != record['step']:
                raise ValueError('Checkpoint training seed or step differs from its freeze')
            config = SpatialConfig(**state['metadata']['field'])
            if config.extra_sources != 5:
                raise ValueError('The spatial field must consume all five auxiliary sources')
            model = SpatialVelocity(config).to(self.device)
            model.load_state_dict(state['model'], strict=True)
            self.models[seed] = model.eval()
        return self.models[seed]

    def field_outputs(self, seed, roles, raw, key, clouds):
        torch = self.gpu()
        from frontier_fm.geometry import build_geometry
        from frontier_fm.model import integrate
        from pcn_experiment.data import sample_partial
        from pcn_experiment.runtime import autocast_context

        for fn, label in ((build_geometry, 'geometry_sha256'), (integrate, 'integrator_sha256'),
                          (sample_partial, 'sampling_sha256')):
            if stable_function_hash(fn) != self.profile_source[label]:
                raise ValueError(f'Imported function source differs: {label}')
        rng = np.random.default_rng(np.random.SeedSequence([17, int(key[:16], 16)]))
        partial, valid, _ = sample_partial(raw, rng)
        partial, valid = (torch.from_numpy(x[None]).to(self.device) for x in (partial, valid))
        q, *sources = (torch.from_numpy(clouds[name][None]).to(self.device) for name in SOURCE_ORDER)
        model = self.model(seed)
        outputs = {}
        with torch.inference_mode():
            geometry = build_geometry(q, partial, valid, sources, 'triton', 1024)
            with autocast_context(self.device, 'bfloat16'):
                condition = model.condition(geometry, q, partial, valid, sources)
                for role in roles:
                    count = 0

                    def counted_velocity(position, t, start, state):
                        nonlocal count
                        count += 1
                        return model(position, t, start, state)

                    gain = int(role == 'flow')
                    output = integrate(counted_velocity, q, condition, nfe=4, gain=gain, solver='euler')
                    if count != 4:
                        raise AssertionError('The locked integration must execute all four velocity calls')
                    self.stats['velocity_calls'] += count
                    output = points32(output[0].cpu().numpy())
                    if role == 'zero_velocity' and not exact(output, clouds['q']):
                        raise ValueError('Positive-step zero velocity changed Q')
                    outputs[role] = output
        return outputs

    def complete(self, key, raw_path, targets):
        # A role cache is committed before the transport-visible .npy. It can
        # restore an interrupted publication without running the model twice.
        asset_paths = {target: self.cache / 'roles' / target / f'{key}.npz' for target in targets}
        stamps = {target: {'profile_sha256': self.identity, 'raw_pcd_sha256': key, 'target': target} for target in targets}
        results, missing = {}, []
        with exclusive(self.cache / 'locks' / f'roles-{key}.lock'):
            for target, path in asset_paths.items():
                if path.exists():
                    clouds, proof = read_bundle(path, stamps[target])
                    results[target] = (clouds['xyz'], proof)
                    self.stats['role_cache_hits'] += 1
                else:
                    missing.append(target)
            if not missing:
                return results
            clouds, parents, raw = self.parents(key, raw_path)
            for seed in SEEDS:
                roles = [target.rsplit('-s', 1)[0] for target in missing if target.endswith(f'-s{seed}')]
                enabled = [name for name in roles if name != 'prior']
                calculated = self.field_outputs(seed, enabled, raw, key, clouds) if enabled else {}
                for role in roles:
                    target = f'{role}-s{seed}'
                    unmoved = clouds['q'] if role == 'prior' else calculated[role]
                    final = clouds['g_q'] if role == 'prior' else self.mls(unmoved)
                    if role == 'zero_velocity' and not exact(final, clouds['g_q']):
                        raise ValueError('The same MLS did not preserve gain-zero identity')
                    payload = {**stamps[target], 'checkpoint_sha256': self.profile['checkpoints'][str(seed)]['sha256'],
                               'raw_xyz_sha256': parents['raw_xyz_sha256'], 'parents_sha256': parents['cloud_sha256'],
                               'raw_endpoint_sha256': xyz_sha(unmoved), 'velocity_calls': 0 if role == 'prior' else 4,
                               'gain': int(role == 'flow'), 'input_key': INPUT_KEY, 'postprocess_steps': 3}
                    saved, proof = write_bundle(asset_paths[target], {'xyz': final}, payload)
                    results[target] = (saved['xyz'], proof)
            return results


def publish(path, cloud):
    if not path.exists():
        atomic_file(path, lambda stream: np.save(stream, cloud, allow_pickle=False))
    require_plain(path)
    if not exact(points32(np.load(path, allow_pickle=False)), cloud):
        raise ValueError(f'Transport-visible output disagrees with its completed role cache: {path.name}')


def run(profile, manifest, output, target):
    rows = input_rows(manifest)
    worker = Predictor(profile)
    targets = TARGETS if target == 'all' else (target,)
    output.mkdir(parents=True, exist_ok=True)
    unique = {}
    for name, key in rows:
        unique.setdefault(key, name)
    with exclusive(output / '.worker.lock'):
        bind_json(output / '.binding.json', {'schema': 1, 'profile_sha256': worker.identity, 'manifest_sha256': file_sha(manifest),
                                               'targets': list(targets), 'rows': len(rows), 'distinct_raw_sha256': len(unique)})
        aggregates = {name: hashlib.sha256() for name in targets}
        for number, (key, name) in enumerate(unique.items(), 1):
            results = worker.complete(key, manifest.parent / name, targets)
            for role, (array, proof) in results.items():
                dest = output / role if target == 'all' else output
                # The operator bridge discovers completed files by their .npy names.
                # A visible prediction must already have its provenance receipt.
                bind_json(dest / '.receipts' / f'{key}.json', proof)
                publish(dest / f'{key}.npy', array)
                aggregates[role].update(bytes.fromhex(key) + bytes.fromhex(proof['cloud_sha256']['xyz']))
            if number == 1 or number % 25 == 0 or number == len(unique):
                print(json.dumps({'published': number, 'distinct_raw_inputs': len(unique), **worker.stats}), flush=True)
        if file_sha(manifest) != read_json(output / '.binding.json')['manifest_sha256']:
            raise ValueError('The input manifest changed during the run')
        expected = {f'{key}.npy' for key in unique}
        for role in targets:
            dest = output / role if target == 'all' else output
            if {path.name for path in dest.glob('*.npy')} != expected:
                raise ValueError('Prediction filenames differ from the content roster')
        bind_json(output / '.complete.json', {'profile_sha256': worker.identity, 'manifest_sha256': file_sha(manifest),
                    'rows': len(rows), 'distinct_raw_sha256': len(unique),
                    'coordinate_digests': {role: digest.hexdigest() for role, digest in aggregates.items()}})
    print(json.dumps(worker.stats), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--profile', type=Path, required=True)
    cli.add_argument('--target', choices=(*TARGETS, 'all'), required=True)
    cli.add_argument('--inputs', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.profile.resolve(strict=True), args.inputs.absolute(), args.output.absolute(), args.target)
