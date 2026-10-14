"""Check an Engram remediation patch against its captured source before applying."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def active_controllers(target):
    found = []
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():
            continue
        try:
            arguments = (process / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(arg.startswith('benchmarks.lifecycle') for arg in arguments) and (process / 'cwd').resolve() == target:
                found.append(int(process.name))
        except (OSError, PermissionError):
            continue
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path, help='Checkout containing the captured baseline working tree')
    parser.add_argument('--apply', action='store_true', help='Apply after all checks; default only checks')
    args = parser.parse_args()
    target = args.target.resolve()
    package = Path(__file__).resolve().parent
    manifest = json.loads((package / 'patch_manifest.json').read_text())
    patch = package / 'implementation.patch'
    if digest(patch) != manifest['patch_sha256']:
        raise SystemExit('Patch checksum mismatch')
    mismatches = []
    for relative, identities in manifest['files'].items():
        path = (target / relative).resolve()
        if target not in path.parents or digest(path) != identities['before_sha256']:
            mismatches.append(relative)
    if mismatches:
        raise SystemExit('Source differs from captured baseline: ' + ', '.join(mismatches))
    subprocess.run(['git', 'apply', '--check', str(patch)], cwd=target, check=True)
    controllers = active_controllers(target)
    if args.apply:
        if controllers:
            raise SystemExit('Refusing to change an active benchmark source; controller PIDs: ' + str(controllers))
        subprocess.run(['git', 'apply', str(patch)], cwd=target, check=True)
        for relative, identities in manifest['files'].items():
            if digest(target / relative) != identities['after_sha256']:
                raise SystemExit('Applied file checksum mismatch: ' + relative)
        print('Patch applied and resulting source hashes verified.')
    else:
        print('Patch preconditions and git apply check passed. Active benchmark controllers:', controllers)


if __name__ == '__main__':
    main()
