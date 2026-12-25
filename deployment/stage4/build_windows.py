"""Build a separate additive Windows identity; never rewrite the Linux manifest."""
import json
import argparse
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deployment.stage4 import manage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', help='Optional new ZIP path; refuses overwrite')
    args = parser.parse_args()
    old = manage.check_package()
    paths = {r["path"] for r in old["files"]}
    paths.update(["deployment/stage4/PACKAGE_MANIFEST.json", "deployment/stage4/windows.py",
                  "deployment/stage4/test_windows.py", "deployment/stage4/build_windows.py",
                  "deployment/stage4/windows.approval.template.json", "WINDOWS_QUICK_START.md",
                  "WINDOWS_READINESS_REPORT.md", "WINDOWS_IMPLEMENTATION_LOG.md"])
    rows = [dict(path=p, size_bytes=(ROOT / p).stat().st_size, sha256=manage.digest(ROOT / p)) for p in sorted(paths)]
    target = ROOT / "deployment/stage4/WINDOWS_PACKAGE_MANIFEST.json"
    payload = dict(profile="windows4060-v1", training_authorized=False, heldout_authorized=False,
                   training_source_sha256=manage.SOURCE, linux_package_manifest_sha256=manage.digest(manage.PACKAGE),
                   files=rows, self_hash="Identity sidecar binds this manifest; self excluded.")
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    identity = dict(profile=payload["profile"], windows_package_manifest_sha256=manage.digest(target),
                    training_source_sha256=manage.SOURCE, linux_package_manifest_sha256=manage.digest(manage.PACKAGE),
                    files=len(rows), training_authorized=False, heldout_authorized=False)
    target.with_name("WINDOWS_PACKAGE_IDENTITY.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(identity, indent=2))
    if args.output:
        extra = ['deployment/stage4/WINDOWS_PACKAGE_MANIFEST.json',
                 'deployment/stage4/WINDOWS_PACKAGE_IDENTITY.json']
        with zipfile.ZipFile(args.output, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(paths) + extra:
                z.write(ROOT/p, p)
        with zipfile.ZipFile(args.output) as z:
            import hashlib
            for p in sorted(paths) + extra:
                if hashlib.sha256(z.read(p)).hexdigest() != manage.digest(ROOT/p):
                    raise ValueError(f'Archived bytes differ: {p}')
        archive_identity = dict(identity, archive_sha256=manage.digest(args.output), archive=args.output,
                                size_bytes=Path(args.output).stat().st_size, archived_bytes_verified=True)
        manage.write_new(str(args.output)+'.identity.json', archive_identity)
        print(json.dumps(archive_identity, indent=2))


if __name__ == "__main__":
    main()
