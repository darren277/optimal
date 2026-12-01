"""
Build (and optionally publish) a Lambda layer for one of Optimal's solver Lambdas.

    python scripts/build_layer.py ortools                # -> ortools_layer.zip
    python scripts/build_layer.py ortools --publish      # build, upload via S3, publish ortools_layer
    python scripts/build_layer.py scip --publish

Downloads Linux wheels for Lambda's Python 3.12 runtime, so it works from Windows. Test folders,
caches and type stubs are stripped. Zips over Lambda's 50 MB direct-upload limit (ortools is ~53 MB)
are published from S3 (--bucket, default: the BUCKET_NAME from .chalice/config.json).

After publishing, put the printed layer ARN in .chalice/config.json if its version isn't :1.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import zipfile

LAYERS = {
    # name: (pip packages, layer name)
    "ortools": (["ortools"], "ortools_layer"),
    "scip": (["pyscipopt", "numpy"], "scip_layer"),
}
DIRECT_UPLOAD_LIMIT = 50 * 1024 * 1024
ROOT = pathlib.Path(__file__).resolve().parent.parent


def build(kind):
    packages, layer_name = LAYERS[kind]
    build_dir = ROOT / f"{layer_name}_build"
    shutil.rmtree(build_dir, ignore_errors=True)
    target = build_dir / "python"
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--quiet",
        "--platform", "manylinux_2_28_x86_64", "--platform", "manylinux_2_17_x86_64",
        "--platform", "manylinux2014_x86_64", "--implementation", "cp", "--python-version", "3.12",
        "--only-binary=:all:", "--target", str(target), *packages,
    ])
    for path in sorted(target.rglob("*"), reverse=True):
        if path.is_dir() and path.name in ("tests", "testing", "__pycache__"):
            shutil.rmtree(path, ignore_errors=True)
        elif path.suffix == ".pyi":
            path.unlink()
    zip_path = ROOT / f"{layer_name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in target.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(build_dir).as_posix())
    unzipped = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"{zip_path.name}: {zip_path.stat().st_size / 1e6:.1f} MB zipped, {unzipped / 1e6:.0f} MB unzipped "
          f"(Lambda allows 250 MB unzipped across a function's code and all its layers)")
    return zip_path, layer_name


def publish(zip_path, layer_name, bucket, region):
    import boto3

    client = boto3.client("lambda", region_name=region)
    kwargs = {"LayerName": layer_name, "CompatibleRuntimes": ["python3.12"],
              "Description": f"Optimal solver layer ({zip_path.stem})"}
    if zip_path.stat().st_size <= DIRECT_UPLOAD_LIMIT:
        kwargs["Content"] = {"ZipFile": zip_path.read_bytes()}
    else:
        key = f"lambda-layers/{zip_path.name}"
        print(f"Uploading to s3://{bucket}/{key} (over the 50 MB direct-upload limit)")
        boto3.client("s3", region_name=region).upload_file(str(zip_path), bucket, key)
        kwargs["Content"] = {"S3Bucket": bucket, "S3Key": key}
    arn = client.publish_layer_version(**kwargs)["LayerVersionArn"]
    print(f"Published {arn}")
    return arn


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=sorted(LAYERS))
    parser.add_argument("--publish", action="store_true", help="publish the layer with your AWS credentials")
    parser.add_argument("--bucket", help="S3 bucket for zips over 50 MB (default: BUCKET_NAME in .chalice/config.json)")
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    args = parser.parse_args()

    zip_path, layer_name = build(args.kind)
    if args.publish:
        bucket = args.bucket
        if not bucket:
            config = json.loads((ROOT / ".chalice" / "config.json").read_text())
            bucket = config["stages"]["dev"]["environment_variables"]["BUCKET_NAME"]
        publish(zip_path, layer_name, bucket, args.region)


if __name__ == "__main__":
    main()
