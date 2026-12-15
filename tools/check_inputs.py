"""Report missing resources without opening datasets or loading model weights."""
import argparse
from pathlib import Path

CORE = ("train.parquet", "test.parquet", "sample_submission.csv",
        "lib_meta.parquet", "extra_cands.parquet", "offsets.npy", "mz.f32", "inten.f16",
        "full_nce.pt", "full_dec.pt", "fragnet_xl.pt",
        *(f"pc_{s}.npy" for s in ("mass", "ik14", "lsid", "lpmid", "np", "off", "smiles")))
EXTRA = ("fragnet_xl_v2b.pt", "fragnet_xl_v3.pt", "fragnet_xl_v3b.pt", "fragnet_xl_v3_cf.pt",
         "ecfp2_train_u32.npy", "spectra.parquet", "ext_meta.parquet", "ext_mz.npy", "ext_in.npy",
         "v80/final_model.pt", "hires/final_model.pt", "rich/final_model.pt", "fuse.py", "gl_fuse.py")


def inventory(root):
    wanted = set(CORE + EXTRA)
    names = {Path(p).name for p in wanted}
    found = set()
    for path in root.rglob("*"):
        if path.name in names and path.is_file():
            found.update({path.name, path.parent.name + "/" + path.name} & wanted)
    return sorted(set(CORE) - found), sorted(set(EXTRA) - found)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--strict", action="store_true", help="Require optional stage markers too")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("Expected an existing input directory")
    missing, optional = inventory(args.root)
    print("Missing core markers:", ", ".join(missing) or "none")
    print("Missing additional stage markers:", ", ".join(optional) or "none")
    print("This check covers paths only. Validate versions, licenses and hashes separately.")
    raise SystemExit(int(bool(missing or (optional and args.strict))))
