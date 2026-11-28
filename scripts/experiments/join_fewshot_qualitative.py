"""At the local workstation, match public images with the verified saved masks."""
import argparse
import json
from pathlib import Path
import numpy as np
import SimpleITK as sitk

parser = argparse.ArgumentParser()
parser.add_argument("masks", type=Path)
parser.add_argument("scans", type=Path, help="Directory containing CASE_0000.nii.gz")
parser.add_argument("output", type=Path)
args = parser.parse_args()

with np.load(args.masks) as data:
    md = json.loads(str(data["metadata"]))
    arrays = {k: data[k] for k in data.files if k != "metadata"}
    published = {}
    for case, info in md.items():
        image = sitk.ReadImage(str(args.scans / f"{case}_0000.nii.gz"))
        for values, key in [(image.GetOrigin(), "origin"), (image.GetSpacing(),"spacing"),
                            (image.GetDirection(),"direction")]:
            assert np.allclose(values, info[key], atol=1e-4, rtol=0), (case,key,values,info[key])
        assert image.GetSize()[::-1] == tuple(info["shape"]), case
        plane = sitk.GetArrayFromImage(image)[info["slice"]]
        a,c,b,d = info["region"]
        arrays[f"{case}_mri"] = plane[a:c,b:d]
        assert arrays[f"{case}_mri"].shape == arrays[f"{case}_expert"].shape,case
        published[case] = {key: info[key] for key in ("fold","slice","ensemble","fewshot")}
        published[case]["window"] = [float(value) for value in np.percentile(plane, [1, 99.5])]
        print(case, "spatial match verified", flush=True)
    np.savez_compressed(args.output, metadata=json.dumps(published), **arrays)
