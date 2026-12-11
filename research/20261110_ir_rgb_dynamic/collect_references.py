"""Save two new primary-source papers and index the existing local references."""
from pathlib import Path
from urllib.request import Request, urlopen
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
LIB = WORKSPACE / "papers/literature_review/fulltexts/pdf"
ITEMS = [
    ("E-D3DGS", "https://arxiv.org/pdf/2404.03613", "2404.03613__Per_Gaussian_Embedding_Based_Deformation_for_Deformable_3D_Gaussian_Splatting.pdf"),
    ("4DGaussians (Wu)", "https://arxiv.org/pdf/2310.08528", "2310.08528__4D_Gaussian_Splatting_for_Real_Time_Dynamic_Scene_Rendering.pdf"),
    ("Deformable 3D Gaussians", "https://arxiv.org/pdf/2309.13101", "2309.13101__Deformable_3D_Gaussians_for_High_Fidelity_Monocular_Dynamic_Scene_Reconstruction.pdf"),
    ("Faster-GS", "https://arxiv.org/pdf/2602.09999", "2602.09999__Faster_GS_Analyzing_and_Improving_Gaussian_Splatting_Optimization.pdf"),
    ("ThermalGaussian", "https://arxiv.org/pdf/2409.07200", "2409.07200__ThermalGaussian.pdf"),
    ("Beyond Darkness / DTGS", "https://arxiv.org/pdf/2511.13011", "2511.13011__Beyond_Darkness_DTGS.pdf"),
    ("Dynamic Thermal Gaussians / DTG", "https://arxiv.org/pdf/2609.24531", "2609.24531__Dynamic_Thermal_Gaussians.pdf"),
    ("ThermoSplat", "https://arxiv.org/pdf/2601.15897", None),
    ("GTSM", "https://arxiv.org/pdf/2610.26918", None),
]

def main():
    dest = ROOT / "references"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = []
    for title, url, existing in ITEMS:
        path = LIB / existing if existing else dest / (url.rsplit("/", 1)[-1] + ".pdf")
        item = {"title": title, "source_url": url, "path": str(path), "checked_at_utc": datetime.now(timezone.utc).isoformat()}
        try:
            if existing and not path.exists():
                raise FileNotFoundError(path)
            if not path.exists():
                request = Request(url, headers={"User-Agent": "Research reference download"})
                with urlopen(request, timeout=30) as response:
                    body = response.read()
                if not body.startswith(b"%PDF-"):
                    raise ValueError("Response was not a PDF")
                path.write_bytes(body)
                item["status"] = "downloaded"
            else:
                item["status"] = "existing_local_file"
            body = path.read_bytes()
            item.update(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
        except Exception as exc:
            item.update(status="unavailable", error=str(exc))
        manifest.append(item)
        print(json.dumps({k: item[k] for k in ("title", "status")}, ensure_ascii=False), flush=True)
    (ROOT / "references_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
