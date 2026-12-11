# Third-Party Notices

This repository contains code derived from or inspired by several research codebases. Please retain the original copyright and license notices when redistributing this repository.

## 3D Gaussian Splatting

Several core files and the Gaussian rasterization interface are derived from the 3D Gaussian Splatting codebase by Inria and MPII. The original license is retained in `LICENSE.md` and in `submodules/diff-gaussian-rasterization/LICENSE.md`.

Reference:

```bibtex
@Article{kerbl3Dgaussians,
  author  = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
  title   = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
  journal = {ACM Transactions on Graphics},
  number  = {4},
  volume  = {42},
  month   = {July},
  year    = {2023},
  url     = {https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/}
}
```

## E-D3DGS

DTG builds on E-D3DGS for dynamic Gaussian deformation and optimization structure. Please cite E-D3DGS when using this implementation.

## DTG Paper

The DTG paper is distributed by ACM under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License. This repository's code remains governed by `LICENSE.md` and the third-party licenses listed here.

## Differential Gaussian Rasterization

The directory `submodules/diff-gaussian-rasterization` contains a modified rasterizer. Its local license file and README should be preserved.

## simple-knn

The directory `submodules/simple-knn` contains CUDA KNN utilities used by Gaussian initialization and densification. It follows the upstream 3D Gaussian Splatting license notices in its source files.

## GLM

The rasterizer includes GLM under `submodules/diff-gaussian-rasterization/third_party/glm`. GLM's own license and notices are retained inside that directory.
