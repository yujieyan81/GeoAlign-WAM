# Third-party notices

The backend now distributed under `src/geoalign_wam` and much of the training/evaluation infrastructure derive from [FastWAM](https://github.com/yuantianyuan01/FastWAM). The package and API were renamed for GeoAlign-WAM; this does not change the original authorship of inherited code. Its MIT license is reproduced in LICENSE with the original copyright. Preserve existing source headers when redistributing.

The inherited backend incorporates components adapted from Wan/Video DiT and LeRobot. Those files retain their upstream provenance and headers. Refer to their original repositories and licenses for the full terms. Wan model weights, T5/tokenizer assets, LIBERO task assets, datasets, Uni3C and PyTorch3D are separate downloads and are not relicensed by this repository.

RoboTwin source was present in the archived snapshot but is not bundled in this release. Configuration files referencing optional benchmarks do not include those benchmarks' assets.

The website is an original implementation inspired by the section structure of the ThinkingVLA project page. No ThinkingVLA text, research figures or demo footage is redistributed. Website videos and stills come from this project's real-world recordings and archived simulation case exports. Editable diagram source is included with the code.
