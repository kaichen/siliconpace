Native ARM64/std subset of [TinyTranslate](https://github.com/dkaraush/tinytranslate/tree/7a5531ca12c0712394664dd7dc9f94d888c9a6c5/src)
(Apache-2.0, see LICENSE). Excludes x86, no_std and the optional C API.
SiliconPace changes in lib.rs and model.rs add the host bridge, encoder dispatch
and pacing checkpoints. kernels.rs uses layout-independent scalar test oracles. Keep model packing and numerical fallback together.
