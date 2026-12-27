# Ming 开发对照

这里保留用于打包量化权重、核对分词和生成数值基准的 Python / MLX 实现。Mac 应用、`build/pacespeech`、PaceAPI 和默认 CTest 均独立运行。模型文件始终由使用者选择和准备。

在仓库根目录使用独立环境运行对照测试。

```sh
uv run --project tools/ming_reference --python 3.12 --frozen python -B -m unittest discover -s tools/ming_reference/tests
```

复现从原始权重到量化缓存的过程时，先运行 `build/pacespeech prepare --precision bf16`，再执行以下命令。把 `q4` 改为 `q8` 可生成八位版本。该工具仅供本地研究，生成文件留在用户缓存目录。

```sh
uv run --project tools/ming_reference --python 3.12 --frozen python -B -m tools.ming_reference prepare --precision q4
```
