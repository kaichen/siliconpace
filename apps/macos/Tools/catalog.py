"""Emit the signed app's offline catalog. The CLI owns the Ming file hashes."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import fetch_ming_tts as ming

ASR = [
    ("full", "Full · Q8", "cstr/cohere-transcribe-2.0-GGUF", "2965d8452a2b9f951439f66bc287ec469a4118af",
     "cohere-transcribe-2-q8_0.gguf", 2313732064, "4f9e7fa9b5af1f4f993d6984f2218ffa38502a8578dc821f99aecefbea561820"),
    ("nano", "Nano · Q8", "cstr/cohere-transcribe-2.0-nano-GGUF", "e6ea048e799a67d0d41085ccb48d72f34a6aaecb",
     "cohere-transcribe-2-nano-q8_0.gguf", 504498240, "190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037"),
    ("full4", "Full · Q4_0", "k41ch3n/cohere-transcribe-2.0-GGUF-ANE", "d8e638dd15d6b0435acaff7f7b613976bd85be43",
     "cohere-transcribe-2-q4_0.gguf", 1290228192, "10b058a01e4fb6c4f3358dcaa7ee2a8e9f3c7768acf3e665f965b176b6cb3112"),
    ("full3", "Full · Q3_K_S", "k41ch3n/cohere-transcribe-2.0-GGUF-ANE", "d8e638dd15d6b0435acaff7f7b613976bd85be43",
     "cohere-transcribe-2-q3_k_s.gguf", 923000064, "eaccec5c58379152c75527e0a12358576d64aadc4875371e61c33da85b31d8e7"),
]
MING_SIZES = {"LICENSE": 1067, "added_tokens.json": 1785, "merges.txt": 1671853, "vocab.json": 2776833,
              "special_tokens_map.json": 2726, "tokenizer.json": 11431389, "tokenizer_config.json": 16260}


def catalog():
    items = [
        dict(id=key, name=name, kind="transcribe", repository=repo, revision=rev, prefix="",
             files=[dict(name=file, size=size, hash=digest)])
        for key, name, repo, rev, file, size, digest in ASR
    ]
    for precision, name, config, weights in [
        ("q8", "Ming · Q8", 5147, 1133295981), ("q4", "Ming · 混合 Q4", 39304, 835107092)
    ]:
        hashes, _ = ming.manifest(precision)
        sizes = {**MING_SIZES, "config.json": config, "model.safetensors": weights}
        items.append(dict(id=precision, name=name, kind="speech", repository=ming.PACKED_REPO,
                          revision=ming.PACKED_REVISION, prefix=precision + "/",
                          files=[dict(name=k, size=sizes[k], hash=v) for k, v in hashes.items()]))
    return items
