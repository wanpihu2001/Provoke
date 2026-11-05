# Resource terms and release contents

Provoke's Apache-2.0 license applies to original project code, the team-authored calculator implementation and original resource-preparation/curation work. It does not relicense external medical publications or model weights.

| Resource | Recorded source and terms | Distribution in this repository |
| --- | --- | --- |
| Original Provoke code/calculators | Project Apache-2.0; see root LICENSE and NOTICE | Included |
| Curated bibliography, access/correction metadata and page fingerprints | Team curation and source identifiers; not full medical text or a medical certification | Included |
| E5 model/configuration | [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), model card declares MIT; associated E5 code notice in `licenses/E5_CODE_LICENSE.txt` | Small adopted configuration overlays included; weights downloaded from the pinned upstream revision |
| BGE reranker/configuration | [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base), model card declares MIT; associated implementation notice in `licenses/BGE_CODE_LICENSE.txt` | Project identity manifest included; weights/tokenizer downloaded from the pinned upstream revision |
| Counting model | [bartowski/Qwen_Qwen3.5-9B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-9B-GGUF), derived from [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B); model cards declare Apache-2.0 | Download identity and instructions only; no GGUF weights included |
| Native counting server | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT; recorded revision and license notice supplied | Build instructions only; no native binaries or vendored server code |
| Medical PDFs/extracted pages/text-containing index | Publisher/issuer-specific terms; unrestricted redistribution is not established | Not included; obtain lawfully and build privately |
| API credentials/private endpoint configuration/consultation records | User-controlled private material | Not included; keep outside the checkout |

`model_sources.json` pins the upstream revisions and file identities; it does not grant additional rights. The model cards and their upstream notices remain authoritative. The `licenses/` directory preserves the retrieved upstream code/model license texts, with their URLs and fingerprints in `licenses/sources.json`. E5/BGE code notices are associated implementation notices, not a claim that the project owns the pretrained weights.

For GitHub, publish the tracked source/configuration templates/public metadata/tests/docs. Keep model downloads and build outputs external; ordinary Git is not a model-weight distribution mechanism. A separate offline model package, if redistributed, must retain the upstream terms and attribution. Do not attach PDFs, extracted pages, text-containing indices, private configurations, credentials, answers, scores or run databases to a public release without the relevant rights and permissions. No such clinical resource bundle is prepared by the public setup procedure.
