# External resources

Only metadata and instructions are included here. Source full text, local model weights, retrieval indices and a tokenizer server are not redistributed.

`runtime/dependencies.json` contains the frozen fingerprints. Its asset keys correspond to private configuration paths:

- `assets_dir`: `registry.json`, `extracted/PV26-Sxxx.json`, `calculator/adult_tool.py`, and `calculator/original/hcm_scd_agent_tool.py`.
- `index_dir`: `index.json`, `vectors.npy` and `manifest.json`.
- `encoder_path`: the local multilingual-e5-small snapshot.
- `reranker_path`: BAAI/bge-reranker-base revision `2cfc18c9415c912f9d8155881c133215df768a70`, including the existing `provoke_model.json` identity manifest.

`source_catalog.json` is a bibliographic lookup, not a runtime registry. The authorized original snapshot must supply extraction, corrections, retrieval permissions and page metadata. The same PDF does not imply identical extraction/index bytes.

`corpus._assets()` checks IDs, PDF hashes, extraction identity and pages. Extracted files contain `source` (`source_id`, `sha256`) and `pages` records (`pdf_page`, `text`, `status`; available text has `text_extracted` status). Preserve originals, permissions, metadata and corrections; do not reconstruct them from the citation-only catalog.

Adult calculator files are retained byte-for-byte in `tests/fixtures/assets/calculator/`. Copy the same files into an authorized external asset directory for deployment. The other test fixtures are synthetic development material.

An authorized extracted corpus can be indexed using the existing function:

```python
from corpus import build_index
build_index('/absolute/resources/assets', '/absolute/resources/index', '/absolute/models/multilingual-e5-small')
```

This uses local models and may be expensive. Rebuilt extraction/index files are not automatically the frozen study snapshot. New resource versions need a distinct manifest/evaluation; never replace hashes just to silence failures. The runner checks resource files and installed versions before execution.

After preparing a private configuration, run `python -B tools/check_environment.py --config /absolute/private/config.local.json` from the repository root. This reuses the runner's frozen-resource and dependency checks without contacting services. It checks local resource identity, not authorization to redistribute the source texts or model files.

## Counting-service contract

The reference `remote_template` mode requires a separately managed compatible service. `backend.py` implements the client:

- `POST /apply-template`: input `messages`, `chat_template_kwargs`, optional `tools`; output `prompt`.
- `POST /tokenize`: input `content`, `add_special`; output `tokens`.
- `/slots` is used only with `check_shared_slot`; the fixed qwen37 configuration does not require it.

The repository contains the client, not the counting-server deployment or tokenizer weights. Frozen margin/overhead estimate input capacity; actual provider `usage` accounts for generated requests. The usage-threshold policy sends no explicit output-token limit and makes no fixed-output reservation. Existing call/time/token/tool limits and unknown-request rules remain active.

## Rights

Obtain each resource through lawful publisher/model distribution routes and preserve its terms. Bibliographic availability does not authorize redistribution of full text or weights. No private paths or download credentials are included.
