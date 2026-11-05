# External resources

Only metadata and instructions are included here. Source full text, local model weights, retrieval indices and a tokenizer server are not redistributed.

An API key alone is insufficient to run a full consultation. Offline tests use synthetic fixtures; those fixtures do not replace the study corpus. Prepare the following before the first live run.

## Resource acquisition and layout

For the original study configuration, arrange lawful access to the exact resource snapshot with the project maintainers. The public repository does not provide a full-text/weight download bundle, an automatic PDF extraction pipeline, or a counting-server launcher. Availability of those separate resources must be confirmed before claiming that the paper setup has been reproduced.

Keep resources and private configuration outside the checkout, for example:

```text
/external/provoke-resources/
  assets/
    registry.json
    extracted/PV26-S001.json ... PV26-S027.json
    calculator/adult_tool.py
    calculator/original/hcm_scd_agent_tool.py
  index/
    index.json
    vectors.npy
    manifest.json
  models/
    multilingual-e5-small/ ... complete frozen snapshot
    bge-reranker-base/ ... complete frozen snapshot, including provoke_model.json
/external/private/config.local.json
/external/provoke-outputs/
```

The complete file lists and SHA-256 fingerprints are in `runtime/dependencies.json`; directory names can differ when the configuration points to them. All listed files are required, and resource-directory contents must match the snapshot, including model metadata. Copy the team-authored calculator files from `tests/fixtures/assets/calculator/` unchanged. Do not copy the synthetic fixture registry/extracted pages as if they were the full resource snapshot. The source registry, permitted uses, extracted page text and index must belong to the same version.

Using your own authorized source extraction, index or model files is a different resource configuration. Retain the original dependency manifest and record a separate manifest/version for that research run; do not relabel it as the frozen study setup. This repository includes the index builder below, but not a complete source-acquisition/extraction/curation procedure. New source permissions and clinical coverage need separate review.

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

The recorded integration environment used a separately managed llama.cpp-compatible counter (`b1-d5f6649`) with `Qwen_Qwen3.5-9B-Q4_K_M.gguf`. It was used for template/token counting, not for generating clinical responses. This is an approximate local capacity estimate with multiplier `1.15` and overhead `256`, not a certified match to the cloud model's tokenizer. `/props` can identify that deployment, but the Agent's normal client contract consists of the two POST endpoints above. No counting-model inference or shared-service restart is required by the consultation runner. Deploy a compatible service separately and verify its template preserves messages and tool schemas; an arbitrary tokenizer endpoint is not interchangeable.

## Endpoint and startup checks

Copy `config.example.json` to a private external location. Set all four resource paths, `dependency_manifest` (absolute path to the frozen manifest), `output_dir` outside the checkout, `tokenizer_url`, and `models.qwen37.url`. Provide `DASHSCOPE_API_KEY` only to the process environment; do not place a key in the configuration or endpoint URL.

The model endpoint must support the fixed model ID, native function calls and JSON Schema response stages, as well as the requested nonthinking setting and complete usage records. Supporting an OpenAI-compatible chat endpoint alone does not establish these capabilities. The runner preserves malformed returns and follows its existing bounded recovery/stopping rules; it does not silently repair fields or retry unknown requests.

From the repository root:

```sh
python -B tools/check_release.py
python -B tools/check_environment.py --config /external/private/config.local.json
python -B single_turn.py --name first_run --config /external/private/config.local.json --question-file /external/private/question.txt
```

The first two commands make no model/counting calls. The environment check validates resources, package versions, configured credential presence and output location; it does not validate provider authentication, service reachability or medical performance. The third command is a real, billable consultation. Use a new run name, fixed materials and explicit resource limits, inspect the saved first response and ledger, and retain failures. Batch size/tool/token/time limits in the template describe a small run and must be fixed for the intended batch before launch. See the README for process exit codes and `docs/OUTPUTS.md` for original model text versus rendered delivery.

## Rights

Obtain each resource through lawful publisher/model distribution routes and preserve its terms. Bibliographic availability does not authorize redistribution of full text or weights. No private paths or download credentials are included.
