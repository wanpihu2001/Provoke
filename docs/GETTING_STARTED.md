# First consultation

For native Windows/PowerShell, use [First consultation on Windows](WINDOWS.md). The steps below are the Linux/Bash path.

The clinical implementation remains frozen at `provoke-publication-20261105`. This setup procedure adds resource acquisition, a local resource build and a separate counting service. It does not change medical rules, prompts, formulas or recovery. Run the commands from the repository root in Bash on Linux. No model API call is made until the final consultation command.

## 1. Install the recorded environment

```sh
export PROVOKE_HOME="$HOME/provoke-local"
mkdir -p "$PROVOKE_HOME"
python3.12 -m venv "$PROVOKE_HOME/venv"
. "$PROVOKE_HOME/venv/bin/activate"
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r configs/requirements-setup.txt
python -m pip install --no-deps -e .
python -B scripts/check_release.py
python -B tests/run_offline.py
```

The reference Python version is 3.12.14. Installation requires access to the indicated package repositories. The model files below require several gigabytes of download/storage; keep downloads, resources and outputs outside the checkout. Failed downloads/builds are retained and do not become usable resources. Choose a new output directory for a new build.

## 2. Obtain the authorized PDFs

Use the [registered source/access list](../resources/SOURCES.md) to obtain all 27 indicated editions through their publishers, issuers or your institutional access. Save them outside the repository as:

```text
$PROVOKE_HOME/pdfs/PV26-S001.pdf
...
$PROVOKE_HOME/pdfs/PV26-S027.pdf
```

Neither PDFs nor extracted medical text nor the text-containing index is distributed here: redistribution rights have not been confirmed. Source metadata and page-text fingerprints are public. Access to the original publications, including any subscription or archived edition, remains a prerequisite; this repository does not bypass it.

The builder uses the recorded pypdf 6.10.0 extraction procedure. Every page must match its frozen text fingerprint and status. A different binary PDF can be accepted only when all extracted page text remains identical; its actual PDF hash is recorded in a new local resource manifest. Text, page-count or edition differences stop the build. The procedure does not independently validate figures, table structure, reading order or medical interpretation.

## 3. Prepare the retrieval models

```sh
python -B scripts/prepare_models.py --output "$PROVOKE_HOME/models"
```

This downloads only recorded files from fixed full-length revisions of `intfloat/multilingual-e5-small` and `BAAI/bge-reranker-base`. The adopted E5 settings and the BGE identity manifest are provided in `resources/model_config/`. Downloads are checked against pinned file identities. After preparation, all 9 adopted E5 functional files and all 7 BGE functional files must match the frozen hashes; missing, changed or extra model inputs stop preparation. Only a root provenance `README.md` may differ. The builder repeats this check before indexing, so modified pooling, tokenizer settings or weights cannot become a new accepted baseline. No alternative revision is selected after an error. Public downloads are anonymous (`token=False`); do not supply the clinical API key to Hugging Face.

If the target server cannot reach Hugging Face, on an online machine install `huggingface-hub==1.33.0` and run:

```sh
python -B scripts/prepare_models.py --download-only --output /external/provoke-download-cache
```

Copy that external cache to the target server, then prepare the models with its normal environment:

```sh
python -B scripts/prepare_models.py --cache /external/provoke-download-cache --output "$PROVOKE_HOME/models"
```

The cache contains public model files only. The Hub client handles its transport/cache operations; these are unrelated to the Agent's action-recovery policy. Existing cache files are still checked before use. An interrupted or invalid file is not a valid model; retain the failure and obtain a verified file before proceeding. A new output name avoids overwriting a failed build.

If the Hub transport stalls on your network, the same pinned files can be obtained through the upstream web download route. For each entry in `resources/model_sources.json`, the fixed URL is `https://huggingface.co/<repo>/resolve/<revision>/<filename>`. Store complete files as `<cache>/<revision>/<filename>`, then pass that cache to `prepare_models.py`; this works for retrieval preparation and `--counter-only`. The tool still checks size and identity before loading or copying any file. Keep incomplete attempts separate, and do not change the recorded revision or hashes to accept them. No clinical API credential is needed for these downloads.

## 4. Deploy the counter

Follow [the fixed CPU counting-service steps](COUNTING_SERVICE.md). Keep that service in its own terminal. Its default documented URL is `http://127.0.0.1:8091`. The counter is used for template/token estimates; clinical answers continue to use the fixed cloud model. Then verify the actual service without generating an answer:

```sh
python -B scripts/check_counting_service.py --url http://127.0.0.1:8091
```

The check verifies readiness, preservation of messages and tool definitions, and deterministic integer token IDs. It does not certify equivalence to the cloud tokenizer. The existing margin `1.15` and overhead `256` remain in the Agent configuration.

## 5. Build private resources and configuration

Replace the example endpoint with your provider's actual HTTPS chat-completions endpoint, with access to the exact fixed model. This is not a key or an authorization embedded in the URL:

```sh
python -B scripts/build_resources.py \
  --pdf-dir "$PROVOKE_HOME/pdfs" \
  --models-dir "$PROVOKE_HOME/models" \
  --output "$PROVOKE_HOME/resources" \
  --model-url https://YOUR_ENDPOINT/compatible-mode/v1/chat/completions \
  --tokenizer-url http://127.0.0.1:8091
```

This validates all pages, copies the project-authored calculators, invokes the existing index builder, checks the actual resource identities, and writes:

```text
$PROVOKE_HOME/resources/assets/
$PROVOKE_HOME/resources/index/
$PROVOKE_HOME/resources/dependencies.local.json
$PROVOKE_HOME/resources/resource-build.json
$PROVOKE_HOME/resources/config.local.json
```

The new manifest explicitly identifies a local build; it does not replace `resources/dependencies.json` or claim byte identity with the original study snapshot. All source IDs, retrieval permissions, historical exclusions and correction conditions are retained. Resources are validated before a usable configuration is emitted. Do not publish the generated PDFs/text/index/private configuration or modify hashes merely to bypass an error.

## 6. Supply your credential and run one question

The provider must support `qwen3.7-flash-2026-07-15`, native functions, JSON Schema response stages, nonthinking generation and complete usage reporting. A generic compatible endpoint alone is insufficient. Model availability/account permission must be arranged with your provider.

Enter the key without putting it in the repository or command history:

```sh
read -r -s -p "DASHSCOPE_API_KEY: " DASHSCOPE_API_KEY
export DASHSCOPE_API_KEY
echo
python -B scripts/check_environment.py --config "$PROVOKE_HOME/resources/config.local.json"
```

Write your adult HCM question and the available information into an external UTF-8 `question.txt`. Then start the first billable request:

```sh
python -B -m provoke \
  --name first_consultation \
  --config "$PROVOKE_HOME/resources/config.local.json" \
  --question-file "$PROVOKE_HOME/question.txt"
```

Outputs are under `$PROVOKE_HOME/resources/consultations/first_consultation/`. Inspect `results.json`, `summary.json`, and `answers.html`; the latter is a read-only answer page without scoring controls. [Output identities](OUTPUTS.md) distinguish original model text, program-rendered results and actual delivery. Use a new name for each run. CLI code 0 denotes a complete saved batch; nonzero results require inspection and must not be replaced with selected retries. Unknown usage/cancellation or uncertain execution still stops under the frozen policy.

Environment checks do not validate provider authentication or medical quality. First answers, failures and costs must be retained. The known genetic-family inference and unsupported-fact limitations remain; the setup work is not a clinical certification.
