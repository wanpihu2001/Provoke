# First consultation on Windows

Use PowerShell from the repository root. Keep the source checkout and private runtime files separate. This procedure uses native Windows Python and the upstream CPU counting server; it does not require a remote execution server, WSL, Docker, a compiler or a GPU. The answer model is still the configured cloud API.

## 1. Prepare the environment and retrieval resources

Install 64-bit Python 3.12 and Git through their official distributions. The local validation uses Python 3.12.15; the original Linux environment recorded 3.12.14. `configs/requirements-windows-py312.lock` records the complete validated Windows package set, including the unchanged core versions in `configs/requirements-setup.txt`. Use the original requirements files for the Linux path rather than this Windows lock.

```powershell
$env:PYTHONUTF8 = '1'
$ProvokeHome = Join-Path $env:USERPROFILE 'provoke-local'
New-Item -ItemType Directory -Path $ProvokeHome
py -3.12 -m venv "$ProvokeHome\venv"
$ProvokePython = "$ProvokeHome\venv\Scripts\python.exe"
& $ProvokePython -m pip install --no-compile --extra-index-url https://download.pytorch.org/whl/cpu -r configs/requirements-windows-py312.lock
& $ProvokePython -m pip install --no-deps -e .
& $ProvokePython -B scripts/check_release.py
& $ProvokePython -B tests/run_offline.py
```

If the launcher does not know your Python 3.12 installation, use that interpreter's absolute path for the `-m venv` command. No Node.js runtime is required.

Keep the virtual environment on a local NTFS disk, such as the default user-profile location above. This avoids the slow small-file installation observed on the external exFAT drive used for the source checkout; it does not require moving the source repository or changing package versions.

Obtain all 27 registered PDF editions lawfully using [SOURCES.md](../resources/SOURCES.md). Save them as `PV26-S001.pdf` through `PV26-S027.pdf` in `$ProvokeHome\pdfs`. Do not add them or extracted medical text to Git.

```powershell
& $ProvokePython -B scripts/prepare_models.py --output "$ProvokeHome\models"
& $ProvokePython -B scripts/prepare_models.py --counter-only --output "$ProvokeHome\counter-model"
```

These commands use the fixed revisions and file digests in `resources/model_sources.json`. Keep the download cache and model outputs outside the checkout. On Windows the Hub cache can operate without symbolic-link permission, using extra disk space; administrator access or Developer Mode is not required just for that cache. For an offline target machine, use the portable cache procedure in [GETTING_STARTED.md](GETTING_STARTED.md).

## 2. Obtain the fixed Windows counting server

The upstream Windows x64 CPU release `b11115` points to the same recorded source commit `d5f66492e661b63e6c74822c2b72f5146053994e` as the Linux build. Download it directly from [the upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/b11115); no native executable is bundled in Provoke.

```powershell
$CounterArchive = Join-Path $ProvokeHome 'llama-b11115-bin-win-cpu-x64.zip'
Invoke-WebRequest -Uri 'https://github.com/ggml-org/llama.cpp/releases/download/b11115/llama-b11115-bin-win-cpu-x64.zip' -OutFile $CounterArchive
$ExpectedCounterHash = '172305d2fe6e5b4aafeff8c49f9e9857a3ef8be98d00672191f8e47ef4f7b09a'
if ((Get-FileHash -LiteralPath $CounterArchive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $ExpectedCounterHash) {
    throw 'Counting-server archive hash mismatch; do not run or substitute it.'
}
Expand-Archive -LiteralPath $CounterArchive -DestinationPath "$ProvokeHome\counter-bin"
& "$ProvokeHome\counter-bin\llama-server.exe" --version
```

The GGUF download is verified separately by `prepare_models.py`. Do not replace it with a differently quantized file. Leave enough memory for the quantized model, context buffers and retrieval models; model download size is not the whole RAM requirement.

Start the dedicated counter in its own terminal:

```powershell
& "$ProvokeHome\counter-bin\llama-server.exe" `
  --model "$ProvokeHome\counter-model\Qwen_Qwen3.5-9B-Q4_K_M.gguf" `
  --alias qwen3.5-9b --host 127.0.0.1 --port 8091 `
  --ctx-size 16384 --parallel 1 --n-gpu-layers 0 `
  --threads 2 --threads-batch 2 --jinja
```

Wait until ready. In another terminal, set `$ProvokeHome` and `$ProvokePython` again, change to the repository root, and check:

```powershell
& $ProvokePython -B scripts/check_counting_service.py --url http://127.0.0.1:8091
```

The counter check does not generate an answer. Keep the service on loopback and stop only your dedicated process when finished. If the port is occupied, choose an unused one consistently in the launch command and private configuration. The original input margin and overhead remain approximate cloud-input safeguards, not proof of exact cloud-tokenizer equality.

## 3. Build the local corpus and private configuration

Replace `YOUR_ENDPOINT` with a provider endpoint that supports the exact fixed model, native functions, JSON Schema stages, nonthinking generation and complete usage reporting.

```powershell
& $ProvokePython -B scripts/build_resources.py `
  --pdf-dir "$ProvokeHome\pdfs" --models-dir "$ProvokeHome\models" `
  --output "$ProvokeHome\resources" `
  --model-url 'https://YOUR_ENDPOINT/compatible-mode/v1/chat/completions' `
  --tokenizer-url http://127.0.0.1:8091
```

The build checks all model inputs and every extracted page, constructs the index and validates the result before emitting `resources\config.local.json`. A local build has its own manifest; the original study manifest is preserved. A new output name is required after a failed build. Do not change fingerprints or silently replace an unavailable edition. This stage can take time on a CPU and does not call the cloud answer model.

## 4. Supply your key and run

Read the credential without displaying it or putting it into command history:

```powershell
$ApiCredential = Read-Host 'DASHSCOPE_API_KEY' -AsSecureString
$env:DASHSCOPE_API_KEY = [System.Net.NetworkCredential]::new('', $ApiCredential).Password
& $ProvokePython -B scripts/check_environment.py --config "$ProvokeHome\resources\config.local.json"
```

Save an adult HCM question and its available information as an external UTF-8 file, `$ProvokeHome\question.txt`. The next command starts billable cloud requests:

```powershell
& $ProvokePython -B -m provoke --name first_consultation `
  --config "$ProvokeHome\resources\config.local.json" `
  --question-file "$ProvokeHome\question.txt"
$ConsultationExitCode = $LASTEXITCODE
Remove-Item Env:DASHSCOPE_API_KEY
$ConsultationExitCode
```

Inspect `resources\consultations\first_consultation\results.json`, `summary.json` and `answers.html`. Retain first answers and failures; use a new run name rather than overwriting a previous run. Exit 0 describes a technically complete saved run, including eligible limited answers, and does not establish medical correctness. See [OUTPUTS.md](OUTPUTS.md) and the known limitations in the README.
