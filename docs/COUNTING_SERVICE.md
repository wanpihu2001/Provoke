# CPU counting service

Native Windows/PowerShell deployment uses the verified upstream CPU binary at the same source commit; see [WINDOWS.md](WINDOWS.md). The source-build instructions below describe Linux.

Provoke uses the native llama.cpp `/apply-template` and `/tokenize` endpoints for approximate input estimates. It does not use this service to generate clinical answers. The cloud model remains `qwen3.7-flash-2026-07-15`; the counter uses the recorded Qwen3.5-9B GGUF/tokenizer/template. Do not substitute another tokenizer or omit tool definitions just to make counting pass.

Upstream contracts: [llama.cpp server at the recorded commit](https://github.com/ggml-org/llama.cpp/blob/d5f66492e661b63e6c74822c2b72f5146053994e/scripts/server/README.md). Model source: [bartowski/Qwen_Qwen3.5-9B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-9B-GGUF). Exact revisions, sizes, digests and licenses are in `resources/model_sources.json`.

## 1. Obtain the fixed GGUF

With the setup environment active, from the Provoke repository root:

```sh
export PROVOKE_HOME="$HOME/provoke-local"
python -B scripts/prepare_models.py --counter-only --output "$PROVOKE_HOME/counter-model"
```

This downloads `Qwen_Qwen3.5-9B-Q4_K_M.gguf` from revision `182be2fd6c7bc44887d88a91cb03ff009cc9f549`. Its recorded size is 6,169,341,984 bytes, and SHA-256 is:

```text
d784ce9eda1a5a7b51e8f705a9e6310844bf4f173654d115823c775fdea56d43
```

If downloading on another machine, obtain the exact file from that pinned upstream revision, verify the digest, then copy it to the target host. No private Hugging Face credential is required for this public model. Keep the GGUF outside Git; the Apache-2.0 model terms remain applicable. A differently named or quantized model is not automatically an equivalent counter.

## 2. Build the pinned native server

On Ubuntu/Debian, install a system C/C++ toolchain, CMake and Git (using your normal administrator-approved installation process, for example `sudo apt-get install build-essential cmake git`). Avoid mixing Conda C compilers with system C++/linker libraries.

```sh
git clone https://github.com/ggml-org/llama.cpp.git "$PROVOKE_HOME/llama.cpp"
git -C "$PROVOKE_HOME/llama.cpp" checkout --detach d5f66492e661b63e6c74822c2b72f5146053994e
env -u CC -u CXX -u CFLAGS -u CXXFLAGS -u CPPFLAGS -u LDFLAGS -u LIBRARY_PATH -u CMAKE_PREFIX_PATH \
  cmake -S "$PROVOKE_HOME/llama.cpp" -B "$PROVOKE_HOME/llama.cpp/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$PROVOKE_HOME/llama.cpp/build" --config Release --target llama-server -j2
```

These commands build a separate CPU server. They do not alter an existing model service or require GPU offloading. The CMake flags and compiler paths describe the Linux procedure; they are not Windows native-build instructions. Ensure enough available RAM for the 9B quantized model and its context buffers, and free disk for the download/build. Do not start it on an already occupied port or stop someone else's process to free one.

## 3. Start it in its own terminal

```sh
"$PROVOKE_HOME/llama.cpp/build/bin/llama-server" \
  --model "$PROVOKE_HOME/counter-model/Qwen_Qwen3.5-9B-Q4_K_M.gguf" \
  --alias qwen3.5-9b \
  --host 127.0.0.1 --port 8091 \
  --ctx-size 16384 --parallel 1 \
  --n-gpu-layers 0 --threads 2 --threads-batch 2 --jinja
```

Wait for readiness. In a second terminal, reactivate the Provoke setup environment and run:

```sh
python -B scripts/check_counting_service.py --url http://127.0.0.1:8091
```

The checker makes only health/identity/template/token requests. It never calls `/completion`, `/v1/chat/completions` or a cloud model. It tests system/user messages, a native tool schema, and repeated tokenization with `add_special=false`. The frozen Agent sends `chat_template_kwargs={"enable_thinking": false}` to `/apply-template`. Keep `--jinja` enabled so the model template and tools are handled by the recorded path.

The local server's 16,384 context setting applies to its own possible inference buffers; the two counting endpoints format/tokenize text without generating a response. Provoke's cloud input capacity remains separately checked against its frozen 32,768-token project limit using the local count plus the existing margin and overhead. This is not a claim of exact cloud-tokenizer equality.

## Troubleshooting

- Connection refused/503: wait for the model to load and check the foreground server log. Check your own process/port; do not disable capacity checks or point at an unrelated service.
- Tool template or integer-token check fails: verify the exact commit, GGUF digest and `--jinja`; preserve the failure. Another chat-compatible API may not implement these native endpoints.
- Compilation references missing `/lib64` or incompatible Conda libraries: use one consistent system compiler toolchain and a fresh build directory with the command-local environment cleanup above. Do not modify system library links or shared model installations as a workaround.
- The host cannot reach the model/source repositories: download the pinned artifacts on an authorized online machine and transfer them, preserving their hashes and licenses. Do not switch to an unrecorded revision.

The server binds to loopback for this local setup. Stop only the dedicated foreground process when finished. No service credentials or deployment-specific hostnames belong in the published repository.
