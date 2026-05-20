# SmolLM – Deep Dive: Integration, Operation & Internals

This document covers **everything** that happens inside the `smollm` Android library module:
how the C++ `llama.cpp` engine is compiled, bridged with JNI, and operated token-by-token from Kotlin.

> **Companion reading:** `DEVELOPER_GUIDE.md` covers the app-level usage of this module (sections 6 & 7). This document goes one level deeper and explains *how it actually works* at the native code level.

---

## Table of Contents

1. [Module Layout](#1-module-layout)
2. [Build System – CMake & the Multi-.so Strategy](#2-build-system--cmake--the-multi-so-strategy)
   - 2.1 [Why Multiple Shared Libraries?](#21-why-multiple-shared-libraries)
   - 2.2 [CMake Functions Explained](#22-cmake-functions-explained)
   - 2.3 [Compile Flags & Link Flags](#23-compile-flags--link-flags)
   - 2.4 [GGUFReader – A Separate Library](#24-ggufreader--a-separate-library)
3. [Runtime Library Selection (Kotlin Side)](#3-runtime-library-selection-kotlin-side)
4. [GGUF Metadata Reading – GGUFReader.cpp](#4-gguf-metadata-reading--ggufreaderCpp)
   - 4.1 [What is GGUF?](#41-what-is-gguf)
   - 4.2 [GGUFReader JNI Functions](#42-ggufreader-jni-functions)
   - 4.3 [Key Names in the GGUF Header](#43-key-names-in-the-gguf-header)
5. [LLMInference C++ Class](#5-llminference-c-class)
   - 5.1 [Member Variables Explained](#51-member-variables-explained)
   - 5.2 [`loadModel()` – Initialisation Step by Step](#52-loadmodel--initialisation-step-by-step)
   - 5.3 [`addChatMessage()` – Building the Conversation List](#53-addchatmessage--building-the-conversation-list)
   - 5.4 [`startCompletion()` – Prompt Preparation](#54-startcompletion--prompt-preparation)
   - 5.5 [`completionLoop()` – The Token-by-Token Generation Engine](#55-completionloop--the-token-by-token-generation-engine)
   - 5.6 [`stopCompletion()` – Finalising a Response](#56-stopcompletion--finalising-a-response)
   - 5.7 [`benchModel()` – Performance Measurement](#57-benchmodel--performance-measurement)
   - 5.8 [Destructor – Memory Cleanup](#58-destructor--memory-cleanup)
6. [JNI Bridge – smollm.cpp](#6-jni-bridge--smollmcpp)
   - 6.1 [The Pointer-as-Handle Pattern](#61-the-pointer-as-handle-pattern)
   - 6.2 [JNI Function Mapping Table](#62-jni-function-mapping-table)
   - 6.3 [Error Propagation to Kotlin](#63-error-propagation-to-kotlin)
   - 6.4 [String Marshalling](#64-string-marshalling)
7. [Kotlin SmolLM API – How It Wraps JNI](#7-kotlin-smollm-api--how-it-wraps-jni)
   - 7.1 [`load()` – Glues GGUFReader + JNI](#71-load--glues-ggufreader--jni)
   - 7.2 [`getResponseAsFlow()` – Streaming via Kotlin Flow](#72-getresponseasflow--streaming-via-kotlin-flow)
   - 7.3 [`getResponse()` – Blocking Version](#73-getresponse--blocking-version)
8. [Full Inference Pipeline: End-to-End Trace](#8-full-inference-pipeline-end-to-end-trace)
9. [Concurrency Model Inside smollm](#9-concurrency-model-inside-smollm)
10. [KV Cache – How Context is Preserved](#10-kv-cache--how-context-is-preserved)
11. [The `storeChats` Flag – Chat vs Task Mode](#11-the-storechats-flag--chat-vs-task-mode)
12. [UTF-8 Token Buffering](#12-utf-8-token-buffering)
13. [Sampler Chain – How Tokens Are Chosen](#13-sampler-chain--how-tokens-are-chosen)
14. [Benchmarking Internals](#14-benchmarking-internals)
15. [Quick Reference: Data Flow Diagram](#15-quick-reference-data-flow-diagram)

---

## 1. Module Layout

```
smollm/
├── build.gradle.kts          # Android Library config; NDK + CMake wiring
└── src/
    ├── main/
    │   ├── cpp/
    │   │   ├── CMakeLists.txt     # Builds all .so variants + ggufreader.so
    │   │   ├── LLMInference.h     # C++ class declaration
    │   │   ├── LLMInference.cpp   # Core inference logic (model load, token loop)
    │   │   ├── smollm.cpp         # JNI binding — bridges Kotlin ↔ C++
    │   │   └── GGUFReader.cpp     # JNI binding — reads GGUF file metadata
    │   └── java/io/shubham0204/smollm/
    │       ├── SmolLM.kt          # Public Kotlin API
    │       └── GGUFReader.kt      # Public Kotlin API for metadata reading
    └── androidTest/               # Instrumentation tests
```

The `llama.cpp` directory (project root) is a **git submodule**. CMakeLists.txt adds it as a subdirectory:
```cmake
add_subdirectory(../../../../llama.cpp llama.cpp)
```

---

## 2. Build System – CMake & the Multi-.so Strategy

### 2.1 Why Multiple Shared Libraries?

Android's ABI split mechanism would normally give you one `.so` per CPU architecture. But SmolChat goes further — it ships **multiple `.so` files for the same architecture (arm64-v8a)**, each compiled with progressively broader ARM instruction set extensions.

This means a Snapdragon 8 Gen 3 device gets a completely different native binary than a mid-range ARMv8 device — and the difference in inference speed can be 2–4×.

Libraries produced per ABI:

| ABI | Libraries built |
|---|---|
| `arm64-v8a` | `libsmollm.so` (baseline), `libsmollm_v8.so`, `libsmollm_v8_2_fp16.so`, `libsmollm_v8_2_fp16_dotprod.so`, `libsmollm_v8_4_fp16_dotprod.so`, `libsmollm_v8_4_fp16_dotprod_sve.so`, `libsmollm_v8_4_fp16_dotprod_i8mm.so`, `libsmollm_v8_4_fp16_dotprod_i8mm_sve.so` |
| `armeabi-v7a` | `libsmollm.so`, `libsmollm_v7a.so` |

Plus, for **both** ABIs: `libggufreader.so`

### 2.2 CMake Functions Explained

The CMakeLists defines three helper functions:

#### `build_library(target_name)` — base function
```cmake
add_library(${target_name} SHARED LLMInference.cpp smollm.cpp)
target_include_directories(...)       # exposes llama.cpp headers
target_compile_options(...           # -fvisibility=hidden (minimise export table)
                                     # -ffunction-sections / -fdata-sections (dead code removal)
target_link_libraries(... android log llama common vulkan)
target_link_options(... -Wl,--gc-sections -flto -Wl,--exclude-libs,ALL)
```

Every built library links against:
- `android` — NDK Android APIs
- `log` — `__android_log_print` for Logcat
- `llama` — the llama.cpp inference library
- `common` — llama.cpp helper utilities (tokenisation, chat templates, etc.)
- `vulkan` — linked but only active if a Vulkan backend is detected at runtime

#### `build_library_arm64(target_name, cpu_flags)` — ARM64-specific
Calls `build_library`, then additionally:
```cmake
-DGGML_USE_CPU -DGGML_USE_CPU_AARCH64  # enable AARCH64-specific ggml kernels
GGML_CPU_KLEIDIAI=ON                   # enable KleidiAI kernels (ARM's ML library)
GGML_OPENMP=ON                         # enable OpenMP for multi-threading
${cpu_flags} -O3                        # e.g. -march=armv8.4-a+fp16+dotprod+i8mm
```

#### `build_library_armv7a(target_name, flags, fpu, fpu_abi)` — 32-bit ARM
```cmake
-DGGML_USE_CPU -march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=softfp -O3
```

#### `build_library_universal(target_name)` — Emulator/fallback
```cmake
-DGGML_USE_CPU -O3   # no SIMD extensions; portable baseline
```

### 2.3 Compile Flags & Link Flags

| Flag | Effect |
|---|---|
| `-fvisibility=hidden` | Hides all symbols by default; reduces `.so` export table size |
| `-fvisibility-inlines-hidden` | Same for inline functions |
| `-ffunction-sections` | Each function → its own ELF section |
| `-fdata-sections` | Each variable → its own ELF section |
| `-Wl,--gc-sections` | Linker removes unreferenced sections → smaller binary |
| `-flto` | Link-Time Optimisation → inlining across compilation units |
| `-Wl,--exclude-libs,ALL` | Hides symbols from linked static libs |
| `-O3` | Maximum compiler optimisation level |
| `-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON` | (Gradle) enables 16 KB page-aligned `.so` files for Android 15+ |

### 2.4 GGUFReader – A Separate Library

`libggufreader.so` is built independently:
```cmake
add_library(ggufreader SHARED GGUFReader.cpp)
target_include_directories(... ${GGML_DIR}/include)
target_link_libraries(ggufreader ggml)   # only needs ggml, not full llama
```

It only needs `gguf.h` from `ggml` to parse the file header — it does not perform any computation, so it's kept lean.

---

## 3. Runtime Library Selection (Kotlin Side)

When the JVM loads the `SmolLM` class for the first time, the `companion object { init { ... } }` block runs immediately (before any constructor call). This is where the right `.so` is selected:

```kotlin
companion object {
    init {
        val cpuFeatures = getCPUFeatures()   // reads /proc/cpuinfo → "Features: ..." line
        val hasFp16    = cpuFeatures.contains("fp16") || cpuFeatures.contains("fphp")
        val hasDotProd = cpuFeatures.contains("dotprod") || cpuFeatures.contains("asimddp")
        val hasSve     = cpuFeatures.contains("sve")
        val hasI8mm    = cpuFeatures.contains("i8mm")
        val isAtLeastArmV82 = cpuFeatures.contains("asimd") &&
                               cpuFeatures.contains("crc32") &&
                               cpuFeatures.contains("aes")
        val isAtLeastArmV84 = cpuFeatures.contains("dcpop") && cpuFeatures.contains("uscat")
        val isEmulated = Build.HARDWARE.contains("goldfish") || Build.HARDWARE.contains("ranchu")
        // ...decision tree → System.loadLibrary("smollm_v8_4_fp16_dotprod_i8mm_sve") etc.
    }
}
```

**Why `/proc/cpuinfo`?** Android doesn't expose CPU feature flags via a public API, so the app reads the kernel-provided `Features:` line directly.

**Feature flags and their meaning:**

| Flag in `/proc/cpuinfo` | Meaning |
|---|---|
| `fp16` / `fphp` | Half-precision FP arithmetic (reduces bandwidth for activations) |
| `dotprod` / `asimddp` | 8-bit dot-product SIMD (critical for INT8 quantised weights) |
| `sve` | Scalable Vector Extension (variable-width SIMD, 128–2048 bits) |
| `i8mm` | 8-bit integer matrix multiply (fastest path for INT8 inference) |
| `asimd` + `crc32` + `aes` | ARMv8.2-a baseline indicators |
| `dcpop` + `uscat` | ARMv8.4-a indicators |
| `goldfish` / `ranchu` | QEMU-based emulator hardware identifiers |

---

## 4. GGUF Metadata Reading – GGUFReader.cpp

### 4.1 What is GGUF?

GGUF (GGML Universal File) is the binary container format used by llama.cpp. An GGUF file contains:
- A **header** with key-value metadata (architecture name, context length, vocabulary, chat template, quantisation type, etc.)
- **Tensor data** (the actual model weights, quantised)

The metadata is structured as a dictionary of typed key-value pairs, accessible via `gguf_find_key()` + `gguf_get_val_*()`.

### 4.2 GGUFReader JNI Functions

#### `getGGUFContextNativeHandle(modelPath: String): Long`

```cpp
gguf_init_params initParams = { .no_alloc = true, .ctx = nullptr };
gguf_context* ggufContext   = gguf_init_from_file(modelPathCStr, initParams);
return reinterpret_cast<jlong>(ggufContext);
```

- `no_alloc = true` — **critical**: this tells gguf to parse only the header, NOT load the weight tensors into RAM. This is why metadata read is fast (milliseconds) vs model loading (seconds).
- Returns the C++ pointer cast to a `jlong`, which Kotlin stores as `nativeHandle: Long`.

#### `getContextSize(nativeHandle: Long): Long`

```cpp
// Step 1: find the model architecture name
int64_t architectureKeyId = gguf_find_key(ggufContext, "general.architecture");
std::string architecture  = gguf_get_val_str(ggufContext, architectureKeyId);
// Result example: "llama" or "phi3" or "gemma"

// Step 2: construct the context length key dynamically
std::string contextLengthKey = architecture + ".context_length";
// Result example: "llama.context_length" or "phi3.context_length"

// Step 3: read the value
uint32_t contextLength = gguf_get_val_u32(ggufContext, contextLengthKeyId);
```

Returns `-1` (→ `null` in Kotlin) if the key is absent.

#### `getChatTemplate(nativeHandle: Long): String`

```cpp
int64_t chatTemplateKeyId = gguf_find_key(ggufContext, "tokenizer.chat_template");
chatTemplate = gguf_get_val_str(ggufContext, chatTemplateKeyId);
```

Returns `""` (→ `null` in Kotlin) if the key is absent.

### 4.3 Key Names in the GGUF Header

| GGUF Key | Type | Purpose |
|---|---|---|
| `general.architecture` | string | Architecture name (e.g. `"llama"`) |
| `{arch}.context_length` | uint32 | Maximum context window in tokens |
| `tokenizer.chat_template` | string | Jinja2 template for conversation formatting |

---

## 5. LLMInference C++ Class

### 5.1 Member Variables Explained

```cpp
class LLMInference {
    llama_context* _ctx;       // Inference context (holds KV cache, computation state)
    llama_model*   _model;     // Loaded model weights (shared across contexts in theory)
    llama_sampler* _sampler;   // Sampling chain (temperature → distribution)
    llama_token    _currToken; // Last sampled token (reused as batch input next iteration)
    llama_batch*   _batch;     // Input token batch for llama_decode()

    llama_batch    g_batch;    // Separate batch used only during benchmarking

    std::vector<llama_chat_message> _messages;
    // Every {role, content} pair in the current conversation.
    // Roles are "system", "user", "assistant".
    // Memory is heap-allocated via strdup(); freed in destructor.

    std::vector<char> _formattedMessages;
    // Buffer holding the result of applying the Jinja2 chat template to _messages.
    // Size = context window size (chars). Acts as the tokenisation input.

    std::vector<llama_token> _promptTokens;
    // Token IDs for the current query after tokenisation.

    const char* _chatTemplate;
    // Pointer to the Jinja2 template string (either from GGUF or passed by caller).

    std::string _response;
    // Accumulates the full response text across all completionLoop() calls.

    std::string _cacheResponseTokens;
    // Buffer for incomplete multi-byte UTF-8 sequences (see Section 12).

    bool _storeChats;
    // If false (task mode): messages cleared before each query, KV cache not kept.

    int64_t _responseGenerationTime = 0;  // total microseconds spent in completionLoop()
    long    _responseNumTokens      = 0;  // total tokens generated

    int _nCtxUsed = 0;
    // Context tokens consumed = max sequence position in KV cache + 1
};
```

---

### 5.2 `loadModel()` – Initialisation Step by Step

```cpp
void LLMInference::loadModel(const char* model_path, float minP, float temperature,
                              bool storeChats, long contextSize, const char* chatTemplate,
                              int nThreads, bool useMmap, bool useMlock)
```

**Step 1 – Load dynamic backends**
```cpp
ggml_backend_load_all();
```
Loads any available hardware backends (CPU, Vulkan, etc.). On most Android devices this activates only the CPU backend.

**Step 2 – Load model weights**
```cpp
llama_model_params model_params = llama_model_default_params();
model_params.use_mmap  = useMmap;   // mmap avoids copying weight data into RAM
model_params.use_mlock = useMlock;  // mlock pins RAM pages, preventing swap
_model = llama_model_load_from_file(model_path, model_params);
```
- **`use_mmap = true`** (default): the OS maps the file into the virtual address space. Pages are loaded on-demand from disk. Fast load time; shares pages across processes.
- **`use_mlock = false`** (default): pages can be swapped. Setting to `true` on a low-RAM device can cause OOM instead.

**Step 3 – Create inference context**
```cpp
llama_context_params ctx_params = llama_context_default_params();
ctx_params.n_ctx     = contextSize;  // token slots in the KV cache
ctx_params.n_batch   = contextSize;  // max tokens processable in one llama_decode() call
ctx_params.n_threads = nThreads;     // CPU threads for matrix multiplications
ctx_params.no_perf   = true;         // disable unnecessary perf counters
_ctx = llama_init_from_model(_model, ctx_params);
```
The context allocates the **KV cache** here. Size = `n_ctx × n_layers × 2 × head_dim × sizeof(float16)`. A 2048-token context on a 1.7B model uses ~200 MB.

**Step 4 – Create sampler chain**
```cpp
_sampler = llama_sampler_chain_init(sampler_params);
llama_sampler_chain_add(_sampler, llama_sampler_init_temp(temperature));
llama_sampler_chain_add(_sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
```
Two-stage chain:
1. **Temperature sampler**: divides all logits by `temperature` before softmax. Lower → sharper distribution (more deterministic). Higher → flatter (more creative).
2. **Distribution sampler**: draws a token from the resulting softmax probability distribution using a PRNG.

Note: `min_p` is configured in `InferenceParams` but currently the sampler chain uses only temperature + distribution sampling. The `minP` parameter is passed through JNI but the chain does not currently add a `llama_sampler_init_min_p()` stage — it is available in the llama.cpp API for future use.

**Step 5 – Set chat template**
```cpp
if (chatTemplate == nullptr) {
    _chatTemplate = llama_model_chat_template(_model, nullptr);
} else {
    _chatTemplate = strdup(chatTemplate);  // heap-copy the caller's string
}
```
If the Kotlin layer passes `null` (which it never does — it always provides a template), the model's embedded template is used. Otherwise, the caller's string is `strdup`'d because the JNI char* would be released after the call.

---

### 5.3 `addChatMessage()` – Building the Conversation List

```cpp
void LLMInference::addChatMessage(const char* message, const char* role) {
    _messages.push_back({strdup(role), strdup(message)});
}
```

`strdup()` allocates a heap copy of each string because the JNI strings (`GetStringUTFChars`) are released by the caller immediately after each JNI call. Without `strdup`, the pointers would become dangling.

Each message is stored as a `llama_chat_message`:
```c
struct llama_chat_message {
    const char* role;     // "system", "user", or "assistant"
    const char* content;  // message text
};
```

This vector is accumulated across multiple `addChatMessage` calls from Kotlin (system prompt + all historical messages + the new user query).

---

### 5.4 `startCompletion()` – Prompt Preparation

Called once per query, right before the token loop begins.

```cpp
void LLMInference::startCompletion(const char* query) {
    // In task mode: clear the formatted buffer to forget previous context
    if (!_storeChats) {
        _formattedMessages.clear();
        _formattedMessages = std::vector<char>(llama_n_ctx(_ctx));
    }

    _responseGenerationTime = 0;
    _responseNumTokens = 0;

    // Push the new user query into the message list
    addChatMessage(query, "user");

    // — CHAT TEMPLATE APPLICATION —
    // Convert _messages (vector<llama_chat_message>) to common_chat_msg format
    std::vector<common_chat_msg> messages;
    for (const llama_chat_message& message : _messages) {
        common_chat_msg msg;
        msg.role    = message.role;
        msg.content = message.content;
        messages.push_back(msg);
    }

    // Apply the Jinja2 template: produces a single formatted string
    // e.g. "<|im_start|>system You are helpful<|im_end|>\n<|im_start|>user Hello<|im_end|>\n<|im_start|>assistant "
    common_chat_templates_inputs inputs;
    inputs.use_jinja = true;
    inputs.messages  = messages;
    auto templates   = common_chat_templates_init(_model, _chatTemplate);
    std::string prompt = common_chat_templates_apply(templates.get(), inputs).prompt;

    // — TOKENISATION —
    // Convert the formatted string into a sequence of integer token IDs
    _promptTokens = common_tokenize(llama_model_get_vocab(_model), prompt, true, true);
    //                                                              add_special=true, parse_special=true

    // — BATCH SETUP —
    // Point the batch at the token array (no copy; just a pointer + count)
    _batch = new llama_batch();
    _batch->token    = _promptTokens.data();
    _batch->n_tokens = _promptTokens.size();
}
```

**Key concepts:**

- **Jinja2 template application** (`common_chat_templates_apply`): llama.cpp ships a built-in Jinja2 engine. The template turns the list of messages into the specific format expected by that model family. Examples:
  - **ChatML** (SmolLM, Qwen): `<|im_start|>role content<|im_end|>`
  - **Llama 3**: `<|begin_of_text|><|start_header_id|>role<|end_header_id|>content<|eot_id|>`
  - **Phi-3**: `<|user|>content<|end|><|assistant|>`

- **Tokenisation** (`common_tokenize`): converts the formatted string into integer token IDs from the model's vocabulary. The `true, true` arguments add BOS (beginning-of-sequence) and parse special tokens.

- **Batch**: a `llama_batch` is llama.cpp's way of describing a set of tokens to process. Initially it covers the entire prompt (all previous context + new query).

---

### 5.5 `completionLoop()` – The Token-by-Token Generation Engine

This is the hot path — called once per generated token and returns a string piece to Kotlin.

```cpp
std::string LLMInference::completionLoop() {
    // 1. CONTEXT OVERFLOW CHECK
    uint32_t contextSize = llama_n_ctx(_ctx);
    _nCtxUsed = llama_memory_seq_pos_max(llama_get_memory(_ctx), 0) + 1;
    if (_nCtxUsed + _batch->n_tokens > contextSize) {
        throw std::runtime_error("context size reached");
    }
    // If exceeded, Kotlin catches this as IllegalStateException and stops generation.

    auto start = ggml_time_us();   // microsecond timestamp

    // 2. FORWARD PASS
    if (llama_decode(_ctx, *_batch) < 0) {
        throw std::runtime_error("llama_decode() failed");
    }
    // llama_decode() runs the transformer forward pass for all tokens in _batch.
    // Results (logits for the last token) are stored inside _ctx.
    // On the FIRST call: _batch has ALL prompt tokens → full prompt processed at once.
    // On SUBSEQUENT calls: _batch has just 1 token (the last generated token).

    // 3. SAMPLING
    _currToken = llama_sampler_sample(_sampler, _ctx, -1);
    // Runs the sampler chain on the logits for the last token position (-1 = last).
    // Returns the sampled token ID.

    // 4. END-OF-GENERATION CHECK
    if (llama_vocab_is_eog(llama_model_get_vocab(_model), _currToken)) {
        addChatMessage(strdup(_response.data()), "assistant");
        _response.clear();
        return "[EOG]";
    }
    // EOG = end-of-generation token (e.g. <|im_end|>, <|eot_id|>, </s>, <eos>).
    // On EOG: push the completed response into _messages as an "assistant" entry,
    // so subsequent queries know the full conversation history.

    // 5. TOKEN → TEXT CONVERSION
    std::string piece = common_token_to_piece(_ctx, _currToken, true);
    // Converts the integer token ID back to its string representation (e.g. " hello").
    // May be empty for special tokens or partial multi-byte sequences.

    // 6. TIMING
    auto end = ggml_time_us();
    _responseGenerationTime += (end - start);
    _responseNumTokens      += 1;

    // 7. UTF-8 BUFFER
    _cacheResponseTokens += piece;
    if (_isValidUtf8(_cacheResponseTokens.c_str())) {
        _response += _cacheResponseTokens;
        std::string valid_piece = _cacheResponseTokens;
        _cacheResponseTokens.clear();
        return valid_piece;   // send complete UTF-8 chunk to Kotlin
    }
    // If not valid UTF-8 yet, hold it in _cacheResponseTokens and return ""
    // (Kotlin Flow emits nothing for empty string pieces).

    // 8. KV CACHE RE-USE — SET UP NEXT ITERATION
    _batch->token    = &_currToken;  // pointer to the single newly generated token
    _batch->n_tokens = 1;
    // Next call to llama_decode() will process only this 1 token.
    // All previous tokens are already cached in the KV cache inside _ctx.
    return "";
}
```

**The KV cache is the key performance mechanism:**
- On the first `llama_decode()` call, the model processes all N prompt tokens simultaneously. Their key-value attention pairs are stored in the KV cache.
- On each subsequent call, only 1 new token is fed in. The attention mechanism retrieves previous KV pairs from cache — no recomputation needed.
- This is why the first response is slow (prompt processing, PP) but subsequent tokens come faster (token generation, TG).

---

### 5.6 `stopCompletion()` – Finalising a Response

```cpp
void LLMInference::stopCompletion() {
    if (_storeChats) {
        addChatMessage(_response.c_str(), "assistant");
    }
    _response.clear();
}
```

In **chat mode** (`_storeChats = true`): pushes the response into `_messages` so the model will see it as context on the next query. This is how multi-turn conversation works.

In **task mode** (`_storeChats = false`): discards the response. `startCompletion()` will also clear `_formattedMessages`, effectively resetting state.

> Note: `completionLoop()` also calls `addChatMessage()` when it detects `[EOG]`. `stopCompletion()` is an additional safeguard called by Kotlin in the `finally`-equivalent part of the Flow builder.

---

### 5.7 `benchModel()` – Performance Measurement

Runs two independent tests:

**Test 1 – Prompt Processing (PP)**
```cpp
// Fill a batch with `pp` fake tokens (token ID = 1)
for (i = 0; i < pp; i++) { common_batch_add(g_batch, 1, i, {0}, false); }
g_batch.logits[g_batch.n_tokens - 1] = true;  // only compute logits for last token
llama_memory_clear(...);     // flush KV cache
llama_decode(_ctx, g_batch); // run the forward pass on pp tokens
// Measure: pp / time_seconds = tokens/second for prompt ingestion
```

**Test 2 – Token Generation (TG)**
```cpp
llama_memory_clear(...);  // flush KV cache
for (i = 0; i < tg; i++) {
    // one token per iteration, pl parallel sequences
    for (j = 0; j < pl; j++) { common_batch_add(g_batch, 0, i, {j}, true); }
    llama_decode(_ctx, g_batch);
}
// Measure: (pl × tg) / time_seconds = tokens/second for generation
```

Runs `nr` repetitions, reports mean ± std dev in Markdown table format:
```
| model | size | params | backend | test | t/s |
| --- | --- | --- | --- | --- | --- |
| SmolLM2-135M-Instruct | 0.270GiB | 0.135B | CPU | pp 512 | 312.5 ± 0 |
| SmolLM2-135M-Instruct | 0.270GiB | 0.135B | CPU | tg 128 | 89.2 ± 2.1 |
```

---

### 5.8 Destructor – Memory Cleanup

```cpp
LLMInference::~LLMInference() {
    for (llama_chat_message& message : _messages) {
        free(const_cast<char*>(message.role));    // free strdup'd role
        free(const_cast<char*>(message.content)); // free strdup'd content
    }
    llama_free(_ctx);         // free inference context + KV cache
    llama_model_free(_model); // unmap/free weight data
    delete _batch;            // free batch struct
    llama_sampler_free(_sampler);
}
```

Called from the JNI `close()` function when Kotlin calls `SmolLM.close()` or when the `SmolLMManager` calls `instance.close()` during `unload()`.

---

## 6. JNI Bridge – smollm.cpp

### 6.1 The Pointer-as-Handle Pattern

JNI does not support passing C++ objects directly between Java/Kotlin and native code. The standard solution used here is the **pointer-as-`jlong`** pattern:

```
Kotlin SmolLM.load()
    │
    ▼  calls JNI
Java_..._SmolLM_loadModel(...)
    │
    ├── new LLMInference()          // allocate on C++ heap
    └── return reinterpret_cast<jlong>(ptr)  // address as integer
            │
            ▼
    SmolLM.nativePtr = <returned jlong>   // stored in Kotlin

// On every subsequent call:
Java_..._SmolLM_addChatMessage(jlong modelPtr, ...)
    │
    └── auto* llmInference = reinterpret_cast<LLMInference*>(modelPtr)
         // cast back to C++ pointer and call the method
```

This means the Kotlin object (`SmolLM`) does NOT own the C++ object; it just holds its memory address. The C++ object lives until `delete llmInference` is called in `Java_..._SmolLM_close()`.

### 6.2 JNI Function Mapping Table

| Kotlin `external fun` | JNI function in `smollm.cpp` | C++ method |
|---|---|---|
| `loadModel(...)` | `Java_io_shubham0204_smollm_SmolLM_loadModel` | `LLMInference::loadModel()` |
| `addChatMessage(ptr, msg, role)` | `Java_..._addChatMessage` | `LLMInference::addChatMessage()` |
| `getResponseGenerationSpeed(ptr)` | `Java_..._getResponseGenerationSpeed` | `LLMInference::getResponseGenerationTime()` |
| `getContextSizeUsed(ptr)` | `Java_..._getContextSizeUsed` | `LLMInference::getContextSizeUsed()` |
| `close(ptr)` | `Java_..._close` | `delete llmInference` (→ destructor) |
| `startCompletion(ptr, prompt)` | `Java_..._startCompletion` | `LLMInference::startCompletion()` |
| `completionLoop(ptr)` | `Java_..._completionLoop` | `LLMInference::completionLoop()` |
| `stopCompletion(ptr)` | `Java_..._stopCompletion` | `LLMInference::stopCompletion()` |
| `benchModel(ptr, pp, tg, pl, nr)` | `Java_..._benchModel` | `LLMInference::benchModel()` |

`GGUFReader.kt`'s externals map to `Java_io_shubham0204_smollm_GGUFReader_*` in `GGUFReader.cpp`.

### 6.3 Error Propagation to Kotlin

C++ exceptions cannot cross the JNI boundary natively. The bridge catches them and converts to Java exceptions:

```cpp
try {
    llmInference->startCompletion(promptCstr);
} catch (std::exception& error) {
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), error.what());
    return;
}
```

On the Kotlin side, `SmolLMManager.getResponse()` wraps the Flow collection in a `try/catch (e: Exception)`, which catches these re-thrown `IllegalStateException`s and routes them to `onError(e)`.

The `"context size reached"` error from `completionLoop()` travels this path:
```
C++ throw → JNI ThrowNew → Kotlin IllegalStateException → SmolLMManager.onError → ViewModel alertDialog
```

### 6.4 String Marshalling

All string parameters from Kotlin to C++ go through:
```cpp
jboolean isCopy = true;
const char* cStr = env->GetStringUTFChars(jStr, &isCopy);
// ... use cStr ...
env->ReleaseStringUTFChars(jStr, cStr);  // MUST be released after use
```

`GetStringUTFChars` returns a pointer to a UTF-8 string. `isCopy = true` means the JNI implementation may return a copy (not always guaranteed). **Always** release after use to prevent memory leaks.

Return strings from C++ to Kotlin:
```cpp
return env->NewStringUTF(cppString.c_str());
```

---

## 7. Kotlin SmolLM API – How It Wraps JNI

### 7.1 `load()` – Glues GGUFReader + JNI

```kotlin
suspend fun load(modelPath: String, params: InferenceParams = InferenceParams()) =
    withContext(Dispatchers.IO) {
        // Phase 1: read metadata WITHOUT loading weights
        val ggufReader = GGUFReader()
        ggufReader.load(modelPath)
        val modelContextSize = ggufReader.getContextSize() ?: DefaultInferenceParams.contextSize
        val modelChatTemplate = ggufReader.getChatTemplate() ?: DefaultInferenceParams.chatTemplate

        // Phase 2: load the full model + create context + sampler
        nativePtr = loadModel(
            modelPath,
            params.minP,
            params.temperature,
            params.storeChats,
            params.contextSize ?: modelContextSize,    // caller override wins
            params.chatTemplate ?: modelChatTemplate,  // caller override wins
            params.numThreads,
            params.useMmap,
            params.useMlock,
        )
    }
```

Both operations run on `Dispatchers.IO` (blocking IO thread pool), keeping the main thread free.

### 7.2 `getResponseAsFlow()` – Streaming via Kotlin Flow

```kotlin
fun getResponseAsFlow(query: String): Flow<String> = flow {
    verifyHandle()         // asserts nativePtr != 0
    startCompletion(nativePtr, query)   // JNI → LLMInference::startCompletion()
    var piece = completionLoop(nativePtr)   // JNI → LLMInference::completionLoop()
    while (piece != "[EOG]") {
        emit(piece)        // send token piece downstream to collector
        piece = completionLoop(nativePtr)
    }
    stopCompletion(nativePtr)   // JNI → LLMInference::stopCompletion()
}
```

This `flow { }` builder is a **cold flow** — the loop does not start until a collector (`collect {}`) subscribes. In `SmolLMManager`, collection happens inside a coroutine on `Dispatchers.Default`:

```kotlin
instance.getResponseAsFlow(query).collect { piece ->
    response += piece
    withContext(Dispatchers.Main) {
        onPartialResponseGenerated(response)  // update UI with accumulated string
    }
}
```

Every `emit(piece)` suspends the flow builder and gives control to the collector. After `onPartialResponseGenerated` returns, the flow resumes and calls `completionLoop()` again.

### 7.3 `getResponse()` – Blocking Version

```kotlin
fun getResponse(query: String): String {
    verifyHandle()
    startCompletion(nativePtr, query)
    var piece = completionLoop(nativePtr)
    var response = ""
    while (piece != "[EOG]") {
        response += piece
        piece = completionLoop(nativePtr)
    }
    stopCompletion(nativePtr)
    return response
}
```

No Flow, no coroutine. Used in contexts where a complete response is needed immediately (e.g. tests). Not used in the main app UI path.

---

## 8. Full Inference Pipeline: End-to-End Trace

```
Kotlin: SmolLMManager.load(chat, modelPath, params)
│
├── SmolLM.load(modelPath, params)    [Dispatchers.IO]
│       ├── GGUFReader().load(modelPath)          JNI → gguf_init_from_file() (header only)
│       │       ├── getContextSize()              JNI → reads "{arch}.context_length"
│       │       └── getChatTemplate()             JNI → reads "tokenizer.chat_template"
│       └── loadModel(...)                        JNI → LLMInference::loadModel()
│               ├── ggml_backend_load_all()       register CPU/Vulkan backends
│               ├── llama_model_load_from_file()  mmap weights from .gguf file
│               ├── llama_init_from_model()       allocate KV cache + context
│               ├── llama_sampler_chain_init()    create sampler
│               │       ├── llama_sampler_init_temp(temperature)
│               │       └── llama_sampler_init_dist(seed)
│               └── set _chatTemplate from model or caller
│
├── SmolLM.addSystemPrompt(chat.systemPrompt)
│       └── addChatMessage(ptr, prompt, "system")   JNI → push to _messages
│
└── for each historical message in DB:
        SmolLM.addUserMessage(msg)  or  SmolLM.addAssistantMessage(msg)
                └── addChatMessage(ptr, ..., "user"/"assistant")

─────────── User sends query ────────────────────────────────────────────────────

Kotlin: SmolLMManager.getResponse(query, ...)    [Dispatchers.Default]
│
└── SmolLM.getResponseAsFlow(query).collect { piece → ... }
        │
        ├── startCompletion(ptr, query)          JNI → LLMInference::startCompletion()
        │       ├── addChatMessage(query, "user")     push new query to _messages
        │       ├── common_chat_templates_apply()     Jinja2 → formatted prompt string
        │       ├── common_tokenize()                 string → token ID list
        │       └── _batch = {tokenIDs, count}
        │
        └── LOOP:
            completionLoop(ptr)                   JNI → LLMInference::completionLoop()
            │
            ├── check context overflow (_nCtxUsed + batch_size > n_ctx)
            ├── llama_decode(_ctx, *_batch)       FORWARD PASS (transformer)
            │       First call:  processes all N prompt tokens
            │       Later calls: processes just 1 token (KV cached)
            ├── llama_sampler_sample()            pick next token from logits
            ├── check llama_vocab_is_eog()        → return "[EOG]" if done
            ├── common_token_to_piece()           token ID → string piece
            ├── _isValidUtf8() check              buffer incomplete multi-byte sequences
            ├── _batch = {&_currToken, 1}         prepare next iteration
            └── return piece  (or "" if buffering UTF-8)

                emit(piece) → SmolLMManager collector
                    response += piece
                    onPartialResponseGenerated(response) → mdRenderer.render() → uiState update

        ├── stopCompletion(ptr)                  JNI → LLMInference::stopCompletion()
        │       └── addChatMessage(_response, "assistant")  if storeChats
        │
        ├── appDB.addAssistantMessage(chatId, finalResponse)   persist to Room DB
        └── onSuccess(SmolLMResponse) → uiState: speed, time, contextUsed
```

---

## 9. Concurrency Model Inside smollm

The `SmolLM` class itself is **not thread-safe**. It holds a single `nativePtr` and all JNI calls mutate shared C++ state (`_messages`, `_response`, `_batch`, `_ctx`).

Thread-safety is provided entirely by `SmolLMManager` using:

- **`ReentrantLock stateLock`**: wraps all public methods (`load`, `unload`, `getResponse`, `stopResponseGeneration`). Only one of these runs at a time.
- **`@Volatile responseGenerationJob`** and **`modelInitJob`**: allows cancellation from any thread.
- **`AtomicBoolean isInstanceLoaded`**: safe flag read without entering the lock.

The inference loop (`getResponseAsFlow()`) runs on `Dispatchers.Default` (a shared thread pool). Each `completionLoop()` call is a blocking native call that holds the thread for ~5–50ms. This is intentional — suspending mid-token-generation would require saving and restoring C++ state, which llama.cpp does not support.

**Cancellation** works by cancelling the coroutine `Job`. Kotlin's coroutine cancellation checks happen at each `suspend` point. In the Flow collector, `withContext(Dispatchers.Main)` is a suspend point — cancellation is detected there, throwing `CancellationException`, which exits the `.collect {}` block and causes the Flow to complete abnormally. `stopCompletion()` is NOT called in this case (the partial response is discarded).

---

## 10. KV Cache – How Context is Preserved

The KV (key-value) cache is the fundamental mechanism for efficient autoregressive generation:

```
Transformer attention: Attention(Q, K, V) = softmax(QK^T / √d) V

For token i, K_i and V_i are computed once and stored in the KV cache.
For token i+1, attention needs K_0..K_i and V_0..V_i — retrieved from cache.
Only K_{i+1} and V_{i+1} need to be computed.
```

In practice:

| Scenario | `n_batch` input to `llama_decode()` | KV cache state |
|---|---|---|
| First call (prompt ingestion) | All prompt tokens (up to context size) | Cache is empty; gets filled with KV pairs for all prompt tokens |
| Second call onwards | 1 token (the last generated one) | Cache has all previous tokens; only new KV pair is appended |
| Chat switch / unload | — | `llama_free(_ctx)` destroys the entire cache; `new LLMInference` + `addChatMessage` for all history rebuilds it |

Size of the KV cache:
```
bytes = n_layers × n_ctx × (n_kv_heads × head_dim) × 2 (K+V) × sizeof(float16)
```
For SmolLM2-1.7B (28 layers, 2048 ctx, 8 heads, 64 dim, float16):
```
= 28 × 2048 × (8 × 64) × 2 × 2 bytes ≈ 230 MB
```

---

## 11. The `storeChats` Flag – Chat vs Task Mode

| | Chat mode (`storeChats=true`) | Task mode (`storeChats=false`) |
|---|---|---|
| **Kotlin flag** | `InferenceParams(storeChats=true)` | `InferenceParams(storeChats=false)` |
| **`startCompletion()`** | Leaves `_formattedMessages` intact | Clears and resets `_formattedMessages` |
| **`stopCompletion()`** | Pushes response into `_messages` | Skips (response discarded from context) |
| **`completionLoop()` EOG** | Pushes response into `_messages` | Same push (always done at EOG) |
| **History replay on load** | All DB messages re-added | Skipped (`if (!chat.isTask)` in SmolLMManager) |
| **DB persistence** | Messages saved to Room | Messages deleted before every query |

The result: in task mode, every query starts from a clean slate (system prompt only), and the model has no memory of previous queries.

---

## 12. UTF-8 Token Buffering

Tokens do not always align with UTF-8 character boundaries. A multi-byte character like `€` (U+20AC) is encoded as 3 bytes `0xE2 0x82 0xAC`. The tokeniser might split this across two tokens:
- Token A → `0xE2 0x82` (invalid UTF-8 on its own)
- Token B → `0xAC` (continuing bytes)

If passed directly to Kotlin, `JNI::NewStringUTF` would throw or corrupt the string.

**Solution — `_cacheResponseTokens` buffer:**

```cpp
_cacheResponseTokens += piece;   // accumulate raw bytes

if (_isValidUtf8(_cacheResponseTokens.c_str())) {
    // Only flush when we have a complete, valid UTF-8 sequence
    _response += _cacheResponseTokens;
    std::string valid = _cacheResponseTokens;
    _cacheResponseTokens.clear();
    return valid;     // send to Kotlin
}
return "";           // Kotlin Flow emits "" → Kotlin checks for "[EOG]", keeps looping
```

`_isValidUtf8()` validates a byte sequence by checking leading byte patterns:
- `0xxxxxxx` = 1-byte (ASCII)
- `110xxxxx 10xxxxxx` = 2-byte
- `1110xxxx 10xxxxxx 10xxxxxx` = 3-byte
- `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` = 4-byte

On the Kotlin side, the Flow loop handles empty string pieces gracefully — they are emitted but `SmolLMManager` accumulates into `response` (adding `""` has no effect).

---

## 13. Sampler Chain – How Tokens Are Chosen

After `llama_decode()` runs the forward pass, it produces **logits**: a vector of `vocabulary_size` floats, one per possible next token. Raw logits are ~-10 to +10 (unnormalised log-probabilities).

The sampler chain transforms logits → selected token ID:

```
logits (vocab_size floats)
    │
    ▼ llama_sampler_init_temp(temperature)
    │   logits[i] /= temperature
    │   (lower T → sharper peaks; higher T → flatter distribution)
    │
    ▼ llama_sampler_init_dist(seed)
    │   softmax(logits) → probability distribution
    │   sample token from distribution using PRNG
    │
    ▼ selected token ID (integer)
```

**Temperature effect:**
- `temperature = 0.1` → nearly always picks the highest-probability token (near-deterministic)
- `temperature = 0.8` → (default) balanced creativity/consistency
- `temperature = 1.5` → very random; may produce incoherent output

**`min_p` sampling** (configured but not currently active in the chain): would filter out tokens with probability < `min_p × max_probability` before sampling, improving coherence without sacrificing creativity like top-k does.

---

## 14. Benchmarking Internals

`benchModel(pp=512, tg=128, pl=1, nr=3)` measures:

- **PP (Prompt Processing)**: how fast the model ingests tokens. Bottleneck: memory bandwidth (reading weights) and matrix-multiply throughput. Improved by dotprod/i8mm extensions.
- **TG (Token Generation)**: how fast the model generates one token at a time. Bottleneck: KV cache read bandwidth and attention computation. Improved by caching (fp16 storage) and SVE.
- **PL (Parallel sequences)**: number of simultaneous sequences in the batch. `pl=1` for normal chat; higher PL simulates server-side batching.
- **NR (Number of repetitions)**: runs `nr` times and averages, reporting mean ± std dev.

Output format (Markdown table, rendered in `BenchmarkModelScreen`):
```
| model | size | params | backend | test | t/s |
| SmolLM2-1.7B-Instruct-Q8_0 | 1.850GiB | 1.71B | CPU | pp 512 | 45.2 ± 1.3 |
| SmolLM2-1.7B-Instruct-Q8_0 | 1.850GiB | 1.71B | CPU | tg 128 | 22.7 ± 0.8 |
```

---

## 15. Quick Reference: Data Flow Diagram

```
╔══════════════════════════════════════════════════════════════╗
║  KOTLIN LAYER                                                ║
║                                                              ║
║  SmolLMManager                                               ║
║  ├── load()         ─────────────────────────────────────┐   ║
║  ├── getResponse()  ──────────────────────────────────┐  │   ║
║  └── unload()       ──────────────────────────────┐   │  │   ║
║                                                    │   │  │   ║
║  SmolLM                                            │   │  │   ║
║  ├── nativePtr: Long  ◄─────────────── (returned) ─┐  │  │   ║
║  ├── load()           ───────────────────────────────│──│──┘  ║
║  ├── addSystemPrompt()──────────────────────────────│──┘      ║
║  ├── addUserMessage() ──────────────────────────────│         ║
║  ├── getResponseAsFlow()────────────────────────────│         ║
║  │   └── Flow { startCompletion → loop → stop }    │         ║
║  └── close()         ───────────────────────────────┘         ║
╚══════════════════════╦═══════════════════════════════════════╝
                       ║ JNI boundary
╔══════════════════════╩═══════════════════════════════════════╗
║  C++ LAYER  (smollm.cpp — JNI bridge)                        ║
║                                                              ║
║  Java_..._loadModel()    → new LLMInference; return ptr      ║
║  Java_..._addChatMessage → ptr->addChatMessage()             ║
║  Java_..._startCompletion→ ptr->startCompletion()            ║
║  Java_..._completionLoop → ptr->completionLoop() → piece     ║
║  Java_..._stopCompletion → ptr->stopCompletion()             ║
║  Java_..._close          → delete ptr                        ║
╚══════════════════════╦═══════════════════════════════════════╝
                       ║
╔══════════════════════╩═══════════════════════════════════════╗
║  C++ LAYER  (LLMInference.cpp)                               ║
║                                                              ║
║  loadModel()                                                 ║
║  ├── ggml_backend_load_all()                                 ║
║  ├── llama_model_load_from_file() → _model (weights)         ║
║  ├── llama_init_from_model()      → _ctx (KV cache)          ║
║  └── llama_sampler_chain_init()   → _sampler                 ║
║                                                              ║
║  startCompletion(query)                                      ║
║  ├── addChatMessage(query, "user")                           ║
║  ├── common_chat_templates_apply() → formatted prompt        ║
║  ├── common_tokenize()             → _promptTokens           ║
║  └── _batch = {tokens, count}                                ║
║                                                              ║
║  completionLoop()       [called N times]                     ║
║  ├── llama_decode(_ctx, _batch)   → FORWARD PASS             ║
║  ├── llama_sampler_sample()       → _currToken               ║
║  ├── llama_vocab_is_eog()?        → return "[EOG]"           ║
║  ├── common_token_to_piece()      → string piece             ║
║  ├── UTF-8 buffering              → return piece or ""       ║
║  └── _batch = {&_currToken, 1}   (next iteration)            ║
║                                                              ║
╚══════════════════════╦═══════════════════════════════════════╝
                       ║
╔══════════════════════╩═══════════════════════════════════════╗
║  llama.cpp / ggml  (compiled as libllama.so + libggml.so)    ║
║                                                              ║
║  llama_decode() → ggml compute graph → CPU (or Vulkan)       ║
║  Quantised matrix multiply: INT8 × INT8 → FP32 accumulate    ║
║  KV cache: FP16 key/value tensors, indexed by sequence pos   ║
╚══════════════════════════════════════════════════════════════╝
```

---

*This document is based on a direct analysis of the source files:*
- *`smollm/src/main/cpp/LLMInference.h`*
- *`smollm/src/main/cpp/LLMInference.cpp`*
- *`smollm/src/main/cpp/smollm.cpp`*
- *`smollm/src/main/cpp/GGUFReader.cpp`*
- *`smollm/src/main/cpp/CMakeLists.txt`*
- *`smollm/src/main/java/io/shubham0204/smollm/SmolLM.kt`*
- *`smollm/src/main/java/io/shubham0204/smollm/GGUFReader.kt`*
- *`smollm/build.gradle.kts`*

