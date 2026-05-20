# SmolChat – Developer Guide

A deep-dive into the architecture, data flow, and every major component of the **SmolChat** Android project.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Module Structure](#2-module-structure)
3. [Technology Stack](#3-technology-stack)
4. [App Initialization & Dependency Injection](#4-app-initialization--dependency-injection)
5. [Data Layer – Room Database](#5-data-layer--room-database)
   - 5.1 [Entities](#51-entities)
   - 5.2 [DAOs](#52-daos)
   - 5.3 [AppDB – Unified Repository Facade](#53-appdb--unified-repository-facade)
   - 5.4 [SharedPrefStore](#54-sharedprefstore)
6. [Inference Engine – `smollm` Module](#6-inference-engine--smollm-module)
   - 6.1 [Native Library Selection (SmolLM.kt)](#61-native-library-selection-smollmkt)
   - 6.2 [GGUF Metadata Reading (GGUFReader.kt)](#62-gguf-metadata-reading-ggufreaderk)
   - 6.3 [SmolLM Kotlin API](#63-smollm-kotlin-api)
   - 6.4 [C++ / JNI Layer](#64-c--jni-layer)
7. [SmolLMManager – Concurrency Wrapper](#7-smollmmanager--concurrency-wrapper)
8. [HuggingFace Model Hub API – `hf-model-hub-api` Module](#8-huggingface-model-hub-api--hf-model-hub-api-module)
9. [Vector Database – `smolvectordb` Module](#9-vector-database--smolvectordb-module)
10. [UI Layer](#10-ui-layer)
    - 10.1 [Activity Flow & Navigation](#101-activity-flow--navigation)
    - 10.2 [ChatActivity & Compose Screen](#102-chatactivity--compose-screen)
    - 10.3 [ChatScreenViewModel – The Brain](#103-chatscreenviewmodel--the-brain)
    - 10.4 [UI State & Events (MVI Pattern)](#104-ui-state--events-mvi-pattern)
    - 10.5 [MDRenderer – Markdown Rendering](#105-mdrenderer--markdown-rendering)
    - 10.6 [DownloadModelActivity & ViewModel](#106-downloadmodelactivity--viewmodel)
11. [Speech-to-Text – AudioTranscriptionService](#11-speech-to-text--audiotranscriptionservice)
12. [Models Repository](#12-models-repository)
13. [Complete End-to-End Flow](#13-complete-end-to-end-flow)
    - 13.1 [App Launch](#131-app-launch)
    - 13.2 [Downloading / Importing a Model](#132-downloading--importing-a-model)
    - 13.3 [Sending a Message](#133-sending-a-message)
    - 13.4 [Switching Chats](#134-switching-chats)
    - 13.5 [Tasks (Stateless Mode)](#135-tasks-stateless-mode)
    - 13.6 [Editing a Message](#136-editing-a-message)
14. [Key Design Decisions](#14-key-design-decisions)
15. [Future Plans](#15-future-plans)

---

## 1. Project Overview

**SmolChat** is an Android application that runs Small Language Models (SLMs) **entirely on-device**, with no cloud backend. Users can:

- Download GGUF models from HuggingFace or import them locally.
- Maintain persistent multi-turn conversations with any model.
- Create **Tasks** — stateless, single-turn prompts (e.g. "Summarise clipboard text").
- Use **Voice Input** (speech-to-text) to dictate queries.
- Organise chats into **Folders**.
- Tweak per-chat model parameters: temperature, min-p, context size, thread count, etc.

---

## 2. Module Structure

```
SmolChat/
├── app/                  # Main Android application (UI + ViewModel + data layer)
├── smollm/               # LLM inference module (Kotlin API + JNI + llama.cpp C++)
├── smolvectordb/         # On-device vector database (embeddings) — future RAG use
├── hf-model-hub-api/     # Ktor-based wrapper around the HuggingFace Hub REST API
└── llama.cpp/            # Git submodule — the underlying ML inference engine (C/C++)
```

| Module | Role |
|---|---|
| `app` | Activities, Composables, ViewModels, Room DB, business logic |
| `smollm` | Wraps `llama.cpp` via JNI; exposes a Kotlin API for loading/running GGUF models |
| `smolvectordb` | Lightweight vector store for embeddings (planned RAG feature) |
| `hf-model-hub-api` | Searches, lists, and fetches metadata about GGUF models from HuggingFace |
| `llama.cpp` | C++ ML runtime compiled via Android NDK; supports many ARM optimisation flags |

---

## 3. Technology Stack

| Category | Library / Tool |
|---|---|
| Language | Kotlin 2.0, C/C++ (NDK) |
| UI | Jetpack Compose + Material 3 |
| Navigation | Compose Navigation |
| DI | Koin 3.5 + KSP annotations |
| Database | Room (SQLite) |
| Networking | Ktor (OkHttp engine) |
| Pagination | Jetpack Paging 3 |
| Markdown | Markwon + Prism4j (syntax highlight) + JLatexMath (LaTeX) |
| Speech-to-Text | Moonshine Voice (ai.moonshine:moonshine-voice) |
| Inference engine | llama.cpp (GGUF format) via JNI |
| Async | Kotlin Coroutines + Flow |
| Serialisation | kotlinx.serialization |

---

## 4. App Initialization & Dependency Injection

### `SmolChatApplication.kt`

The custom `Application` class is the very first thing Android instantiates. It boots Koin:

```kotlin
class SmolChatApplication : Application() {
    override fun onCreate() {
        super.onCreate()
        startKoin {
            androidContext(this@SmolChatApplication)
            modules(KoinAppModule().module)   // KSP-generated Koin module
        }
    }
}
```

### `KoinAppModule.kt`

Annotated with `@Module` + `@ComponentScan`. All classes annotated `@Single` or `@KoinViewModel` in the project are automatically registered during KSP compilation — no manual `single { }` blocks needed.

Key singletons registered:
- `AppDB` — database facade
- `SmolLMManager` — inference concurrency manager
- `ModelsRepository` — model file management
- `AudioTranscriptionService` — mic + ASR
- `HFModelsAPI` — HuggingFace search
- `MDRenderer` — Markwon setup
- `SharedPrefStore` — typed SharedPreferences wrapper
- `DownloadModelsViewModel` — model download ViewModel

---

## 5. Data Layer – Room Database

### 5.1 Entities

#### `Chat` (table: `Chat`)

Represents a single conversation thread.

| Field | Type | Purpose |
|---|---|---|
| `id` | Long (PK) | Auto-generated unique identifier |
| `name` | String | User-visible title ("Untitled 1") |
| `systemPrompt` | String | Instruction given to the model at the start |
| `dateCreated` | Date | Creation timestamp |
| `dateUsed` | Date | Last-accessed timestamp (used for sorting) |
| `llmModelId` | Long | FK → `LLMModel.id`; -1 means no model attached yet |
| `minP` | Float | Min-P sampling threshold (default 0.1) |
| `temperature` | Float | Sampling temperature (default 0.8) |
| `nThreads` | Int | CPU thread count for inference |
| `useMmap` | Boolean | Memory-mapped file loading for faster model load |
| `useMlock` | Boolean | Pin model in RAM (anti-swap) |
| `contextSize` | Int | Max context window in tokens |
| `contextSizeConsumed` | Int | Tokens used so far this session |
| `chatTemplate` | String | Jinja2 chat template (may be empty to use model default) |
| `isTask` | Boolean | If `true`, messages are NOT persisted (stateless task mode) |
| `folderId` | Long | FK → `Folder.id`; -1 means no folder |
| `llmModel` | LLMModel? | `@Ignore` — populated at runtime, not stored in DB |

#### `ChatMessage` (table: `ChatMessage`)

A single message inside a chat.

| Field | Type | Purpose |
|---|---|---|
| `id` | Long (PK) | Auto-generated |
| `chatId` | Long | FK → `Chat.id` |
| `message` | String | Raw text content |
| `isUserMessage` | Boolean | `true` = user, `false` = assistant |
| `renderedMessage` | Spanned | `@Ignore` — Markwon-rendered version, populated at runtime |

#### `LLMModel` (table: `LLMModel`)

A downloaded GGUF model file registered in the app.

| Field | Type | Purpose |
|---|---|---|
| `id` | Long (PK) | Auto-generated |
| `name` | String | Display name (usually the filename) |
| `url` | String | Source URL (empty if side-loaded) |
| `path` | String | Absolute path to the `.gguf` file on device storage |
| `contextSize` | Int | Context window size read from GGUF metadata |
| `chatTemplate` | String | Jinja2 template read from GGUF metadata |

#### `Task` (table: `Task`)

A reusable, stateless prompt template.

| Field | Type | Purpose |
|---|---|---|
| `id` | Long (PK) | Auto-generated |
| `name` | String | Human-readable task name |
| `systemPrompt` | String | The instruction/template for the task |
| `modelId` | Long | FK → `LLMModel.id` — which model runs this task |
| `shortcutId` | String? | (reserved for Android shortcuts) |
| `modelName` | String | `@Transient` — resolved at runtime, not stored |

#### `Folder` (table: `Folder`)

A named group for organising chats.

| Field | Type | Purpose |
|---|---|---|
| `id` | Long (PK) | Auto-generated |
| `name` | String | User-visible folder name |

---

### 5.2 DAOs

Each entity has a corresponding DAO interface annotated with `@Dao`:

- **`ChatsDao`** — `getChats()` (Flow), `insertChat()`, `getRecentlyUsedChat()`, `deleteChat()`, `updateChat()`, `getChatsCount()`, `getChatsForFolder()`, `updateFolderIds()`, `deleteChatsInFolder()`
- **`ChatMessageDao`** — `getMessages()` (Flow), `getMessagesForModel()`, `insertMessage()`, `deleteMessages()`, `deleteMessage()`
- **`LLMModelDao`** — `getAllModels()` (Flow), `getAllModelsList()`, `getModel()`, `insertModels()`, `deleteModel()`
- **`TaskDao`** — `getTask()`, `getTasks()` (Flow), `insertTask()`, `updateTask()`, `deleteTask()`
- **`FolderDao`** — `getFolders()` (Flow), `insertFolder()`, `updateFolder()`, `deleteFolder()`

All mutating operations are `suspend` functions; read-by-flow operations are non-suspend and return `Flow<List<T>>` so the UI reacts to DB changes automatically.

---

### 5.3 AppDB – Unified Repository Facade

`AppDB` is a **single `@Single` Koin class** that wraps all DAOs and exposes a clean, non-suspend API (using `runBlocking(Dispatchers.IO)` internally). Its methods are grouped by domain:

```
AppDB
├── Chat operations:    getChats(), getRecentlyUsedChat(), addChat(), updateChat(),
│                       deleteChat(), getChatsCount(), loadDefaultChat(), getChatsForFolder()
├── Message operations: getMessages(), getMessagesForModel(), addUserMessage(),
│                       addAssistantMessage(), deleteMessage(), deleteMessages()
├── Model operations:   addModel(), getModel(), getModels(), getModelsList(), deleteModel()
├── Task operations:    getTask(), getTasks(), addTask(), deleteTask(), updateTask()
└── Folder operations:  getFolders(), addFolder(), updateFolder(), deleteFolder(),
                        deleteFolderWithChats()
```

**`loadDefaultChat()`** is a convenience method: creates an "Untitled" chat if the DB is empty, otherwise returns the most recently used one.

---

### 5.4 SharedPrefStore

A type-safe, reactive wrapper around `SharedPreferences`. It exposes a `StateFlow<String?>` (`sharedPrefStoreChanges`) that emits the key name whenever any preference is written, allowing the ViewModel to react to settings changes (e.g., when the user enables/disables Speech-to-Text).

---

## 6. Inference Engine – `smollm` Module

The `smollm` module is the bridge between Android Kotlin code and the `llama.cpp` C++ runtime. It provides **two public Kotlin classes**:

### 6.1 Native Library Selection (`SmolLM.kt`)

In `SmolLM`'s `companion object { init { ... } }`, the app reads `/proc/cpuinfo` to detect ARM CPU feature flags and loads the most optimised `.so` available:

```
CPU Feature Detection → Load best .so
────────────────────────────────────────────────────────────────
ARMv8.4 + SVE + i8mm + fp16 + dotprod  →  libsmollm_v8_4_fp16_dotprod_i8mm_sve.so
ARMv8.4 + SVE + fp16 + dotprod          →  libsmollm_v8_4_fp16_dotprod_sve.so
ARMv8.4 + i8mm + fp16 + dotprod         →  libsmollm_v8_4_fp16_dotprod_i8mm.so
ARMv8.4 + fp16 + dotprod                →  libsmollm_v8_4_fp16_dotprod.so
ARMv8.2 + fp16 + dotprod                →  libsmollm_v8_2_fp16_dotprod.so
ARMv8.2 + fp16                          →  libsmollm_v8_2_fp16.so
ARMv8 (baseline)                        →  libsmollm_v8.so
ARMv7a (32-bit)                         →  libsmollm_v7a.so
Emulator / unknown                      →  libsmollm.so  (no SIMD)
```

This ensures the app uses hardware-accelerated integer matrix multiplications (i8mm/dotprod) and half-precision floating point (fp16) wherever available, significantly improving inference speed.

---

### 6.2 GGUF Metadata Reading (`GGUFReader.kt`)

Before loading the model for inference, the app reads metadata directly from the `.gguf` file using a separate native library (`libggufreader.so`). This allows extracting:

- **Context size** (`llama.context_length` key in the GGUF header)
- **Chat template** (Jinja2 template string embedded in the model)

```kotlin
val ggufReader = GGUFReader()
ggufReader.load(modelPath)                        // calls getGGUFContextNativeHandle() via JNI
val contextSize = ggufReader.getContextSize()     // returns Long? (null if not present)
val chatTemplate = ggufReader.getChatTemplate()   // returns String? (null if not present)
```

If the model doesn't embed these values, `SmolLM.DefaultInferenceParams` provides fallbacks:
- `contextSize = 1024`
- `chatTemplate = "...ChatML format template..."`

---

### 6.3 SmolLM Kotlin API

`SmolLM` holds a single `nativePtr: Long` — a pointer to the `LLMInference` C++ object allocated on the heap. All JNI calls pass this pointer.

#### Key Methods

| Method | Description |
|---|---|
| `suspend fun load(modelPath, params)` | Reads GGUF metadata, then calls `loadModel()` JNI. Runs on `Dispatchers.IO`. |
| `fun addSystemPrompt(prompt)` | Calls `addChatMessage(ptr, prompt, "system")` |
| `fun addUserMessage(message)` | Calls `addChatMessage(ptr, message, "user")` |
| `fun addAssistantMessage(message)` | Calls `addChatMessage(ptr, message, "assistant")` |
| `fun getResponseAsFlow(query)` | Returns `Flow<String>` — calls `startCompletion()`, then loops `completionLoop()` until `"[EOG]"` token, then calls `stopCompletion()`. Each piece is emitted as it's generated. |
| `fun getResponse(query)` | Blocking version — same loop but collects into a single `String`. |
| `fun getResponseGenerationSpeed()` | Returns tokens/second of the last generation. |
| `fun getContextLengthUsed()` | Returns how many tokens the context window has consumed. |
| `fun benchModel(pp, tg, pl, nr)` | Runs llama.cpp's built-in benchmark and returns a report string. |
| `fun close()` | Frees native resources; sets `nativePtr = 0`. |

#### `InferenceParams` data class

```kotlin
data class InferenceParams(
    val minP: Float = 0.1f,         // minimum probability filter
    val temperature: Float = 0.8f,  // sampling randomness
    val storeChats: Boolean = true, // keep conversation history in LLM context
    val contextSize: Long? = null,  // override GGUF value if set
    val chatTemplate: String? = null,
    val numThreads: Int = 4,
    val useMmap: Boolean = true,    // memory-mapped file I/O
    val useMlock: Boolean = false,  // lock model in RAM
)
```

---

### 6.4 C++ / JNI Layer

The native side lives in `smollm/src/main/cpp/`:

- **`smollm.cpp`** — JNI binding functions. Each `private external fun` in `SmolLM.kt` maps to one `Java_io_shubham0204_smollm_SmolLM_*` C function here.
- **`llm_inference.cpp`** — The `LLMInference` C++ class, which wraps llama.cpp's C API:
  - `loadModel()` → calls `llama_model_load_from_file()`, creates a context, sets sampling params.
  - `addChatMessage()` → pushes a message (with role) into the conversation list.
  - `startCompletion()` → applies the chat template (via llama.cpp's `llama_chat_apply_template()`), tokenises the prompt, starts generation.
  - `completionLoop()` → generates one token per call; returns `"[EOG]"` when done.
  - `stopCompletion()` → resets generation state.
  - `close()` → calls `llama_free()` + `llama_model_free()`.

---

## 7. SmolLMManager – Concurrency Wrapper

`SmolLMManager` (`@Single`) owns **the single `SmolLM` instance** and handles all thread-safety concerns.

```
SmolLMManager
├── SmolLM instance          (the actual JNI wrapper)
├── ReentrantLock stateLock  (protects all state mutations)
├── AtomicBoolean isInstanceLoaded
├── @Volatile isInferenceOn
├── @Volatile modelInitJob: Job?      (coroutine loading the model)
└── @Volatile responseGenerationJob: Job?  (coroutine streaming response)
```

### `load(chat, modelPath, params, onError, onSuccess)`

1. Acquires `stateLock`, cancels any pending `modelInitJob`.
2. Launches a new coroutine on `Dispatchers.Default`.
3. Calls `instance.load(modelPath, params)` (suspend, runs on IO internally).
4. Adds **system prompt** if `chat.systemPrompt` is non-empty.
5. If NOT a task chat, re-adds **all historical messages** from the DB in order (`user`/`assistant`) — this reconstructs the full conversation context in the model's memory.
6. Calls `onSuccess()` on Main thread or `onError()` on failure.

### `getResponse(query, …)`

1. Acquires `stateLock`, cancels previous job.
2. Launches coroutine on `Dispatchers.Default`.
3. Sets `isInferenceOn = true`.
4. Collects `instance.getResponseAsFlow(query)` — each emitted token piece is forwarded to `onPartialResponseGenerated` on Main thread (for live streaming UI).
5. Measures total generation time with `measureTime {}`.
6. Applies `responseTransform` (thinking-block HTML conversion).
7. Saves the complete response to Room DB via `appDB.addAssistantMessage()`.
8. Calls `onSuccess(SmolLMResponse(...))` on Main thread.

### `unload()`

Cancels both jobs, closes the `SmolLM` instance, resets flags. Safe to call even if model was never loaded.

### `stopResponseGeneration()`

Cancels only `responseGenerationJob`, setting `isInferenceOn = false`.

### `benchmark(onResult)`

Calls `instance.benchModel(512, 128, 1, 3)` on a background coroutine and posts result to Main thread.

---

## 8. HuggingFace Model Hub API – `hf-model-hub-api` Module

This module provides a Ktor-based HTTP client to the [HuggingFace Hub REST API](https://huggingface.co/docs/hub/api).

```
HFModels (companion object factory)
├── HFModelSearch  — searches for GGUF conversational models
├── HFModelInfo    — fetches model card / metadata by model ID
└── HFModelTree    — lists files in a model repository
```

All methods use an `HttpClient` with OkHttp engine + `ContentNegotiation` (Kotlinx JSON).

### `HFModelSearch.searchModels(query, author, filter, sort, direction, limit, full, config)`

- Calls `GET https://huggingface.co/api/models` with query parameters.
- Filters by `gguf,conversational` (hardcoded in `HFModelsAPI`).
- Returns `List<ModelSearchResult>` sorted by downloads descending.
- Handles pagination via the `Link` response header (RFC 5988).

In the `app` module, `HFModelsAPI` wraps `HFModelSearch` in a **Jetpack Paging 3** `PagingSource` (`HFModelSearchPagedDataSource`), making the search results infinite-scrollable in the UI.

### `HFModelInfo.getModelInfo(modelId)`

Returns a `ModelInfo` object with model metadata (tags, likes, downloads, etc.).

### `HFModelTree.getModelFileTree(modelId)`

Returns all files in a model repository. `DownloadModelsViewModel` filters this list to `.gguf` files only, so the user can pick a specific quantisation variant.

---

## 9. Vector Database – `smolvectordb` Module

`SmolVectorDB` provides a simple on-device embedding store. It is present in the codebase as infrastructure for a planned **RAG (Retrieval-Augmented Generation)** feature (see the `Android-Doc-QA` integration mentioned in Future Plans). It is not yet wired into the chat flow.

---

## 10. UI Layer

### 10.1 Activity Flow & Navigation

```
App Launch
    │
    ▼
MainActivity.onCreate()
    │
    ├── No models in DB? ──► DownloadModelActivity  (model browser / file picker)
    │
    └── Models exist?    ──► ChatActivity            (main chat screen)
```

Android `DownloadManager` is used for background downloads. The manifest also declares a `SEND` intent filter on `ChatActivity` so other apps (browser, notes app, etc.) can share text directly into SmolChat as a query.

Additional activities:
- `ManageTasksActivity` — CRUD for reusable Tasks
- `ManageASRActivity` — download and select the speech-to-text model

### 10.2 ChatActivity & Compose Screen

`ChatActivity` sets the Compose content. It uses the **Compose Navigation** library with a `NavHost` containing these destinations:

| Route | Screen |
|---|---|
| `ChatScreen` | Main chat interface |
| `EditChatSettingsScreen` | Per-chat settings (name, system prompt, model params) |
| `BenchmarkModelScreen` | Run llama.cpp benchmark |

`ChatActivity` also handles the **`ACTION_SEND` intent** — if the app is opened from a share sheet, the shared text is extracted from the intent and pre-filled into the query field.

The main `ChatScreen` composable contains:
- `ModalNavigationDrawer` — slide-open sidebar with folder tree and chat list (`ChatListDrawer`)
- `TopAppBar` — chat name, model loading state indicator, options menu
- `LazyColumn` — scrollable list of chat messages, rendered with `ChatMessageText`
- Bottom input bar — `TextField` for query, send / stop-generation buttons, optional mic button

### 10.3 ChatScreenViewModel – The Brain

`ChatScreenViewModel` (`@KoinViewModel`) is the single ViewModel for both `ChatActivity` and its nested Compose screens. It manages:

- Loading/unloading the LLM for the current chat
- Sending queries and streaming partial responses to the UI
- All chat/model/folder/task CRUD via `AppDB`
- Speech-to-text start/stop
- Memory usage display
- Benchmark invocation

#### Initialization sequence (`init` block)

```
init
 ├── setupCollectors()   — launches 6 coroutine collectors:
 │    ├── collect AppDB.getChats()    → updates uiState.chats
 │    ├── collect AppDB.getFolders()  → updates uiState.folders
 │    ├── collect AppDB.getTasks()    → updates uiState.tasks (resolves model names)
 │    ├── collect AppDB.getModels()   → updates uiState.models
 │    ├── collect messages when chat changes → renders markdown, updates uiState.messages
 │    ├── resolves llmModel for current chat
 │    └── reacts to SharedPref changes (Speech-to-Text toggle)
 └── loadModel()         — loads the LLM for the default/current chat
```

### 10.4 UI State & Events (MVI Pattern)

The ViewModel follows an **MVI-like pattern** with a single immutable state object and a sealed event class.

#### `ChatScreenUIState`

```kotlin
data class ChatScreenUIState(
    val chat: Chat,                           // currently active chat
    val isGeneratingResponse: Boolean,        // llm is running
    val renderedPartialResponse: Spanned?,    // streaming partial response
    val modelLoadingState: ModelLoadingState, // NOT_LOADED | IN_PROGRESS | SUCCESS | FAILURE
    val responseGenerationsSpeed: Float?,     // tok/sec after last response
    val responseGenerationTimeSecs: Int?,     // wall-clock seconds of last response
    val memoryUsage: Pair<Float, Float>?,     // (available GB, total GB)
    val folders, chats, models, messages, tasks,  // lists from DB
    val benchmarkResult: String?,
    val audioTranscriptionUIState: AudioTranscriptionUIState,
    // dialog/sheet visibility flags:
    val showChangeFolderDialog: Boolean,
    val showSelectModelListDialog: Boolean,
    val showMoreOptionsPopup: Boolean,
    val showTasksBottomSheet: Boolean,
)
```

#### `ChatScreenUIEvent` sealed hierarchy

```
ChatScreenUIEvent
├── ChatEvents
│   ├── UpdateChatModel(model)       — switch model, reload
│   ├── LoadChatModel                — (deprecated/no-op)
│   ├── DeleteModel(model)           — delete model file + DB record
│   ├── SendUserQuery(query)         — run LLM
│   ├── StopGeneration               — cancel coroutine
│   ├── OnTaskSelected(task)         — create ephemeral chat from task, switch to it
│   ├── OnMessageEdited(...)         — delete old msgs, reload model, resend
│   ├── OnDeleteChat(chat)           — confirmation dialog → delete
│   ├── OnDeleteChatMessages(chat)   — clear messages, reload
│   ├── NewChat                      — create and switch
│   ├── SwitchChat(chat)             — stop generation, switch
│   ├── UpdateChatSettings(settings) — persist settings, reload model
│   ├── StartBenchmark(onResult)     — benchmark the loaded model
│   ├── StartAudioTranscription(cb)  — start mic + ASR
│   └── StopAudioTranscription       — stop mic
├── FolderEvents
│   ├── UpdateChatFolder(folderId)
│   ├── AddFolder(name)
│   ├── UpdateFolder(folder)
│   ├── DeleteFolder(folderId)
│   └── DeleteFolderWithChats(folderId)
└── DialogEvents
    ├── ToggleChangeFolderDialog(visible)
    ├── ToggleSelectModelListDialog(visible)
    ├── ToggleMoreOptionsPopup(visible)
    ├── ToggleTaskListBottomList(visible)
    ├── ToggleRAMUsageLabel
    └── ShowContextLengthUsageDialog(chat)
```

All events are handled in `onEvent(event: ChatScreenUIEvent)`.

### 10.5 MDRenderer – Markdown Rendering

`MDRenderer` (`@Single`) wraps [Markwon](https://github.com/noties/Markwon) with these plugins:

| Plugin | Purpose |
|---|---|
| `CorePlugin` | Basic Markdown (bold, italic, lists, etc.) |
| `SyntaxHighlightPlugin` | Code block syntax highlighting via Prism4j (Darkula theme) |
| `MarkwonInlineParserPlugin` | Enables inline code + inline LaTeX |
| `JLatexMathPlugin` | Renders `$...$` and `$$...$$` LaTeX blocks |
| `LinkifyPlugin` | Auto-detects and links URLs |
| `HtmlPlugin` | Renders raw HTML in Markdown (used for `<blockquote>` thinking blocks) |
| Custom theme | JetBrains Mono font for code blocks, white-on-black code rendering |

**Thinking blocks** (`<think>...</think>` from reasoning models) are transformed by a regex in `sendUserQuery()`:

```
<think>...</think>  →  <blockquote><i><h6>...</i></h6></blockquote>
```

This makes the thinking block render as a styled blockquote in the Markdown output.

The `render(mdText: String): Spanned` method produces an Android `Spanned` object used directly with `TextView` via the `ChatMessageText` composable (which bridges Compose and the legacy `Spanned` rendering API).

### 10.6 DownloadModelActivity & ViewModel

`DownloadModelsViewModel` manages three ways to get a model onto the device:

#### 1. Download from a pre-defined list
`downloadModelFromIndex(index)` → calls `downloadModelFromUrl(url)`.

#### 2. Download from any URL
```kotlin
fun downloadModelFromUrl(modelUrl: String) {
    // Uses Android DownloadManager API
    // Downloads to Environment.DIRECTORY_DOWNLOADS
    // Shows system notification with progress
}
```

After the download completes, the user manually registers the model in the app (or the app could watch the DownloadManager broadcast).

#### 3. Import local file (copy to internal storage)
```kotlin
fun copyModelFile(uri: Uri, onComplete: () -> Unit)
```
1. Queries the ContentResolver for the file name.
2. Streams the file into `context.filesDir/<filename>`.
3. Reads GGUF metadata (context size + chat template) with `GGUFReader`.
4. Calls `appDB.addModel(...)` to register the model in Room.

#### 4. Browse HuggingFace search results
`getModels(query)` returns a `Flow<PagingData<...>>` from `HFModelsAPI.getModelsList()`, displayed as an infinite-scrolling list. Tapping a model calls `fetchModelInfoAndTree()` to show its files, then the user picks a `.gguf` file to download.

---

## 11. Speech-to-Text – AudioTranscriptionService

`AudioTranscriptionService` (`@Single`) wraps the **Moonshine Voice** library (`ai.moonshine:moonshine-voice`), which runs a small ASR model on-device.

### Flow

```
startTranscription(asrModel, onLineComplete)
    │
    ├── Load model if different from previous: micTranscriber.loadFromFiles(modelDir, arch)
    ├── Check RECORD_AUDIO permission (returns Error.AudioRecordingPermissionNotGranted if missing)
    ├── Register listener: emit transcription when TranscriptEvent.LineCompleted fires
    ├── micTranscriber.onMicPermissionGranted()
    └── micTranscriber.start()   — starts recording + real-time transcription

stopTranscription()
    └── micTranscriber.stop()
```

Two model architectures are supported: `TINY` and `BASE` (defined in `ASRModel`/`ASRModelArch`). The selected model name is persisted in `SharedPrefStore`.

When a line is complete, `onLineComplete(transcription)` is called on the Main thread, which the ViewModel uses to populate the chat input field.

---

## 12. Models Repository

`ModelsRepository` (`@Single`) provides a clean API for model file lifecycle management:

```kotlin
init {
    // On startup: verify all registered models still exist on disk
    // Delete orphaned DB entries (model was deleted outside the app)
    for (model in appDB.getModelsList()) {
        if (!File(model.path).exists()) deleteModel(model.id)
    }
}
```

| Method | Description |
|---|---|
| `getModelFromId(id)` | Fetch a single `LLMModel` by ID |
| `getAvailableModels()` | `Flow<List<LLMModel>>` — reactive list |
| `getAvailableModelsList()` | Blocking list (used in `MainActivity` to check if any model exists) |
| `deleteModel(id)` | Deletes the `.gguf` file from disk AND removes the DB record |
| `isSpeech2TextModelDownloaded(asrModel)` | Checks if ASR model directory exists in `filesDir` |

---

## 13. Complete End-to-End Flow

### 13.1 App Launch

```
Android starts SmolChatApplication
    └── Koin initialises all @Single singletons

ModelsRepository.init()
    └── purges DB records for missing .gguf files

MainActivity.onCreate()
    ├── modelsRepository.getAvailableModelsList().isEmpty()?
    │       YES → start DownloadModelActivity (must set up a model first)
    │       NO  → start ChatActivity

ChatActivity sets Compose content → NavHost → ChatScreen

ChatScreenViewModel.init()
    ├── setupCollectors() launches 6 background flows
    └── loadModel() → SmolLMManager.load(chat, model.path, params, ...)
            └── SmolLM.load() via JNI → llama.cpp loads the .gguf file into RAM
                ├── addSystemPrompt(chat.systemPrompt)
                └── for each DB message: addUserMessage / addAssistantMessage
                      (reconstructs conversation context in model memory)
```

### 13.2 Downloading / Importing a Model

```
DownloadModelActivity
    ├── Option A: HuggingFace search
    │     HFModelsAPI.getModelsList(query) → Paging3 → LazyColumn
    │     User picks model → fetchModelInfoAndTree() → list .gguf files
    │     User picks file → downloadModelFromUrl() via Android DownloadManager
    │
    ├── Option B: Paste any URL → downloadModelFromUrl()
    │
    └── Option C: Pick local file via file picker
              copyModelFile(uri)
                  ├── Copy bytes to filesDir
                  ├── GGUFReader reads contextSize + chatTemplate
                  └── appDB.addModel(...)
```

### 13.3 Sending a Message

```
User types query → taps Send
    │
    ▼
ChatScreenUIEvent.ChatEvents.SendUserQuery(query)
    │
    ▼
ChatScreenViewModel.sendUserQuery(query)
    ├── Update chat.dateUsed → appDB.updateChat()
    ├── If task chat: appDB.deleteMessages(chat.id)  (stateless cleanup)
    ├── appDB.addUserMessage(chat.id, query)          (persist user message)
    ├── uiState → isGeneratingResponse = true
    │
    └── SmolLMManager.getResponse(query, ...)
            │
            ├── instance.getResponseAsFlow(query)      JNI → llama.cpp token loop
            │       Each token piece:
            │           accumulate response string
            │           onPartialResponseGenerated → mdRenderer.render() → uiState.renderedPartialResponse
            │
            ├── response = responseTransform(response)  (replace <think> with blockquote)
            ├── appDB.addAssistantMessage(chat.id, response)   (persist final response)
            │
            └── onSuccess(SmolLMResponse)
                    uiState → isGeneratingResponse=false, responseGenerationsSpeed, time, context
```

The UI observes `uiState.renderedPartialResponse` and `uiState.messages`. During generation, the partial response is shown below the last message. Once complete, the DB emits the new `ChatMessage` via Flow, which the collector renders and replaces the partial view.

### 13.4 Switching Chats

```
User selects a chat from the drawer
    │
ChatScreenUIEvent.ChatEvents.SwitchChat(chat)
    │
ChatScreenViewModel.switchChat(chat)
    ├── stopGeneration()        — cancel any in-flight generation
    ├── uiState.chat = newChat
    └── loadModel()             — unload old model, load new one
                                  (SmolLMManager.load also re-adds all messages from DB)
```

### 13.5 Tasks (Stateless Mode)

```
User taps "Tasks" → selects a Task
    │
ChatScreenUIEvent.ChatEvents.OnTaskSelected(task)
    │
    ├── appDB.addChat(name=task.name, systemPrompt=task.systemPrompt,
    │                 llmModelId=task.modelId, isTask=true)
    └── switchChat(newTaskChat)
```

When the user sends a query in a task chat:
- `sendUserQuery` detects `chat.isTask == true`
- Calls `appDB.deleteMessages(chat.id)` **before** saving the new user message
- This maintains "stateless" behaviour — each query is independent, history is never fed back to the model

In `SmolLMManager.load()`, task chats skip the historical message re-loading step entirely (`if (!chat.isTask) { ... load messages ... }`).

The `InferenceParams.storeChats` is set to `!chat.isTask`, which tells `llama.cpp` not to cache KV state across calls.

### 13.6 Editing a Message

Since `llama.cpp` has no native "edit conversation" API, editing requires full context reconstruction:

```
User edits a message
    │
ChatScreenUIEvent.ChatEvents.OnMessageEdited(chatId, oldMessage, lastMessage, newText)
    │
    ├── deleteMessage(oldMessage.id)
    ├── if lastMessage is assistant: deleteMessage(lastMessage.id)  (remove old response)
    ├── appDB.addUserMessage(chatId, newText)
    ├── unloadModel()   — releases all llama.cpp context
    └── loadModel(onComplete = {
              if SUCCESS: sendUserQuery(newText, addMessageToDB=false)
        })
        — reload adds system prompt + all remaining messages + new user message
        — then generates a fresh response
```

---

## 14. Key Design Decisions

| Decision | Rationale |
|---|---|
| **Per-CPU native library selection** | Maximises inference throughput; newer ARMv8.4 instructions (i8mm, dotprod) give 2–4× speedup for matrix multiplications in quantised models |
| **`AppDB` as a synchronous facade** | Keeps ViewModel and business logic free of `suspend` boilerplate; all IO is dispatched internally |
| **`SmolLMManager` with `ReentrantLock`** | Prevents race conditions when rapidly switching chats; ensures `close()` completes before next `load()` runs |
| **`Flow`-driven UI state** | The `ChatScreenUIState` is a single `StateFlow` — no multiple `LiveData` fields to synchronise |
| **MVI-like event dispatch** | All actions go through `onEvent()` — easy to trace, test, and extend |
| **Tasks as ephemeral chats** | Tasks reuse the `Chat` entity and `ChatActivity` code path — no separate activity or flow needed |
| **Jinja2 chat template from GGUF** | Models specify their own formatting — SmolChat doesn't hard-code a single format, supporting any instruction-tuned model |
| **Markwon for markdown** | `TextView`-based rendering is used instead of Compose's built-in `AnnotatedString` because Markwon supports code highlighting, LaTeX, and HTML — none of which Compose supports out of the box |
| **Paging 3 for HuggingFace search** | HuggingFace API is paginated; Paging 3 handles page loading, retry, and infinite scroll automatically |

---

## 15. Future Plans

Planned features from the project roadmap:

- **Automatic chat naming** — use the LLM to generate a title for each chat (like ChatGPT)
- **Message search** — add a search bar in the drawer to find messages across chats
- **Desktop companion** — background service using Bluetooth/HTTP/WiFi to relay queries from a PC to the phone
- **Auto-scroll during generation** — fix the chat list to scroll to the bottom as tokens stream in
- **RAM usage measurement** — track MB used by the model specifically (current implementation shows system-wide memory)
- **RAG / Document QA** — integrate `smolvectordb` with `Android-Doc-QA` for asking questions over local documents
- **Vulkan backend** — investigate if `llama.cpp`'s Vulkan backend can accelerate inference on Android GPUs

---

*Generated from source analysis of the SmolChat-Android project. All file paths are relative to the project root.*

