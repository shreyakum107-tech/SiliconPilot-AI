# SiliconPilot AI — System Architecture & Technical Design

## 1. Executive Architectural Overview

**SiliconPilot AI** is an intelligent, local, computer-aided design (CAD) exploration cockpit and engineering assistant for Analog Integrated Circuit (IC) design. It bridges the gap between high-level heuristic circuit sizing, fast machine learning surrogates, deterministic SPICE circuit simulation, and multimodal layout inspection.

The architecture emphasizes **provenance transparency**, **fail-closed trust policies**, and **process isolation**. It explicitly delineates between what is simulated, what is statistically estimated, and what is optically observed from layout screenshots.

```mermaid
graph TD
    subgraph UI ["User Interface Layer (Streamlit)"]
        App["app.py (Multipage Router)"]
        P1["Overview & Telemetry"]
        P2["Dataset Explorer"]
        P3["Model Trust & Evaluation"]
        P4["Layout & Sizing Prediction"]
        P5["Candidate Optimization & Pareto"]
        P6["Multimodal AI Assistant"]
        P7["System Information"]
        P8["SPICE Simulation Studio"]
    end

    subgraph Core ["Algorithmic & Engineering Core (src/)"]
        Opt["CandidateOptimizer (Pareto / NSGA-II concepts)"]
        Registry["ModelRegistry & ModelPolicy (Trust Enforcer)"]
        Chat["Assistant (built-in notes + the one selected AI provider)"]
        Data["Dataset loaders & provenance checks"]
        EDA["EDAArtifactInspector (GDSII / OASIS / LEF / Netlist)"]
        SPICE["NGSpiceRunner & NetlistManager (Worker Isolation)"]
    end

    subgraph Models ["Surrogate & Policy Layer"]
        PolicyJSON["config/model_trust_policy.json"]
        ManifestJSON["models/saved_models/models_manifest.json"]
        M1["ICLR Geometry Predictor (Restricted)"]
        M2["OSIRIS Area/PEX Surrogate (Exploratory)"]
        M3["OSIRIS Electrical Predictor (Exploratory)"]
        M4["DRC Verification Classifier (Quarantined)"]
    end

    subgraph External ["External Runtimes & Foundries"]
        DLL["ngspice.dll (C-API / Shared Library)"]
        Ollama["Ollama (local models, no key)"]
        CloudAI["Google Gemini API / OpenAI API (user's own key)"]
        Claude["Anthropic Claude (planned, not implemented)"]
        LocalFS["Local EDA Files (.gds, .cir, .rpt)"]
    end

    App --> P1 & P2 & P3 & P4 & P5 & P6 & P7 & P8
    P5 & P8 --> Opt
    P1 & P3 & P4 & P5 & P7 & P8 --> Registry
    P6 --> Chat & EDA
    P1 & P2 & P5 & P7 --> Data
    P1 & P7 & P8 --> SPICE

    Registry --> PolicyJSON & ManifestJSON
    Registry --> M1 & M2 & M3 & M4
    SPICE --> DLL
    Chat -->|only if selected| Ollama
    Chat -->|only if selected| CloudAI
    Chat -.->|not available| Claude
    EDA --> LocalFS
```

---

## 2. Core Subsystems

### 2.1. Presentation & Routing Layer (`dashboard/`)
* **Framework:** Native Streamlit multi-page application.
* **Router:** `app.py` sets up page configuration, custom theming (`.streamlit/config.toml`), and sidebar navigation.
* **Pages (`dashboard/pages/`):**
  1. `overview.py`: System health, quick telemetry, environment paths, and quick navigation.
  2. `dataset_explorer.py`: Shows the published datasets and the generated sample, each with its origin and limitations. A missing dataset is shown as missing.
  3. `model_training.py`: Registry status, saved test scores with an explanation of what each one means, model metadata, and trust policy states.
  4. `layout_prediction.py`: Parametric transistor sizing input ($W, L, M, N_{fingers}$), aspect ratio visualization, and surrogate inference.
  5. `candidate_comparison.py`: Multi-objective Pareto candidate exploration, constraint filtering, and trade-off comparison.
  6. `ai_assistant.py`: Interactive engineering dialogue, EDA artifact inspector, and multi-image layout review tray.
  7. `system_info.py`: Machine diagnostics, KiCad / ngspice detection, Python runtime, and provider configs.
  8. `simulation_studio.py`: Parameterized SPICE netlist generation, AC frequency sweeps, transient analyses, and metric extraction.
* **Component Library (`dashboard/components/`):** Reusable layout widgets, metric cards, waveform viewers, the provider panel (`provider_panel.py`) and the data origin labels (`data_origin.py`).

---

### 2.2. Model Registry & Trust Enforcement (`src/models/`)
* **Registry (`model_registry.py`):** Serializes and versions scikit-learn pipelines with metadata tracking in `models_manifest.json`.
* **Trust Policy (`model_policy.py` & `config/model_trust_policy.json`):**
  * All model invocations pass through `load_model_for_permitted_use()`.
  * **Training Data Check:** The training script records the origin of each model's training data. A model loses its permissions if that origin differs from the policy entry, or if the policy names benchmark data and no origin was recorded.
  * **Fail-Closed Resolution:** Missing, corrupted, or unclassified models default to `unapproved` and cannot be invoked.
  * **Policy States:**
    * `quarantined`: Strictly forbidden from inference (e.g., `layout_verification_classifier`).
    * `restricted`: Permitted for metadata review only; barred from candidate ranking (e.g., `iclr_layout_geometry_predictor`).
    * `exploratory`: Permitted for exploratory candidate generation with visible disclaimers (e.g., OSIRIS models).
    * `approved`: Fully validated signoff surrogate (reserved for future calibrated PDK models).

---

### 2.3. Deterministic SPICE Simulation Subsystem (`src/simulation/`)
* **Architecture:** `NGSpiceRunner` interacts directly with `ngspice.dll` via Python `ctypes`.
* **Worker Isolation:** Simulations run in a separate Python process, so a crash in the ngspice DLL cannot stop the app. `ngspice_runner.py` starts `ngspice_worker.py` directly and talks to it through a pipe. It does not use `multiprocessing.Process`, because on Windows that runs the whole Streamlit app again in each new worker.
* **Failure Reasons:** `SimulationResult.failure_kind` separates a simulator that did not start, crashed or timed out from an invalid netlist, a solver that found no solution and missing output. If the simulator started for neither analysis, the circuit is shown as not simulated and nothing is saved. If it did not start for only one of them, the findings of the other are kept.
* **Supported Topologies:**
  1. Miller Two-Stage Operational Amplifier
  2. Five-Transistor Operational Transconductance Amplifier (OTA)
  3. Folded Cascode Amplifier
  4. Telescopic Cascode Amplifier
* **Automated Metric Extraction:**
  * **AC Analysis:** DC Open-Loop Gain ($A_v$), Gain-Bandwidth Product (GBW), Phase Margin ($PM$), Unity-Gain Frequency ($f_u$).
  * **Transient Analysis:** Slew Rate ($SR^+$, $SR^-$), Settling Time ($t_s$), Peak Overshoot.
  * **Operating Point Analysis:** Quiescent current consumption, device saturation margins ($V_{dsat}$), total DC power.
* **Path Management on Windows:** Automatically utilizes short 8.3 filesystem paths (`GetShortPathNameW`) to eliminate ngspice parser crashes caused by spaces in OneDrive/User directories.

---

### 2.4. AI Assistant & Providers (`src/assistant/`)
* **Built-in notes:** Local text on standard analog topics. They need no provider, key or internet connection.
* **Selected AI provider:** The user chooses one provider and model, and nothing is selected by default. Greetings are answered locally. Every other message goes only to that provider, with no automatic retry or switch.

| Provider | Status | How it connects |
| :--- | :--- | :--- |
| Ollama | Available | Local address only; no key; cloud-hosted models are refused |
| Google Gemini | Available | `generateContent` API with the user's own key |
| OpenAI | Available | Responses API with the user's own key |
| Anthropic Claude | **Not implemented** | Shown as planned; no code sends anything to Claude |

* **Structure:** Adapters share the `ChatProvider` interface in `providers/base.py` and are listed in `providers/provider_factory.py`. Keys saved in the app are kept in Windows Credential Manager. See [VISION_PROVIDERS.md](VISION_PROVIDERS.md).
* **Consent & Privacy Boundary:**
  * Text goes to the provider the user selected. Images also need consent for each request, and are not sent to a model known to read text only.
  * Images are held in volatile Streamlit session state and are never persisted to disk or included in exported report JSONs.
* **Image Answers:** The system prompt asks for six sections: visible observations, potential issues, recommended modifications, expected benefits and trade-offs, required physical verification, and confidence and optical limitations. This is an instruction to the model, not a guarantee.

---

### 2.5. EDA Artifact & Netlist Inspector (`src/eda/`)
* **Read-Only Static Ingestion:** Parses physical design and verification artifacts without executing external EDA binaries:
  * **Physical Layout:** GDSII and OASIS file headers, cell hierarchy, bounding boxes, and layer counts via `gdstk`.
  * **Exchange Formats:** DEF (Design Exchange Format) and LEF (Library Exchange Format) component and pin counts.
  * **Verification Reports:** DRC and LVS summary logs from text, JSON, CSV, or HTML sources.
  * **Netlists:** SPICE subcircuit headers, transistor device instances, and pin counts (statically parsed, never simulated without explicit user trigger in Simulation Studio).

---

## 3. Data & Storage Architecture

| Data Asset | Path | Description | Version Control Status |
| :--- | :--- | :--- | :--- |
| **Model Trust Policy** | `config/model_trust_policy.json` | Declarative trust boundaries and permitted usage rules. | Tracked in Git |
| **Model Manifest** | `models/saved_models/models_manifest.json` | Registered model metadata, evaluation metrics, and feature schemas. | Tracked in Git |
| **Generated Sample** | `data/sample/osiris_sample.csv` | Rows generated from equations and random numbers. Not OSIRIS or benchmark data. | Tracked in Git |
| **Sample Generator** | `data/sample/generate_sample.py` | Script that generated the sample. | Tracked in Git |
| **Raw Benchmarks** | `data/raw/` (`index.csv`, `variants.parquet`) | Downloaded copies of the published ICLR-ADAPT and OSIRIS tables. | Excluded (`.gitignore`) |
| **Trained Binaries** | `models/saved_models/*.joblib` | Scikit-learn pickled estimators (>10MB). | Excluded (`.gitignore`) |
| **Simulation History** | `data/simulation_results.db` | SQLite runtime database logging user SPICE simulations. | Excluded (`.gitignore`) |

### 3.1. Data Provenance (`src/data/provenance.py`)

Every loaded table carries its origin, source, file hash and limitations. Splitting, schema reports, training and the model manifest keep this information, and the pages show it.

| Origin | Meaning |
| :--- | :--- |
| Published benchmark data | The file's SHA-256 equals that of the publisher's file |
| Unverified copy | The file differs from the known published file. It is not treated as benchmark data |
| Generated data | Made by this project from equations and random numbers |
| Generated fallback data | Made-up rows that a developer requested explicitly. The app never uses them |
| Not available | The file is missing. Nothing is shown in its place |

* A failed, incomplete or wrong download raises an error and leaves no file behind. Datasets are never swapped for one another.
* When the app downloads a file, it records the address, time and hash beside it.
* `scripts/train_baseline_models.py` checks every dataset before training. It stops if one is missing or has the wrong origin.
* Published does not mean measured. Both benchmark datasets contain layouts made by software, and two of the three ICLR-ADAPT processes are mock PDKs.
* If a publisher releases a new version, its file shows as an unverified copy until the known hash in `provenance.py` is updated.
