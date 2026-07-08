# AION (AI Operating Layer)

AION is a production-grade, modular AI operating layer designed for Windows. It acts as an autonomous digital brain, seamlessly blending real-time **voice, vision, cognitive planning, OS-level controls, UI automation, and an extensible agent framework** into a single cohesive ecosystem.

---

## 💡 System Capabilities & Flow

AION processes multimodal sensory inputs (voice, gesture, vision) to plan and execute complex operating system commands, UI interactions, and agent routines.

```mermaid
graph TD
    %% Inputs
    Voice[🎤 Voice Input / Wake Word] --> Brain
    Vision[📷 Camera / Gaze / Hand Gestures] --> Brain
    UserReq[⌨️ Direct User Request] --> Brain

    subgraph AION Brain & Planning
        Brain[🧠 Cognitive Brain] --> |Intent Classification| Memory[💾 Memory Consultation]
        Brain --> Planner[📋 Task Planner]
    end

    subgraph Orchestration & Execution
        Planner --> |Capabilities Routing| AgentManager[🤖 Universal Agent Manager]
        Planner --> |Tool Execution| ToolFramework[🛠️ Tool Execution Framework]
    end

    subgraph Low-Level Integrations
        AgentManager --> |Agent Session Run| Agents[🤖 Custom Agents: VSCode, Terminal, etc.]
        ToolFramework --> |UI Operations| UIAutomation[🖥️ Universal UI Automation]
        ToolFramework --> |OS Controls| OSCL[⚙️ OS Control Layer]
    end

    %% Fallback Diagnostics
    UIAutomation --> |Interaction Logs| Telemetry[📊 Telemetry & Live Diagnostics]
    AgentManager --> |Execution Stats| Telemetry
```

---

## 🏗️ Core Architecture & Subsystems

AION's design is heavily decoupled, using a Dependency Injection (DI) container and orchestrated using a priority-based asynchronous `EventBus`.

### 1. The Cognitive Layer (`brain`, `planner`, `memory`)
* **Brain**: Intent classifier that decides whether requests need local model inference, tool execution, or voice synthesis.
* **Planner**: Generates structured execution trees containing task dependencies, parameters, and success criteria.
* **Memory**: An append-only local storage system optimized for conversational context and metadata.

### 2. AI Runtime Core (`ai_runtime`)
* **Extensible Provider Layer**: Out-of-the-box support for Ollama, with interface contracts for OpenAI, Anthropic, or Hugging Face.
* **Adaptive Resource Scheduler**: Dynamically evaluates GPU/CPU limits, model priority, and request queues before scaling/loading models.
* **Diagnostics**: Real-time profiling reporting active models, load status, memory footprints, and queue throughput.

### 3. OS Control Layer (`oscl`)
* **Keyboard & Mouse**: Simulated, safety-monitored cursor operations (smooth movements, clicks, typing, and shortcuts).
* **Pointer Prototypes**: Prototype prototypes for Windows APIs avoiding pointer truncation or segmentation faults on 64-bit platforms.

### 4. Universal UI Automation Layer (`ui`)
* **Resilient Locator Matrix**: Three-way selector architecture using Accessibility Tree tags, Visual Template Matching, and OCR (Tesseract).
* **Coordinate Mapping**: Maps normalized ratios into absolute multi-monitor coordinate grids.
* **Recovery Engine**: Auto-heals unexpected states (e.g. re-focusing minimized windows, switching to alternative text query if accessibility IDs change).

### 5. Universal Agent Framework (`agent`)
* **Standardized State Machine**: State tracking (`UNINITIALIZED` ➔ `READY` ➔ `RUNNING` ➔ `PAUSED` ➔ `COMPLETED`/`FAILED`).
* **Session Tree Hierarchy**: Tracks parent-child execution graphs and retries.
* **Telemetry**: Automatically collects process execution time, CPU load, and RAM usage.

---

## 📂 Directory Structure

Below is the directory tree of the AION codebase:

```
agent/
├── .gitignore                     # Configured gitignore (excludes secrets/caches)
├── requirements.txt               # Main package dependencies
├── pyproject.toml                 # Ruff, Pytest, and build setup
├── README.md                      # Project documentation (this file)
├── start_aion.bat                 # Direct startup script
├── run_diagnostics.bat            # Quick verification script
├── src/
│   └── aion/
│       ├── __init__.py            # Main entry imports
│       ├── app.py                 # Application bootstrap and DI container registration
│       ├── main.py                # Command-line entry point
│       ├── agent/                 # SPRINT 6: Agent Framework (BaseAgent, Registry, Sessions)
│       ├── ai_runtime/            # SPRINT A/B: Providers, Registry, Resource Manager, Scheduler
│       ├── brain/                 # Brain & Reasoning Modules
│       ├── planner/               # Task planning and execution graph generators
│       ├── core/                  # EventBus, Dependency Injector, Module Interfaces
│       ├── execution/             # SPRINT C: Tool Execution Framework, Middlewares, Validation
│       ├── oscl/                  # SPRINT D: Keyboard, Mouse, and Win32 Clipboard Managers
│       ├── ui/                    # SPRINT E: UI Locators, OCR, Screenshots, Retry & Recoveries
│       ├── memory/                # Json Memory database
│       ├── vision/                # OpenCV & landmark model frame processors
│       └── voice/                 # Speech Recognition and Text-To-Speech services
└── tests/                         # Full Pytest Suite (260+ tests passing)
    ├── test_adaptive_intelligence.py
    ├── test_agent.py              # Agent lifecycle, selection, and retry tests
    ├── test_ai_runtime.py
    ├── test_oscl.py
    ├── test_ui_automation.py      # Locator matching, OCR fallbacks, and recovery tests
    └── test_universal_tool_execution.py
```

---

## 🔄 Event-Driven Execution Flow

The sequence below illustrates how AION resolves a user command via asynchronous events:

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant App as AION Application
    participant Bus as EventBus
    participant Brain as BrainModule
    participant Planner as TaskPlanner
    participant AgentMgr as AgentManager
    participant ToolFrame as ToolExecutionFramework
    participant OS as OperatingSystemManager

    User->>App: "Create a directory on my desktop"
    App->>Bus: Publish Event(UserRequestReceived)
    Bus->>Brain: Dispatch to Brain
    activate Brain
    Brain->>Brain: Classify intent -> FileManagement
    Brain->>Bus: Publish Event(IntentClassified)
    deactivate Brain

    Bus->>Planner: Dispatch to Planner
    activate Planner
    Planner->>Planner: Build Task Graph: [mkdir, focus]
    Planner->>Bus: Publish Event(PlanGenerated)
    deactivate Planner

    Bus->>AgentMgr: Select Agent matching "FileManagement"
    activate AgentMgr
    AgentMgr->>AgentMgr: Match Agent: FileAgent (Priority 500)
    AgentMgr->>Bus: Publish Event(AgentStateChanged: READY)
    AgentMgr->>ToolFrame: Request execution
    activate ToolFrame
    ToolFrame->>OS: Execute Tool: mkdir (Desktop/NewFolder)
    OS-->>ToolFrame: Success
    ToolFrame-->>AgentMgr: Complete
    deactivate ToolFrame
    AgentMgr->>Bus: Publish Event(AgentExecutionFinished: COMPLETED)
    deactivate AgentMgr
```

---

## 🛠️ Developer Setup & Execution

### 1. Prerequisites
* **Python 3.10+** (Python 3.13 recommended)
* Windows (For native OSCL and Win32 UI hooks)

### 2. Installation
```powershell
# Clone the repository
git clone https://github.com/SunnyPandit26/agent
cd agent

# Set up virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# Install dependencies (with development additions)
python -m pip install -e .[dev]
```

### 3. Running AION
You can startup AION directly using the command line or helper batch script:
```powershell
# Command Line
python -m aion.main

# Batch script
.\start_aion.bat
```

### 4. Running the Verification Suite
Execute the entire test suite covering all modules:
```powershell
# Run all tests
.\.venv\Scripts\pytest

# Run tests with coverage summary
.\.venv\Scripts\pytest -v --tb=short
```
