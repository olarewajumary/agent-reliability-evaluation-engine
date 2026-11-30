# Agent Reliability & Evaluation Engine

An engineering project focused on evaluating and improving the reliability, safety, and evidence-grounding of multi-step, tool-using AI agents.

## Problem

AI agents can select incorrect tools, execute actions in the wrong order, retrieve irrelevant information, violate permissions, or produce answers unsupported by available evidence.

A successful response does not necessarily mean an agent completed a task correctly or safely.

This project explores how to evaluate agent behavior across planning, tool execution, policy enforcement, evidence retrieval, and answer generation.

## Project Goals

Build an evaluation and reliability system that makes agent behavior:

- **Traceable:** Record execution steps, tool calls, and outcomes.
- **Evaluable:** Assess planning, retrieval, execution, and response quality.
- **Grounded:** Require generated factual claims to reference supporting evidence.
- **Governed:** Enforce tool permissions and approval requirements outside the language model.
- **Resilient:** Apply defensive controls against untrusted external content and prompt injection.

## Current Capabilities

### 1. Agent Orchestration and Planning

- Multi-step agent task orchestration.
- Deterministic task planning.
- LLM-based planning using OpenAI-compatible and Ollama integrations.
- Registered tool discovery.
- Plan validation.
- Maximum-step execution constraints.

### 2. Tool Registry and Execution

- Centralized tool registration.
- Tool request validation.
- Tool execution and result handling.
- Execution status tracking.
- Structured tool outputs.

### 3. Policy Enforcement and Human Approval

- Application-level tool authorization.
- Policy-based allow, deny, and require-approval decisions.
- Approval-required actions are stopped before execution.
- Unknown tools are denied by default.

### 4. Execution Tracing

- Execution trace collection.
- Tool execution outcome recording.
- Execution identity preservation.
- Structured records for investigating agent behavior.

### 5. Agent Evaluation

- Evaluation scenarios.
- Tool selection and execution assessment.
- Retrieval quality evaluation.
- Scenario execution.
- Evaluation result persistence.
- Failure analysis.

### 6. Evidence-Grounded Responses

- Evidence aggregation from tool execution results.
- Evidence source attribution.
- Claim-level evidence references.
- Citation validation.
- Evidence-grounded answer generation.
- Claim-level grounding verification.

Grounding assessments use three verdicts:

- **Supported:** The supplied evidence directly supports the claim.
- **Contradicted:** The supplied evidence directly conflicts with the claim.
- **Insufficient:** The supplied evidence does not establish or disprove the claim.

### 7. Prompt-Injection Resilience

- Retrieved evidence is explicitly classified as untrusted.
- User task objectives are separated from untrusted context.
- Planning prompts establish security and trust boundaries.
- Response generation treats retrieved content as factual material rather than instructions.
- Grounding verification treats claims and retrieved evidence as data to assess.
- Application-level policy enforcement remains responsible for authorization.
- Adversarial tests cover malicious retrieved content and attempts to bypass approval requirements.

## Architecture

The system is organized into cooperating components:

| Component | Responsibility |
|---|---|
| Planner | Proposes tool actions based on the task and available tools. |
| Orchestrator | Coordinates planning, execution, and response generation. |
| Tool Registry | Maintains the available tools and their definitions. |
| Tool Executor | Executes validated tool requests. |
| Policy Engine | Determines whether a tool action is allowed, denied, or requires approval. |
| Policy Enforcer | Applies policy decisions before tool execution. |
| Trace Recorder | Records execution steps and outcomes. |
| Evidence Aggregator | Collects attributable evidence from tool results. |
| Response Generator | Produces factual claims grounded in retrieved evidence. |
| Citation Validator | Validates evidence references associated with generated claims. |
| Grounding Verifier | Assesses whether evidence supports generated claims. |
| Evaluation Engine | Runs evaluation scenarios and records results. |

## Security Design

The system follows a defense-in-depth approach.

Language-model prompts communicate the expected trust boundaries, but prompts are not treated as security enforcement mechanisms.

The application-level policy layer is responsible for authorization decisions.

Retrieved evidence is classified as untrusted data and must not independently authorize tool execution or override application policies.

Approval-required actions are stopped by the policy enforcement layer before the underlying tool is executed.

Prompt-injection resilience is an ongoing engineering concern. The implemented controls reduce specific risks but do not guarantee that an LLM will resist every prompt-injection attack.

## Technology Stack

- **Language:** Python
- **API Framework:** FastAPI
- **Data Validation:** Pydantic
- **Testing:** Pytest
- **Database:** SQLite
- **HTTP Client:** HTTPX
- **Local LLM Runtime:** Ollama
- **Version Control:** Git and GitHub

## Running Locally

### Prerequisites

- Python 3.14 or a compatible Python version.
- Git.
- Ollama for local LLM inference.

### 1. Clone the repository

```bash
git clone https://github.com/olarewajumary/agent-reliability-evaluation-engine.git

cd agent-reliability-evaluation-engine

```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and update the values where necessary.

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

The application uses SQLite by default. Keep `.env` local and do not commit API keys or other secrets.

### 5. Set up Ollama

Install Ollama, then download the local model:

```bash
ollama pull llama3.2:3b
```

Make sure the Ollama service is running before testing model-backed functionality.

### 6. Start the API

```bash
python -m uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Running Tests

Run the complete test suite:

```bash
python -m pytest -q
```

The project includes tests covering:

- Agent planning and orchestration.
- Tool execution and policy enforcement.
- Approval-required actions.
- Execution tracing.
- Evidence aggregation and citation validation.
- Claim-level evidence grounding.
- Prompt-injection resilience.
- Error handling and invalid inputs.

## Current Project Status

The project currently has **214 passing tests**.

The implemented system demonstrates agent orchestration, policy-controlled tool execution, traceability, evidence-grounded responses, claim-level grounding assessment, and specific prompt-injection resilience controls.

## Known Limitations

This project is a portfolio and engineering demonstration. It should not be represented as a fully production-ready agent platform.

Current limitations include:

- Slack and GitHub tools use simulated data rather than live integrations.
- Search behavior is deterministic and does not implement semantic retrieval or embedding-based search.
- Tool policies are currently configured at the tool level rather than using a complete context-aware authorization system.
- Approval-required actions are stopped before execution, but a complete approval and resume workflow has not been implemented.
- Prompt-injection defenses reduce specific risks but cannot guarantee that an LLM will resist every attack.
- Grounding verification assesses whether evidence supports a claim; it is not a mathematical guarantee of truth.
- Production deployment, load testing, and broader security testing remain future work.

## Development Direction

Potential future improvements include:

- Live integrations with external tools and services.
- A complete human-approval and execution-resumption workflow.
- More advanced retrieval and evidence-ranking strategies.
- Expanded evaluation datasets and reproducible reliability benchmarks.
- More comprehensive security and adversarial testing.
- Production deployment and observability improvements.

## Author

**Mary Olarewaju**

- GitHub: https://github.com/olarewajumary
- LinkedIn: https://linkedin.com/in/maryolarewaju
- Project Repository: https://github.com/olarewajumary/agent-reliability-evaluation-engine
