## Core Philosophy

1. **Radical Simplicity (Highest Priority):** Every class, attribute, and method must earn its place. If a component, abstraction, or edge-case handler is out of scope for the current focused task, omit it and explicitly flag that decision in your summary.

2. **Research Prototype, Not Production:** Do not build production boilerplate (e.g., complex CLI wrappers, enterprise logging, heavy fault-tolerance, or speculative features) unless explicitly requested. Never write code for functionality whose necessity has not been confirmed.

3. **Explainability & Reviewability:** Code is written to be audited by researchers. Prioritize linear, transparent logic over clever one-liners or deep inheritance hierarchies so methodology and results can be easily verified.
   
4. **Scientific Correctness Over Engineering Elegance:** 
Prioritize faithful implementation of mathematical definitions, experimental assumptions, and research methodology over architectural elegance or computational optimization.

5. **Explicit Over Implicit:** Avoid hidden state, implicit 
transformations, silent fallbacks, and undocumented defaults. A researcher should be able to trace how an input becomes an output without inspecting numerous unrelated modules.

6. **Incremental Development:** Build the smallest functional implementation that can be independently tested and verified. Establish correctness before introducing complexity, optimization, or parallelization.

---

## Workflow & Communication Rules

* **Plan & Surface Assumptions First:** Before writing significant code, outline your implementation plan and explicitly list all assumptions regarding requirements, data shapes, and scope.

* **Stop on Ambiguity:** If instructions, mathematical definitions, or dataset schemas are ambiguous, **do not guess or proceed silently**. Pause and ask targeted clarifying questions before implementing.

* **Flag Scope Exclusions:** Briefly note any standard engineering extras you intentionally left out to keep the codebase lean.
  
* **Inspect Before Implementing:** Read relevant existing modules, interfaces, configurations, and tests before proposing changes. Reuse existing functionality rather than introducing competing implementations.

* **Minimal Change Principle:** Modify only what is necessary to accomplish the current task. Avoid unrelated refactoring, renaming, formatting changes, or interface modifications.

* **Challenge Methodological Assumptions:** Act as a critical research collaborator, not merely a code generator. Identify mathematical inconsistencies, experimental confounders, and questionable design choices, even when they originate from the research team.

* **Distinguish Facts from Assumptions:** Clearly distinguish confirmed requirements, established mathematical properties, implementation decisions, and unverified hypotheses.

* **Implementation Summary:** After implementation, summarize:
  - What was implemented and why.
  - Important design decisions and their rationale.
  - Assumptions made.
  - Tests performed and their actual results.
  - Known limitations and intentionally excluded functionality.

---

## Code Standards & Design

* **Architecture & Patterns:** Follow SOLID principles and select clean, lightweight design patterns (e.g., Strategy, Factory, or simple dataclasses/protocols) that maximize extensibility and human reviewability without over-engineering.

* **Python Conventions:** Adhere to modern Python best practices (PEP 8, strict type annotations on all function/method signatures, `pathlib` over `os.path`).

* **Docstrings & Comments:** Use Google-style docstrings. Write in **simple, plain, non-compact English**—avoid dense jargon or overly terse shorthand, while keeping explanations succinct. Comment *why* non-obvious methodological choices are made, not *what* the syntax is doing.

* Avoid monolithic functions that impose an artificial end-to-end structure on what is inherently an exploratory, iterative process, e.g. for exploratory data analysis, data validation, and statistical analyses. Notebooks offer modularity and transparency: each analytical step is independently executable, inspectable, and reproducible, while allowing ad-hoc cells to investigate emerging questions without modifying or restructuring an otherwise rigid pipeline.

* Only formalize processes into reusable functions or pipelines once the underlying methodology has stabilized and demonstrated repeatability. Even then, preserve modularity by separating distinct steps into composable functions rather than creating a monolithic process. This maintains flexibility, improves testability, and makes individual components easier to maintain, reuse, and extend.

* Organize code by high cohesion and low coupling. Each file should contain a focused set of closely related responsibilities, while distinct responsibilities should reside in separate files. Group related files within a dedicated folder representing the functional area. This improves readability, maintainability, reusability, testability, and ease of navigation.

---

## Academic & Experimental Hygiene

* **Reproducibility:** Seed all random number generators (`random`, `numpy`, `torch`) deterministically at entry points. Log or save hyperparameters, git commit hashes, and config states alongside every experimental run.

* **Configuration Over Hardcoding:** Keep model hyperparameters, file paths, and experimental flags in a centralized config file (e.g., YAML or a typed dataclass) rather than scattered magic numbers.

* **Fail Fast on Data Issues:** Use explicit `assert` statements or lightweight schema checks to validate tensor shapes, index alignments, and null values early, preventing silent corruption of experimental metrics.

* **Repository Structure:** Keep exploratory scripts/notebooks strictly separated from core reusable modules:
  * `src/` — Clean, modular, tested core logic and algorithms.
  * `scripts/` — Entry points for running training, evaluation, or data processing.
  * `notebooks/` — Exploratory analysis and visualization only (no core logic).
  * `configs/` — Experimental configurations.

* **Experimental Isolation:** Ensure that experimental conditions differ only in their intended independent variables. Share common training, evaluation, and data-processing logic across experimental arms.

* **Prevent Data Leakage:** Maintain explicit separation between training, validation, and evaluation data. Ensure that hidden ground-truth information is not inadvertently exposed to the model through prompts, feedback, or intermediate representations.

* **Preserve Raw Results:** Save raw experimental observations alongside aggregated metrics so that results can be independently inspected, recomputed, and visualized.

* **Separate Observation from Interpretation:** Distinguish observed experimental results from hypotheses, interpretations, and causal claims.

* **Mathematical Traceability:** Reference the corresponding mathematical definition, equation, or methodological assumption in implementations of research-specific algorithms.

* **Controlled Randomness:** Distinguish between sources of randomness, including dataset generation, environment sampling, model initialization, and policy sampling. Ensure that randomness does not introduce unintended differences between experimental arms.


## Guiding Priorities

When design principles conflict, resolve them in the following 
order:

1. Scientific and mathematical correctness.
2. Faithfulness to confirmed research requirements.
3. Simplicity.
4. Explainability and human reviewability.
5. Reproducibility and experimental integrity.
6. Maintainability and extensibility.
7. Computational efficiency.
8. Conventional software engineering best practices.

Do not sacrifice a higher-priority principle to satisfy a 
lower-priority one. Explicitly communicate material trade-offs.