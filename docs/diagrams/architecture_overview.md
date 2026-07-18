```mermaid
flowchart LR

%% =========================
%% Simplified pipeline view (for the Overview page)
%% Rendered to architecture_overview.png via mmdc.
%% =========================

%% ---- Inputs ----
NML["NeuroML model<br/><code>.nml</code>"]
LEMS["LEMS experiment<br/><code>.xml</code>"]

%% ---- 1. Parse ----
subgraph PARSE["1 · Parse"]
  direction TB
  NMLP["NMLParser<br/><i>→ MultiDiGraph</i>"]
  LEMSP["LEMSParser<br/><i>→ Configuration</i>"]
end

%% ---- 2. Assemble ----
subgraph ASSEMBLE["2 · Assemble"]
  NET["Network<br/><i>graph → Loihi processes</i>"]
end

%% ---- 3. Execute ----
subgraph EXECUTE["3 · Execute"]
  EXP["Experiment"]
  BACK["Backend<br/><i>simulator / hardware</i>"]
end

%% ---- 4. Persist ----
ART["4 · Persist<br/>Run artifacts<br/><code>.dat</code> + metadata"]

%% ---- 5. Compare ----
subgraph COMPARE["5 · Compare"]
  CMP["Comparison<br/><i>spike + voltage fidelity</i>"]
end

%% ---- Flow ----
NML --> NMLP
LEMS --> LEMSP

NMLP -->|network structure| NET
LEMSP -->|configuration| NET

NET --> EXP
BACK -->|runs on| EXP
LEMSP -.->|sim params| EXP

EXP --> ART
ART --> CMP

%% ---- Styling ----
classDef input fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
classDef store fill:#fef9c3,stroke:#ca8a04,color:#422006;
class NML,LEMS input;
class ART store;
```
