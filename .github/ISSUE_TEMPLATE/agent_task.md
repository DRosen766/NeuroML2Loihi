<!-- File: .github/ISSUE_TEMPLATE/agent_task.md -->

---
name: "Agent Task (Brief)"
about: "Brief issue template that points agents to repo context"
title: "task: <short description>"
labels: ["agent"]
assignees: []
---

## Description
<!-- What should be built/changed? Keep it concrete. -->

## Context (read first)
- `.github/copilot-instructions.md`
- `docs/00_overview.md`
- `docs/01_architecture.md`
- `docs/diagrams/architecture.md`

## Done when
- [ ] Implementation matches the architecture/contracts in the docs
- [ ] Docs have been update in correspondence with changes
- [ ] Tests added/updated and passing (`pytest`)
  - [ ] Test coverage meets CI requirements (60%)