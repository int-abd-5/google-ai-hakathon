# Antigravity Usage Video Script (<=10 MB target)

## Goal
Show how Antigravity-style orchestration is central to workflow execution.

## Recording Steps (1.5–2.5 minutes)
1. Start backend and show APIs:
   - `/v1/signals/ingest`
   - `/v1/incidents/detect`
   - `/v1/actions/plan`
   - `/v1/actions/simulate`
   - `/v1/incidents/{id}/antigravity/logs`
2. Trigger one full incident flow.
3. Open returned `antigravity/logs` payload.
4. Highlight sections:
   - `workplan`
   - `task_plan`
   - `reasoning_steps`
   - `decision_flow`
   - `action_execution`
5. Show exported files in `docs/demo/antigravity_logs`.

## Narration Prompt
"Antigravity handles planning and execution stages through structured agent steps. Every decision and action is captured and exported as trace artifacts for transparent judging."

