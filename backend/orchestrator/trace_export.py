from __future__ import annotations

from typing import Any


def build_antigravity_log_bundle(incident_id: str, timeline: list[dict[str, Any]]) -> dict[str, Any]:
    workplan: list[dict[str, Any]] = []
    task_plan: list[dict[str, Any]] = []
    reasoning_steps: list[dict[str, Any]] = []
    decision_flow: list[dict[str, Any]] = []
    action_execution: list[dict[str, Any]] = []

    for idx, event in enumerate(timeline, start=1):
        step = event.get("step", "unknown")
        agent = event.get("agent", "unknown_agent")
        details = event.get("details", {})
        ts = event.get("timestamp")

        workplan.append(
            {
                "order": idx,
                "stage": step,
                "owner_agent": agent,
                "status": "completed",
                "timestamp": ts,
            }
        )
        task_plan.append(
            {
                "task_id": f"{incident_id}-task-{idx}",
                "title": step,
                "assignee": agent,
                "status": "done",
                "timestamp": ts,
            }
        )
        reasoning_steps.append(
            {
                "step": step,
                "agent": agent,
                "rationale": f"{agent} processed {step} based on available multi-source context.",
                "evidence": details,
                "timestamp": ts,
            }
        )
        decision_flow.append(
            {
                "from": agent,
                "decision": step,
                "output_summary": details,
                "timestamp": ts,
            }
        )
        if step == "actions_simulated":
            for action_log in details.get("execution_logs", []):
                action_execution.append(
                    {
                        "action": action_log.get("action"),
                        "status": action_log.get("status"),
                        "metadata": action_log,
                        "timestamp": action_log.get("timestamp", ts),
                    }
                )

    return {
        "incident_id": incident_id,
        "artifact_type": "antigravity_trace_bundle",
        "workplan": workplan,
        "task_plan": task_plan,
        "reasoning_steps": reasoning_steps,
        "decision_flow": decision_flow,
        "action_execution": action_execution,
        "raw_timeline": timeline,
    }

