import json

from prompt import SYSTEM_PROMPT, SUMMARIZE_SYSTEM_PROMPT
from llm_call import llm_call
from tools import code_execution, wikipedia_summary, web_search

TOOLS = {
    "wikipedia_summary": wikipedia_summary,
    "web_search": web_search,
    "code_execution": code_execution,
}


def _execute_task(objective: str, task, context: str, working_memory: str, max_steps: int = 8) -> str:
    """
    Run a ReAct loop to execute a single subtask.

    Always returns a string — even on failure the return value is a short
    human-readable status/explanation, never an exception.
    """
    try:
        task_description = getattr(task, "task_description", str(task))

        question = (
            f"Overall objective: {objective}\n"
            f"Current subtask: {task_description}\n\n"
            f"Context from previous tasks / memory:\n{context or '(none)'}\n\n"
            f"Working memory summary:\n{working_memory or '(empty)'}\n\n"
            "Focus strictly on completing the current subtask and produce a concise final answer."
        )

        history = []
        information = ""

        for step in range(1, max_steps + 1):
            history = history[-6:]
            history_str = "\n".join(history)
            prompt = (
                f"User question: {question}\n"
                f"History Summary: {information}\n"
                f"Recent Events:\n{history_str}\n\n"
                "Write your next step. If you have enough information, write your final answer."
            )

            raw = llm_call(SYSTEM_PROMPT, prompt)
            if not raw:
                history.append("System Error: empty LLM response. Retry with valid JSON.")
                continue

            cleaned = raw.replace("```json", "").replace("```", "").strip()

            try:
                data = json.loads(cleaned)
            except json.JSONDecodeError as e:
                print(f"\nStep {step} → JSON Parse Error. Forcing retry...")
                history.append(
                    f"System Error: Invalid JSON ({str(e)}). Ensure quotes are escaped and output is strictly valid JSON."
                )
                continue

            thought = data.get("thought", "") or ""
            action = data.get("action")
            inp = data.get("input")
            answer = data.get("answer")

            print(f"\nStep {step} → Thought: {thought}")

            if not action or action == "null":
                final = answer or thought or "Done."
                return str(final).strip() or "Done."

            print(f"   Action: {action} | Input: {inp}")

            tool = TOOLS.get(action)
            try:
                obs = tool(inp) if tool else f"Unknown tool: {action}"
            except Exception as te:
                obs = f"Tool error: {te}"

            print(f"   Obs: {str(obs)[:150]}...")

            history.append(f"Thought: {thought}")
            history.append(f"Action: {action} Input: {inp}")
            history.append(f"Observation: {obs}")

            turn_data = f"Thought: {thought}\nAction: {action} Input: {inp}\nObservation: {obs}"

            if information == "":
                information = turn_data
            else:
                combined_data = f"Current Summary: {information}\nNew Step:\n{turn_data}"
                raw_summary = llm_call(SUMMARIZE_SYSTEM_PROMPT, combined_data)
                try:
                    summary_data = json.loads(
                        (raw_summary or "").replace("```json", "").replace("```", "").strip()
                    )
                    information = summary_data.get("summary", combined_data)
                except json.JSONDecodeError:
                    information = combined_data

        return (
            f"Task not completed within {max_steps} steps. "
            f"Best partial summary: {information or '(no progress)'}"
        )

    except Exception as e:
        return f"Task failed: {e}"