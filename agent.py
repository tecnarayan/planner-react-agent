import json
import math
import re

from llm_call import llm_call, llm_embed
from prompt import (
    _CONTEXT_QUERY_SYSTEM,
    _INITIAL_PLANNER_SYSTEM,
    _UPDATE_TASK_LIST_SYSTEM,
    _WORKING_MEMORY_SYSTEM,
)
from react import _execute_task


class Task:
    def __init__(self, task_description: str):
        self.task_description = task_description


class TaskList:
    def __init__(self):
        self.tasks = []


def _cosine(a: list, b: list) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class EpisodicMemory:
    def __init__(self):
        self.memory = []  # {"task_description": str, "result": str, "embedding": list[float]}

    def add(self, task_description: str, result: str) -> None:
        embedding = llm_embed(
            result,
            task_type="retrieval_document",
            title=(task_description or "Episodic result")[:200],
        ) or []
        self.memory.append(
            {"task_description": task_description, "result": result, "embedding": embedding}
        )

    def get_matching_memory(self, goal: str, count: int = 3) -> list:
        if not self.memory:
            return []

        query_emb = llm_embed(goal, task_type="retrieval_query")
        if not query_emb:
            return list(self.memory[-count:])

        scored = []
        for item in self.memory:
            emb = item.get("embedding") or []
            score = _cosine(query_emb, emb)
            scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:count]]



def _parse_json_obj(raw: str) -> dict:
    if not raw or not raw.strip():
        return {}
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _initialize_task(objective: str) -> TaskList:
    task_list = TaskList()
    if not (objective or "").strip():
        return task_list

    user_prompt = (
        "Objective:\n"
        f"{objective.strip()}\n\n"
        "Plan the initial task list as JSON per the schema."
    )
    raw = llm_call(_INITIAL_PLANNER_SYSTEM, user_prompt)
    data = _parse_json_obj(raw)

    items = data.get("tasks") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return task_list

    for item in items:
        if not isinstance(item, dict):
            continue
        desc = item.get("description")
        if isinstance(desc, str) and desc.strip():
            task_list.tasks.append(Task(desc.strip()))

    return task_list


def _propose_retrieval_goals(objective: str, task: Task, working_memory: str) -> list:
    user_prompt = (
        f"Objective: {objective}\n"
        f"Current subtask: {task.task_description}\n\n"
        f"Working memory:\n{working_memory or '(empty)'}\n\n"
        "Return retrieval goals as JSON per the schema."
    )
    raw = llm_call(_CONTEXT_QUERY_SYSTEM, user_prompt) # can have 0 to multiple goals
    data = _parse_json_obj(raw)

    goals = data.get("goals") if isinstance(data, dict) else None
    if isinstance(goals, list):
        out = []
        for g in goals:
            if isinstance(g, str) and g.strip():
                out.append(g.strip())
        return out

    return []


def _merge_episodic_matches(episodic_memory: EpisodicMemory, goals: list, k: int = 3) -> list:
    """For each goal, fetch top-k matches; merge and dedupe by (task_description, result)."""
    merged = []
    seen = set()
    for goal in goals:
        for m in episodic_memory.get_matching_memory(goal, count=k):
            key = (m.get("task_description", ""), m.get("result", ""))
            if key in seen:
                continue
            seen.add(key)
            merged.append(m)
    return merged


def _get_context( objective: str, task: Task, episodic_memory: EpisodicMemory, working_memory: str, k: int = 3) -> str:

    parts = [f"Objective: {objective}"]

    if working_memory and working_memory.strip():
        parts.append(f"Working memory:\n{working_memory.strip()}")

    goals = _propose_retrieval_goals(objective, task, working_memory)
    if not goals:
        return "\n\n".join(parts)

    matches = _merge_episodic_matches(episodic_memory, goals, k=k)
    goals_block = "\n".join(f"- {g}" for g in goals)
    if matches:
        rendered = []
        for i, m in enumerate(matches, 1):
            rendered.append(
                f"[{i}] -- {m['result']}" # only show the results .. so results should be informative and concise
            )
        parts.append(
            "Relevant past result:\n"
            + "\n".join(rendered)
        )
    else:
        pass

    return "\n\n".join(parts)


def _update_working_memory(objective: str, result: str, working_memory: str) -> str:
    if not result or not result.strip():
        return working_memory or ""

    user_prompt = (
        f"Objective: {objective}\n\n"
        f"Previous working memory:\n{working_memory or '(empty)'}\n\n"
        f"New result to integrate:\n{result.strip()}\n\n"
        "Return updated working memory as JSON per the schema."
    )
    raw = llm_call(_WORKING_MEMORY_SYSTEM, user_prompt)
    data = _parse_json_obj(raw)
    updated = data.get("working_memory") if isinstance(data, dict) else None

    if isinstance(updated, str) and updated.strip():
        return updated.strip()

    if working_memory:
        return f"{working_memory}\n- {result.strip()}"
    return f"- {result.strip()}"


def _update_task_list(
    task_list: TaskList,
    objective: str,
    last_task: Task,
    last_result: str,
    completed: list, # list of {"task_description": str, "result": str} for all tasks finished so far
    working_memory: str = "",
) -> TaskList:
    remaining = [t.task_description for t in task_list.tasks]

    completed_block = (
        "\n".join(
            f"- {c['task_description']}\n  => {c.get('result', '')}" for c in completed
        )
        if completed
        else "(none)"
    )

    user_prompt = (
        f"Objective: {objective}\n\n"
        f"Completed tasks so far (do NOT repeat these):\n{completed_block}\n\n"
        f"Working memory:\n{working_memory or '(empty)'}\n\n"
        f"Most recently completed task: {last_task.task_description}\n"
        f"Most recent result:\n{last_result or '(empty)'}\n\n"
        f"Currently pending tasks (in order):\n"
        + ("\n".join(f"- {t}" for t in remaining) if remaining else "(none)")
        + "\n\nReturn the revised pending task list as JSON per the schema."
    )
    raw = llm_call(_UPDATE_TASK_LIST_SYSTEM, user_prompt)
    data = _parse_json_obj(raw)
    items = data.get("tasks") if isinstance(data, dict) else None

    if not isinstance(items, list):
        return task_list

    new_list = TaskList()
    for item in items:
        if not isinstance(item, dict):
            continue
        desc = item.get("description")
        if not isinstance(desc, str) or not desc.strip():
            continue
        new_list.tasks.append(Task(desc.strip()))

    return new_list




if __name__ == "__main__":
    OBJECTIVE = "Find the top 3 richest people currently alive in India and sum up their total current net worth in USD. Next, find the current price of 1 Bitcoin in USD. Finally, write a python script to calculate exactly how many standard 20-foot shipping containers you would need to hold this combined net worth if it was converted entirely into physical $100 bills. Assume a single $100 bill weighs exactly 1 gram, and a standard 20-foot shipping container has a maximum payload capacity of 28,000 kg."

    task_list = _initialize_task(OBJECTIVE)
    episodic_memory = EpisodicMemory()
    working_memory = ""

    print("\n=== Initial tasks ===")
    for t in task_list.tasks:
        print(f" - {t.task_description}")

    MAX_TASK_EXECUTIONS = 12
    task_execution_count = 0
    completed = []  # list of {"task_description": str, "result": str}

    while task_list.tasks and task_execution_count < MAX_TASK_EXECUTIONS:
        task_execution_count += 1
        task = task_list.tasks.pop(0)
        print(f"\n=== Task Execution {task_execution_count} | Task: {task.task_description} ===")

        context = _get_context(OBJECTIVE, task, episodic_memory, working_memory)
        result = _execute_task(OBJECTIVE, task, context, working_memory)
        print(f"Result: {result}")

        working_memory = _update_working_memory(OBJECTIVE, result, working_memory)
        episodic_memory.add(task.task_description, result)
        completed.append({"task_description": task.task_description, "result": result})
        task_list = _update_task_list(
            task_list, OBJECTIVE, task, result, completed, working_memory
        )

    print("\n=== Final working memory ===")
    print(working_memory)
