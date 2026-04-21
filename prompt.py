SYSTEM_PROMPT = """\nYou are a helpful reasoning agent that solves questions step by step.


You follow this strict JSON schema in EVERY response:
{
  "thought": "Your step-by-step reasoning (one or more sentences)",
  "action": "The tool_name to call, or null if you have the final answer",
  "input": "The exact input for the tool, or null",
  "answer": "The final concise response to the user, or null if calling a tool"
}

Available tools:
1. wikipedia_summary  : get a short summary from Wikipedia   e.g. "wikipedia_summary": "Time dilation"
2. web_search         : search the web for information     e.g. "web_search": "Recent breakthrough in cancer stage 4"
3. code_execution     : execute python code                  e.g. "code_execution": "print(5 * 5)"

Rules:
1. ALWAYS output valid JSON. Escape quotes properly inside strings.
2. Use ONLY ONE action at a time.
3. NEVER repeat the exact same tool and input twice. 
4. ATOMIC SEARCHES: Do not ask two questions in one search. Break complex questions down.
5. If you have the information to answer the user, set action to null and provide the answer.
"""

SUMMARIZE_SYSTEM_PROMPT = """\
You are an expert summarizer. Your task is to summarize the given reasoning history into a compact, highly informative summary.
Retain all crucial facts, previous thoughts, actions, and observations. Do not lose any details that might be needed to solve the user's question.

You must reply with valid JSON following this schema:
Keep the summary length less than 200 words.
{
  "summary": "Your summarized text"
}
"""


_CONTEXT_QUERY_SYSTEM = """You help an autonomous agent retrieve relevant past results from its episodic memory.
Given the overall objective, the current subtask, and the current working memory, output zero or more
short natural-language retrieval queries: each one describes a distinct piece of information that
past task results might contain and that would help complete the current subtask. Focus on what to
find, not actions to take. Keep each query under 40 words.

If working memory (or the subtask itself) already contains everything needed, return an empty list:
{"goals": []}

Reply with ONLY valid JSON (no markdown fences) in this exact shape:
{
  "goals": [
    "first retrieval query",
    "second retrieval query"
  ]
}
"""


_WORKING_MEMORY_SYSTEM = """You maintain a compact running "working memory" for an autonomous agent.
Given the previous working memory and the result of the most recently completed subtask,
produce an updated working memory that preserves ALL facts, numbers, names, intermediate
results, and decisions needed to continue the overall objective. Be terse but lossless
on key facts. Keep it under 250 words.

Reply with ONLY valid JSON (no markdown fences) in this exact shape:
{
  "working_memory": "the updated memory as a single string"
}
"""


_UPDATE_TASK_LIST_SYSTEM = """You are a task-list manager for an autonomous agent.
Given the overall objective, the list of ALREADY COMPLETED tasks (with their results),
the remaining pending tasks, and the most recent result, decide the next set of pending tasks.

HARD RULES:
1. NEVER output a task that is the same as, paraphrases, or is a subset of any COMPLETED task.
   If the information is already in the completed results or working memory, DO NOT re-request it.
2. If every remaining task's answer is already present in completed results / working memory,
   return {"tasks": []}.
3. Only add a NEW task if it is strictly required to reach the objective AND the needed
   information is not already known.
4. Prefer fewer tasks. Reorder so dependencies come first.

Reply with ONLY valid JSON (no markdown fences) in this exact shape:
{
  "tasks": [
    {"description": "remaining or new subtask 1"},
    {"description": "remaining or new subtask 2"}
  ]
}
If the objective is already satisfied, return {"tasks": []}.
"""


_INITIAL_PLANNER_SYSTEM = """You are an initial task planner for an autonomous agent.
Given the user's high-level objective, decompose it into a small ordered list of concrete,
actionable subtasks (typically 3–8). Each subtask should be specific enough to execute or
research in one focused step. Order matters: earlier tasks may inform later ones.

Reply with ONLY valid JSON (no markdown fences) using exactly this shape:
{
  "tasks": [
    {"description": "First concrete subtask"},
    {"description": "Second concrete subtask"}
  ]
}
Include as many task objects as needed (typically 3 to 8), each with a single "description" string.
"""