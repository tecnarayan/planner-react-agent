import os
import re
import urllib.parse
import httpx
from e2b_code_interpreter import Sandbox

def code_execution(code: str) -> str:
    match = re.search(
        r"```(?:python|py)?\s*\n?(.*?)\n?```",
        code,
        re.DOTALL | re.IGNORECASE
    )
    if match:
        code = match.group(1).strip()
    else:
        code = code.strip()

    try:
        with Sandbox.create() as sandbox:
            execution = sandbox.run_code(code, timeout=5)
            output_parts = []

            if execution.logs and execution.logs.stdout:
                stdout = "\n".join(execution.logs.stdout).strip()
                if stdout:
                    output_parts.append(stdout)

            if execution.logs and execution.logs.stderr:
                stderr = "\n".join(execution.logs.stderr).strip()
                if stderr:
                    output_parts.append(f"STDERR:\n{stderr}")

            if execution.results:
                for result in execution.results:
                    if hasattr(result, 'text') and result.text:
                        output_parts.append(result.text.strip())
                    elif hasattr(result, 'png') and result.png:
                        output_parts.append("[Image/Chart generated]")
                    elif hasattr(result, 'json') and result.json:
                        output_parts.append(str(result.json))

            if hasattr(execution, 'error') and execution.error:
                err = f"ERROR: {execution.error.name} - {execution.error.value}"
                output_parts.append(err)
                if execution.error.traceback:
                    output_parts.append(execution.error.traceback)

            if not output_parts and hasattr(execution, 'text') and execution.text:
                output_parts.append(execution.text.strip())

            final = "\n\n".join(filter(None, output_parts)).strip()
            return final if final else "Code ran successfully (no output)."
    except Exception as e:
        return f"System Error: {str(e)}"


def wikipedia_summary(q):
    headers = {
        "User-Agent": "MyWikipediaTestScript/1.0 (tecnarayan@gradpipe.com)"
    }
    search_url = "https://en.wikipedia.org/w/api.php"
    search_params = {
        "action": "query",
        "list": "search",
        "srsearch": q,
        "format": "json",
        "srprop": "snippet",
        "utf8": "1"
    }
    
    try:
        r = httpx.get(search_url, params=search_params, headers=headers, timeout=10)
        r.raise_for_status()
        results = r.json()["query"]["search"]
        
        if not results:
            return f"No results for '{q}'"
        
        # Take up to top 2  results
        top_results = results[:2]
        summaries = []
        
        for result in top_results:
            title = result["title"]
            # Get summary with that exact title
            summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title.replace(' ', '_'))}"
            
            try:
                r2 = httpx.get(summary_url, headers=headers, timeout=10)
                r2.raise_for_status()
                extract = r2.json().get("extract", "").strip()
                if extract:
                    summaries.append(extract)
            except Exception:
                continue
                
        if not summaries:
            return "No summaries found."
            
        return "\n\n".join(summaries)
    
    except Exception as e:
        return f"Wikipedia error: {str(e)}"


def web_search(query: str) -> str:
    url = "https://google.serper.dev/search"
    headers = {
        "X-API-KEY": os.getenv("SEARCH_KEY"),
        "Content-Type": "application/json"
    }

    try:
        r = httpx.post(url, json={"q": query, "num": 2}, headers=headers, timeout=10)
        r.raise_for_status()
        data = r.json()

        organic = data.get("organic", [])
        if not organic:
            return f"No results found for '{query}'"

        snippets = []
        for result in organic[:2]:
            title = result.get("title", "")
            snippet = result.get("snippet", "")
            if snippet:
                snippets.append(f"{title}\n{snippet}")

        return "\n\n".join(snippets) if snippets else f"No snippets found for '{query}'"

    except Exception as e:
        return f"Search error: {str(e)}"