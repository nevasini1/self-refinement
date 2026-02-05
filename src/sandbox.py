"""Subprocess-based code execution sandbox with timeout."""

import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path


def execute_transform(code: str, input_grid: list[list[int]], timeout: float = 2.0) -> dict:
    """Execute an ARC transform function in a sandboxed subprocess.

    Args:
        code: Python code defining `def transform(grid: np.ndarray) -> np.ndarray`
        input_grid: The input grid to transform
        timeout: Maximum execution time in seconds

    Returns:
        dict with keys:
            - success: bool
            - output: list[list[int]] or None
            - error: str or None
    """
    harness = textwrap.dedent(f"""\
        import sys
        import json
        import numpy as np

        # Read input grid from stdin
        input_data = json.loads(sys.stdin.read())
        input_grid = np.array(input_data, dtype=int)

        # User-provided transform code
        {textwrap.indent(code, '        ').strip()}

        # Execute and output result
        try:
            result = transform(input_grid)
            if isinstance(result, np.ndarray):
                result = result.tolist()
            # Validate output
            if not isinstance(result, list):
                print(json.dumps({{"error": "transform must return a list or np.ndarray"}}))
                sys.exit(1)
            print(json.dumps({{"output": result}}))
        except Exception as e:
            print(json.dumps({{"error": str(e)}}))
            sys.exit(1)
    """)

    return _run_code(harness, json.dumps(input_grid), timeout)


def execute_gsm_code(code: str, timeout: float = 5.0) -> dict:
    """Execute GSM8K solution code in a sandboxed subprocess.

    Args:
        code: Python code that prints the final numeric answer
        timeout: Maximum execution time in seconds

    Returns:
        dict with keys:
            - success: bool
            - output: str or None (stdout)
            - error: str or None
    """
    harness = textwrap.dedent(f"""\
        import sys
        import json
        import math

        # Capture print output
        _outputs = []
        _original_print = print
        def print(*args, **kwargs):
            import io
            buf = io.StringIO()
            kwargs['file'] = buf
            _original_print(*args, **kwargs)
            _outputs.append(buf.getvalue().rstrip())

        try:
            {textwrap.indent(code, '            ').strip()}
            _original_print(json.dumps({{"output": "\\n".join(_outputs)}}))
        except Exception as e:
            _original_print(json.dumps({{"error": str(e)}}))
            sys.exit(1)
    """)

    return _run_code(harness, "", timeout)


def _run_code(code: str, stdin_data: str, timeout: float) -> dict:
    """Run code in a subprocess with timeout."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={"PYTHONHASHSEED": "0", "PATH": "/usr/bin:/usr/local/bin"},
        )

        if result.returncode != 0:
            # Try to parse structured error from stdout
            if result.stdout.strip():
                try:
                    parsed = json.loads(result.stdout.strip())
                    if "error" in parsed:
                        return {"success": False, "output": None, "error": parsed["error"]}
                except json.JSONDecodeError:
                    pass
            error_msg = result.stderr.strip() if result.stderr else "Unknown error"
            # Truncate long error messages
            if len(error_msg) > 500:
                error_msg = error_msg[:500] + "..."
            return {"success": False, "output": None, "error": error_msg}

        # Parse stdout
        try:
            parsed = json.loads(result.stdout.strip())
            if "output" in parsed:
                return {"success": True, "output": parsed["output"], "error": None}
            elif "error" in parsed:
                return {"success": False, "output": None, "error": parsed["error"]}
        except json.JSONDecodeError:
            return {"success": False, "output": None, "error": f"Invalid output: {result.stdout[:200]}"}

        return {"success": False, "output": None, "error": "No output produced"}

    except subprocess.TimeoutExpired:
        return {"success": False, "output": None, "error": f"Timeout after {timeout}s"}
    except Exception as e:
        return {"success": False, "output": None, "error": str(e)}
    finally:
        Path(tmp_path).unlink(missing_ok=True)
