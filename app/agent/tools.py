from dataclasses import dataclass, field
from typing import Any, Callable

@dataclass
class Evidence:
    evidence_id: str
    text: str
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float | None = None

class ToolError(RuntimeError):
    pass

class Tool:
    def __init__(self, name: str, description: str, function: Callable[..., Any]):
        self.name = name
        self.description = description
        self.function = function

    def run(self, **kwargs):
        return self.function(**kwargs)

class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, tool: Tool):
        if tool.name in self._tools:
            raise ToolError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str):
        if name not in self._tools:
            raise ToolError(f"Unknown tool: {name}")
        return self._tools[name]

    def names(self):
        return list(self._tools)

    def run(self, name: str, **kwargs):
        return self.get(name).run(**kwargs)
