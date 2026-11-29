class ToolNotAllowedError(Exception):
    """Raised when a tool is not on the allowlist or does not exist."""


class ToolRegistry:
    """A box of tools. Only tools whose names are on the allowlist may run."""

    def __init__(self, allowed):
        self.allowed = set(allowed)
        self.tools = {}

    def register(self, name, function):
        self.tools[name] = function

    def call(self, name, arguments):
        if name not in self.allowed or name not in self.tools:
            raise ToolNotAllowedError(f"tool not allowed {name!r}")
        return self.tools[name](**arguments)
