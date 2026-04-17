"""Base class for all AgentFlow tools."""
from abc import ABC, abstractmethod


class BaseTool(ABC):
    name: str = "base_tool"
    description: str = "Base tool"

    @abstractmethod
    def run(self, context: str) -> str:
        """Execute the tool with the given context string and return a result string."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
