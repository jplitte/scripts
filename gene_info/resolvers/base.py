from abc import ABC, abstractmethod
from ..models import PanelRow, ResultRow


class Resolver(ABC):
    @abstractmethod
    def resolve(self, row: PanelRow, skip_cell_types: bool = False) -> ResultRow: ...
