from typing import List
from .Machine import Machine


class DeviceLayer:
    """
    The device layer is responsible for the executing the production tasks, it represent the workstation, a set of order machines
    """
    def __init__(self, machines: List[Machine]) -> None:
        """
        machines: list of the available machines in the system
        length of machines is a parameters of the env
        """
        self.machines = machines