from typing import List

class Job:
    """
    This class represents a job in a manufacturing system.

    Attributes:
    -----------
    id : int
        The unique identifier for the job.
    arrivingTime : float
        The time when the job arrives in the system.
    dueDate : float
        The due date by which the job should be completed.
    unitTardinessPenalty : float
        The cost penalty for each unit of time the job is late.
    mode : int
        The mode in which the job should be processed.
    operationTimes : List[float]
        The list of processing times for the job on various machines. 
        Each index corresponds to a different machine.
    :completion_times List[float]:
        A list of completion times for each machine. The index in the list corresponds to the machine number.

    Methods:
    --------
    get_total_processing_time() -> float:
        Calculate the total processing time for the job across all machines.

    is_late(current_time: float) -> bool:
        Determine if the job is late based on the current time.

    calculate_tardiness(current_time: float) -> float:
        Calculate the tardiness of the job based on the current time.

    get_operation_time(machine_id: int) -> float:
        Retrieve the operation time for a specific machine.
    """

    def __init__(self, id: int, arrivingTime: float, dueDate: float, unitTardinessPenalty: float, mode: int,
                  operationTimes: List[float], completion_times: List[float]=[]) -> None:
        self.id = id
        self.arrivingTime = arrivingTime
        self.dueDate = dueDate
        self.unitTardinessPenalty = unitTardinessPenalty
        self.mode = mode
        self.operationTimes = operationTimes
        self.completion_times = completion_times

    def get_total_processing_time(self) -> float:
        """Calculate the total processing time for the job across all machines."""
        return sum(self.operationTimes)

    def is_late(self, current_time: float) -> bool:
        """Determine if the job is late based on the current time."""
        return current_time > self.dueDate

    def calculate_tardiness(self, current_time: float) -> float:
        """
        Calculate the tardiness of the job based on the current time.
        Tardiness is the amount of time the job exceeds its due date.
        """
        if self.is_late(current_time):
            return self.unitTardinessPenalty
        return 0.0


    def get_operation_time(self, machine_id: int) -> float:
        """
        Retrieve the operation time for a specific machine.

        Parameters:
        -----------
        machine_id : int
            The index of the machine to retrieve the operation time from.

        Returns:
        --------
        float
            The operation time of the job on the specified machine.
        """
        if 0 <= machine_id < len(self.operationTimes):
            return self.operationTimes[machine_id]
        raise IndexError("Machine ID is out of range")
    
    def __str__(self) -> str:
        """Return a string representation of the job."""
        return (f"Job ID: {self.id}, Arrival Time: {self.arrivingTime}, Due Date: {self.dueDate}, "
                f"Penalty: {self.unitTardinessPenalty}, Mode: {self.mode}, "
                f"Operation Times: {self.operationTimes}, Completion Times: {self.completion_times}")
