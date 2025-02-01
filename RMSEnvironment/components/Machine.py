from typing import List, Optional
from RMSEnvironment.env.Utils import MachineStatus
from .Job import Job


class Machine:
    """
    A class representing a Machine in a manufacturing process.
    
    Attributes:
    -----------
    index : int
        The unique identifier for the machine.
    status : MachineStatus
        The current operational status of the machine (IDLE, PROCESSING, RECONFIGURING).
    currentMode : int
        The current operational mode of the machine.
    setupTime : int
        The time required to set up the machine before processing jobs.
    executedJob : Optional[Job]
        The job currently being processed by the machine, or None if idle.
    buffer : List[Job]
        A list of Job objects that are queued in the machine's buffer.
    available_time : float
        The time when the machine will be available for the next job (after completing the current one).

    Methods:
    --------
    is_idle() -> bool:
        Check if the machine is currently idle.

    add_to_buffer(job: Job) -> None:
        Add a Job object to the machine's buffer.

    clear_buffer() -> None:
        Clear the machine's buffer.

    start_processing(job: Job, current_time: float) -> None:
        Start processing a job, set status to PROCESSING, and update available_time.
    """

    def __init__(self, 
                 index: int, 
                 status: MachineStatus, 
                 currentMode: int, 
                 setupTime: int, 
                 executedJob: Optional[Job] = None,  # Default is None
                 buffer: List[Job] = None,
                 available_time: float = 0.0) -> None:
        """
        Initializes a Machine object with the given attributes.

        :param index: The unique identifier for the machine.
        :param status: The current operational status of the machine.
        :param currentMode: The current operational mode of the machine.
        :param executedJob: The Job currently being processed by the machine, or None if idle.
        :param buffer: A list of Job objects representing the machine's buffer, defaults to an empty list.
        :param available_time: The time at which the machine will be available for the next job.
        """
        self.index = index
        self.status = status
        self.currentMode = currentMode
        self.executedJob = executedJob
        self.buffer = buffer if buffer is not None else []  # Default to an empty list if None
        self.available_time = available_time  # Initialize available time

    def __repr__(self):
        """Return a string representation of the Machine object."""
        return (f"Machine(index={self.index}, status={self.status}, "
                f"currentMode={self.currentMode}"
                f"executedJob={self.executedJob}, available_time={self.available_time}, "
                f"buffer={[job.id for job in self.buffer]})")

    def is_idle(self) -> bool:
        """
        Check if the machine is currently idle.

        :return: True if the machine is idle, False otherwise.
        """
        return self.status == MachineStatus.IDLE

    def add_to_buffer(self, job: Job) -> None:
        """
        Add a Job object to the machine's buffer.

        :param job: The Job object to add to the buffer.
        """
        self.buffer.append(job)

    def clear_buffer(self) -> None:
        """
        Clear the machine's buffer of all jobs.
        """
        self.buffer.clear()

    def start_processing(self, job: Job, current_time: float) -> None:
        """
        Start processing a job by assigning the Job object and setting the status to PROCESSING.
        Also, update the available_time based on the current time and the job's processing time.

        :param job: The Job object to be processed by the machine.
        :param current_time: The current system time when the machine starts processing the job.
        """
        self.executedJob = job
        self.status = MachineStatus.PROCESSING
        # Update available_time based on job processing time
        self.available_time = current_time + job.get_operation_time(self.index)
