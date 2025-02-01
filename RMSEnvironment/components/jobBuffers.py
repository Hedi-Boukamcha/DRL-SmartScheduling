from typing import List, Optional
from .Job import Job

class JobBuffers:
    """
    The JobBuffers class manages the buffers in the system, which store jobs that cannot be processed immediately.
    Each buffer corresponds to a specific production mode, and jobs are assigned to the appropriate buffer based on their mode.
    The buffers help regulate job flow and handle dynamic job arrivals efficiently.
    """
    def __init__(self, job_buffers: List[List[Job]]) -> None:
        """
        Initializes the JobBuffers with a list of buffers, where each buffer corresponds to a specific production mode.
        Each buffer receives jobs in an unpredictable manner depending on job arrivals.

        :param job_buffers: A list of job buffers, where each buffer is a list of Job objects corresponding to different production modes.
        """
        self.job_buffers = job_buffers

    def get_job_by_buffer_by_id(self, job_id: int, current_mode: int) -> Optional[Job]:
        """
        Retrieves a job from the specified buffer and mode using the job's ID. 

        :param job_id: The ID of the job to find.
        :param current_mode: The index of the buffer that corresponds to the current production mode.
        :return: The Job object if found, otherwise None.
        """
        # Ensure the mode index is within bounds
        if current_mode < 0 or current_mode >= len(self.job_buffers):
            raise ValueError(f"The mode, {current_mode} doesn't exist in the available modes")


        # Iterate through jobs in the specified buffer for the current mode
        for job in self.job_buffers[current_mode]:
            if job.id == job_id:
                return job

        raise ValueError("job doesn't exist in the current mode's buffer")  # Return None if no job is found

    