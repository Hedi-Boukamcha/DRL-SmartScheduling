from enum import Enum

# Define an enum class
class MachineStatus(Enum):
    IDLE = "idle"
    PROCESSING = 'processing'
    RECONFIGURING = 'reconfiguring'
