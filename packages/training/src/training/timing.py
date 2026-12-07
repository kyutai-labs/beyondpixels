import logging
import time


class display_execution_time:
    def __init__(self, task_name: str, print_output: bool = True):
        self.task_name = task_name
        self.print_output = print_output
        self.start_time = None
        self.elapsed_time_ms = None
        self.logger = logging.getLogger(__name__)

    def __enter__(self):
        self.start_time = time.monotonic()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = time.monotonic()
        self.elapsed_time_ms = int((end_time - self.start_time) * 1000)
        if self.print_output:
            # Display time in ms if less than 1 second, else in seconds
            if self.elapsed_time_ms < 1000:
                self.logger.info("%s took %dms", self.task_name, self.elapsed_time_ms)
            else:
                self.logger.info("%s took %.2fs", self.task_name, self.elapsed_time_ms / 1000.0)
        return False  # Don't suppress exceptions
