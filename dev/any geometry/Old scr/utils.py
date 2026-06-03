import time
from functools import wraps

def log_runtime(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            # Ensure the instance has a dictionary to store times
            if not hasattr(self, 'runtimes'):
                self.runtimes = {}
                
            start = time.perf_counter()
            result = func(self, *args, **kwargs)
            self.runtimes[func.__name__] = time.perf_counter() - start
            
            return result
        return wrapper