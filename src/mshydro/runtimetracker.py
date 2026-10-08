import time
from contextlib import contextmanager

class RuntimeTracker:
    def __init__(self):
        self.runtimes = {}

    @contextmanager
    def monitor(self, label: str):
        start_time = time.perf_counter()
        try:
            yield
        finally:
            end_time = time.perf_counter()
            duration = end_time - start_time
            self.runtimes.setdefault(label, []).append(duration)


# import cProfile
# import pstats

# solver = IsolatedBodySolver()

# # Profile the entire execution tree of the solve method
# with cProfile.Profile() as pr:
#     solver.solve()

# # Format and print the results beautifully
# stats = pstats.Stats(pr)
# stats.sort_stats(pstats.SortKey.TIME)  # Sort by internal execution time
# stats.print_stats(10)                  # Print the top 10 bottleneck functions