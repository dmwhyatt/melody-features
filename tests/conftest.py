import os

from hypothesis import HealthCheck, settings

# "ci" is the default so that results are the same on every machine and
# every run: derandomize uses a fixed seed derived from each test. Use
# HYPOTHESIS_PROFILE=dev for randomised local exploration.
settings.register_profile(
    "ci",
    derandomize=True,
    deadline=None,
    max_examples=60,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile("dev", deadline=None, max_examples=300)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))
