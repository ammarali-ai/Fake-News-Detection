"""Save package versions and hardware info next to the results."""
import json, os, platform, sys
from importlib.metadata import version, PackageNotFoundError
import metrics

pk = {}
for p in ["scikit-learn", "numpy", "pandas", "torch", "transformers", "gradio", "joblib", "pyarrow"]:
    try:
        pk[p] = version(p)
    except PackageNotFoundError:
        pk[p] = None
metrics.save("environment", {"python": sys.version.split()[0], "platform": platform.platform(),
                             "cpu_count": os.cpu_count(), "packages": pk, "seed": 42})
print("saved results/environment.json")
