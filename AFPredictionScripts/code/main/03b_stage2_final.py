"""Step 3 (final setting): runs 03_stage2_insample.py with the final SGD setting (learning_rate 'adaptive',
eta0 0.001, random_state 5) and checks that the result is identical to the model file in run_output/models.
Use this step to rebuild the final Stage-2 models from scratch.
Output: run_output/models/stage2_A_insample_hazard_03b.joblib"""
import os, sys
import numpy as np, joblib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from paths import OUT
import common
SETTING = dict(learning_rate="adaptive", eta0=0.001, random_state=5)
_orig = common.make_pipe
common.make_pipe = lambda: _orig().set_params(**{f"clf__{k}": v for k, v in SETTING.items()})
src = open(os.path.join(HERE, "03_stage2_insample.py"), encoding="utf-8").read()
old = 'os.path.join(OUT, "models", "stage2_A_insample_hazard.joblib")'
assert src.count(old) == 1; src = src.replace(old, 'os.path.join(OUT, "models", "stage2_A_insample_hazard_03b.joblib")')
g = {"__name__": "__main__", "__file__": os.path.join(HERE, "03_stage2_insample.py")}; exec(compile(src, "03_stage2_insample.py", "exec"), g)
NEW = joblib.load(os.path.join(OUT, "models", "stage2_A_insample_hazard_03b.joblib"))
INST = joblib.load(os.path.join(OUT, "models", "stage2_A_insample_hazard.joblib"))
for m in INST["models"]:
    a, b = NEW["models"][m], INST["models"][m]
    d = max(np.abs(a.named_steps["clf"].coef_ - b.named_steps["clf"].coef_).max(), np.abs(a.named_steps["clf"].intercept_ - b.named_steps["clf"].intercept_).max(),
            np.abs(a.named_steps["scl"].mean_ - b.named_steps["scl"].mean_).max(), abs(NEW["thresholds"][m] - INST["thresholds"][m]))
    print(f"CHECK {m}: max |diff| vs installed model {d:.2e}"); assert d < 1e-9, m
print("CHECK passed: 03b reproduces the installed final models exactly")
