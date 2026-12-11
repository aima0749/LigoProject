"""Require regenerated realistic injection rows to match the committed baseline."""
import io, subprocess
import pandas as pd
from pathlib import Path

root=Path(__file__).resolve().parents[1]
current=pd.read_csv(root/'runs'/'realistic_injection_results.csv')
proc=subprocess.run(['git','show','HEAD:runs/realistic_injection_results.csv'],cwd=root,
                    check=True,capture_output=True,text=True)
baseline=pd.read_csv(io.StringIO(proc.stdout))
pd.testing.assert_frame_equal(current,baseline,rtol=1e-6)
assert (root/'runs'/'realistic_injection_params.csv').is_file(), 'runs/realistic_injection_params.csv missing'
print('IDENTICAL: regenerated realistic_injection_results.csv matches HEAD at rtol=1e-6')
print('CONFIRMED: runs/realistic_injection_params.csv exists')
