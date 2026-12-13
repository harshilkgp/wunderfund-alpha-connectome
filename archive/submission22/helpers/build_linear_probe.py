from pathlib import Path
root=Path(__file__).resolve().parents[2]
s=(root/'submission22/helpers/probe.py').read_text()
s=s.replace('model=Head(norm)','model=Head(norm,rank=0)')
s=s.replace("family='residual'","family='linear'")
s=s.replace("RUN/'native_probe'","RUN/'native_linear_probe'")
s=s.replace("RUN/'native_probe.json'","RUN/'native_linear_probe.json'")
(root/'submission22/helpers/linear_probe.py').write_text(s)
