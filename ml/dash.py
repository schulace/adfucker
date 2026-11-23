"""Progress and metric lines for the claudash dashboard (logfmt on stdout).

Jobs run through `claudash relay run` (scripts/_job.sh with_gpu_lock); the relay parses every line made only
of key=value pairs as a record: numbers become metric series, strings attributes. `X` next to `X_total`
becomes a progress bar with an ETA (claudash docs/design.md §7), e.g. epoch / epoch_total, step / step_total.
Without the relay the lines just land in the log.

    from dash import emit
    emit(epoch=3, epoch_total=60, loss=0.81, brand_48=0.66)
    log("saved ckpt", path=p)          # level=info msg="saved ckpt" path=...

Every line a job prints should be one of these (or JSON): plain text reaches the dashboard only as a message,
its numbers are not parsed.
"""
import math


def _fmt(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.6g}"
    s = str(v)
    return '"' + s.replace('"', "'") + '"' if (" " in s or "=" in s or not s) else s


def key(name):
    """A metric-friendly field name: brand@48 -> brand_48."""
    return name.replace("@", "_").replace("/", "_").replace("-", "_").replace(" ", "_")


def emit(**kv):
    print(" ".join(f"{key(k)}={_fmt(v)}" for k, v in kv.items() if v is not None), flush=True)


def log(msg, level="info", **kv):
    """A message as a logfmt record: level=... msg="..." plus any fields (the relay timestamps it)."""
    emit(level=level, msg=str(msg), **kv)
