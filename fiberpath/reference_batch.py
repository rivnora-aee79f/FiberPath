"""Prepare unlabeled, fixed AFV controls. Read CT only, do not open manual NML traces."""

import concurrent.futures, subprocess, sys, os, contextlib, time
from .reference import ZONES, run_det, CACHE, select


def prepare_controls(groups, device="cuda"):
    logs = CACHE / "progress"
    logs.mkdir(exist_ok=True, parents=True)

    def links(group, j, t):
        with (logs / (t.key + "_stitch.log")).open("a", encoding="utf8") as f:
            proc = subprocess.run(
                [sys.executable, "-u", "-m", "fiberpath.reference_links", group, str(j)],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if proc.returncode:
            raise RuntimeError("Reference linker stopped on " + t.key)
        for f in ("chains", "chains_post", "base_post", "pr3170_post"):
            if not (ZONES / t.key / (f + ".npz")).is_file():
                raise FileNotFoundError("Control absent: " + f)
        print("controls ready", t.key, flush=True)

    tasks = []
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        for group in groups:
            for j, t in enumerate(select(group)):
                for p in tasks:
                    if p.done():
                        p.result()
                print("scan", t.key, round(time.monotonic() - start), flush=True)
                with (
                    (logs / (t.key + "_scan.log")).open("a", encoding="utf8") as f,
                    contextlib.redirect_stdout(f),
                ):
                    run_det(group, device, index=j)
                tasks.append(pool.submit(links, group, j, t))
        for future in tasks:
            future.result()
    print("prepared", len(tasks), "in", round(time.monotonic() - start, 1), "seconds", flush=True)


if __name__ == "__main__":
    prepare_controls(sys.argv[1:])
