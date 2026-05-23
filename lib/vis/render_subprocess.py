"""Subprocess entry point for aitviewer headless rendering.

aitviewer caches its compiled GL shader programs at module level via
``@functools.lru_cache`` (see ``aitviewer/shaders.py``). Once a
``HeadlessRenderer`` has compiled its shaders against a moderngl EGL context,
those program objects cannot be reused inside a second ``HeadlessRenderer``
that lives in a *different* GL context. Trying to do so aborts with::

    _moderngl.Error: the program belongs to a different context

To keep the world / cam renders of ``demo.py`` independent, each mode is run
in a fresh Python process (a fresh GL context, a fresh lru_cache). This
script is that "fresh process" entry point.

The parent passes all inputs through a pickle file so the heavy work
(detection, SLAM, infiller, MANO forward) is only done once.
"""

import argparse
import os
import pickle
import shutil
import sys


def _resolve_render_fn(mode):
    project_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
    )
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from lib.vis.run_vis2 import run_vis2_on_video, run_vis2_on_video_cam

    if mode == "world":
        return run_vis2_on_video
    if mode == "cam":
        return run_vis2_on_video_cam
    raise ValueError(f"unsupported mode: {mode!r}")


def _run_render(mode, data):
    render_fn = _resolve_render_fn(mode)
    if mode == "world":
        return render_fn(
            data["left_dict"],
            data["right_dict"],
            data["output_pth"],
            data["img_focal"],
            data["image_names"],
            R_c2w=data["R_c2w"],
            t_c2w=data["t_c2w"],
            interactive=False,
        )
    return render_fn(
        data["left_dict"],
        data["right_dict"],
        data["output_pth"],
        data["img_focal"],
        data["image_names"],
        R_w2c=data["R_w2c"],
        t_w2c=data["t_w2c"],
        interactive=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--payload",
        type=str,
        required=True,
        help="Path to the pickled payload dict produced by demo.py.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=("world", "cam"),
        help="Which render to perform.",
    )
    parser.add_argument(
        "--final-name",
        type=str,
        default=None,
        help=(
            "If set, rename the produced video file to this filename inside the "
            "same aitviewer/ output folder before returning. Use this when the "
            "parent will run a second render in the same folder, so the two "
            "renders do not clobber each other."
        ),
    )
    parser.add_argument(
        "--output-marker",
        type=str,
        default=None,
        help=(
            "Optional path. If given, the final video path is written to this "
            "file so the parent process can pick it up reliably."
        ),
    )
    args = parser.parse_args()

    with open(args.payload, "rb") as f:
        data = pickle.load(f)

    src = _run_render(args.mode, data)

    final = src
    if args.final_name and src and os.path.exists(src):
        dst = os.path.join(os.path.dirname(src), args.final_name)
        if os.path.abspath(src) != os.path.abspath(dst):
            if os.path.exists(dst):
                os.remove(dst)
            shutil.move(src, dst)
        final = dst

    if args.output_marker is not None:
        with open(args.output_marker, "w") as f:
            f.write(final or "")

    print(f"[render_subprocess] mode={args.mode} -> {final}")


if __name__ == "__main__":
    main()
