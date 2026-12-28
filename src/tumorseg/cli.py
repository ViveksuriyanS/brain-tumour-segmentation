"""Command line: tumorseg <command> --help"""

import argparse
import json

import matplotlib

from .config import auto_config, load_config


def main():
    ap = argparse.ArgumentParser(prog="tumorseg")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cmd(name, help, *flags):
        p = sub.add_parser(name, help=help)
        for f, kw in flags:
            p.add_argument(f, **kw)

    req = dict(required=True)
    cfg, work = ("--config", req), ("--work", req)
    data, out, ckpt = ("--data", req), ("--out", req), ("--ckpt", req)
    hours = ("--max-hours", dict(type=float, help="stop cleanly after this long; rerun to resume"))
    seen = ("--allow-seen", dict(action="store_true", help="scan names match the training data by chance"))
    force = ("--force", dict(action="store_true", help="replace the file if it exists"))
    init = ("--init", dict(help="start from the weights of this trained model"))
    cmd(
        "download",
        "fetch BraTS 2021 from Kaggle",
        out,
        ("--limit", dict(type=int)),
        ("--source", dict(help="folder that already holds the Kaggle files")),
    )
    cmd(
        "arrange",
        "give another public dataset BraTS file names",
        data,
        out,
        ("--kind", dict(choices=["mu-glioma-post", "utsw-glioma"], required=True)),
    )
    cmd("demo-data", "make synthetic scans", out, ("--kind", dict(choices=["brats", "ct"], default="brats")))
    cmd("auto", "write a config for a new Decathlon-format dataset", data, out, force)
    cmd("prepare", "split and preprocess", cfg, data, work)
    cmd("train", "train or resume", cfg, work, out, hours, init, seen)
    cmd("evaluate", "score the held-out test set", work, ckpt, out, ("--limit", dict(type=int)), seen)
    cmd(
        "external",
        "score a trained model on another dataset, without retraining",
        cfg,
        data,
        ckpt,
        out,
        ("--limit", dict(type=int)),
        ("--work", dict(help="score only the held-out test scans of this work folder")),
        seen,
    )
    cmd(
        "finetune",
        "adapt a trained model to a small dataset, cross-testing every patient",
        cfg,
        data,
        ckpt,
        work,
        out,
        ("--folds", dict(type=int, default=5)),
        seen,
    )
    cmd(
        "report",
        "write one results table per dataset",
        out,
        ("--result", dict(action="append", required=True, metavar="NAME=summary.csv")),
        force,
    )
    cmd(
        "compare",
        "compare two models on the same scans",
        ("--before", dict(required=True, help="per_case.csv of the first model")),
        ("--after", dict(required=True, help="per_case.csv of the second model")),
        ("--config", dict(help="config that says which scans belong to one patient")),
        ("--out", {}),
    )
    cmd("predict", "segment one patient", ckpt, out, ("--images", dict(nargs="+", required=True)))
    cmd("run", "prepare + train + evaluate", cfg, data, work, out, hours, init, seen)
    cmd("app", "open the local web app", ckpt)
    a = ap.parse_args()
    matplotlib.use("Agg")  # draw to files, never to a window

    if a.cmd == "download":
        from .data.download import download_brats

        print("Data folder:", download_brats(a.out, a.limit, source=a.source))
    elif a.cmd == "arrange":
        from .data.arrange import arrange

        arrange(a.data, a.out, a.kind)
    elif a.cmd == "demo-data":
        from .data import synthetic

        (synthetic.make_brats if a.kind == "brats" else synthetic.make_ct)(a.out)
    elif a.cmd == "auto":
        print(json.dumps(auto_config(a.data, a.out, force=a.force), indent=1))
    elif a.cmd == "predict":
        from .engine.inference import predict_to_file

        for r, v in predict_to_file(a.ckpt, a.images, a.out).items():
            print(f"{r}: {v:.1f} ml")
    elif a.cmd == "app":
        from .app import build_app

        build_app(a.ckpt).launch()
    elif a.cmd == "external":
        from .engine.evaluator import evaluate_external

        evaluate_external(
            a.data, load_config(a.config), a.ckpt, a.out, limit=a.limit, work=a.work, allow_seen=a.allow_seen
        )
    elif a.cmd == "finetune":
        from .engine.crossval import cross_validate

        cross_validate(a.data, load_config(a.config), a.ckpt, a.work, a.out, a.folds, a.allow_seen)
    elif a.cmd == "report":
        from .report import write_report

        write_report(dict(r.split("=", 1) for r in a.result), a.out, a.force)
    elif a.cmd == "compare":
        from .report import compare

        compare(a.before, a.after, a.out, load_config(a.config)["group_regex"] if a.config else None)
    elif a.cmd == "evaluate":
        from .engine.evaluator import evaluate

        evaluate(a.work, a.ckpt, a.out, limit=a.limit, allow_seen=a.allow_seen)
    else:
        from .data.preprocessing import prepare
        from .engine.trainer import train

        c = load_config(a.config)
        if a.cmd in ("prepare", "run"):
            prepare(a.data, a.work, c)
        if a.cmd in ("train", "run"):
            finished = train(a.work, c, a.out, a.max_hours, a.init, allow_seen=a.allow_seen)
        if a.cmd == "run" and not finished:
            print("The test set is scored once training has finished.")
        elif a.cmd == "run":
            from .engine.evaluator import evaluate

            evaluate(a.work, f"{a.out}/best.pt", f"{a.out}/test", allow_seen=a.allow_seen)


if __name__ == "__main__":
    main()
