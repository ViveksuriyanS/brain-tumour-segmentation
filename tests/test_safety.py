"""Each test here stops a mistake that could give wrong scores or lose work without anyone noticing."""

import json
import os
import shutil
import tarfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch

from tumorseg import cli
from tumorseg.config import auto_config, load_config
from tumorseg.data import files, synthetic
from tumorseg.data.cases import check_unseen, find_cases, patient_of
from tumorseg.data.dataset import Patches
from tumorseg.data.download import download_brats
from tumorseg.data.io import check_label, load_image
from tumorseg.data.preprocessing import prepare
from tumorseg.engine import crossval, evaluator, inference, trainer
from tumorseg.engine.evaluator import evaluate, evaluate_external, summarise
from tumorseg.engine.inference import predict_to_file
from tumorseg.engine.trainer import train
from tumorseg.metrics import bootstrap_ci
from tumorseg.report import compare, write_report

ROOT = Path(__file__).resolve().parents[1]


def splits_of(work):
    return json.loads((Path(work) / "splits.json").read_text())


@pytest.fixture
def trained(brats, cfg, tmp_path):
    prepare(brats, tmp_path / "w", cfg)
    assert train(tmp_path / "w", cfg, tmp_path / "o") is True
    return tmp_path


@pytest.mark.parametrize("kind", ["mri", "ct"])
def test_small_scans_are_padded_the_same_way_in_training_and_testing(tmp_path, cfg, monkeypatch, kind):
    """Scans smaller than a patch once got a different border in testing, which cost accuracy."""
    if kind == "mri":
        synthetic.make_brats(tmp_path / "d", n=8, size=24)
        c = cfg
    else:
        synthetic.make_ct(tmp_path / "d", n=6)
        auto_config(tmp_path / "d", tmp_path / "c.yaml")
        c = load_config(tmp_path / "c.yaml")
        c.update(base_width=4, workers=0, patch=[96, 96, 32])
    c.update(iterations=1, val_every=1)
    prepare(tmp_path / "d", tmp_path / "w", c)
    first = splits_of(tmp_path / "w")["train"][0]
    trained_on = Patches(tmp_path / "w/cache", [first], c, 1)[0][0]
    borders = {"train": float(trained_on[0, 0, 0, 0])}
    real, stage = inference.F.pad, "validate"

    def spy(x, pad, value=0.0, **k):
        if any(pad):
            borders[stage] = float(value)
        return real(x, pad, value=value, **k)

    monkeypatch.setattr(inference.F, "pad", spy)
    train(tmp_path / "w", c, tmp_path / "o")
    stage = "test"
    case = next(x for x in find_cases(tmp_path / "d", c) if x["id"] == first)
    inference.predict_case(*inference.load_model(tmp_path / "o/best.pt"), case["images"])
    assert set(borders) == {"train", "validate", "test"}
    assert max(borders.values()) - min(borders.values()) < 0.05, borders


def test_same_seed_gives_the_same_patches_and_a_resume_continues_them(trained, cfg):
    def draw(n, start=0):
        ids = json.loads((trained / "w/splits.json").read_text())["train"]
        data = Patches(trained / "w/cache", ids, cfg, n, start)
        return [data[i][0] for i in range(n)]

    a, b, resumed = draw(4), draw(4), draw(2, start=2)
    assert all(torch.equal(p, q) for p, q in zip(a, b))
    assert torch.equal(resumed[0], a[2]) and not torch.equal(a[0], a[2])


def _other_split(work):
    s = json.loads((work / "splits.json").read_text())
    s["test"], s["train"] = s["train"][:1], s["train"][1:] + s["test"]
    (work / "splits.json").write_text(json.dumps(s))


def test_resuming_on_another_split_is_refused(trained, cfg):
    _other_split(trained / "w")
    with pytest.raises(ValueError, match="different split"):
        train(trained / "w", cfg, trained / "o")


def test_scoring_scans_the_model_trained_on_is_refused(trained, brats, cfg):
    _other_split(trained / "w")
    with pytest.raises(ValueError, match="patients used to train"):
        evaluate(trained / "w", trained / "o/best.pt", trained / "t")
    with pytest.raises(ValueError, match="patients used to train"):
        evaluate_external(brats, cfg, trained / "o/best.pt", trained / "t")


def test_regions_in_another_order_are_refused(trained, cfg):
    cfg["regions"] = dict(reversed(cfg["regions"].items()))
    with pytest.raises(ValueError, match="different config"):
        train(trained / "w", cfg, trained / "o")


def test_cache_made_with_other_settings_is_refused(trained, brats, cfg):
    cfg["regions"] = {**cfg["regions"], "ET": [1]}
    with pytest.raises(ValueError, match="different settings"):
        prepare(brats, trained / "w", cfg)


def test_changing_the_number_of_folds_is_refused(trained, tmp_path, monkeypatch):
    synthetic.make_brats(tmp_path / "raw/g", n=9, size=40, new_names=True)
    c = load_config(ROOT / "configs/brats_africa_finetune.yaml")
    c.update(patch=[32, 32, 32], base_width=4, workers=0, iterations=1, val_every=1)
    args = (tmp_path / "raw", c, trained / "o/best.pt", tmp_path / "cw", tmp_path / "co")
    # A computer that does not allow links, as on many Windows machines.
    monkeypatch.setattr(Path, "symlink_to", lambda *a, **k: (_ for _ in ()).throw(OSError("no links")))
    crossval.cross_validate(*args, folds=2)
    crossval.cross_validate(*args, folds=2)  # finished folds are kept
    with pytest.raises(ValueError, match="other patients, settings or weights"):
        crossval.cross_validate(*args, folds=3)
    for bad in (1, 10):
        with pytest.raises(ValueError, match="--folds must be"):
            crossval.cross_validate(*args, folds=bad)
    c["lr"] = 0.5
    with pytest.raises(ValueError, match="other patients, settings or weights"):
        crossval.cross_validate(*args, folds=2)


def test_ct_folds_keep_the_scaling_of_the_starting_model(tmp_path):
    synthetic.make_ct(tmp_path / "ct", n=6)
    auto_config(tmp_path / "ct", tmp_path / "c.yaml")
    c = load_config(tmp_path / "c.yaml")
    c.update(base_width=4, iterations=1, val_every=1, workers=0)
    prepare(tmp_path / "ct", tmp_path / "w", c)
    train(tmp_path / "w", c, tmp_path / "o")
    state = torch.load(tmp_path / "o/best.pt", weights_only=True)
    state["seen"] = []  # pretend the starting model came from another dataset
    torch.save(state, tmp_path / "start.pt")
    crossval.cross_validate(
        tmp_path / "ct", c, tmp_path / "start.pt", tmp_path / "cw", tmp_path / "co", folds=2
    )
    for k in range(2):
        assert torch.load(tmp_path / f"co/fold{k}/best.pt", weights_only=True)["stats"] == state["stats"]


def test_labels_of_test_scans_are_checked_before_scoring(brats, cfg, tmp_path, monkeypatch):
    data = tmp_path / "data"
    shutil.copytree(brats, data)
    splits = prepare(data, tmp_path / "w", cfg)
    train(tmp_path / "w", cfg, tmp_path / "o")
    seg = data / splits["test"][0] / f"{splits['test'][0]}_seg.nii.gz"
    img = nib.load(seg)
    lab = np.asarray(img.dataobj).copy()
    lab[0, 0, 0] = 3
    nib.save(nib.Nifti1Image(lab, img.affine), seg)
    monkeypatch.setattr(evaluator, "predict_case", lambda *a, **k: pytest.fail("scoring had already begun"))
    with pytest.raises(ValueError, match="not in the config"):
        evaluate(tmp_path / "w", tmp_path / "o/best.pt", tmp_path / "t")
    lab[0, 0, 0] = 0
    nib.save(nib.Nifti1Image(lab, np.eye(4)), seg)  # would be mirrored
    with pytest.raises(ValueError, match="not aligned"):
        evaluate(tmp_path / "w", tmp_path / "o/best.pt", tmp_path / "t")


def test_interval_counts_patients_not_scans():
    v = np.random.default_rng(0).random(20)
    one, three = bootstrap_ci(v), bootstrap_ci(np.repeat(v, 3), np.repeat(np.arange(20), 3))
    assert np.allclose(one, three)
    lo, hi = bootstrap_ci(np.repeat(v, 3))
    assert hi - lo < 0.75 * (three[1] - three[0])  # treating scans as separate people looks too certain


def _scores(dice, volume, scans=2):
    names = [f"MU-{p:04d}-{s}" for p in range(len(dice) // scans) for s in range(scans)]
    return pd.DataFrame(dict(case=names, region="ET", dice=dice, volume_true_ml=volume, hd95_mm=1.0))


def test_summary_separates_scans_that_lack_a_region():
    s = summarise(_scores([0.8, 0.6, 0.0, 1.0], [5, 5, 0, 0]), r"(MU-\d+)-").loc["ET"]
    assert (s["cases"], s["patients"], s["cases_with_region"]) == (4, 2, 2)
    assert s["dice"] == pytest.approx(0.6) and s["dice_if_present"] == pytest.approx(0.7)
    # Patient averages are 0.7 and 0.5. Scans treated separately would reach much further.
    assert (s["dice_ci_low"], s["dice_ci_high"]) == (pytest.approx(0.5), pytest.approx(0.7))


def test_compare_pairs_the_same_scans(tmp_path):
    _scores([0.4, 0.6, 0.5, 0.7], 5).to_csv(tmp_path / "a.csv", index=False)
    _scores([0.6, 0.8, 0.4, 0.9], 5).iloc[::-1].to_csv(tmp_path / "b.csv", index=False)
    t = compare(tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv", r"(MU-\d+)-").loc["ET"]
    assert t["change"] == pytest.approx(0.125) and (t["better"], t["worse"]) == (3, 1)
    assert (t["change_ci_low"], t["change_ci_high"]) == (pytest.approx(0.05), pytest.approx(0.2))
    assert (t["below_half_before"], t["below_half_after"]) == (1, 1) and (tmp_path / "c.csv").exists()


def test_report_never_replaces_a_page_unasked(tmp_path):
    summarise(_scores([0.8, 0.6], 5)).to_csv(tmp_path / "s.csv")
    page = tmp_path / "results.md"
    page.write_text("written by hand")
    with pytest.raises(FileExistsError):
        write_report({"A": tmp_path / "s.csv"}, page)
    assert page.read_text() == "written by hand"
    write_report({"A": tmp_path / "s.csv"}, page, force=True)
    assert "## A (2 test scans)" in page.read_text(encoding="utf-8")


def test_prediction_cannot_replace_an_input_scan(trained, brats, cfg):
    scans = find_cases(brats, cfg)[0]["images"]
    with pytest.raises(ValueError, match="overwrite"):
        predict_to_file(trained / "o/best.pt", scans, scans[-1])


def test_smaller_download_into_a_used_folder_is_refused(brats, tmp_path):
    download_brats(tmp_path / "d", limit=5, source=brats)
    download_brats(tmp_path / "d", limit=5, source=brats)
    with pytest.raises(ValueError, match="already holds"):
        download_brats(tmp_path / "d", limit=3, source=brats)


def test_links_are_repaired_and_half_copies_are_redone(tmp_path, monkeypatch):
    a, b, t = tmp_path / "a", tmp_path / "b", tmp_path / "t"
    a.write_text("first")
    b.write_text("second")
    files.link_or_copy(a, t)
    a.unlink()
    files.link_or_copy(b, t)
    assert t.read_text() == "second"
    t.unlink()
    t.write_text("sec")  # an interrupted copy
    monkeypatch.setattr(Path, "symlink_to", lambda *a, **k: (_ for _ in ()).throw(OSError("no links")))
    files.link_or_copy(b, t)
    assert t.read_text() == "second" and not t.is_symlink()


def test_both_nifti_versions_load(tmp_path):
    data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / "one.nii")
    nib.save(nib.Nifti2Image(data, np.eye(4)), tmp_path / "two.nii")
    img, _, _ = load_image([tmp_path / "one.nii", tmp_path / "two.nii"])
    assert np.array_equal(img[0], data) and np.array_equal(img[1], data)


def test_unclear_inputs_are_explained(brats, tmp_path, cfg):
    with pytest.raises(ValueError, match="group_regex"):
        patient_of("scan7", r"(p\d+)_")
    shutil.copytree(brats, tmp_path / "d/one")
    shutil.copytree(brats, tmp_path / "d/two")
    with pytest.raises(ValueError, match="found twice"):
        find_cases(tmp_path / "d", cfg)
    text = (ROOT / "configs/demo.yaml").read_text().replace("lr: 0.002", "lr: 1e-4")
    (tmp_path / "c.yaml").write_text(text)
    assert load_config(tmp_path / "c.yaml")["lr"] == pytest.approx(1e-4)


def _tumorseg(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["tumorseg", *map(str, args)])
    cli.main()


def test_commands_from_the_readme(brats, cfg, tmp_path, monkeypatch, capsys):
    text = (ROOT / "configs/demo.yaml").read_text()
    for a, b in (("[48, 48, 48]", "[32, 32, 32]"), ("base_width: 8", "base_width: 4")):
        assert a in text
        text = text.replace(a, b)
    text = text.replace("iterations: 900", "iterations: 2").replace("val_every: 150", "val_every: 1")
    conf, w, o = tmp_path / "c.yaml", tmp_path / "w", tmp_path / "o"
    conf.write_text(text + "\nworkers: 0\n")
    run = ("run", "--config", conf, "--data", brats, "--work", w, "--out", o)
    _tumorseg(monkeypatch, *run, "--max-hours", "1e-9")
    assert not (o / "test").exists() and "once training has finished" in capsys.readouterr().out
    _tumorseg(monkeypatch, *run)
    assert (o / "test/summary.csv").exists()
    synthetic.make_brats(tmp_path / "new", n=2, size=40, new_names=True)
    ext = ("external", "--config", ROOT / "configs/brats2023.yaml", "--data", tmp_path / "new")
    _tumorseg(monkeypatch, *ext, "--ckpt", o / "best.pt", "--out", tmp_path / "ext")
    scores = tmp_path / "ext/per_case.csv"
    _tumorseg(monkeypatch, "compare", "--before", scores, "--after", scores)
    _tumorseg(
        monkeypatch, "report", "--out", tmp_path / "r.md", "--result", f"X={tmp_path / 'ext/summary.csv'}"
    )
    scans = find_cases(brats, cfg)[0]["images"]
    _tumorseg(
        monkeypatch, "predict", "--ckpt", o / "best.pt", "--out", tmp_path / "m.nii.gz", "--images", *scans
    )
    assert nib.load(tmp_path / "m.nii.gz").shape == nib.load(scans[0]).shape
    assert (tmp_path / "r.md").exists()


def test_web_app_keeps_scans_in_a_folder_that_is_removed(trained, brats, cfg, monkeypatch):
    pytest.importorskip("gradio")
    monkeypatch.setenv("GRADIO_TEMP_DIR", "elsewhere")
    from tumorseg.app import build_app

    app = build_app(trained / "o/best.pt")
    folder = app.scan_folder.name
    fn = next(f.fn for f in app.fns.values() if f.api_name == "predict")
    _, _, picture, table, mask = fn(*find_cases(brats, cfg)[0]["images"])
    assert Path(mask).is_relative_to(folder) and picture.ndim == 3 and len(table) == 3
    caches = {b.GRADIO_CACHE for b in app.blocks.values() if hasattr(b, "GRADIO_CACHE")}
    assert {Path(c).resolve() for c in caches} == {Path(folder).resolve()}  # where Gradio puts uploads
    app.scan_folder.cleanup()
    assert not os.path.exists(folder)


def test_a_resumed_run_does_not_repeat_itself(trained, cfg, monkeypatch):
    seeds, starts = [], []
    monkeypatch.setattr(trainer.torch, "manual_seed", lambda s: seeds.append(s))
    real = trainer.Patches
    monkeypatch.setattr(trainer, "Patches", lambda *a: starts.append(a[4]) or real(*a))
    train(trained / "w", {**cfg, "iterations": 6}, trained / "o")
    assert starts == [4 * cfg["batch"]] and seeds[-1] == cfg["seed"] + 4


def test_an_interrupted_save_keeps_the_old_model(tmp_path, monkeypatch):
    trainer._save(dict(a=1), tmp_path / "best.pt")

    def dies(state, path):
        Path(path).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(trainer.torch, "save", dies)
    with pytest.raises(KeyboardInterrupt):
        trainer._save(dict(a=2), tmp_path / "best.pt")
    assert torch.load(tmp_path / "best.pt", weights_only=True) == dict(a=1)


def test_a_model_remembers_every_scan_that_shaped_it(trained, brats, cfg):
    first = splits_of(trained / "w")
    assert set(inference.seen_ids(trained / "o/best.pt")) == {*first["train"], *first["val"]}
    later = dict(train=first["test"], val=first["val"], test=[])
    (trained / "w2").mkdir()
    (trained / "w2/splits.json").write_text(json.dumps(later))
    everything = {"train": first["train"] + first["test"], "val": first["val"], "test": []}
    (trained / "w/splits.json").write_text(json.dumps(everything))
    prepare(brats, trained / "w", cfg)  # adds the test scan to the cache
    train(trained / "w2", cfg, trained / "o2", init=trained / "o/best.pt", cache=trained / "w/cache")
    assert set(inference.seen_ids(trained / "o2/best.pt")) == {c["id"] for c in find_cases(brats, cfg)}


def test_another_scan_of_a_training_patient_is_refused():
    cases, rule = [dict(id="BraTS-SSA-00001-001")], r"(BraTS-\w+-\d+)-\d+"
    check_unseen(cases, ["BraTS-SSA-00002-000", "BraTS2021_00001"], rule)
    with pytest.raises(ValueError, match="patients used to train"):
        check_unseen(cases, ["BraTS-SSA-00001-000"], rule)


def test_scores_are_saved_as_they_come(trained, brats, cfg, monkeypatch):
    real, calls = evaluator.predict_case, []

    def second_fails(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("power cut")
        return real(*a, **k)

    monkeypatch.setattr(evaluator, "predict_case", second_fails)
    with pytest.raises(RuntimeError):
        evaluate_external(brats, cfg, trained / "o/best.pt", trained / "t", allow_seen=True)
    assert pd.read_csv(trained / "t/per_case.csv")["case"].nunique() == 1


def test_label_stored_in_another_orientation_is_accepted(brats, cfg, tmp_path):
    case = find_cases(brats, cfg)[0]
    turned = nib.as_closest_canonical(nib.load(case["label"]))
    nib.save(turned, tmp_path / "seg.nii.gz")
    assert np.array_equal(
        check_label({**case, "label": tmp_path / "seg.nii.gz"}, cfg), check_label(case, cfg)
    )
    nib.save(nib.Nifti1Image(np.asarray(turned.dataobj)[..., None], turned.affine), tmp_path / "four.nii.gz")
    with pytest.raises(ValueError, match="label shape"):
        check_label({**case, "label": tmp_path / "four.nii.gz"}, cfg)


def test_old_cache_and_old_model_are_not_trusted_blindly(trained, brats, cfg, capsys):
    (trained / "w/cache/recipe.json").unlink()
    with pytest.raises(ValueError, match="different settings"):
        prepare(brats, trained / "w", cfg)
    state = torch.load(trained / "o/best.pt", weights_only=True)
    del state["seen"], state["seen_complete"]
    torch.save(state, trained / "old.pt")
    assert inference.seen_ids(trained / "old.pt") == [] and "Warning" in capsys.readouterr().out


def test_zipped_and_unzipped_copies_count_once(brats, tmp_path, cfg):
    shutil.copytree(brats, tmp_path / "src")
    for f in (tmp_path / "src").glob("*0/*.nii.gz"):
        nib.save(nib.load(f), f.with_suffix(""))
    download_brats(tmp_path / "d", source=tmp_path / "src")
    assert len(find_cases(tmp_path / "d", cfg)) == 8


def test_unknown_training_scans_stay_unknown_after_finetuning(trained, brats, cfg, capsys):
    """A model from before scans were recorded must not look clean once it has been fine-tuned."""
    state = torch.load(trained / "o/best.pt", weights_only=True)
    del state["seen"], state["seen_complete"]
    torch.save(state, trained / "old.pt")
    train(trained / "w", cfg, trained / "o2", init=trained / "old.pt")
    train(trained / "w", {**cfg, "iterations": 5}, trained / "o2")  # resumed
    capsys.readouterr()
    inference.seen_ids(trained / "o2/best.pt")
    inference.seen_ids(trained / "o2/last.pt")
    assert capsys.readouterr().out.count("Warning") == 2


def test_leak_from_the_starting_model_is_found_before_training(trained, cfg):
    _other_split(trained / "w")
    with pytest.raises(ValueError, match="patients used to train"):
        train(trained / "w", cfg, trained / "o2", init=trained / "o/best.pt")
    assert not (trained / "o2/last.pt").exists()
    train(trained / "w", cfg, trained / "o2", init=trained / "o/best.pt", allow_seen=True)


def test_the_rule_for_patients_of_the_model_is_used_too(trained, brats, cfg):
    state = torch.load(trained / "o/best.pt", weights_only=True)
    state["cfg"]["group_regex"], state["seen"] = r"(BraTS2021_\d{4})\d", ["BraTS2021_00009"]
    torch.save(state, trained / "m.pt")
    with pytest.raises(ValueError, match="patients used to train"):
        evaluate_external(brats, cfg, trained / "m.pt", trained / "t")


def test_changing_how_patients_are_divided_is_refused(trained, brats, cfg):
    for change in (dict(seed=99), dict(group_regex=r"(BraTS2021)_\d+")):
        with pytest.raises(ValueError, match="patients were divided"):
            prepare(brats, trained / "w", {**cfg, **change})


def test_training_settings_cannot_change_on_the_way(trained, cfg):
    with pytest.raises(ValueError, match="another value of"):
        train(trained / "w", {**cfg, "lr": 0.5, "iterations": 9}, trained / "o")
    with pytest.raises(ValueError, match="another 'spacing'"):
        train(trained / "w", {**cfg, "spacing": [2, 2, 2]}, trained / "o2", init=trained / "o/best.pt")


def test_scores_of_another_model_or_dataset_are_kept(trained, brats, cfg):
    evaluate(trained / "w", trained / "o/best.pt", trained / "t")
    evaluate(trained / "w", trained / "o/best.pt", trained / "t")  # the same again is fine
    before = (trained / "t/per_case.csv").read_bytes()
    with pytest.raises(ValueError, match="another model or other scans"):
        evaluate_external(brats, cfg, trained / "o/best.pt", trained / "t", allow_seen=True)
    assert (trained / "t/per_case.csv").read_bytes() == before
    with pytest.raises(ValueError, match="no scans"):
        evaluate(trained / "w", trained / "o/best.pt", trained / "t2", limit=0)


def test_number_names_survive_cross_testing(trained, tmp_path):
    synthetic.make_brats(tmp_path / "x/g", n=4, size=40)
    for f in sorted((tmp_path / "x").rglob("*.nii.gz")):
        f.rename(f.with_name(f.name.replace("BraTS2021_", "")))
    c = load_config(ROOT / "configs/brats2021.yaml")
    c.update(patch=[32, 32, 32], base_width=4, workers=0, iterations=1, val_every=1)
    c["group_regex"] = None
    results = crossval.cross_validate(
        tmp_path / "x", c, trained / "o/best.pt", tmp_path / "cw", tmp_path / "co", folds=2
    )
    assert results["g"]["cases"].tolist() == [4, 4, 4]
    assert "00000" in (tmp_path / "co/per_case.csv").read_text()


def test_an_interrupted_cache_is_repaired(trained, brats, cfg, monkeypatch):
    cid = splits_of(trained / "w")["train"][0]
    good = trained / f"w/cache/{cid}.npz"
    good.unlink()
    monkeypatch.setattr(
        np, "savez", lambda f, **k: f.write(b"half") and (_ for _ in ()).throw(KeyboardInterrupt)
    )
    with pytest.raises(KeyboardInterrupt):
        prepare(brats, trained / "w", cfg)
    assert not good.exists()  # so the next run makes it again


def test_archives_and_unpacked_cases_are_combined(brats, tmp_path, cfg, capsys):
    (tmp_path / "src").mkdir()
    folders = sorted(p for p in Path(brats).iterdir() if p.is_dir())
    with tarfile.open(tmp_path / "src/a.tar", "w") as tar:
        for p in folders[:-1]:
            tar.add(p, p.name)
    shutil.copytree(folders[-1], tmp_path / "src" / folders[-1].name)
    download_brats(tmp_path / "d", source=tmp_path / "src", limit=20)
    assert len(find_cases(tmp_path / "d", cfg)) == len(folders)
    assert f"only {len(folders)} cases" in capsys.readouterr().out


def test_auto_never_replaces_an_edited_config(tmp_path):
    synthetic.make_ct(tmp_path / "ct", n=2)
    (tmp_path / "c.yaml").write_text("mine")
    with pytest.raises(FileExistsError, match="--force"):
        auto_config(tmp_path / "ct", tmp_path / "c.yaml")
    assert (tmp_path / "c.yaml").read_text() == "mine"
