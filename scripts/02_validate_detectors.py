"""Validate the pixel detectors on REAL frames against emulator ground truth, before trusting them on dreams.

Every number reported later for generated frames (ball returned? boxer still there?) comes from these
detectors, so this step answers: how often are they wrong when the truth is known?

    python scripts/02_validate_detectors.py --game Pong   --split test
    python scripts/02_validate_detectors.py --game Boxing --split test

Writes runs/detectors/<game>.json (and, for Boxing, the presence thresholds used by the D2 scripts).
Boxing uses a continuous measure, the boxer "strength" (see dx/boxing.py), instead of a yes/no detector.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dx import boxing, common, data, pong  # noqa: E402


def validate_pong(eps) -> dict:
    tp = fp = fn = tn = 0
    delays, timer_ok, timer_n = Counter(), 0, 0
    opp_r, own_r = [], []
    n_points = n_served = 0
    by_eps = {}
    for ep in eps:
        native = ep["nat"][:, 0]
        truth_full, truth_none = native >= 12, native == 0          # fully visible ball / no ball at all
        det = pong.ball_present(ep["obs"])
        tp += int((det & truth_full).sum()); fn += int((~det & truth_full).sum())
        fp += int((det & truth_none).sum()); tn += int((~det & truth_none).sum())
        pauses = pong.find_pauses(ep["rew"], det)
        pauses_gt = pong.find_pauses(ep["rew"], native > 0)
        n_points += int((ep["rew"] != 0).sum()) - 1                 # the last point ends the game: no serve follows
        n_served += len(pauses)
        for pa in pauses:
            delays[pa.delay] += 1
        d = by_eps.setdefault(float(ep["eps"]), dict(pauses=0, agree=0))
        gt = {q.p: q.r for q in pauses_gt}
        d["pauses"] += len(pauses)
        d["agree"] += sum(1 for q in pauses if gt.get(q.p) == q.r)
        lab = pong.frame_labels(ep["rew"], det)
        m = lab["in_pause"]
        timer = ep["ram"][:, pong.RAM_TIMER].astype(int)
        timer_n += int(m.sum())
        timer_ok += int((np.abs(np.ceil(timer[m] / 4) - (lab["tts"][m] - 1)) <= 1).sum())  # timer counts raw frames down to the serve
        y, cnt = pong.opp_paddle(ep["obs"])
        v = (cnt > 0) & (ep["ram"][:, pong.RAM_OPP_Y] > 0)
        if v.sum() > 10:
            opp_r.append(np.corrcoef(y[v], ep["ram"][v, pong.RAM_OPP_Y])[0, 1])
        y, cnt = pong.own_paddle(ep["obs"])
        v = cnt > 0
        if v.sum() > 10:
            own_r.append(np.corrcoef(y[v], ep["ram"][v, pong.RAM_OWN_Y])[0, 1])
    return dict(
        ball_recall=tp / max(1, tp + fn), ball_false_positive_rate=fp / max(1, fp + tn),
        frames_with_ball=tp + fn, frames_without_ball=fp + tn,
        points_followed_by_serve=n_points, pauses_found=n_served,
        serve_delay_hist={int(k): int(v) for k, v in sorted(delays.items())},
        serve_frame_agreement_with_emulator={f"{k:g}": v["agree"] / max(1, v["pauses"]) for k, v in sorted(by_eps.items())},
        ram_timer_consistent_frac=timer_ok / max(1, timer_n),
        opp_paddle_y_corr_with_ram=float(np.mean(opp_r)) if opp_r else None,
        own_paddle_y_corr_with_ram=float(np.mean(own_r)) if own_r else None,
    )


def validate_boxing(eps, horizon: int = 200) -> dict:
    stats = [boxing.boxer_stats(ep["obs"]) for ep in eps]                  # per episode: strength (T,2), centroid (T,2,2), canvas_ok (T,)
    strength = np.concatenate([s for s, _, _ in stats])
    canvas_ok = np.concatenate([o for _, _, o in stats])
    p1 = np.percentile(strength, 1, axis=0)
    thr = {n: float(max(2.0, round(0.3 * float(p), 2))) for n, p in zip(boxing.NAMES, p1)}
    native = np.concatenate([ep["nat"] for ep in eps])
    corr, nat_corr = {}, {}
    for i, (name, rx, ry) in enumerate((("white", boxing.RAM_OWN_X, boxing.RAM_OWN_Y), ("black", boxing.RAM_OPP_X, boxing.RAM_OPP_Y))):
        cx, cy, gx, gy = [], [], [], []
        for ep, (_, cent, _) in zip(eps, stats):
            c = cent[:, i]
            ok = ~np.isnan(c[:, 0])
            cy.append(c[ok, 0]); cx.append(c[ok, 1]); gx.append(ep["ram"][ok, rx]); gy.append(ep["ram"][ok, ry])
        corr[name] = dict(x=float(np.corrcoef(np.concatenate(cx), np.concatenate(gx))[0, 1]),
                          y=float(np.corrcoef(np.concatenate(cy), np.concatenate(gy))[0, 1]))
        # the 64x64 strength should track the exact pixel count of the native 210x160 frame
        nat_corr[name] = float(np.corrcoef(strength[:, i], native[:, i])[0, 1])
    # false-vanish rate: the same metric that will be applied to dreams, applied to real windows
    false_vanish, n_win = 0, 0
    for s_ep, _, _ in stats:
        for s in range(0, len(s_ep) - horizon, horizon):
            v = boxing.persistence_summary(s_ep[None, s : s + horizon], thr)
            false_vanish += int(v["any"][0] >= 0)
            n_win += 1
    # the contrast edit used by the context interventions (d2_15) must change the measured strength by exactly
    # the requested factor, and must not touch the other boxer
    sub = np.concatenate([ep["obs"][::25] for ep in eps])
    base = boxing.boxer_strength(sub)
    edit = {}
    for i, name in enumerate(boxing.NAMES):
        for a in (0.5, 0.0):
            st = boxing.boxer_strength(boxing.scale_contrast(sub, name, a))
            edit[f"{name}_x{a:g}"] = dict(edited_boxer_ratio=float(np.median(st[:, i] / base[:, i])),
                                          other_boxer_ratio=float(np.median(st[:, 1 - i] / base[:, 1 - i])))
    return dict(
        thresholds=thr,
        strength_percentiles={n: dict(min=float(strength[:, i].min()), p1=float(p1[i]), median=float(np.median(strength[:, i])), max=float(strength[:, i].max()))
                              for i, n in enumerate(boxing.NAMES)},
        native_count_median={n: float(np.median(native[:, i])) for i, n in enumerate(boxing.NAMES)},
        strength_corr_with_native_pixel_count=nat_corr,
        centroid_corr_with_ram=corr,
        real_windows=n_win, real_windows_flagged_vanished=false_vanish, horizon=horizon,
        real_frames_recognised_as_ring=float(canvas_ok.mean()),
        contrast_edit_check=edit,
        frames=int(len(strength)),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--split", default="test")
    args = common.parsed(ap.parse_args())
    eps = data.load_episodes(args.game, args.split)
    res = validate_pong(eps) if args.game == "Pong" else validate_boxing(eps)
    res.update(game=args.game, split=args.split, episodes=len(eps))
    out = common.RUNS / "detectors" / f"{args.game}.json"
    common.save_json(res, out)
    for k, v in res.items():
        print(f"{k}: {v}")
    print("->", out)


if __name__ == "__main__":
    main()
