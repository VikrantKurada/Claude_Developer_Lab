"""
Lesson 11.5: Is it drifting? - control bands, drift rules and the first day on a new model

WHAT YOU WILL LEARN
-------------------
* How to turn an hourly metric into a baseline with one, two and three sigma
  bands, and how often plain noise crosses each band.
* Why a slow drift slips under a three-sigma alarm, what run rules and averaged
  points cost in false alarms, and why the baseline must not follow the drift.
* How to tell drift from a change in the mix of traffic: compare within
  segments and split a change into "mix" and "behaviour".
* What to compare in the first hour and the first day after the model
  changes: stop reasons, refusals, output length, format-valid rate,
  tool-call rate and a judge score on a fixed sample, each with its noise.
* How to find unusual usage by key, tenant and hour, tie each detection tier
  to one action, and keep the detector plain code that a model only summarises.

WHY IT MATTERS
--------------
A Claude feature rarely breaks with an error. Its replies get a little
longer, are cut off or declined a little more often, and every single hour
still looks normal. A fixed threshold either sleeps through that or wakes
someone for noise every night. Bands that come from the data, rules that
look at patterns, and a comparison that holds the traffic mix still turn
"it feels different since Tuesday" into a number with a known false alarm
rate and an action attached to it.

HOW TO RUN
----------
    python run.py 11.5                    steps 1-8 are simulators; step 9 asks your local model for a note
    python run.py 11.5 --offline          everything scripted, the same output every run
    python run.py 11.5 --provider claude  step 9 makes one small Claude call

WORDS USED
----------
baseline          what "normal" looked like: the mean and spread of a known-good period.
sigma             the standard deviation: the typical distance of one hour from the mean.
control band      the range mean +/- k sigma. A point outside it is unusual to degree k.
z-score           how many sigmas a value lies from the baseline mean.
run rule          an alarm on a PATTERN of points (eight in a row above the mean), not on one.
drift             a lasting move of the true level, often too small to see in one hour.
frozen reference  a baseline that stays fixed until somebody decides to replace it.
traffic mix       the share of each kind of request (each segment) in the traffic.
proxy signal      a cheap number that moves when quality moves: stop reasons, length, format.
MAD               median absolute deviation: a measure of spread that one wild value cannot inflate.
"""

import hashlib
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import chat, pricing, run_lesson, show  # noqa: E402

# SOURCES (read on 2026-12-13; product facts change, so read them again)
#   https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
#   https://platform.claude.com/docs/en/about-claude/model-deprecations
#   https://platform.claude.com/docs/en/models/sonnet-5-5/migration-guide
#   https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
#   https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
#   https://platform.claude.com/docs/en/api/errors   (the request-id header)
#   https://platform.claude.com/docs/en/manage-claude/usage-cost-analytics-api
#   https://code.claude.com/docs/en/model-config   (aliases update over time; pinning)
#   https://code.claude.com/docs/en/monitoring-usage   (metrics and events with a model attribute)
# The statistics (sigma bands, Western Electric run rules, two-proportion z-test, Bonferroni
# correction, median absolute deviation) are general engineering knowledge. Every number
# printed comes from a seeded simulator or a made-up data file, not from measuring Claude.

DATA = Path(__file__).resolve().parent / "data"
SCENARIO = json.loads((DATA / "05_desk_scenario.json").read_text(encoding="utf-8"))
RECORDED = json.loads((DATA / "05_recorded_notes.json").read_text(encoding="utf-8"))

WEEK = 168                           # hours
NORMAL = statistics.NormalDist()     # the bell curve, for "how often does noise do this?"
TRIALS = 400                         # simulated fortnights behind steps 3 and 4
DASHBOARD_POINTS = 8 * 24            # 8 hourly metrics on one dashboard = 192 points a day
LOG_SD = math.sqrt(math.log(1 + 0.45 ** 2))    # spread of one reply's length (simulated)


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def mean_sd(values):
    """Mean and sample standard deviation."""
    mean = math.fsum(values) / len(values)
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))


def beyond(k):
    """The chance that bell-curve noise lands more than k sigma from the mean, either side."""
    return 2 * (1 - NORMAL.cdf(k))


def clock(hour):
    return f"day {hour // 24 + 1}, {hour % 24:02d}:00"


# ---- The hourly metric, its bands and the run rules (steps 1 to 4, and 8) ----

def shift_at(hour, events):
    """How far (in sigmas) the simulator has moved the TRUE level in this hour."""
    shift = 0.0
    for event in events:
        if event["kind"] == "step" and event["start"] <= hour < event["end"]:
            shift += event["sigmas"]
        if event["kind"] == "ramp" and hour >= event["start"]:
            shift += event["sigmas"] * min(1.0, (hour - event["start"]) / event["ramp_hours"])
    return shift


def simulate_series(spec, rng):
    """One value per hour: the true level plus bell-curve noise. The simulator has no
    day and night cycle. Yours has one: see the comment in step 2."""
    return [rng.gauss(spec["mean"] + spec["sigma"] * shift_at(hour, spec["events"]), spec["sigma"])
            for hour in range(spec["hours"])]


def rolling_baseline(series, window):
    """(mean, sd) of the `window` hours BEFORE each hour. None until a full window exists.
    Two running sums make this one cheap pass, however long the history is."""
    out, total, squares = [], 0.0, 0.0
    for i, x in enumerate(series):
        if i >= window:
            mean = total / window
            variance = (squares - window * mean * mean) / (window - 1)
            out.append((mean, math.sqrt(max(variance, 1e-12))))
            total, squares = total - series[i - window], squares - series[i - window] ** 2
        else:
            out.append(None)
        total, squares = total + x, squares + x * x
    return out


def z_scores(series, baselines):
    return [None if b is None else (x - b[0]) / b[1] for x, b in zip(series, baselines)]


# The four Western Electric run rules, read on z-scores. R1 is the plain three-sigma
# alarm. R2 to R4 fire on patterns that noise rarely makes, although no single point in
# them is alarming. (R4: the Western Electric handbook asks for eight in a row, the
# later Nelson rules for nine. It is a dial, like every number here.)
RULES = {
    "R1": "1 point beyond 3 sigma",
    "R2": "2 of the last 3 points beyond 2 sigma, same side",
    "R3": "4 of the last 5 points beyond 1 sigma, same side",
    "R4": "8 points in a row on the same side of the centre",
}
SLOW = 6      # hours averaged into one "slow" point
RULE_SETS = [("hourly points, three sigma only", 1, {"R1"}), ("hourly points, all four rules", 1, set(RULES)),
             ("6-hour means, three sigma only", SLOW, {"R1"}), ("6-hour means, all four rules", SLOW, set(RULES)),
             ("daily means, three sigma only", 24, {"R1"})]


def rules_at(z, i):
    """The rules that fire at point i. The newest point must itself be part of the pattern."""
    side = 1 if z[i] > 0 else -1

    def same_side(points, limit):
        recent = z[max(0, i - points + 1): i + 1]
        return sum(1 for value in recent if value * side > limit) if len(recent) == points else 0
    fired = ["R1"] if abs(z[i]) > 3 else []
    if abs(z[i]) > 2 and same_side(3, 2) >= 2:
        fired.append("R2")
    if abs(z[i]) > 1 and same_side(5, 1) >= 4:
        fired.append("R3")
    if same_side(8, 0) == 8:
        fired.append("R4")
    return fired


def block_points(z, block):
    """One point per `block` hours: the mean z-score, rescaled so that its own sigma is
    1 again. A mean of n points has sigma / sqrt(n), so the same small shift stands
    sqrt(n) times taller in a block mean: 0.8 sigma per hour is 2 sigma per 6 hours."""
    return [math.fsum(z[i:i + block]) / math.sqrt(block) for i in range(0, len(z) - block + 1, block)]


def first_alarms(z):
    """For every rule set: hours until its first alarm on this stretch of hourly
    z-scores (a block is known when it ends), or None when it stays silent."""
    points = {block: block_points(z, block) for _, block, _ in RULE_SETS}
    return {label: next((block * (i + 1) for i in range(len(points[block]))
                         if rules.intersection(rules_at(points[block], i))), None)
            for label, block, rules in RULE_SETS}


def drift_trials(drift, rng):
    """Many simulated fortnights, in sigma units: a reference week, a quiet week (does a
    rule set fire on nothing?) and a week with the drift (how soon is it caught?). Also the
    mean z of the drift week's LAST day, against a frozen and a rolling baseline (step 4)."""
    quiet = {label: 0 for label, _, _ in RULE_SETS}
    delays = {label: [] for label, _, _ in RULE_SETS}
    last_day = {"frozen": [], "rolling": []}
    ramp = [shift_at(hour, [dict(drift, start=0)]) for hour in range(WEEK)]
    for _ in range(TRIALS):
        reference = [rng.gauss(0, 1) for _ in range(WEEK)]
        mean, sd = mean_sd(reference)
        calm = [(rng.gauss(0, 1) - mean) / sd for _ in range(WEEK)]
        moved = [rng.gauss(shift, 1) for shift in ramp]
        z = [(x - mean) / sd for x in moved]
        for label, first in first_alarms(calm).items():
            quiet[label] += first is not None
        for label, first in first_alarms(z).items():
            delays[label].append(first)
        rolled = z_scores(reference + moved, rolling_baseline(reference + moved, WEEK))
        last_day["frozen"].append(math.fsum(z[-24:]) / 24)
        last_day["rolling"].append(math.fsum(rolled[-24:]) / 24)
    return quiet, delays, last_day


# THE POLICY IS A TABLE AND A FUNCTION (step 8). Each tier names its evidence and its one
# action. Sudden things are judged on hours, slow things on 6-hour means, a page needs more.
TIERS = {
    1: ("1 hour beyond 2 sigma", "log line and dashboard mark; nobody is told"),
    2: ("hour beyond 3 sigma, or rule on 6 h means", "ticket with segment table; read next working day"),
    3: ("beyond 3 sigma 2 hours running", "page; halt rollouts; restore the last good setting"),
}
OPEN_HOURS = 24      # a ticket or a page stays open this long; later firings attach to it


def tier_at(z, slow, i):
    """(tier, evidence, z of the point that fired) for hour i."""
    if abs(z[i]) > 3 and i > 0 and abs(z[i - 1]) > 3 and z[i] * z[i - 1] > 0:
        return 3, "3 sigma twice", z[i]
    if abs(z[i]) > 3:
        return 2, "R1, hourly", z[i]
    if i % SLOW == SLOW - 1 and rules_at(slow, i // SLOW):
        return 2, "+".join(rules_at(slow, i // SLOW)) + ", 6 h means", slow[i // SLOW]
    return (1 if abs(z[i]) > 2 else 0), "", z[i]


def replay(z, start, events):
    """Run the policy over history. Returns what WOULD have happened, hour by hour.
    `truth` is what the simulator really did then; production has no such column."""
    slow = block_points(z, SLOW)
    out, ticket_until, page_until = [], -1, -1
    for i in range(start, len(z)):
        tier, evidence, value = tier_at(z, slow, i)
        if tier == 3 and i > page_until:
            page_until = ticket_until = i + OPEN_HOURS
        elif tier >= 2 and i > ticket_until:
            tier, ticket_until = 2, i + OPEN_HOURS
        elif tier != 1:
            continue
        truth = "noise" if shift_at(i, events) == 0 else next(
            e["name"] for e in reversed(events) if i >= e["start"])
        out.append({"hour": i, "tier": tier, "evidence": evidence, "z": f"{value:+.2f}", "truth": truth})
    return out


# ---- Simulated turns of the desk assistant (steps 5 and 6) ----

def simulate_turns(count, mix, traffic, rng, model, longer=1.0, stops=None, segment_longer=None):
    """`count` log rows, one per customer turn, shaped like the record of lesson 11.1: model,
    segment, stop_reason, output tokens, format check passed or not, tool called or not."""
    stops = stops or traffic["stops"]
    names, weights = list(mix), list(mix.values())
    rows = []
    for _ in range(count):
        segment = rng.choices(names, weights)[0]
        spec = traffic["segments"][segment]
        mean = spec["output_tokens"] * longer * (segment_longer or {}).get(segment, 1.0)
        draw = rng.random()
        stop = ("refusal" if draw < stops["refusal"] else
                "max_tokens" if draw < stops["refusal"] + stops["max_tokens"] else "end_turn")
        rows.append({
            "model": model, "segment": segment, "stop_reason": stop,
            "output_tokens": rng.lognormvariate(math.log(mean) - LOG_SD ** 2 / 2, LOG_SD),
            # A cut-off or declined reply cannot pass the format check.
            "format_valid": stop == "end_turn" and rng.random() < traffic["valid_when_complete"],
            "tool_called": rng.random() < spec["tool_rate"],
        })
    return rows


def completed(rows):
    """Replies that ended normally. Length is measured on these only: a cut-off reply
    already shows up in the max_tokens count and must not be counted twice."""
    return [r for r in rows if r["stop_reason"] == "end_turn"]


def tokens(row):
    return row["output_tokens"]


def by_segment(rows, value):
    """{segment: (share of the rows, mean of value(row))}"""
    groups = {}
    for row in rows:
        groups.setdefault(row["segment"], []).append(value(row))
    return {name: (len(vals) / len(rows), math.fsum(vals) / len(vals)) for name, vals in groups.items()}


def split_change(before, today, value):
    """Split "today minus reference" into a MIX part and a BEHAVIOUR part with one extra
    number: today's segment means weighted with the REFERENCE shares. Then
        from mix       = today overall - today at the reference mix
        from behaviour = today at the reference mix - reference overall
    and the two add up to the whole change. (A segment that is new today has no
    reference share: report it on its own.)"""
    ref, now = by_segment(before, value), by_segment(today, value)
    ref_overall = sum(share * mean for share, mean in ref.values())
    now_overall = sum(share * mean for share, mean in now.values())
    adjusted = sum(ref[name][0] * now[name][1] for name in ref if name in now)
    return ref_overall, now_overall, adjusted


def rate_z(hits_a, n_a, hits_b, n_b):
    """Two-proportion z-test: how many standard errors apart are two rates? Worked
    number: 1.0% of 40,000 against 2.4% of 5,760 gives a pooled rate of 1.18%, a
    standard error of 0.15 points, and z = 1.4 / 0.15 = about 9."""
    pooled = (hits_a + hits_b) / (n_a + n_b)
    error = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    return 0.0 if error == 0 else (hits_b / n_b - hits_a / n_a) / error


def mean_z(a, b):
    """The same idea for two means: difference / standard error of the difference."""
    (mean_a, sd_a), (mean_b, sd_b) = mean_sd(a), mean_sd(b)
    return (mean_b - mean_a) / math.sqrt(sd_a ** 2 / len(a) + sd_b ** 2 / len(b))


# One row per proxy signal: name, kind, the value read from a log row, and which
# rows count. They need nothing but fields that every response already carries.
SIGNALS = [
    ("max_tokens stops", "rate", lambda r: r["stop_reason"] == "max_tokens", None),
    ("refusals", "rate", lambda r: r["stop_reason"] == "refusal", None),
    ("format-valid, all", "rate", lambda r: r["format_valid"], None),
    ("format-valid, completed", "rate", lambda r: r["format_valid"], completed),
    ("tool-call rate", "rate", lambda r: r["tool_called"], None),
    ("output tokens, completed", "mean", tokens, completed),
]


def compare(before, after, limit):
    """Each signal before and after, with its z and a verdict that can say "too few"."""
    out = []
    for name, kind, value, keep in SIGNALS:
        a, b = (keep(before), keep(after)) if keep else (before, after)
        if kind == "rate":
            hits_a, hits_b = sum(map(value, a)), sum(map(value, b))
            z = rate_z(hits_a, len(a), hits_b, len(b))
            pooled = (hits_a + hits_b) / (len(a) + len(b))
            # The z-test needs about five expected events of the RARER kind in the small sample.
            few = min(pooled, 1 - pooled) * len(b) < 5
            texts = pct(hits_a / len(a)), pct(hits_b / len(b))
        else:
            values_a, values_b = [value(r) for r in a], [value(r) for r in b]
            z, few = mean_z(values_a, values_b), False
            texts = f"{mean_sd(values_a)[0]:.0f}", f"{mean_sd(values_b)[0]:.0f}"
        verdict = "too few" if few else "MOVED" if abs(z) > limit else "noise"
        out.append({"name": name, "before": texts[0], "after": texts[1], "z": z, "verdict": verdict})
    return out


# ---- Usage by key, tenant and hour (step 7) ----

def simulate_usage(entities, days, rng, noise, bumps=()):
    """{name: [output tokens per hour]}. Interactive traffic peaks after noon, the batch
    job runs from 01:00 to 04:00. A bump (name, day, hour, times) multiplies one cell."""
    def profile(kind, hour):
        if kind == "night":
            return 1.0 if 1 <= hour <= 4 else 0.1
        return 0.2 + 0.8 * math.sin(math.pi * (hour - 7) / 12) if 7 <= hour <= 19 else 0.2
    table = {name: [spec["output_tokens_per_peak_hour"] * profile(spec["profile"], h % 24)
                    * math.exp(rng.gauss(0, noise)) for h in range(24 * days)]
             for name, spec in entities.items()}
    for name, day, hour, times in bumps:
        table[name][24 * day + hour] *= times
    return table


def usage_scale(past):
    """What is normal for ONE key: the median of each hour of the day over the reference days,
    and the usual size of the log-ratio "actual / expected", measured with the standard
    deviation and with 1.4826 x MAD (the factor makes the MAD equal sigma on bell-curve data).
    The spread is measured LEAVE-ONE-OUT: each cell against the median of the same hour on
    the OTHER days, which is how a new day will be judged. Against a median that contains
    the cell itself, one residual in seven is exactly zero and the others shrink, so with
    seven days the spread reads about a quarter too low and every z-score too high."""
    expected = [statistics.median(past[h::24]) for h in range(24)]
    residuals = []
    for i, value in enumerate(past):
        others = past[i % 24::24]
        del others[i // 24]
        residuals.append(math.log(value / statistics.median(others)))
    centre = statistics.median(residuals)
    robust = 1.4826 * statistics.median(abs(r - centre) for r in residuals)
    return expected, mean_sd(residuals)[1], robust


def usage_cells(reference, today, limit):
    """Every (who, hour) of `today` whose usage is more than `limit` robust sigmas from
    what that key normally uses AT THAT HOUR OF THE DAY."""
    cells = []
    for name, values in today.items():
        expected, _, robust = usage_scale(reference[name])
        for hour, value in enumerate(values):
            z = math.log(value / expected[hour % 24]) / robust
            if abs(z) > limit:
                cells.append({"who": name, "hour": hour, "times": value / expected[hour % 24], "z": z})
    return cells


def backtest_usage(reference, limit):
    """What would `limit` have flagged in the reference days? Each day is scored against
    the OTHER days only. Scored against a baseline built from the same days, a day looks
    calmer than a new day will, and the limit looks safer than it is."""
    cells = []
    for day in range(len(next(iter(reference.values()))) // 24):
        rest = {name: v[:24 * day] + v[24 * day + 24:] for name, v in reference.items()}
        held_out = {name: v[24 * day: 24 * day + 24] for name, v in reference.items()}
        cells += [dict(cell, hour=cell["hour"] + 24 * day) for cell in usage_cells(rest, held_out, limit)]
    return cells


def read_usage(cells, entities, kind):
    """Is it the HOUR (most entities are unusual at once) or ONE entity (alone)?"""
    by_hour = {}
    for cell in cells:
        by_hour.setdefault(cell["hour"], []).append(cell)
    shared = {hour for hour, found in by_hour.items() if 2 * len(found) > entities}
    findings = [{"unusual": "the hour", "who": f"{len(by_hour[hour])} of {entities} {kind}s",
                 "cells": by_hour[hour]} for hour in sorted(shared)]
    alone = {}
    for cell in cells:
        if cell["hour"] not in shared:
            alone.setdefault(cell["who"], []).append(cell)
    findings += [{"unusual": f"one {kind}", "who": who, "cells": found} for who, found in alone.items()]
    for finding in findings:
        hours = [c["hour"] for c in finding["cells"]]
        finding["hours"] = f"{min(hours):02d}:00-{max(hours) + 1:02d}:00"
        finding["times"] = statistics.median(c["times"] for c in finding["cells"])
        finding["z"] = max(c["z"] for c in finding["cells"])
    return findings


# ---- The shift note and its check (step 9) ----

NUMBER = re.compile(r"\d+(?:\.\d+)?")


def invented_numbers(note, findings):
    """Numbers in the note that appear nowhere in the findings. A summary may reword
    facts. It may not add any, and a number is the easiest added fact to catch."""
    def numbers(text):
        return {float(n) for n in NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3})", "", text))}
    return sorted(numbers(note) - numbers(json.dumps(findings)))


def template_note(findings):
    """The fallback when the model's note fails the check: dull, and always right."""
    parts = [f"{findings['event_count']} band events on {findings['metric']}."]
    parts += [f"{m['signal']} went from {m['before']} to {m['after']} on {findings['model_change']['to']}."
              for m in findings["model_change"]["moved"]]
    parts += [f"Usage of {u['who']} was {u['times_expected']} times its normal level at {u['hours']}."
              for u in findings["usage"]]
    return " ".join(parts)


def main() -> None:
    show.title("Lesson 11.5: Is it drifting?")
    spec = SCENARIO["series"]
    events = spec["events"]
    incident, drift = (next(e for e in events if e["name"] == name) for name in ("incident", "drift"))
    week_3 = range(drift["start"], spec["hours"])

    show.step("1. One metric, one fixed threshold: no value of it works")
    # The service desk assistant of Spoke & Sprocket answers customers about
    # bookings, parts and repairs. The team watches one cheap number per hour:
    # the mean output tokens per reply. Longer replies cost more, read worse on
    # a phone, and are often the first sign that something changed.
    # Three simulated weeks. Weeks 1 and 2 are quiet, apart from a three-hour
    # incident in week 2 (a tool returned error pages and the replies quoted
    # them). In week 3 a prompt edit rolls out branch by branch: the true level
    # climbs for three days and stays about 3% higher. Alert "above N": which N?
    # (243 is where step 2 will draw its three-sigma line from the measured week 1.
    # Against the simulator's true level, 220 with sigma 8.0, it is 2.9 sigmas.)
    series = simulate_series(spec, random.Random(spec["seed"]))
    quiet = [h for h in range(drift["start"]) if not incident["start"] <= h < incident["end"]]
    rows = []
    for threshold in (232, 236, 243, 252):
        caught = any(series[h] > threshold for h in range(incident["start"], incident["end"]))
        rows.append([f"> {threshold}", f"{(threshold - spec['mean']) / spec['sigma']:+.1f}",
                     sum(1 for h in quiet if series[h] > threshold), "caught" if caught else "MISSED",
                     sum(1 for h in week_3 if series[h] > threshold)])
    show.table(rows, headers=["alert when", "in sigmas", "alerts, 2 quiet weeks", "3-hour incident",
                              "alerts in week 3 (168 h)"])
    week_1, last_days = mean_sd(series[:WEEK])[0], mean_sd(series[-96:])[0]
    show.value("mean, week 1 -> last 4 days", f"{week_1:.1f} -> {last_days:.1f} tokens "
               f"({100 * (last_days / week_1 - 1):+.1f}%)")
    show.note("Simulated data. The seed and the events are in data/05_desk_scenario.json.")
    show.say(f"""
        The tight thresholds do ring in week 3, and they rang {rows[0][2]} and {rows[1][2]}
        times in the quiet fortnight too, so nobody is listening any more. The
        loose ones rang {rows[2][2]} and {rows[3][2]} times in the quiet fortnight, and in
        week 3 they produce {rows[2][4]} and {rows[3][4]} alerts.
        None of them says the one true thing, that the level moved and stayed.
        And each number was typed by hand: the day normal changes on purpose,
        all of them are wrong.
    """)

    show.step("2. Bands from a rolling baseline, and how often noise crosses them")
    # Let the data say what normal is. BASELINE = the mean and the standard
    # deviation (sigma) of the 168 hours before this hour: a full week, so
    # every weekday is in it once. A value is judged by its z-score,
    # (value - mean) / sigma, and the bands are simply z = 1, 2 and 3.
    # If your metric has a daily cycle (most do), a band over all hours is as
    # wide as the cycle and hides everything. Compare each hour with the same
    # hour of earlier days, as step 7 does for usage.
    baselines = rolling_baseline(series, WEEK)
    z_roll = z_scores(series, baselines)
    centre, sigma = baselines[WEEK]
    show.value("baseline after week 1", f"mean {centre:.1f}, sigma {sigma:.1f}")
    show.value("bands", "   ".join(f"{k} sigma: {centre - k * sigma:.0f}..{centre + k * sigma:.0f}"
                                   for k in (1, 2, 3)))
    # How often does NOISE ALONE cross a band? The bell curve gives the theory, the
    # quiet hours of week 2 the check. The last column decides whether a band may
    # wake anyone: crossings per day on a dashboard of 8 hourly metrics.
    week_2 = [z_roll[h] for h in range(WEEK, 2 * WEEK) if not incident["start"] <= h < incident["end"]]
    show.table([[f"{k} sigma", pct(beyond(k), 2), f"1 hour in {1 / beyond(k):.0f}",
                 f"{sum(1 for z in week_2 if abs(z) > k)} (expected {beyond(k) * len(week_2):.1f})",
                 f"{beyond(k) * DASHBOARD_POINTS:.1f}"] for k in (1, 2, 3)],
               headers=["beyond", "noise does it", "which is", f"week 2 ({len(week_2)} quiet hours)",
                        "per day at 192 points"])
    show.say(f"""
        One sigma is crossed by a third of all healthy hours: it is not a signal.
        Two sigma on this dashboard means about {beyond(2) * DASHBOARD_POINTS:.0f} crossings a
        day with nothing wrong. Even three sigma comes up about once every
        {1 / (beyond(3) * DASHBOARD_POINTS):.0f} days from noise alone, so one such point may
        open a ticket but should not wake a person (step 8). Real metrics have
        fatter tails than a bell curve: measure this table on your own quiet weeks.
    """)
    # What the bands are good at: something sudden. One trap: afterwards the incident
    # sits INSIDE the window and stretches sigma for a week. Leave flagged hours out.
    worst = max(range(incident["start"], incident["end"]), key=lambda h: z_roll[h])
    show.value("incident, worst hour", f"{series[worst]:.0f} tokens, z = {z_roll[worst]:+.1f} at {clock(worst)}")
    show.value("sigma before / after", f"{baselines[incident['start']][1]:.1f} / "
               f"{baselines[incident['end']][1]:.1f} (the incident is now part of 'normal')")

    show.step("3. A slow drift stays under three sigma: run rules and slower points")
    # Week 3 against a FROZEN reference: the mean and sigma of week 1, kept
    # fixed (step 4 explains why not rolling). Each hour becomes a symbol:
    #     .   inside 1 sigma        + -   between 1 and 2 (above / below)
    #     # = between 2 and 3       ! v   beyond 3
    # followed by the day's four 6-hour means, as z-scores of their own.
    # Hardly an hour looks wrong. The PATTERN does: far more + than -.
    frozen = mean_sd(series[:WEEK])
    z_frozen = z_scores(series, [frozen] * len(series))
    slow = block_points(z_frozen, SLOW)
    for day in range(drift["start"] // 24, len(series) // 24):
        marks = "".join((".+#!" if z > 0 else ".-=v")[min(3, int(abs(z)))] for z in z_frozen[24 * day: 24 * day + 24])
        show.value(f"day {day + 1}", marks + "   " + " ".join(f"{v:+.1f}" for v in slow[4 * day: 4 * day + 4]))
    show.table([[name, meaning] for name, meaning in RULES.items()], headers=["rule", "fires on"])
    # WHICH ALARM? Each choice is judged on two things at once: how often it fires
    # in a quiet week, and how soon it catches this drift. One week is one draw, so
    # the middle columns come from TRIALS simulated fortnights; the last is our week.
    quiet_alarms, delays, last_day = drift_trials(drift, random.Random(spec["seed"] + 2))
    ours = first_alarms([z_frozen[h] for h in week_3])
    rows = []
    for label, _, _ in RULE_SETS:
        caught = sorted(d for d in delays[label] if d is not None)
        rows.append([label, pct(quiet_alarms[label] / TRIALS, 0), pct(len(caught) / TRIALS, 0),
                     f"{statistics.median(caught):.0f} h" if caught else "never",
                     "silent" if ours[label] is None else f"{ours[label]} h"])
    show.table(rows, headers=["alarm on", "quiet weeks with an alarm", "drifts caught in 7 days",
                              "median delay", "our week 3"])
    show.say(f"""
        The drift is {drift['sigmas']} sigma, reached over {drift['ramp_hours']} hours. The plain
        hourly alarm misses {100 - int(rows[0][2][:-1])}% of such drifts in a week. Adding the
        run rules to hourly points catches {rows[1][2]} of them, soonest, and rings in
        {rows[1][1]} of the quiet weeks: a bell that rings that often proves
        little. Averaging first is the better trade: six-hour means with the
        run rules ({rows[3][1]} of quiet weeks, median {rows[3][3]}) or daily means
        ({rows[4][1]}, {rows[4][3]}). Pick the size of the point to match the speed of
        what you hunt: hours for incidents, longer means for drift. And a rule
        that still rings on nothing opens a ticket. It never pages.
    """)

    show.step("4. The baseline that follows the drift")
    # A rolling baseline has a flaw that only a slow change exposes: the new level
    # flows into the window, the centre moves up with it, and the z-scores sink
    # back towards zero. The alarm clears itself and nothing was fixed. "Still out"
    # means: the last day's mean is beyond 3 of its own sigmas (sigma / sqrt(24)).
    rows = []
    for label, base, z in (("rolling, last 168 hours", baselines[-1], z_roll),
                           ("frozen at the end of week 1", frozen, z_frozen)):
        trials = last_day[label.split(",")[0].split()[0]]
        rows.append([label, f"{base[0]:.1f}", f"{statistics.mean(z[-24:]):+.2f}",
                     f"{statistics.mean(trials):+.2f}",
                     pct(sum(1 for v in trials if abs(v) * math.sqrt(24) > 3) / TRIALS, 0)])
    show.table(rows, headers=["baseline", "centre, end of week 3", "mean z, last day",
                              f"same, {TRIALS} drifts", "day 7 still out"])
    show.say("""
        Use both, for different jobs. The rolling baseline is fine for sudden
        things. Drift is judged against a frozen reference from a period you
        trust, and the reference is replaced only by a recorded decision ("the
        new prompt is approved, re-baseline from Monday"), never by time passing.
    """)

    show.step("5. Drift, or a different mix of traffic?")
    # The assistant has three kinds of work, and they differ a lot: a booking
    # reply is short, repair advice is long. So the overall mean moves whenever
    # the SHARES move, with every single reply unchanged. Two simulated days:
    #   campaign day    a spring service offer doubles the repair questions.
    #   regression day  the mix is normal, but repair advice got 16% longer.
    traffic = SCENARIO["traffic"]
    rng = random.Random(traffic["seed"])
    per_hour = traffic["turns_per_hour"]
    # MODEL IDS. The new id must be a model of lab/pricing.py (a KeyError here means the
    # data file names one the lab does not know). The old id, claude-sonnet-5, is the
    # previous snapshot: lab/pricing.py does not price it, and its id comes from the
    # model-ids-and-versions page (see SOURCES).
    old_model = SCENARIO["model_change"]["from"]
    new_model = pricing.MODELS[SCENARIO["model_change"]["to"]].model
    reference = simulate_turns(7 * 24 * per_hour, traffic["reference_mix"], traffic, rng, old_model)
    regression = {traffic["regression"]["segment"]: traffic["regression"]["longer"]}
    days = {"campaign day": simulate_turns(24 * per_hour, traffic["campaign_mix"], traffic, rng, old_model),
            "regression day": simulate_turns(24 * per_hour, traffic["reference_mix"], traffic, rng, old_model,
                                             segment_longer=regression)}
    hour_sigma = mean_sd([tokens(r) for r in completed(reference)])[1] / math.sqrt(per_hour)
    rows, moved_by = [], {}
    for name, day in days.items():
        ref_all, now_all, adjusted = split_change(completed(reference), completed(day), tokens)
        moved_by[name] = (now_all - ref_all) / hour_sigma
        rows.append([name, f"{ref_all:.0f}", f"{now_all:.0f}", f"{(now_all - ref_all) / hour_sigma:+.1f}",
                     f"{adjusted:.0f}", f"{now_all - adjusted:+.1f}", f"{adjusted - ref_all:+.1f}"])
    show.table(rows, headers=["output tokens", "reference", "that day", "hourly sigmas",
                              "at ref. mix", "from mix", "from behaviour"])
    # The same question asked inside each segment, where the mix cannot play.
    ref_segments = by_segment(completed(reference), tokens)
    rows, segment_z = [], {}
    for segment in traffic["segments"]:
        row = [segment, pct(traffic["reference_mix"][segment], 0), f"{ref_segments[segment][1]:.0f}"]
        for name, day in days.items():
            before = [tokens(r) for r in completed(reference) if r["segment"] == segment]
            after = [tokens(r) for r in completed(day) if r["segment"] == segment]
            segment_z[name, segment] = mean_z(before, after)
            row.append(f"{mean_sd(after)[0]:.0f}, {segment_z[name, segment]:+.1f}, "
                       f"{pct(len(after) / len(completed(day)), 0)}")
        rows.append(row)
    show.table(rows, headers=["segment", "share", "ref mean", "campaign: mean, z, share",
                              "regression: mean, z, share"])
    # The words follow the numbers, so the text stays true when you change the data file.
    campaign_z = max(abs(z) for (name, _), z in segment_z.items() if name == "campaign day")
    regression_z = segment_z["regression day", traffic["regression"]["segment"]]
    inside = ("nothing moved: the customers changed, the assistant did not" if campaign_z < 3
              else "something moved as well: read the segment table")
    hourly = ("so no single hour gives it away" if abs(moved_by["regression day"]) < 2
              else "which an hourly band can catch")
    clear = ("unmistakable" if abs(regression_z) > 3
             else "visible but not yet conclusive (under three sigma: wait for more days)")
    show.say(f"""
        The campaign day sits {moved_by['campaign day']:+.1f} hourly sigmas from the
        reference, and inside each segment {inside}. The regression day is
        {moved_by['regression day']:+.1f} hourly sigmas away overall, {hourly}, and
        inside one segment (z {regression_z:+.1f}) it is {clear}. So band the
        number "at the reference mix" (or each large segment on its own), and
        show the mix as its own panel: a mix change is news, not a fault.
    """)

    show.step("6. The first day on a new model")
    # The desk service asks its gateway for a model by the team's own name,
    # "desk-default", and a table in the gateway maps that name to a model id.
    # Somebody edited the table. No deploy of the desk service, no error.
    # What gives it away is one field: every Messages API response carries
    # `model`, the model that produced the reply. Log it on every request
    # (lesson 11.1) and count by it, and the switch is a fact with a time.
    change = SCENARIO["model_change"]
    after = simulate_turns(24 * per_hour, traffic["reference_mix"], traffic, rng, new_model,
                           longer=change["longer"], stops=change["stops"])
    cut = change["switch_at_turn_of_hour"]
    around = reference[-(per_hour + cut):] + after[:2 * per_hour - cut]      # three hours of log rows
    show.table([[f"{13 + i}:00", change["requested_as"]]
                + [sum(1 for r in around[i * per_hour: (i + 1) * per_hour] if r["model"] == model)
                   for model in (old_model, new_model)] for i in range(3)],
               headers=["hour", "name the service asked for", f"answered by {old_model}",
                        f"answered by {new_model}"])
    show.note("A model id never seen before is an event of its own: record the time, start the "
              "comparison below, and hold any other release until it is read.")
    # WHAT TO COMPARE. Six proxy signals from the log, the week before against
    # the first hour and the first day. Seven comparisons at once (with the
    # judge below) are seven chances for noise to look like news, so the bar
    # is raised from z = 1.96 to the Bonferroni value: 5% shared between them.
    tests = len(SIGNALS) + 1
    limit = NORMAL.inv_cdf(1 - 0.05 / (2 * tests))
    first_hour, first_day = compare(reference, after[:per_hour], limit), compare(reference, after, limit)
    show.table([[d["name"], d["before"], h["after"], f"{h['z']:+.1f}", h["verdict"],
                 d["after"], f"{d['z']:+.1f}", d["verdict"]] for h, d in zip(first_hour, first_day)],
               headers=["signal", "before", "hour 1", "z", "reads", "day 1", "z", "reads"])
    show.value("z needed for MOVED", f"{limit:.2f} with {tests} comparisons (1.96 would do for one)")
    # A JUDGE SCORE ON A FIXED SAMPLE: the same 60 prompts, replayed on both
    # models and graded by the same judge (lessons 7.2 and 13.4). It does not
    # wait for traffic and no mix can disturb it, but 60 pairs only show a
    # large move. The pairs are compared prompt by prompt (lesson 7.3).
    judge = change["judge"]
    quality = [rng.gauss(judge["mean_score"], 0.5) for _ in range(judge["fixed_prompts"])]
    old_scores, new_scores = ([min(5, max(1, round(q + rng.gauss(0, judge["noise"])))) for q in quality]
                              for _ in range(2))      # the same true quality, graded twice
    gap_mean, gap_sd = mean_sd([n - o for o, n in zip(old_scores, new_scores)])
    gap_error = gap_sd / math.sqrt(len(quality))
    judge_reads = "MOVED" if abs(gap_mean / gap_error) > limit else "noise"
    show.value("judge, fixed sample", f"{statistics.mean(old_scores):.2f} -> {statistics.mean(new_scores):.2f}"
               f" of 5 (z {gap_mean / gap_error:+.1f}: {judge_reads}; smallest visible move "
               f"{limit * gap_error:.2f} points)")
    # HOW LONG UNTIL YOU CAN TELL? A planning rule: to see a rate move by d
    # against a long history you need about 8 x p x (1 - p) / d^2 new turns,
    # with p the rate halfway (80% power at the 5% level; 16 if both groups
    # are the same size). Worked: 1% to 2% gives 8 x 0.015 x 0.985 / 0.01^2 = 1,182.
    rows = []
    for name, base, target in (("max_tokens stops", 0.01, 0.02), ("refusals", 0.005, 0.01),
                               ("format-valid", 0.97, 0.95), ("tool-call rate", 0.40, 0.37)):
        middle = (base + target) / 2
        needed = 8 * middle * (1 - middle) / (target - base) ** 2
        rows.append([name, f"{pct(base)} -> {pct(target)}", f"{needed:,.0f}", f"{needed / per_hour:.0f} h"])
    show.table(rows, headers=["to see this move", "from -> to", "turns needed", f"at {per_hour} turns/hour"])
    # The reading is chosen from the verdicts of day 1, so it stays true for other data.
    reads = {d["name"]: d["verdict"] for d in first_day}
    moved = [name for name, verdict in reads.items() if verdict == "MOVED"]
    if reads["format-valid, all"] == "MOVED" and reads["format-valid, completed"] != "MOVED":
        reading = ("""Here the format-valid rate moved, and the "completed" row shows why: replies
                   that finish are as valid as before, so the change is in how many are cut off
                   or declined. That points at max_tokens and at the refusal handling, not at
                   the prompt.""")
    elif moved:
        reading = f"Here these moved on day 1: {'; '.join(moved)}. Read each one against the table above."
    else:
        reading = "Here nothing moved beyond noise: on these signals the new model looks the same so far."
    show.say(f"""
        So the first hour answers one question only: is it broken? Read errors,
        format-valid and the fixed sample then. Rates of rare events need the
        day. {reading} Lesson 1.5 is the gate before a switch, this the watch after.
    """)

    show.step("7. Unusual usage: a tenant, a key or an hour?")
    # Hourly output tokens per API key and per tenant (the five branches),
    # from the usage block the service logs on every response. Seven reference
    # days, then today. Usage has a strong daily shape, so each cell is judged
    # against the SAME HOUR of earlier days, as a ratio, on a log scale.
    usage = SCENARIO["usage"]
    usage_rng = random.Random(usage["seed"])
    earlier = usage["earlier_incident"]
    tables = {}
    for kind in ("key", "tenant"):
        bumps = [(earlier["who"], earlier["day"], earlier["hour"], earlier["times"])] if kind == "key" else []
        today_bumps = [(who, 0, hour, bump["times"]) for bump in usage["today"] if bump["table"] == kind
                       for who in bump["who"] for hour in bump["hours"]]
        tables[kind] = (simulate_usage(usage[kind + "s"], 7, usage_rng, usage["noise"], bumps),
                        simulate_usage(usage[kind + "s"], 1, usage_rng, usage["noise"], today_bumps))
    # THE NAIVE CHECK: one limit per key, mean + 3 sigma over all its hours.
    # A key that burns five times its night level at 03:00 is using what it
    # uses on a normal afternoon, so the limit never sees it. The dollars are
    # small at this size. An open door to the account is not.
    loud = usage["today"][0]
    past, now = tables["key"][0][loud["who"][0]], tables["key"][1][loud["who"][0]]
    flat_mean, flat_sd = mean_sd(past)
    night = max(now[h] for h in loud["hours"])
    show.value(f"{loud['who'][0]}, night peak", f"{night:,.0f} tokens/hour; flat limit "
               f"{flat_mean + 3 * flat_sd:,.0f} -> {'alarm' if night > flat_mean + 3 * flat_sd else 'NO alarm'}")
    # WHY THE MEDIAN. Last week desk-web had an incident of its own. A standard
    # deviation swallows it and widens the band; the MAD ignores it. Seven days
    # are few, so the MAD is itself an estimate: the limit is set by the back-test.
    _, plain, robust = usage_scale(tables["key"][0][earlier["who"]])
    show.value(f"{earlier['who']}, usual spread", f"sd {plain:.2f} against 1.4826 x MAD {robust:.2f} "
               f"(log ratio; simulated noise {usage['noise']})")
    rows, usage_findings = [], []
    for kind, (reference_usage, today_usage) in tables.items():
        # Back-test first: what does this limit flag in the reference days, each one
        # scored against the other six? (Keys: last week's incident, as it should.)
        flagged = backtest_usage(reference_usage, usage["limit"])
        show.value(f"{kind}s: back-test", f"{len(flagged)} of {7 * 24 * len(reference_usage)} reference cells "
                   f"beyond {usage['limit']} robust sigmas" + "".join(
                       f" ({c['who']}, day {c['hour'] // 24 + 1}, {c['hour'] % 24:02d}:00)" for c in flagged[:2]))
        for finding in read_usage(usage_cells(reference_usage, today_usage, usage["limit"]),
                                  len(today_usage), kind):
            action = ("traffic, not a fault: check capacity (10.2)" if finding["unusual"] == "the hour"
                      else "page; rotate or stop the key (8.7)" if kind == "key"
                      else "ticket to account owner; quota (14.3)")
            rows.append([finding["hours"], finding["who"], f"{finding['times']:.1f}x",
                         f"{finding['z']:+.0f}", finding["unusual"], action])
            usage_findings.append({"who": finding["who"], "hours": finding["hours"],
                                   "times_expected": f"{finding['times']:.1f}", "unusual": finding["unusual"]})
    show.table(rows, headers=["today", "who", "vs expected", "z", "unusual is", "action (lesson)"])
    show.note("Simulated usage. The limit comes from the back-test, each reference day scored against "
              "the other six: a quiet week must flag almost nothing.")

    show.step("8. Every tier has one action, and the policy can be replayed")
    # A detection without an action is a habit of ignoring alerts. The policy is
    # data plus one function (TIERS, tier_at), so it can be run over history BEFORE
    # it goes live, and loosened if it opens more tickets than the team can read.
    show.table([[tier, evidence, action] for tier, (evidence, action) in TIERS.items()],
               headers=["tier", "evidence", "what happens"])
    history = replay(z_frozen, WEEK, events)
    acted_on = [e for e in history if e["tier"] >= 2]
    show.table([[clock(e["hour"]), {2: "2 ticket", 3: "3 PAGE"}[e["tier"]], e["evidence"], e["z"], e["truth"]]
                for e in acted_on], headers=["when", "tier", "evidence", "z of that point", "the simulator did"])
    counts = {tier: sum(1 for e in history if e["tier"] == tier) for tier in TIERS}
    tight = [h for h in range(WEEK, len(series)) if series[h] > 236]
    in_drift = sum(1 for h in tight if h >= drift["start"] and shift_at(h, events) > 0)
    in_noise = sum(1 for h in tight if shift_at(h, events) == 0)
    show.value("this policy, 2 weeks", f"{counts[1]} log lines, {counts[2]} tickets, {counts[3]} page(s)")
    show.value("'page above 236'", f"{len(tight)} pages: {len(tight) - in_drift - in_noise} for the incident, "
               f"{in_drift} for a small drift, {in_noise} for nothing")
    digest = hashlib.sha256(json.dumps(history, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    show.value("replay fingerprint", f"{digest} (the same on every run: same history, same decisions)")
    noise_tickets = sum(1 for e in acted_on if e["truth"] == "noise")
    show.say(f"""
        {noise_tickets} of the {counts[2]} tickets came from noise, and the drift opened a new
        one each time the last had closed: an unanswered ticket repeats. A
        false ticket costs minutes of reading, a false page costs sleep and
        trust, so the tiers differ. The detector contains no model, on purpose: it has to
        give the same answer for the same hour every time, run over a year of
        history in seconds, and be explainable line by line to whoever it woke.
    """)

    show.step("9. A model writes the shift note; the code keeps the verdict")
    # What a model is good for here: turning a pile of findings into a few
    # sentences a tired person can read. It gets ONLY the findings, as JSON.
    # Its note is checked before anyone sees it, and the tier and the action
    # are added by code, so a wrong sentence cannot change what happens.
    acted_on = [{k: v for k, v in e.items() if k != "truth"} for e in acted_on]
    findings = {
        "service": "Spoke & Sprocket service desk assistant (simulated data)", "metric": spec["metric"],
        "baseline": {"centre": f"{frozen[0]:.1f}", "sigma": f"{frozen[1]:.1f}"},
        "event_count": len(acted_on), "events": acted_on,
        "model_change": {"from": old_model, "to": new_model,
                         "moved": [{"signal": d["name"], "before": d["before"], "after": d["after"]}
                                   for d in first_day if d["verdict"] == "MOVED"],
                         "within_noise": [d["name"] for d in first_day if d["verdict"] == "noise"]},
        "usage": usage_findings,
    }
    system = ("You write the shift note for the on-call engineer of a bicycle workshop's service desk "
              "assistant. Use only the facts in the JSON you are given. Do not add causes, numbers, "
              "forecasts or advice that are not in it. Write four to six plain sentences, no lists.")
    messages = [{"role": "user", "content": "Findings:\n" + json.dumps(findings, indent=1)}]
    # Offline, the scripted reply is the template with a few words in front.
    reply = chat(messages, system=system, max_tokens=1200, effort="low",
                 offline="Since the last note: " + template_note(findings))
    note = reply.text.strip()
    for label, text in (("the model's note", note), ("a recorded bad note", RECORDED["bad_note"])):
        extra = invented_numbers(text, findings)
        problem = ("it is empty or was cut off" if not text or (text is note and reply.stop_reason != "end_turn")
                   else f"numbers that are not in the findings: {extra}" if extra else None)
        show.value(label, "accepted" if problem is None else f"REJECTED ({problem})")
        show.say(text or "(no text)")
        if problem:
            # THE FALLBACK, run and shown: the rejected text reaches nobody, the template does.
            show.value("goes out instead", "the plain template (template_note), built by code from the findings")
            show.say(template_note(findings))
    show.note("The bad note is an illustration written for this lesson, not the output of a model.")
    # The part no model writes: one line per event, straight from the policy.
    for event in acted_on:
        show.value(f"{clock(event['hour'])}, tier {event['tier']}", TIERS[event["tier"]][1])
    show.note("The number check is narrow on purpose. It cannot tell a wrong word from a right one, "
              "which is why the note explains and never decides.")

    show.step("10. The same ideas in Claude's own products, and what to measure")
    # Each row is a documented field or setting (see SOURCES). Nothing here is
    # sent: the response and the request below are shown, not run.
    show.table([
        ["which model answered", "response field `model`; names the fallback model if one answered"],
        ["join a log row to a request", "response header `request-id`; `_request_id` in the Python SDK"],
        ["a pinned id", f"{new_model} is a fixed snapshot; an update gets a new id"],
        ["names that DO move", "Claude 4.5 aliases (claude-haiku-4-5); Claude Code `sonnet`; your own names"],
        ["change under a pinned id", "serving infrastructure can change while the weights stay fixed"],
        ["cut off or declined", "stop_reason max_tokens, model_context_window_exceeded, refusal"],
        ["a refusal is not an error", "HTTP 200 with stop_details; an error-rate panel never shows it"],
    ], headers=["idea in this lesson", "where it lives"])
    show.data({"id": "msg_01EXAMPLE", "type": "message", "role": "assistant", "model": new_model, "content": [],
               "stop_reason": "refusal", "stop_details": {"type": "refusal", "category": None, "explanation": None},
               "usage": {"input_tokens": 1840, "output_tokens": 0}},
              "RECORDED EXAMPLE (illustrative, not a measurement): a declined reply, as a log sees it")
    # NAMES. From the Claude 4.6 generation on, a model id has no date and is
    # still one fixed snapshot. Earlier ids carry a date. On the Claude API, the
    # Claude 4.5 models' dated ids (the documentation's example is
    # claude-haiku-4-5-20251001) also have a short alias (claude-haiku-4-5) that
    # points to the most recent dated snapshot for its minor version. Claude Code's
    # aliases (`sonnet`, `opus`, `haiku`, `fable`) update over time: pin with
    # a full model name or ANTHROPIC_DEFAULT_SONNET_MODEL and its siblings.
    # Under a pinned id the serving side (request router, safety classifiers,
    # sampling logic) can still change, so the bands stay on.
    # REFUSALS. `category` and `explanation` can be null and the explanation
    # text is not stable: count on stop_reason, never parse the text. The
    # migration guide says Claude Sonnet 5.5 declines in more categories than
    # Claude Sonnet 5 and that its effort levels are recalibrated. A guide
    # tells you WHERE to look. Only your own log tells you how much.
    # USAGE FROM ANTHROPIC'S SIDE. The Usage and Cost Analytics API (beta) reports
    # tokens and requests per time bucket and dimension. Its data typically
    # refreshes within 4 hours and can take up to 24 (each response carries
    # `data_refreshed_at`), so it reconciles step 7 while the alarm reads your own
    # logs. It needs an Admin API credential: a back-office job, never the desk service.
    show.data({
        "method": "GET", "url": "https://api.anthropic.com/v1/organizations/analytics/usage",
        "headers": {"anthropic-version": "2026-10-21", "anthropic-beta": "analytics-usage-cost-2026-08-24",
                    "x-api-key": "<an Admin API key, read from a secret store>"},
        "query": {"starting_at": "2026-12-12T00:00:00Z", "ending_at": "2026-12-13T00:00:00Z", "time_bucket_width": "1h",
                  "group_by[]": ["model", "api_key_id"], "order_by": "time", "order": "asc"},
    }, "The request that would list hourly usage by model and key (shown, not sent)")
    # CODING AGENTS. Claude Code's OpenTelemetry export has a `model` attribute
    # on the claude_code.token.usage metric and on the claude_code.api_request
    # event (with duration_ms and output_tokens), and a claude_code.api_refusal
    # event: enough for step 6 on a fleet of coding agents (lesson 16.2).
    # RETIREMENT IS A DATE, SO IT IS AN ALERT TOO. The deprecations page gives
    # each model id a state (Active, Legacy, Deprecated, Retired) and a tentative
    # retirement date: "not sooner than" a date while the model is active, a
    # fixed date (or "to be announced") once it is deprecated. A request to a
    # retired model fails with a 404 not_found_error. Lessons 1.5 and 9.4 turn
    # that date into a planned move. Check the rollback target's date as well:
    # for a deprecated model it is a deadline.
    # WHAT TO MEASURE IN YOUR OWN SYSTEM, so that the bands themselves stay honest.
    show.table([
        ["noise crossings", "quiet hours beyond 1, 2, 3 sigma, per metric", "off from step 2: fix the bands"],
        ["alarm precision", "tickets and pages that led to a change", "falling: loosen or re-baseline"],
        ["time to detect", "hours from a known change to tier 2", "replay your past incidents"],
        ["mix-adjusted level", "today's segment means at reference shares", "band this, not the raw mean"],
        ["model served", "requests per response `model`, per hour", "a new id is an event"],
        ["reference age", "days since the frozen baseline was approved", "re-baseline by decision only"],
    ], headers=["measure", "how", "what it is for"])

    show.takeaways([
        "Bands come from the data: a baseline mean and sigma. Noise alone crosses one sigma in a third of "
        "all hours and three sigma once in 370, so count your points before a band may page.",
        "A slow drift hides under three sigma. Run rules on averaged points catch it. Count the false "
        "alarms of quiet weeks too, and use a frozen reference: a rolling baseline adopts the drift.",
        "Before calling it drift, hold the traffic mix still: compare within segments, band the level "
        "at the reference mix.",
        "Log the `model` field of every response. On a new id, compare stop reasons, refusals, length, "
        "format, tool rate and a fixed judged sample with the week before, with the bar raised for the "
        "number of comparisons. The first hour shows a break, the first day a shift.",
        "Judge usage against the same hour of earlier days with median and MAD: is it the hour or one key?",
        "Every tier has one action, the detector is deterministic code that can be replayed over history, "
        "and a model only writes a checked summary.",
    ])

    # TRY THIS
    # --------
    # 1. In data/05_desk_scenario.json set the drift's "sigmas" to 0.5 and run
    #    again. Which rows of the step 3 table still catch it within 7 days?
    # 2. Change TRIALS to 100 and then to 1000. How far do the percentages in
    #    steps 3 and 4 move? That spread is the noise of the simulation itself.
    # 3. In "campaign_mix" give "repair advice" 0.60 and "booking" 0.10. Step 5
    #    should still say "from behaviour" is close to zero. Then set
    #    "regression" "longer" to 1.05: is one day enough to see it in the segment?
    # 4. In "model_change" set "stops" back to {"max_tokens": 0.010, "refusal":
    #    0.005} and "longer" to 1.0. Step 6 should now find nothing. Try two or
    #    three other "seed" values under "traffic": does a row say MOVED anyway?


if __name__ == "__main__":
    run_lesson(main)
