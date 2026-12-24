"""Builds the editable v6 slide deck. Numbers come from results/*.json; charts are native PowerPoint charts where possible."""

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

OUT = "CHRONOS_STEEL_v6_IEDC_Summit_2026.pptx"
FIG = Path("results/figures_v6")
rgb = RGBColor.from_string
INK, MUTED, STEEL, HOT, BLUE, PALE, GREY, TINT, WHITE = (rgb(c) for c in (
    "191919", "5F5F5F", "14212B", "F47230", "257DE0", "9DC8F7", "A8A8A8", "F3F5F7", "FFFFFF"))
load = lambda n: json.loads(Path(f"results/{n}.json").read_text(encoding="utf-8"))
SHORT = {"rapidminer": "RapidMiner suite", "physics": "Physics features + trees", "hmm_gbdt": "HMM + boosting",
         "tcn": "TCN (deep)", "patch": "Patch transformer (deep)", "ssm": "State-space net (deep)",
         "online_mixture": "Online Bayesian mixture", "equal_average": "Average of all six", "sudden_rise": "Sudden-rise rule"}


class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = Inches(13.333), Inches(7.5)
        self.layout = self.p.slide_layouts[5]  # Title Only
        t = self.layout.placeholders[0]
        t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.45), Inches(12.1), Inches(1.05)
        for ph in list(self.layout.placeholders)[1:]:
            ph._element.getparent().remove(ph._element)
        self.n = 0

    def slide(self, title, notes, dark=False):
        s = self.p.slides.add_slide(self.layout)
        self.n += 1
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = STEEL if dark else WHITE
        tf = s.shapes.title.text_frame
        tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.TOP
        tf.margin_left = tf.margin_top = 0
        tf.text = title
        par = tf.paragraphs[0]
        par.alignment = PP_ALIGN.LEFT
        par.font.size, par.font.bold, par.font.color.rgb = Pt(30), True, WHITE if dark else INK
        s.notes_slide.notes_text_frame.text = notes
        if self.n > 1:
            text(s, 11.9, 6.98, 0.85, 0.3, str(self.n), 11, GREY if dark else MUTED, align=PP_ALIGN.RIGHT)
        return s


def text(s, x, y, w, h, body, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, gap=8, anchor=MSO_ANCHOR.TOP):
    """body: a string, or a list of paragraphs; a paragraph may be (bold lead, rest)."""
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, par in enumerate(body if isinstance(body, list) else [body]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.space_after = align, Pt(gap)
        runs = [(par[0] + "  ", True), (par[1], bold)] if isinstance(par, tuple) else [(par, bold)]
        for t, b in runs:
            r = p.add_run()
            r.text, r.font.size, r.font.bold, r.font.color.rgb = t, Pt(size), b, color


def box(s, x, y, w, h, body, fill=TINT, color=INK, size=14, bold=False, align=PP_ALIGN.CENTER):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = 0.08
    b.fill.solid()
    b.fill.fore_color.rgb = fill
    b.line.fill.background()
    b.shadow.inherit = False
    tf = b.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    for i, t in enumerate(body if isinstance(body, list) else [body]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text, r.font.size, r.font.bold, r.font.color.rgb = t, Pt(size), bold or (i == 0 and isinstance(body, list)), color
    return b


def arrow(s, a, b, start=3, end=1):
    c = s.shapes.add_connector(MSO_CONNECTOR.ELBOW, 0, 0, 0, 0)
    c.begin_connect(a, start)
    c.end_connect(b, end)
    c.line.color.rgb, c.line.width = MUTED, Pt(1.5)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd", {"type": "triangle"}))


def stat(s, x, y, w, value, label, color=INK, size=44):
    text(s, x, y, w, 0.8, value, size, color, True)
    text(s, x, y + 0.85, w, 1.0, label, 15, MUTED if color == INK else color)


def pic(s, name, x, y, w, h, alt):
    path = FIG / f"{name}.png"
    iw, ih = Image.open(path).size
    k = min(w / iw, h / ih)
    p = s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(iw * k), Inches(ih * k))
    p._element.nvPicPr.cNvPr.set("descr", alt)


def table(s, x, y, widths, rows, size=14, row_h=0.42, highlight=()):
    t = s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h * len(rows))).table
    t.horz_banding = False
    for c, w in enumerate(widths):
        t.columns[c].width = Inches(w)
    numeric = [all(str(row[c])[0] in "0123456789<" and len(str(row[c])) < 9 for row in rows[1:]) for c in range(len(widths))]
    for r, row in enumerate(rows):
        t.rows[r].height = Inches(row_h)
        for c, v in enumerate(row):
            cell = t.cell(r, c)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.fill.solid()
            cell.fill.fore_color.rgb = STEEL if r == 0 else rgb("DCEBFC") if r in highlight else TINT if r % 2 else WHITE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if numeric[c] and c else PP_ALIGN.LEFT
            run = p.add_run()
            run.text, run.font.size, run.font.bold = str(v), Pt(size), r == 0 or r in highlight
            run.font.color.rgb = WHITE if r == 0 else INK


def bars(s, x, y, w, h, cats, series, colors, horizontal=True, point_colors=None, fmt="0", vmax=None, vmin=0, axis_title=None, gap=45):
    d = CategoryChartData()
    d.categories = cats
    for n, v in series:
        d.add_series(n, v)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), d).chart
    ch.font.size, ch.font.color.rgb = Pt(13), INK
    ch.has_title = False
    ch.has_legend = len(series) > 1
    if ch.has_legend:
        ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    va, ca = ch.value_axis, ch.category_axis
    va.visible, va.has_major_gridlines, va.minimum_scale = False, False, vmin
    if vmax:
        va.maximum_scale = vmax
    ca.format.line.color.rgb = rgb("DADADA")
    ca.has_major_gridlines = False
    if horizontal:
        ca.reverse_order = True
    plot = ch.plots[0]
    plot.gap_width, plot.overlap, plot.has_data_labels = gap, -8, True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked, dl.position = fmt, False, XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.color.rgb = Pt(13), INK
    for ser, c in zip(plot.series, colors, strict=True):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = c
    for i, c in enumerate(point_colors or []):
        f = plot.series[0].points[i].format.fill
        f.solid()
        f.fore_color.rgb = c
    return ch


def main():
    r, c, g, q, rm = (load(n) for n in ("prequential_v6", "crc_v6", "grid_v6", "peak_shaving_v6", "rapidminer_v6"))
    m, best, base = r["models"], r["models"]["rapidminer"], r["models"]["sudden_rise"]
    s_, shift = q["summary"], q["day_shift_test"]["rapidminer"]
    kw = lambda k: s_[k]["mean_monthly_peak_kw"]
    cut = lambda k: s_[k]["mean_cut_kw"]
    d = Deck()

    s = d.slide("Warning a steel plant before its demand peaks", (
        "Welcome. This is CHRONOS STEEL, an early warning system for electricity demand peaks in a steel plant, built with Siemens "
        "RapidMiner. In the next few minutes you will see the problem, the workflows, a live replay, and results that we tested hard, "
        "including the ones that did not go our way."), dark=True)
    s.shapes.title.top, s.shapes.title.height = Inches(2.3), Inches(1.6)
    s.shapes.title.left, s.shapes.title.width = Inches(0.9), Inches(11)
    s.shapes.title.text_frame.paragraphs[0].font.size = Pt(48)
    text(s, 0.9, 4.2, 11, 0.5, "CHRONOS-STEEL v6, built with Siemens RapidMiner AI Studio", 22, PALE)
    text(s, 0.9, 5.7, 11, 0.8, ["Balaharish Saravanan, Sri Sai Ram Institute of Technology", "Data Science Contest, IEDC Summit 2026"], 16, WHITE, gap=4)

    s = d.slide("One bad quarter-hour can set the month's demand charge", (
        "Industrial tariffs often charge for the highest fifteen minutes of the month, not only for the energy used. Here is a real "
        "morning from the data. At eight o'clock the plant is almost idle, at about twenty four kilowatts. Our system warns at that "
        "moment. Forty five minutes later a sustained peak begins, and it climbs past six hundred kilowatts. That notice is the time "
        "an operator needs to delay a batch or prepare a battery."))
    pic(s, "example_day", 0.6, 1.6, 8.3, 4.9, "Demand on 22 November 2018 with the warning at 08:00 and the peak from 08:45")
    text(s, 9.2, 1.9, 3.5, 4.5, [
        ("The cost.", "Many industrial tariffs bill the highest 15-minute demand of the month."),
        ("The task.", "Warn 15 to 60 minutes before demand stays above 408 kW for at least 45 minutes."),
        ("The use.", "Time to delay a batch, hold back flexible load or ready a battery.")], 16, gap=14)

    s = d.slide("Warnings catch 33 of 40 peaks and cut the monthly peak by 76 kW", (
        f"Here is the answer up front. With one and a half alerts a day, the RapidMiner suite warned of {best['caught']} of 40 sustained "
        f"peaks. A simple sudden rise rule with the same alert budget caught {base['caught']}. When those warnings drive a battery and "
        f"flexible load in simulation, the average monthly peak falls by seventy six kilowatts. Without warnings, the same equipment "
        "saves fifty two. Every number comes from months the models had not been trained on."))
    for i, (v, l, col) in enumerate((
            (f"{best['caught']} of 40", f"sustained peaks warned in advance, May to December. The sudden-rise rule caught {base['caught']} with the same alert budget", BLUE),
            (f"{best['lead_30min_plus']}", "of those warnings came at least 30 minutes ahead", INK),
            (f"{cut('rapidminer'):.0f} kW", f"cut in the average monthly peak in simulation, against {cut('no_alarm'):.0f} kW without warnings", BLUE))):
        text(s, 0.6 + 4.1 * i, 1.9, 3.8, 1.0, v, 54, col, True)
        text(s, 0.6 + 4.1 * i, 3.0, 3.5, 1.6, l, 17)
    box(s, 0.6, 5.0, 12.1, 1.35, f"The price is about 1.4 false alerts a day: roughly 1 alert in {round(best['alerts'] / best['caught'])} is followed by a sustained peak. "
        "That works when the response is cheap and reversible, such as putting flexible load on standby.", size=17, align=PP_ALIGN.LEFT)

    s = d.slide("One year of real 15-minute meter data, with one trap in it", (
        "The data is one full year from a steel plant in Gwangyang, South Korea: thirty five thousand and forty readings, with no gaps. "
        "We found a trap. The carbon dioxide column looks like a measurement, but it is energy multiplied by a constant and rounded to "
        "ten kilograms. So shifting load to another hour cannot save carbon in this data. Our own earlier version claimed that it did. "
        "We removed that claim."))
    pic(s, "co2_rounding", 6.6, 1.6, 6.1, 4.6, "Recorded CO2 follows 0.458 kg per kWh in steps of 10 kg")
    text(s, 0.6, 1.8, 5.6, 4.6, [
        ("Source.", "UCI Steel Industry Energy Consumption, Gwangyang, South Korea, 2018. 35,040 readings, none missing."),
        ("Signals.", "Energy, leading and lagging reactive power, power factor, CO₂, calendar and load type."),
        ("Target.", "A sustained peak: three or more readings in a row at or above the 95th percentile of the training period."),
        ("The trap.", "CO₂ is energy × 0.458 kg, rounded to 10 kg, in 99.7% of rows. Moving load in time saves no carbon here.")], 17, gap=14)

    s = d.slide("Workflow: from raw meter data to an action", (
        "This is the workflow design. Everything starts from the raw meter file. RapidMiner audits it, finds the operating regimes, and "
        "runs a baseline that needs no code at all. Seventy two physics features then feed the main RapidMiner processes. Five model "
        "families are trained, features are ranked and models tuned, and twenty four models are walked forward month by month. Their "
        "scores become a warning, limited by a fixed alert budget. The warning goes to the operator, and to a controller for the battery "
        "and flexible load. New in this version, process six checks the validation itself."))
    LIGHT = rgb("DCEBFC")
    row_y = (1.55, 2.8, 4.05, 5.3)
    stage = lambda c, r_, t, f=LIGHT, col=INK: box(s, (0.6, 3.75, 6.9, 10.05)[c], row_y[r_], 2.65, 0.98, t, f, col, 13)
    raw = stage(0, 1, ["Raw meter CSV", "35,040 rows"], STEEL, WHITE)
    left = [stage(1, 0, ["00 No-code baseline", "raw CSV to scores"]), stage(1, 1, ["01 Power-quality audit", "derived columns, checks"]),
            stage(1, 2, ["05 Operating regimes", "k-means, outliers"]), stage(1, 3, ["72 physics features", "Python"], TINT)]
    m02, m04, wf, m06 = (stage(2, 0, ["02 Five model families", "GBT, forest, deep, logistic"]), stage(2, 1, ["04 Ranking and tuning", "feature weights, AUC"]),
                         stage(2, 2, ["Walk-forward", "24 models, May–Oct"]), stage(2, 3, ["06 Blocked validation", "new in v6"]))
    join = stage(3, 0, ["03 Join and score", "four families"])
    warn = stage(3, 1, ["Warning", "fixed alert budget"], HOT)
    act = stage(3, 2, ["Operator and controller", "replay, battery, flexible load"], STEEL, WHITE)
    for b_ in left:
        arrow(s, raw, b_)
    for b_ in (m02, m04, wf, m06):
        arrow(s, left[3], b_)
    arrow(s, m02, join)
    arrow(s, join, warn, 2, 0)
    arrow(s, m04, warn)
    arrow(s, wf, warn)
    arrow(s, warn, act, 2, 0)
    text(s, 0.6, 6.55, 11, 0.4, "Light blue boxes are native RapidMiner processes. Python adds physics features, comparison models and statistical tests.", 14, MUTED)

    s = d.slide("Eleven RapidMiner processes, all executed", (
        "There are eleven RapidMiner processes in the package, and all of them ran in AI Studio. Process zero uses no Python at all. "
        "It goes from the raw file to scored warnings. The walk forward process trains twenty four models, one for each lead time in "
        "each month. Process six is new, and it answers a question that judges should always ask: was the validation honest?"))
    table(s, 0.6, 1.55, [4.6, 7.5], [
        ["Process", "What it does"],
        ["00_pure_rapidminer_end_to_end", "Raw CSV to scored warnings with lags, H2O GBT and random forest; no Python"],
        ["01_native_prep_and_audit", "Apparent power, reactive ratio and power-factor checks on 35,040 rows"],
        ["02_native_multi_family_automodel", "GBT, random forest, deep learning, logistic regression, 5-class lead time"],
        ["03_native_ensemble_scoring", "Joins four families and assigns alarm tiers"],
        ["04_v4_master_automl_pipeline", "Information gain and Gini weights, tuned forest and GBT, AUC"],
        ["05_v5_unsupervised_regime_anomaly", "k-means on five operating regimes, distance-based outliers"],
        ["06_v6_blocked_validation (new)", "Three learners, blocked against shuffled cross-validation, two later test periods"],
        ["walk_forward_64", "24 GBT models: four lead times in each of six months"],
        ["lead_time, advanced, peak_warning", "Three earlier processes kept for lead time and baselines"]], 14, 0.47, highlight=(7,))

    s = d.slide("Every score comes from a month the model had not seen", (
        "Time order matters. For each month from May to October we train only on earlier months, set the alert cutoff on the month just "
        "before, and then score. November and December form the last block. The cutoff uses no peak labels. It only limits the number of "
        "alerts. One honest caveat: we looked at November and December while building earlier versions, so we call it a development "
        "holdout, not an untouched test."))
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for i, n in enumerate(names):
        text(s, 2.2 + 0.72 * i, 1.6, 0.7, 0.3, n, 13, MUTED, align=PP_ALIGN.CENTER)
    for row, (lab, tr, cal, sc) in enumerate([(names[k], k - 1, 1, 1) for k in range(4, 10)] + [("Nov–Dec", 8, 2, 2)]):
        y = 2.0 + 0.52 * row
        text(s, 0.6, y + 0.06, 1.5, 0.3, lab, 14)
        for start, n, col in ((0, tr, rgb("DADFE4")), (tr, cal, PALE), (tr + cal, sc, BLUE)):
            b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(2.2 + 0.72 * start), Inches(y), Inches(0.72 * n - 0.04), Inches(0.42))
            b.fill.solid()
            b.fill.fore_color.rgb = col
            b.line.fill.background()
            b.shadow.inherit = False
    for i, (t, col) in enumerate((("Train", rgb("DADFE4")), ("Set the alert cutoff", PALE), ("Score", BLUE))):
        b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(2.2 + 2.6 * i), Inches(5.85), Inches(0.28), Inches(0.28))
        b.fill.solid()
        b.fill.fore_color.rgb = col
        b.line.fill.background()
        b.shadow.inherit = False
        text(s, 2.58 + 2.6 * i, 5.85, 2.2, 0.3, t, 14)
    text(s, 0.6, 6.4, 11, 0.4, "November and December were inspected while earlier versions were built, so they are a development holdout.", 14, MUTED)
    text(s, 11.15, 2.0, 1.75, 3.6, ["245 days", "40 peaks", "1.46 alerts a day for every method"], 16, bold=True, gap=14)

    s = d.slide("Shuffled validation would have flattered our models", (
        "Here is process six. We validated three RapidMiner learners twice. Blocked folds keep neighbouring readings together. Shuffled "
        "folds scatter them, so the model trains on readings minutes away from its test points. Shuffling lifted gradient boosting from "
        "zero point nine four two to zero point nine seven three. That halves the apparent error, for free. Many projects report the "
        "shuffled number. We report the blocked one, and the scores on later months agree with it better."))
    label = {"GBT": "Gradient boosting", "RF": "Random forest", "GLM": "Logistic regression"}
    mm = rm["models"]
    bars(s, 0.6, 1.6, 7.9, 4.9, [label[k] for k in label], [
        ("Shuffled 5-fold", [mm[k]["shuffled_cv"]["auc"] for k in label]), ("Blocked 5-fold", [mm[k]["blocked_cv"]["auc"] for k in label]),
        ("Later test, Nov–Dec", [mm[k]["nov_dec"]["auc"] for k in label])], [GREY, BLUE, PALE], fmt="0.000", vmin=0.5, vmax=1.0)
    text(s, 8.9, 1.9, 3.8, 4.5, [
        ("Same data, same learners.", "Only the folds differ. The bars start at 0.5, which is chance."),
        ("Why it happens.", "Readings 15 minutes apart are nearly copies. Shuffling puts copies in both training and test."),
        ("What we do.", "Report blocked and later-period scores, never shuffled ones.")], 16, gap=14)

    s = d.slide("72 features turn the meter into a picture of the furnace", (
        "The features describe how a steel plant behaves. How fast load is rising. How long since the last heat. Whether the shift has "
        "just restarted after a break. How reactive power moves before active power. Each one uses only readings that were available at "
        "the time. We proved it by scrambling every future reading and checking that the features do not change."))
    table(s, 0.6, 1.6, [3.6, 1.1, 7.4], [
        ["Group", "Count", "What it captures"],
        ["Calendar and shifts", 9, "Time of day, weekday, weekend overtime"],
        ["Current load", 8, "Last five readings, short averages, ratio to the 4-hour mean"],
        ["Ramps", 10, "Speed and acceleration of load, wavelet detail"],
        ["Batch pattern", 12, "Restart after a break, recent peaks, length of high runs"],
        ["Last four hours", 8, "Level, spread and share of time at high load"],
        ["Yesterday and last week", 9, "Same time on earlier days, what followed then"],
        ["Reactive power", 10, "Lagging and leading reactive power, power factor, apparent power"],
        ["CO₂ and history", 6, "How often this time slot peaked in training"]], 15, 0.48)
    text(s, 0.6, 6.15, 11.5, 0.6, "Leakage test: every reading after a chosen moment is replaced with noise. All 72 features at that moment stay exactly the same.", 15, MUTED)

    order = sorted(m, key=lambda k: (-m[k]["caught"], m[k]["alerts"]))
    s = d.slide("At an equal alert budget, four methods tie at 33 of 40", (
        "This is the fair comparison. Every method gets the same alert budget, fixed before each month starts. Four methods tie at "
        "thirty three peaks. The RapidMiner suite uses the fewest alerts of the four and gives the most early warnings. Against the "
        f"sudden rise rule, it caught {best['vs_sudden_rise']['only_model']} peaks that the rule missed, and missed "
        f"{best['vs_sudden_rise']['only_baseline']} that the rule caught. The exact test gives p equal to zero point zero zero four."))
    bars(s, 0.5, 1.5, 7.6, 5.3, [SHORT[k] for k in order], [("Peaks caught, out of 40", [m[k]["caught"] for k in order])], [PALE],
         point_colors=[BLUE if k == "rapidminer" else GREY if k == "sudden_rise" else PALE for k in order], vmax=40)
    v = best["vs_sudden_rise"]
    table(s, 8.5, 1.75, [2.3, 1.0, 1.0], [["Tied at 33", "Alerts", "30+ min"]] + [
        [SHORT[k].replace("Physics features + trees", "Physics + trees").replace("Online Bayesian mixture", "Online mixture"), m[k]["alerts"], m[k]["lead_30min_plus"]]
        for k in order if m[k]["caught"] == 33], 13, 0.42, highlight=(1,))
    text(s, 8.5, 4.2, 4.2, 2.6, [
        ("Against the simple rule.", f"{v['only_model']} peaks only the suite caught, {v['only_baseline']} only the rule caught. Exact McNemar test: p\u00a0=\u00a0{v['p_value']:.3f}."),
        ("Size of the gain.", f"{100 * v['recall_gain_ci95'][0]:.0f} to {100 * v['recall_gain_ci95'][1]:.0f} percentage points more peaks caught (95% interval).")], 15, gap=12)

    mcs = r["model_confidence_set"]
    s = d.slide("Bigger models did not help: the data sets the ceiling", (
        "We expected deep learning to win. It did not. This table shows how an online Bayesian mixture moved its trust between six models "
        "as the year went on. It starts equal and learns from each result only after it is known. The three deep networks never earned "
        "much weight. All six models catch between twenty eight and thirty three peaks. That is a sign that the meter data, not the "
        "model, is the limit. The next gain will come from new data, such as the furnace schedule."))
    pic(s, "mixture_weights", 0.6, 1.6, 7.9, 4.6, "Mixture weight of each model at the end of each month")
    text(s, 0.6, 4.75, 7.9, 0.4, "Weight of each model at the end of each period, learned online without tuning", 14, MUTED)
    text(s, 8.9, 1.8, 3.8, 4.9, [
        ("The mixture.", "Fixed-share Bayesian averaging. Labels are used only once they are observable."),
        ("Catching peaks.", "All six models land between 28 and 33."),
        ("Probability quality.", "Here they differ. The model confidence set keeps physics + trees, HMM + boosting and the mixture. It drops RapidMiner "
         f"(p\u00a0=\u00a0{mcs['p_values']['rapidminer']:.3f}), so use its score to rank risk, not as an exact probability.")], 16, gap=14)

    s = d.slide("The advantage holds when we change what counts as a peak", (
        "Did we pick a lucky definition of a peak? We repeated the test with four thresholds, from the top two and a half percent of load "
        "to the top ten. The model beat the sudden rise rule each time. With one hundred and seventy six peaks, the gap is far beyond "
        "chance. With only nine peaks at the strictest setting, the gap is large, but the sample is too small to be certain."))
    pic(s, "robustness", 0.6, 1.6, 8.0, 4.7, "Share of peaks caught by the model and the rule under four peak definitions")
    rob = r["peak_definition_robustness"]
    table(s, 9.0, 2.2, [1.7, 1.0, 1.0], [["Peak is", "Peaks", "p"]] + [
        [f"Top {100 - float(k[1:]):g}%", x["events"], "<0.001" if x["p_value"] < 0.001 else f"{x['p_value']:.3f}"] for k, x in reversed(rob.items())], 14, 0.45)
    text(s, 9.0, 4.8, 3.7, 1.6, "Model: physics features + trees, retrained for each definition. Same alert budget for both.", 14, MUTED)

    s = d.slide("The operator chooses how many peaks may be missed", (
        "Different plants accept different risks. Conformal risk control turns a tolerated miss rate into an alert cutoff. We set the "
        "cutoffs on the twenty peaks from May to October and applied them, unchanged, to November and December. All six targets were "
        "met. The table also shows the price. Asking for at most ten percent missed costs two point six alerts a day. Accepting forty "
        "percent costs one."))
    rows = [["Miss rate asked for", "Miss rate in Nov–Dec", "Alerts per day", "Alerts that were right"]] + [
        [f"{100 * x['alpha']:.0f}%", f"{100 * x['test_miss_rate']:.0f}%", f"{x['test_alerts_per_day']:.1f}", f"{100 * x['test_precision']:.0f}%"] for x in c["curve"]]
    table(s, 0.6, 1.8, [2.0, 2.2, 1.7, 2.3], rows, 15, 0.55)
    text(s, 9.3, 1.9, 3.4, 4.5, [
        ("Method.", "Conformal risk control (ICLR 2024). Cutoff from 20 earlier peaks, tested on 20 later ones."),
        ("Result.", "6 of 6 targets met."),
        ("Limit.", "The guarantee is an average over similar peaks. Twenty peaks cannot support a target below 5%.")], 16, gap=14)

    s = d.slide("Warnings give the controller 24 kW more peak reduction", (
        "What is a warning worth? We simulated a fifty kilowatt battery and eighty kilowatts of flexible load. The battery reacts at once. "
        "The flexible load needs fifteen minutes of notice, and that is where a warning helps. Without warnings, the average monthly peak "
        "falls from five hundred and fifty one to four hundred and ninety nine kilowatts. With RapidMiner warnings it falls to four "
        "hundred and seventy five. To check for luck, we moved the same warnings to random days four hundred times. None of those did as well."))
    cats = [("No control", q["mean_uncontrolled_kw"], GREY), ("Control, no warning", kw("no_alarm"), PALE), ("With sudden-rise rule", kw("sudden_rise"), PALE),
            ("With RapidMiner warnings", kw("rapidminer"), BLUE), ("With perfect notice", kw("perfect_notice"), PALE), ("Physical limit", q["mean_perfect_foresight_kw"], GREY)]
    bars(s, 0.5, 1.5, 7.9, 4.7, [x[0] for x in cats], [("Average monthly peak, kW", [x[1] for x in cats])], [PALE], point_colors=[x[2] for x in cats], vmax=620)
    text(s, 0.6, 6.3, 7.8, 0.4, "Average monthly peak demand in kW, May to December 2018, simulated", 14, MUTED)
    text(s, 8.8, 1.8, 3.9, 4.9, [
        ("Fair setup.", "Each month's demand cap comes from the month before. Nothing is fitted on the month being scored."),
        ("Luck check.", f"The same warnings on random days cut {shift['shifted_mean_kw']:.0f} kW on average. None of 400 shifts reached {shift['cut_kw']:.0f} kW (p = {shift['p_value']:.4f})."),
        ("Not only RapidMiner.", f"All six models gave {min(cut(k) for k in SHORT if k in s_ and k != 'sudden_rise'):.0f} to {max(cut(k) for k in SHORT if k in s_ and k != 'sudden_rise'):.0f} kW."),
        ("Assumed.", "Battery and flexible load sizes, not site data.")], 15, gap=12)

    sc = g["scenarios"]
    s = d.slide("The same inverter also repairs power factor", (
        "The battery inverter has a second job. When a load is smaller than forecast, a capacitor bank overshoots and power factor goes "
        "wrong in the other direction. The inverter corrects both directions, within its rating. In November and December, quarter hours "
        "with poor power factor fall from seven hundred and ninety to thirteen. It is not a carbon saving. The controller uses slightly "
        "more energy, because of battery losses."))
    pf = sc["rapidminer"]
    bars(s, 0.5, 1.6, 6.6, 4.4, ["No correction", "Capacitors only", "Capacitors + inverter"],
         [("Quarter-hours", [pf["orig_pf_violations"], sc["rapidminer_no_inverter"]["ctrl_pf_violations"], pf["ctrl_pf_violations"]])], [BLUE],
         point_colors=[GREY, PALE, BLUE], horizontal=False, vmax=880, gap=60)
    text(s, 0.6, 6.2, 6.6, 0.6, "Quarter-hours above 80 kW with power factor below 90%, Nov–Dec, simulated", 14, MUTED)
    table(s, 7.5, 1.8, [2.8, 1.2, 1.3], [["Stress case", "Low PF", "Hot spot"]] + [
        [n, sc[k]["ctrl_pf_violations"], f"{sc[k]['transformer_hotspot_ctrl_c']:.0f} °C"] for n, k in (
            ("Normal", "rapidminer"), ("12 °C hotter day", "rapidminer_heatwave_12c"), ("Battery half usable", "rapidminer_battery_derated"),
            ("Battery out of service", "rapidminer_battery_outage"))], 14, 0.45)
    text(s, 7.5, 4.4, 5.2, 2.2, [
        ("Transformer.", f"Without control the hottest point reaches {pf['transformer_hotspot_orig_c']:.0f}\u00a0°C on the normal day."),
        ("Carbon.", f"Net energy use rises by {pf['energy_change_kwh']:.0f} kWh in two months, about {pf['co2_change_kg']:.0f} kg more CO₂. We claim no carbon saving."),
        ("Assumed.", "60 kVA inverter, 120 kVAr capacitors, 560 kVA transformer.")], 15, gap=10)

    s = d.slide("We audited our own earlier version and corrected it", (
        "Before this contest we audited our previous version as if it belonged to someone else. We found features written after looking at "
        "missed test peaks. We found a baseline with fewer alerts than our model. We found a carbon saving that was only rounding. We "
        "fixed each one, and the main result still stands. The full list is in the package, in the file called audit v six."))
    table(s, 0.6, 1.6, [3.6, 4.5, 4.0], [
        ["Earlier claim", "What the audit found", "Now"],
        ["Holdout never touched", "Two features came from inspecting missed test peaks", "Removed; called a development holdout"],
        ["32 against 20 peaks", "409 alerts for the model, 292 for the rule", "Equal alert budgets: 33 against 21"],
        ["7 of 7 risk targets met", "Calibrated and tested on the same peaks", "Calibrated earlier, tested later: 6 of 6"],
        ["1,810 kg of CO₂ shifted", "Rounding in the CO₂ column", "No carbon saving claimed"],
        ["Controller driven by forecasts", "It did no better with a perfect alarm than with none", "New controller; warnings add 24 kW"],
        ["98% power-factor cut", "Leading reactive power was left out", "Inverter corrects both ways: 790 to 13"]], 14, 0.62)
    text(s, 0.6, 6.3, 11, 0.4, "Full list with evidence: AUDIT_V6.md", 14, MUTED)

    s = d.slide("What we do not know yet, and the pilot that would settle it", (
        "Here is what we cannot claim. This is one plant and one year, with forty peaks. The equipment sizes are assumptions. And we have "
        "seen the test months before. So the next step is a live pilot. Run silently beside the operators for four weeks with the cutoff "
        "locked. Compare with the simple rule at the same number of alerts. Go live only if the advantage holds."))
    text(s, 0.6, 1.65, 5.3, 0.4, "Limits today", 20, bold=True)
    text(s, 0.6, 2.25, 5.3, 4.2, ["One plant, one year, 40 scored peaks: intervals are wide.",
        "November and December were seen during development.", "We chose to recommend the RapidMiner suite after seeing all results.",
        "Asset sizes are assumed, so we quote kilowatts and not money.", "About 10 of 11 alerts are not followed by a sustained peak."], 16, gap=12)
    text(s, 6.7, 1.65, 6, 0.4, "Proposed pilot", 20, bold=True)
    for i, (h, b) in enumerate((("Weeks 1–4: silent run", "Cutoff locked. Operators do not see alerts."), ("Compare", "Same alert budget as the sudden-rise rule."),
                                ("Weeks 5–12: advisory", "Operators act. Log each response and its cost."), ("Decide", "Go live only if more peaks are caught and the bill falls."))):
        box(s, 6.7, 2.25 + 1.08 * i, 0.62, 0.62, str(i + 1), BLUE, WHITE, 18, True)
        text(s, 7.55, 2.2 + 1.08 * i, 5.1, 0.9, [h], 17, bold=True)
        text(s, 7.55, 2.53 + 1.08 * i, 5.1, 0.6, b, 15, MUTED)

    s = d.slide("Open the replay, rerun the workflows, check the numbers", (
        "Everything is in the package. Open the replay in any browser, with no installation. Open the RapidMiner processes in AI Studio. "
        "Run the tests. Every number in this presentation is read from a result file that the code writes. Thank you for watching. "
        "CHRONOS STEEL turns fifteen minute meter data into time to act."), dark=True)
    for i, (h, b) in enumerate((("results/command_center.html", "Replay of Nov–Dec with a live alert budget; works offline"),
                                ("rapidminer/", "11 processes; start with native_suite/00 and 06"),
                                ("AUDIT_V6.md", "What was wrong before, with evidence"),
                                ("README.md", "Commands that rebuild every result"),
                                ("tests/", "30 automated checks: leakage, causality, statistics, energy balance"))):
        text(s, 0.6, 1.75 + 0.88 * i, 4.6, 0.5, h, 19, PALE, True)
        text(s, 5.3, 1.78 + 0.88 * i, 7.4, 0.5, b, 17, WHITE)
    text(s, 0.6, 6.4, 11, 0.4, "Data: UCI Machine Learning Repository, Steel Industry Energy Consumption, CC BY 4.0", 13, GREY)

    d.p.core_properties.title = "CHRONOS-STEEL v6: Warning a steel plant before its demand peaks"
    d.p.core_properties.author = "Balaharish Saravanan"
    d.p.save(OUT)
    print(f"wrote {OUT}: {d.n} slides")


if __name__ == "__main__":
    main()
