#!/usr/bin/env python3
"""Derive the frontend conformance rule's line from a run's arrays.

The conformance harness compares a frontend's log-mel against the exact
float64 reference by per-band relative Frobenius error, restated here: for
every band,

    ||candidate - reference|| / (||reference|| + 1e-8)

over the frames compared, where the norm runs across the frame axis. The
harness's percentiles are numpy's default linear interpolation, so the P50,
P95, P99 and P100 this script prints are the harness's own figures.

The candidate and the baseline are the two frontends compared against the
same exact reference; the baseline is the standard's own output. Inputs are
numpy arrays in the ``(1, bands, frames)`` or ``(bands, frames)`` layout.

With ``--padding-first-frame N`` the frames ``[0, N)`` are the content and
the frames ``[N, frames)`` are the padded region. The report then adds the
content-frame percentiles for each arm, the padded region's offset (the
minimum and maximum of candidate minus reference over every band and
frame), the median band's share of its squared error that falls in the
padding region, and each arm's per-band error with its floor error removed:
the squared error of the exactly-floor reference elements (which carry only
the arm's padding offset) is dropped from the content numerator, and the
denominator is the reference's norm over all frames.

Every arm is then broken down by the exact reference's value over the
content frames: the share of elements, the root-mean-square error and the
maximum absolute error of each class, and the reference's lowest and
highest value. The report ends with the rule's verdict for the limits
given: the candidate's P50 (all frames) at most ``ratio_limit`` times the
baseline's P50 and at most ``candidate_p50_limit``, with no NaN or Inf in
the candidate.

No device, model or framework is read: only the three committed arrays.
"""

import argparse
import sys

import numpy as np

#: The harness's RFE denominator epsilon (`crates/colcheia-whisper-harness/src/bin/conform.rs`).
RFE_EPSILON = 1e-8
#: The harness's percentiles, in report order.
PERCENTILE_LABELS = ("P50", "P95", "P99", "P100")
PERCENTILES = (50.0, 95.0, 99.0, 100.0)


def load_array(path):
    """Load one array in the ``(1, bands, frames)`` or ``(bands, frames)`` layout."""
    array = np.load(path, allow_pickle=False)
    if array.ndim == 3:
        if array.shape[0] != 1:
            raise ValueError(
                f"{path}: expected a (1, bands, frames) or (bands, frames) array, "
                f"found shape {array.shape}"
            )
        array = array[0]
    elif array.ndim != 2:
        raise ValueError(
            f"{path}: expected a (1, bands, frames) or (bands, frames) array, "
            f"found shape {array.shape}"
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{path}: the array has an empty axis, shape {array.shape}")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{path}: expected a floating-point array, found {array.dtype}")
    return array.astype(np.float64, copy=False)


def per_band_error(candidate, reference):
    """The harness's per-band RFE: ``||c - r|| / (||r|| + 1e-8)`` across frames."""
    difference = candidate - reference
    numerator = np.sqrt(np.sum(difference * difference, axis=1))
    denominator = np.sqrt(np.sum(reference * reference, axis=1)) + RFE_EPSILON
    return numerator / denominator


def percentiles(values):
    """``[P50, P95, P99, P100]`` with numpy's default linear interpolation."""
    return [float(np.percentile(values, q)) for q in PERCENTILES]


def median_band(values):
    """The band at the upper median rank of ``values`` (a band, not an average)."""
    order = np.argsort(values, kind="stable")
    return int(order[len(order) // 2])


def class_table(candidate, reference, floor):
    """Absolute error by class of the reference's value: share, RMS and maximum."""
    difference = candidate - reference
    squared = difference * difference
    absolute = np.abs(difference)
    classes = (
        ("above 0.5", reference > 0.5),
        ("0 to 0.5", (reference >= 0.0) & (reference <= 0.5)),
        ("-0.5 to 0", (reference < 0.0) & (reference >= -0.5)),
        ("below -0.5, not the floor", (reference < -0.5) & (reference != floor)),
        ("exactly at the floor", reference == floor),
    )
    rows = []
    for name, mask in classes:
        count = int(np.count_nonzero(mask))
        if count:
            rms = float(np.sqrt(np.mean(squared[mask])))
            maximum = float(np.max(absolute[mask]))
        else:
            rms = float("nan")
            maximum = float("nan")
        rows.append(
            {
                "class": name,
                "elements": count,
                "share": count / reference.size,
                "rms": rms,
                "max": maximum,
            }
        )
    return rows


def derive(candidate, reference, baseline, padding_first_frame=None):
    """Compute every figure the report carries from the three arrays."""
    if candidate.shape != reference.shape or baseline.shape != reference.shape:
        raise ValueError(
            "the candidate, reference and baseline must share one shape, found "
            f"{candidate.shape}, {reference.shape} and {baseline.shape}"
        )
    bands, frames = reference.shape
    result = {"bands": bands, "frames": frames, "arms": {}}
    for name, arm in (("candidate", candidate), ("baseline", baseline)):
        result["arms"][name] = {"all": percentiles(per_band_error(arm, reference))}
    result["nonfinite"] = {
        "nan": int(np.count_nonzero(np.isnan(candidate))),
        "inf": int(np.count_nonzero(np.isinf(candidate))),
    }
    result["reference_lowest"] = float(np.min(reference))
    result["reference_highest"] = float(np.max(reference))

    if padding_first_frame is not None:
        first = int(padding_first_frame)
        if not 0 < first < frames:
            raise ValueError(
                f"--padding-first-frame {first} must fall inside the frame axis "
                f"(0 < N < {frames})"
            )
        result["padding_first_frame"] = first
        floor = float(np.min(reference))
        floor_mask = reference == floor
        result["content"] = {}
        result["floor_removed"] = {}
        for name, arm in (("candidate", candidate), ("baseline", baseline)):
            arm_result = result["arms"][name]
            arm_result["content"] = percentiles(per_band_error(arm[:, :first], reference[:, :first]))
            offset = arm[:, first:] - reference[:, first:]
            arm_result["padding_offset"] = [float(np.min(offset)), float(np.max(offset))]
            error = per_band_error(arm, reference)
            band = median_band(error)
            squared = (arm - reference) ** 2
            total = float(np.sum(squared[band]))
            padded = float(np.sum(squared[band, first:]))
            arm_result["median_band"] = band
            arm_result["median_band_padding_share"] = padded / total if total else float("nan")
            arm_result["floor_offset"] = float(np.mean(offset))
            # The floor error removed: the exactly-floor reference elements carry
            # only the arm's padding offset; drop their squared error from the
            # content numerator and keep the full-frame denominator.
            content_squared = squared[:, :first]
            floor_squared = np.sum(content_squared * floor_mask[:, :first], axis=1)
            numerator = np.sqrt(np.maximum(np.sum(content_squared, axis=1) - floor_squared, 0.0))
            denominator = np.sqrt(np.sum(reference * reference, axis=1)) + RFE_EPSILON
            result["floor_removed"][name] = percentiles(numerator / denominator)
        result["floor_removed"]["ratio"] = (
            result["floor_removed"]["candidate"][0] / result["floor_removed"]["baseline"][0]
            if result["floor_removed"]["baseline"][0]
            else float("nan")
        )
        result["content_ratio"] = (
            result["arms"]["candidate"]["content"][0] / result["arms"]["baseline"]["content"][0]
        )
        result["classes"] = {
            name: class_table(arm[:, :first], reference[:, :first], result["reference_lowest"])
            for name, arm in (("candidate", candidate), ("baseline", baseline))
        }
    return result


def render(result, candidate_path, reference_path, baseline_path):
    """Render the report as one line per figure."""
    lines = ["arrays:"]
    for name, path in (
        ("candidate", candidate_path),
        ("reference", reference_path),
        ("baseline", baseline_path),
    ):
        lines.append(f"  {name}: {path}")
    lines.append(f"  bands {result['bands']} x frames {result['frames']}")
    lines.append("")
    lines.append(f"all frames ({result['bands']} bands x {result['frames']} frames):")
    for name in ("candidate", "baseline"):
        p = result["arms"][name]["all"]
        lines.append(
            f"  {name}: P50 {p[0]:.6e}  P95 {p[1]:.6e}  P99 {p[2]:.6e}  P100 {p[3]:.6e}"
        )
    if "padding_first_frame" in result:
        first = result["padding_first_frame"]
        lines.append("")
        lines.append(f"content frames (0 to {first}):")
        for name in ("candidate", "baseline"):
            p = result["arms"][name]["content"]
            lines.append(
                f"  {name}: P50 {p[0]:.6e}  P95 {p[1]:.6e}  P99 {p[2]:.6e}  P100 {p[3]:.6e}"
            )
        lines.append(f"  ratio of P50s: {result['content_ratio']:.6f}")
        lines.append("")
        lines.append(f"padding region ({first} to {result['frames']}):")
        for name in ("candidate", "baseline"):
            arm = result["arms"][name]
            lines.append(
                f"  {name}: offset min {arm['padding_offset'][0]:.6e}  "
                f"max {arm['padding_offset'][1]:.6e}  "
                f"median band {arm['median_band']} padding share of squared error "
                f"{arm['median_band_padding_share']:.6f}"
            )
        lines.append("")
        lines.append(f"floor error removed (content numerator, full denominator):")
        for name in ("candidate", "baseline"):
            arm = result["arms"][name]
            p = result["floor_removed"][name]
            lines.append(
                f"  {name}: floor offset {arm['floor_offset']:.6e}  "
                f"P50 {p[0]:.6e}  P95 {p[1]:.6e}  P99 {p[2]:.6e}  P100 {p[3]:.6e}"
            )
        lines.append(f"  ratio of P50s: {result['floor_removed']['ratio']:.6f}")
        lines.append("")
        lines.append("absolute error by class of reference value (content frames):")
        lines.append(
            "  class                          share   candidate RMS   candidate max   "
            "baseline RMS   baseline max"
        )
        for candidate_row, baseline_row in zip(
            result["classes"]["candidate"], result["classes"]["baseline"]
        ):
            lines.append(
                f"  {candidate_row['class']:<30} {candidate_row['share'] * 100.0:5.1f}%   "
                f"{candidate_row['rms']:.6e}     {candidate_row['max']:.6e}      "
                f"{baseline_row['rms']:.6e}     {baseline_row['max']:.6e}"
            )
    lines.append("")
    lines.append(
        f"reference values: lowest {result['reference_lowest']:.6e}  "
        f"highest {result['reference_highest']:.6e}"
    )
    lines.append(
        f"non-finite: candidate {result['nonfinite']['nan']} NaN, "
        f"{result['nonfinite']['inf']} Inf"
    )
    lines.append("")
    lines.append("rule:")
    return lines


def verdict(result, ratio_limit, candidate_p50_limit):
    """The rule's conditions and verdict for the limits given."""
    candidate_p50 = result["arms"]["candidate"]["all"][0]
    baseline_p50 = result["arms"]["baseline"]["all"][0]
    ratio = candidate_p50 / baseline_p50 if baseline_p50 else float("nan")
    ratio_pass = candidate_p50 <= ratio_limit * baseline_p50
    cap_pass = candidate_p50 <= candidate_p50_limit
    nonfinite_pass = result["nonfinite"]["nan"] == 0 and result["nonfinite"]["inf"] == 0
    lines = [
        f"  ratio limit: {ratio_limit}",
        f"  candidate P50 limit: {candidate_p50_limit}",
        f"  candidate P50 {candidate_p50:.6e} vs baseline P50 {baseline_p50:.6e}: "
        f"ratio {ratio:.6f}",
        f"  ratio condition (candidate P50 at most {ratio_limit:g} x baseline P50): "
        f"{'pass' if ratio_pass else 'fail'}",
        f"  candidate P50 cap condition (candidate P50 at most {candidate_p50_limit:g}): "
        f"{'pass' if cap_pass else 'fail'}",
        f"  non-finite condition (no NaN or Inf): {'pass' if nonfinite_pass else 'fail'}",
        f"  rule verdict: {'PASS' if ratio_pass and cap_pass and nonfinite_pass else 'FAIL'}",
    ]
    return lines, ratio_pass and cap_pass and nonfinite_pass


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Derive the frontend conformance rule's line from a run's arrays."
    )
    parser.add_argument("candidate", help="the engine's float32 output (.npy)")
    parser.add_argument("reference", help="the exact float64 reference (.npy)")
    parser.add_argument("baseline", help="the standard's float32 output (.npy)")
    parser.add_argument("--padding-first-frame", type=int, default=None)
    parser.add_argument("--ratio-limit", type=float, default=2.5)
    parser.add_argument("--candidate-p50-limit", type=float, default=1e-5)
    arguments = parser.parse_args(argv)
    try:
        candidate = load_array(arguments.candidate)
        reference = load_array(arguments.reference)
        baseline = load_array(arguments.baseline)
        result = derive(candidate, reference, baseline, arguments.padding_first_frame)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    lines = render(
        result, arguments.candidate, arguments.reference, arguments.baseline
    )
    rule_lines, _ = verdict(result, arguments.ratio_limit, arguments.candidate_p50_limit)
    print("\n".join(lines + rule_lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
