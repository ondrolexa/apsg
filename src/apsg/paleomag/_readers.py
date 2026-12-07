"""Format dispatch for paleomagnetic data files.

Every reader returns a list of ``Specimen``, as the instrument formats (2G,
JR6, ...) hold several specimens per file. ``Specimen.from_file`` and
``Sample.from_file`` / ``Sample.from_directory`` go through here.
"""

import re
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

from apsg.math._vector import Vector3
from apsg.paleomag._specimen import (
    DemagStep,
    Specimen,
    _agico_orientation,
    _check_geometry,
    _dir,
    _direction_or_none,
    _first_line_numbers,
    _float,
    _read_lines,
    _spin,
    bedding_vector,
)

__all__ = ()

_OE_TO_MT = 0.1  # 1 Oe = 0.1 mT
_G_TO_AM = 1e3  # emu/cm3 (G) to A/m


def _pmd(source, **kwargs):
    return [Specimen.from_pmd(source, **kwargs)]


def _rs3(source, **kwargs):
    return [Specimen.from_rs3(source, **kwargs)]


def _squid(source, **kwargs):
    return [Specimen.from_squid(source, **kwargs)]


def _by_name(items):
    """Group (name, item) pairs by name, in order of first appearance."""
    groups = {}
    for name, item in items:
        groups.setdefault(name, []).append(item)
    return groups


# ---------------------------------------------------------------------------
# AGICO JR6 / JR6A spinner magnetometer
# ---------------------------------------------------------------------------


class _NeedsDemag(ValueError):
    """A treatment without a type, for a file read without ``demag=``."""


def _jr6_treatment(text, demag):
    """Return (kind, level) of a JR6 treatment field.

    The REMA6W manual only gives the field width (8 characters). Two spellings
    occur: the type first (``T300``, ``A20``, ``M20`` = ARM) and the level first with
    a unit after it (``20mT``, ``120°C``, ``350T``). The unit is read as AF for
    ``M``/``MT`` and as thermal when it contains ``C`` or ``T``; this is inferred from
    example files, not from the manual. A bare number has no type and needs `demag`.
    Remasoft also writes its components as rows (``CA``, ``CB``, ...), which `_jr6`
    skips.
    """
    s = text.strip().upper()
    if not s or s.startswith("N"):
        return "nrm", 0.0
    kind = {"T": "thermal", "A": "af", "M": "arm"}.get(s[0])
    if kind is None:
        m = re.match(r"([-+]?\d+\.?\d*)\s*(.*)", s)
        number = _float(m.group(1)) if m else None
        if number is None:
            raise ValueError(f"unknown treatment {text!r}")
        unit = m.group(2)
        if unit in ("M", "MT"):
            kind = "af"
        elif "C" in unit or "T" in unit:
            kind = "thermal"
        if kind is None:
            if demag is None:
                raise _NeedsDemag(
                    f"treatment {text!r} has no type, pass demag='thermal' or 'af'"
                )
            kind = demag
        return kind, number
    number = _float(s[1:])
    if number is None:
        raise ValueError(f"unknown treatment {text!r}")
    return kind, number


def _jr6(source, demag=None):
    """Read an AGICO JR6 file: several specimens, 80 columns per measurement."""
    rows, bad_lines = [], []
    for line_number, line in enumerate(_read_lines(source), start=1):
        if not line.strip():
            continue
        if re.fullmatch(r"C[A-Z][A-Z0-9]*", line[10:18].strip().upper()):
            continue  # a component (CA, CB, ...) row written by Remasoft, not a step
        try:
            rows.append(_jr6_row(line, demag))
        except _NeedsDemag:
            raise
        except ValueError:
            bad_lines.append(line_number)
    if bad_lines:
        warnings.warn(
            f"{source}: {len(bad_lines)} malformed JR6 lines skipped "
            f"(lines {_first_line_numbers(bad_lines)})",
            stacklevel=3,
        )
    if not rows:
        raise ValueError(f"{source}: no JR6 data found")

    groups = _by_name((row["name"], row) for row in rows)
    return [_jr6_specimen(name, group, source, demag) for name, group in groups.items()]


def _jr6_row(line, demag):
    """The fields of one JR6 measurement line; raises ValueError if malformed."""
    if len(line.rstrip()) < 64:
        raise ValueError("line too short")
    xyz = [float(line[start : start + 6]) for start in (18, 24, 30)]
    exponent = int(line[36:40])
    # core azimuth and dip, bedding azimuth and dip
    angles = [float(line[start : start + 4]) for start in (40, 44, 48, 52)]
    codes = [int(line[start : start + 3]) for start in (64, 67, 70, 73)]
    kind, level = _jr6_treatment(line[10:18], demag)
    return {
        "name": line[:10].strip(),
        "kind": kind,
        "level": level,
        "moment": np.array(xyz) * 10.0**exponent,
        "angles": angles,
        "codes": codes,
    }


def _jr6_specimen(name, rows, source, demag):
    """Build one specimen; its orientation is taken from the first row."""
    core_azimuth, core_dip, bed_azimuth, bed_dip = rows[0]["angles"]
    azimuth, hade, spin, dipdir = _agico_orientation(
        *rows[0]["codes"], core_azimuth, core_dip, bed_azimuth, source=source
    )

    steps, arm = [], []
    for row in rows:
        kind, level = row["kind"], row["level"]
        moment = _spin(Vector3(row["moment"]), spin)
        step = DemagStep(_step_label(kind, level), level, moment, treatment=kind)
        if kind == "arm":
            arm.append(step)
        else:
            steps.append(step)

    treatments = {step.treatment for step in steps} - {"nrm"}
    if len(treatments) <= 1:
        steps.sort(key=lambda step: step.level)  # files may list the levels unsorted

    return Specimen(
        name=name,
        steps=steps,
        demag=demag or _demag_of(steps),
        azimuth=azimuth,
        hade=hade,
        bedding=bedding_vector(dipdir, bed_dip),
        arm=arm,
        filename=_filename_of(source),
    )


def _step_label(kind, level):
    """Label of an NRM, thermal or AF (also ARM) step."""
    if kind == "nrm":
        return "NRM"
    if kind == "thermal":
        return f"T{level:g}"
    return f"M{level:03g}"


def _filename_of(source):
    """`source` as a string, None for an open file object."""
    if hasattr(source, "read"):
        return None
    return str(source)


def _demag_of(steps):
    """Demagnetization type from the treatment kinds of the steps."""
    kinds = {s.treatment for s in steps} - {"nrm", None}
    return kinds.pop() if len(kinds) == 1 else None


# ---------------------------------------------------------------------------
# Caltech (CIT) format
# ---------------------------------------------------------------------------

_CIT_KINDS = {"NR": "nrm", "AF": "af", "TT": "thermal"}


def _cit_specimen(path):
    """Read one CIT specimen file."""
    lines = _read_lines(path)
    if len(lines) < 2:
        lines = [line for line in lines if line.strip()]
    if len(lines) < 3:
        raise ValueError(f"{path}: not a CIT specimen file")
    name = lines[0][4:13].strip() or Path(path).stem
    head = lines[1].split()
    if len(head) < 5:
        raise ValueError(f"{path}: orientation line of a CIT file needs 5 numbers")
    _, core_strike, core_dip, bed_strike, bed_dip = (float(h) for h in head[:5])

    steps, geo, tilt, skipped = [], [], [], []
    for line_number, line in enumerate(lines[2:], start=3):
        if not line.strip():
            continue
        parsed = _cit_row(line)
        if parsed is None:
            skipped.append(line_number)
            continue
        step, printed_geo, printed_tilt = parsed
        steps.append(step)
        geo.append(printed_geo)
        tilt.append(printed_tilt)

    if skipped:
        warnings.warn(
            f"{path}: {len(skipped)} lines are not CIT data lines and were "
            f"skipped (lines {_first_line_numbers(skipped)})",
            stacklevel=4,
        )
    if not steps:
        raise ValueError(f"{path}: no CIT data lines found")

    specimen = Specimen(
        name=name,
        steps=steps,
        demag=_demag_of(steps),
        azimuth=(core_strike + 270) % 360,
        hade=core_dip,
        bedding=bedding_vector((bed_strike + 90) % 360, bed_dip),
        filename=str(path),
    )
    _check_geometry(specimen, geo, tilt, path)
    return specimen


def _cit_row(line):
    """``(step, geographic, tilt-corrected)`` of a data line, None if it is not one."""
    kind = _CIT_KINDS.get(line[:2].upper())
    if kind is None or len(line) < 57:
        return None
    level = _float(line[2:6].replace("M", " ").strip(), 0.0)
    intensity = _float(line[30:39])
    dec, inc = _float(line[45:51]), _float(line[51:57])
    if intensity is None or dec is None or inc is None:
        return None

    moment = Vector3(intensity * _G_TO_AM * _dir(dec, inc))
    step = DemagStep(_step_label(kind, level), level, moment, treatment=kind)
    printed = []
    for column in (6, 24):  # geographic, then tilt-corrected direction
        printed_dec = _float(line[column : column + 6])
        printed_inc = _float(line[column + 6 : column + 12])
        printed.append(_direction_or_none(printed_dec, printed_inc))
    return step, printed[0], printed[1]


def _cit(source):
    """Read a CIT ``.sam`` index (or a single specimen file)."""
    if hasattr(source, "read"):
        raise ValueError("CIT files are read by name, the index refers to other files")
    path = Path(source)
    if path.suffix.lower() != ".sam":
        return [_cit_specimen(path)]
    specimens = []
    for name in [ln.strip() for ln in _read_lines(path)[2:] if ln.strip()]:
        file = path.parent / name
        if not file.is_file():
            warnings.warn(f"{path}: specimen file {name!r} not found", stacklevel=3)
            continue
        specimens.append(_cit_specimen(file))
    if not specimens:
        raise ValueError(f"{path}: no specimen files found")
    return specimens


# ---------------------------------------------------------------------------
# 2G Enterprises
# ---------------------------------------------------------------------------

_TWOG_PROTOCOLS = (
    "normal",
    "tray_normal",
    "normal_tray",
    "tray_normal_yflip",
    "tray_first",
    "tray_normal_ignore",
)
_TWOG_TREATMENTS = {
    "none": "nrm",
    "degauss x, y, & z": "af",
    "degauss z": "af",
    "degauss z - arm axial": "arm",
    "irm": "irm",
    "thermal demag": "thermal",
}


def _combine_tray(rows, protocol, source):
    """Subtract the holder (tray) measurements.

    `rows` are ``(info, M)`` pairs in file order; returns the corrected ones.
    The formulas follow the protocols of the 2G software: the sample line
    supplies the metadata, tray lines are subtracted. For ``tray_normal_yflip``
    the third line is the sample flipped by 180 degrees about y, so that
    ``N - R = 2 (x, 0, z)``, ``N - T = (x, y, z)`` and ``R - T = (-x, y, -z)``;
    x and z are the mean of the three estimates, y of two.
    """
    size = {"tray_normal": 2, "normal_tray": 2, "tray_normal_ignore": 2}
    size = size.get(protocol, 3 if protocol == "tray_normal_yflip" else 1)
    if protocol == "tray_first":
        if not rows:
            return []
        tray = np.asarray(rows[0][1])
        return [(info, Vector3(np.asarray(M) - tray)) for info, M in rows[1:]]
    if protocol == "tray_normal_ignore":
        tray = np.asarray(rows[0][1]) if rows else np.zeros(3)
    out = []
    if len(rows) % size:
        warnings.warn(
            f"{source}: {len(rows)} lines do not fit the {protocol!r} protocol "
            f"(groups of {size}); the last incomplete group is dropped",
            stacklevel=4,
        )
    for i in range(0, len(rows) - size + 1, size):
        group = rows[i : i + size]
        Ms = [np.asarray(M, dtype=float) for _, M in group]
        if protocol == "tray_normal":
            info, M = group[1][0], Ms[1] - Ms[0]
        elif protocol == "normal_tray":
            info, M = group[0][0], Ms[0] - Ms[1]
        elif protocol == "tray_normal_ignore":
            info, M = group[1][0], Ms[1] - tray
        else:  # tray_normal_yflip
            T, N, R = Ms
            n_t, n_r, r_t = N - T, (N - R) / 2, R - T
            M = np.array(
                [
                    np.mean([n_t[0], n_r[0], -r_t[0]]),
                    np.mean([n_t[1], r_t[1]]),
                    np.mean([n_t[2], n_r[2], -r_t[2]]),
                ]
            )
            info = group[1][0]
        out.append((info, Vector3(M)))
    return out


class _TwoGRow:
    """One line of a 2G file, with its values looked up by column name."""

    def __init__(self, line_number, line, columns):
        self.line_number = line_number
        self._cells = line.split("\t")
        self._columns = columns

    def text(self, name):
        """The cell as text, empty if the file lacks the column."""
        index = self._columns.get(name.lower())
        if index is None or index >= len(self._cells):
            return ""
        return self._cells[index].strip().strip('"')

    def number(self, name):
        """The cell as a number, None if missing or NA."""
        value = self.text(name)
        if value.upper() in ("", "NA"):
            return None
        return _float(value)


def _twog_kind(row):
    """Treatment kind of a 2G row: the column, else the first filled field."""
    kind = _TWOG_TREATMENTS.get(row.text("Treatment Type").lower())
    if kind:
        return kind
    for column, name in (
        ("ARM Gauss", "arm"),
        ("IRM Gauss", "irm"),
        ("AF X", "af"),
        ("AF Z", "af"),
        ("Temp C", "thermal"),
    ):
        if row.number(column) is not None:
            return name
    return "nrm"


def _twog_af_field(row):
    """The first filled AF field (Z, X, Y) in Oe, 0 if none."""
    for axis in "ZXY":
        field = row.number(f"AF {axis}")
        if field is not None:
            return field
    return 0


def _twog_step(row, moment):
    """The ``DemagStep`` of a 2G row with the measured `moment`."""
    kind = _twog_kind(row)
    k = row.number("MS corr")
    if kind == "thermal":
        temp = row.number("Temp C") or 0.0
        return DemagStep(f"T{temp:g}", temp, moment, k=k, treatment=kind)
    if kind == "af":
        level = _twog_af_field(row) * _OE_TO_MT
        return DemagStep(f"M{level:03g}", level, moment, k=k, treatment=kind)
    if kind == "irm":
        field = (row.number("IRM Gauss") or 0.0) * _OE_TO_MT
        return DemagStep(
            f"IRM{field:g}", field, moment, k=k, treatment=kind, field=field
        )
    if kind == "arm":
        level = _twog_af_field(row) * _OE_TO_MT
        bias = row.number("ARM Gauss")
        field = None if bias is None else bias * _OE_TO_MT
        return DemagStep(
            f"ARM{level:g}", level, moment, k=k, treatment=kind, field=field
        )
    return DemagStep("NRM", 0.0, moment, k=k, treatment="nrm")


def _twog(source, moment="polar", protocol="normal", demag=None):
    """Read a 2G Enterprises ``.DAT`` file of discrete samples.

    Tab-separated, the columns are found by their names. NA values are
    missing. Intensities are in G (emu/cm3), AF fields in Oe.

    Continuous (long core) files (``Meas. type`` ``Sample/Continuous``) give one
    specimen per section and depth (``Depth``, or ``Position``): `site` is the
    section (the ``Sample ID``), `depth` the position and the name
    ``<section>_<depth>``. Only ``moment="polar"`` is read for them.
    """
    if moment not in ("polar", "cartesian"):
        raise ValueError(f"moment must be 'polar' or 'cartesian', not {moment!r}")
    if protocol not in _TWOG_PROTOCOLS:
        raise ValueError(f"protocol must be one of {_TWOG_PROTOCOLS}, not {protocol!r}")
    rows = _twog_rows(source)

    is_continuous = False
    keyed_rows = []  # (specimen key, (row, moment or None))
    for row in rows:
        if "continuous" in row.text("Meas. type").lower():
            is_continuous = True
            _check_continuous_options(source, moment, protocol)
        measured = _twog_moment(row, moment)
        section = row.text("Sample ID")
        depth = None
        if is_continuous:
            # one specimen per position along the core
            depth = row.number("Depth")
            if depth is None:
                depth = row.number("Position")
        keyed_rows.append(((section, depth), (row, measured)))

    return [
        _twog_specimen(
            section,
            depth,
            group,
            source=source,
            protocol=protocol,
            demag=demag,
            is_continuous=is_continuous,
        )
        for (section, depth), group in _by_name(keyed_rows).items()
    ]


def _twog_rows(source):
    """The data lines of a 2G file."""
    lines = [line for line in _read_lines(source) if line.strip()]
    if len(lines) < 2:
        raise ValueError(f"{source}: not a 2G file")
    columns = {
        name.strip().strip('"').lower(): index
        for index, name in enumerate(lines[0].split("\t"))
    }
    if "sample id" not in columns:
        raise ValueError(f"{source}: no 'Sample ID' column, is this a 2G file?")
    return [
        _TwoGRow(line_number, line, columns)
        for line_number, line in enumerate(lines[1:], start=2)
    ]


def _check_continuous_options(source, moment, protocol):
    if moment != "polar":
        raise ValueError(
            f"{source}: continuous (long core) 2G files are read with "
            "moment='polar' (the sensor response is not modelled)"
        )
    if protocol != "normal":
        raise ValueError(f"{source}: tray protocols are for discrete samples")


def _twog_moment(row, moment):
    """Magnetization of a row in A/m, None for a line without a measurement."""
    if moment == "polar":
        intensity = row.number("Intensity")
        dec = row.number("Declination: Unrotated")
        inc = row.number("Inclination: Unrotated")
        if intensity is None or dec is None or inc is None:
            return None
        return Vector3(intensity * _G_TO_AM * _dir(dec, inc))

    volume = row.number("Volume") or 10.8  # cm3, the standard core specimen
    for tag in ("corr", "mean"):
        xyz = [row.number(f"{axis} {tag}") for axis in "XYZ"]
        if None not in xyz:
            return Vector3(np.array(xyz) * _G_TO_AM / volume)
    return None


def _attach_susceptibility(entries, group):
    """Give each susceptibility-only line to the step measured before it.

    `entries` are ``[line number, step]`` lists, updated in place.
    """
    for row, moment in group:
        k = row.number("MS corr")
        if moment is not None or k is None:
            continue
        earlier = [
            entry
            for entry in entries
            if entry[0] < row.line_number and entry[1].k is None
        ]
        if earlier:
            earlier[-1][1] = replace(earlier[-1][1], k=k)


def _twog_specimen(section, depth, group, *, source, protocol, demag, is_continuous):
    """Build one specimen from its ``(row, moment)`` pairs."""
    measured = [(row, moment) for row, moment in group if moment is not None]
    if protocol != "normal":
        measured = _combine_tray(measured, protocol, source)

    entries = [[row.line_number, _twog_step(row, moment)] for row, moment in measured]
    geo, tilt = [], []
    for row, _ in measured:
        if _twog_kind(row) in ("arm", "irm"):
            continue
        for printed, frame in ((geo, "Sample"), (tilt, "Formation")):
            dec = row.number(f"Declination: {frame} Rotated")
            inc = row.number(f"Inclination: {frame} Rotated")
            printed.append(_direction_or_none(dec, inc))
    _attach_susceptibility(entries, group)

    # ARM and IRM acquisitions are not part of the demagnetization series
    all_steps = [step for _, step in entries]
    arm = [step for step in all_steps if step.treatment == "arm"]
    irm = [step for step in all_steps if step.treatment == "irm"]
    steps = [step for step in all_steps if step.treatment not in ("arm", "irm")]

    first = group[0][0]
    azimuth = first.number("Sample Azimiuth")  # sic, misspelt by the 2G software
    dip = first.number("Sample Dip")
    bed_azimuth = first.number("Formation Dip Azimuth")
    bed_dip = first.number("Formation Dip")

    bedding = Vector3(0.0, 0.0, -1.0)
    if bed_azimuth is not None and bed_dip is not None:
        bedding = bedding_vector(bed_azimuth, bed_dip)
    volume = None
    for row, _ in group:
        if row.number("Volume"):
            volume = row.number("Volume") * 1e-6  # cm3 to m3
            break

    specimen = Specimen(
        name=section if depth is None else f"{section}_{depth:g}",
        site=section if is_continuous else "",
        depth=depth,
        steps=steps,
        demag=demag or _demag_of(steps),
        azimuth=(azimuth or 0.0) % 360,
        hade=0.0 if dip is None else 90.0 - dip,
        bedding=bedding,
        volume=volume,
        arm=arm,
        irm=irm,
        filename=_filename_of(source),
    )
    is_oriented = azimuth is not None and dip is not None
    if protocol == "normal" and is_oriented:
        # reached through _twog and _read_specimens
        _check_geometry(specimen, geo, tilt, source, stacklevel=4)
    return specimen


# format name -> reader returning a list of specimens
_READERS = {
    "pmd": _pmd,
    "rs3": _rs3,
    "squid": _squid,
    "jr6": _jr6,
    "cit": _cit,
    "2g": _twog,
}
# file extension -> format name
_EXTENSIONS = {
    ".pmd": "pmd",
    ".rs3": "rs3",
    ".squid": "squid",
    ".jr6": "jr6",
    ".sam": "cit",
    ".dat": "2g",
}


def _sniff(path):
    """Guess the format of a file from its content, None if unknown."""
    try:
        lines = _read_lines(path)[:3]
    except (OSError, UnicodeDecodeError):
        return None
    head = " ".join(lines)
    nonblank = [ln for ln in lines if ln.strip()]
    if (
        len(nonblank) >= 3
        and "SDec" in nonblank[0]
        and nonblank[2].lstrip().upper().startswith("ID")
    ):
        return "rs3"
    if "a=" in head and "b=" in head and "v=" in head:
        return "pmd"
    if lines and "\t" in lines[0] and "sample id" in lines[0].lower():
        return "2g"
    if lines and all(len(ln.rstrip()) in (79, 80) for ln in lines if ln.strip()):
        return "jr6"
    if len(lines) == 3 and lines[2][:2] in _CIT_KINDS:
        return "cit"
    return None


def detect_format(path):
    """Format name of the file `path` by its extension, else by its content.

    Returns None when the format is not recognized.
    """
    path = Path(path)
    return _EXTENSIONS.get(path.suffix.lower()) or _sniff(path)


def _read_specimens(source, fmt=None, **kwargs):
    """Read all specimens of a file; `fmt` overrides the detection."""
    if fmt is None:
        if hasattr(source, "read"):
            raise ValueError("fmt is required when reading from an open file")
        fmt = detect_format(source)
        if fmt is None:
            ext = Path(source).suffix.lower()
            raise ValueError(
                f"Unsupported file type {ext!r}, expected one of "
                f"{sorted(_EXTENSIONS)} or a recognizable content"
            )
    if fmt not in _READERS:
        raise ValueError(f"Unknown format {fmt!r}, expected one of {sorted(_READERS)}")
    return _READERS[fmt](source, **kwargs)


def _read_directory(
    path, pattern="*", recursive=False, fmt=None, errors="warn", **kwargs
):
    """Read all files of a directory matching `pattern`, sorted by name.

    Without `fmt`, files of an unrecognized type are skipped. A file that cannot
    be read (e.g. a header without steps) is skipped with a warning, or raises
    with ``errors="raise"``.
    """
    if errors not in ("warn", "raise"):
        raise ValueError(f"errors must be 'warn' or 'raise', not {errors!r}")
    path = Path(path)
    if not path.is_dir():
        raise NotADirectoryError(str(path))
    files = sorted(
        f
        for f in (path.rglob(pattern) if recursive else path.glob(pattern))
        if f.is_file()
    )
    specimens = []
    for f in files:
        if fmt is None and detect_format(f) is None:
            continue
        try:
            specimens.extend(_read_specimens(f, fmt=fmt, **kwargs))
        except (ValueError, NotImplementedError) as err:
            if errors == "raise":
                raise
            warnings.warn(f"{f.name} skipped: {err}", stacklevel=3)
    return specimens
