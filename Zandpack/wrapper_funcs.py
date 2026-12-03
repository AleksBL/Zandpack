###
### These functions have been generated using DeepSeek v4.1 flash 1017
###
import re
_FIELD_KNOT = re.compile(r"(?P<u>[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
                         r"\s*:\s*(?P<v>[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|@[A-Za-z0-9_]+)")

def _field_val(text):
    """'0.35' -> '0.35' (eV), '@1' -> 'bias(t, 1)', '@last' -> 'bias(t, nlead - 1)'."""
    if not text.startswith("@"):
        return repr(float(text))
    return "bias(t, nlead - 1)" if text[1:] == "last" else f"bias(t, {int(text[1:])})"


def _build_ramp_field(spec):
    """'0:@0 0.3:@0 0.7:0.35 1:@1' -> piecewise linear ramp_field source for Bias.py.

    Knots are '<position>:<value>' pairs along the transport direction, position
    normalised from 0 (electrode 0) to 1 (last electrode), or in Angstrom if the
    spec starts with 'a:'.  A value is a number in eV, @<lead> or @last.  The
    field is linear between knots and held constant outside them, so a flat
    region is two equal values and a ramp is two different ones.
    """
    spec = spec.strip()
    units = "u"
    if spec[:2].lower() in ("u:", "a:"):
        units, spec = spec[0].lower(), spec[2:]
    knots = [(float(m["u"]), _field_val(m["v"])) for m in _FIELD_KNOT.finditer(spec)]
    if len(knots) < 2 or _FIELD_KNOT.sub(" ", spec).replace(",", " ").strip():
        raise ValueError(f"Field specification {spec!r} must be at least two "
                         f"'<position>:<value>' knots, e.g. '0:@0 1:@1'.")
    us = [u for u, _ in knots]
    if any(b <= a for a, b in zip(us, us[1:])):
        raise ValueError(f"Field knot positions must increase, got {us}.")
    pos = "(r - P1).dot(drc)" if units == "a" else "((r - P1).dot(drc) - X0) / (X1 - X0)"
    return ("    _Fu = np.array([%s])\n"      % ", ".join(repr(u) for u in us)
            + "    def ramp_field(r, t):\n"
            + "        _Fv = np.array([%s])\n" % ", ".join(v for _, v in knots)
            + f"        return float(np.interp({pos}, _Fu, _Fv))\n")

###
### End
###

