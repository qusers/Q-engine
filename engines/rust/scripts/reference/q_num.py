"""Small binary64/f32 helpers shared by the reference oracles.

Originally copied from bendFEP fad2408 (see reference/PROVENANCE.md).
"""
import math
import struct


def f32(value):
    """Round a binary64 value to the nearest IEEE binary32 (Q default REAL)."""
    return struct.unpack("!f", struct.pack("!f", value))[0]


def sub(a, b):
    return [x-y for x, y in zip(a, b)]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))
