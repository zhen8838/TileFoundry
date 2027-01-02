# RUN: roundtrip %s:CompactToFactored
# RUN: evaluate %s:CompactToFactored %s:Identity
# RUN: evaluate %s:FactoredToCompact %s:Identity
# RUN: not as_script %s:SwizzleAdded 2>&1 | filecheck %s --check-prefix=SWIZZLE
# RUN: not as_script %s:NotComposable 2>&1 | filecheck %s --check-prefix=COMPOSE

# SWIZZLE: IRError: Bitcast: source and result must have the same swizzle and offset
# COMPOSE: IRError: Bitcast: composition: Shape Divisibility Condition

"""Refactoring modes preserves all logical elements."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu

_COMPACT = Layout((64,), (1,))
_FACTORED = Layout(((8, 8),), ((8, 1),))


@module(entry="run", target=cpu.Target())
class CompactToFactored:
    @func
    def run(x: Tensor[(64,), "f32", _COMPACT, "rmem"]):
        return tf.bitcast(x, _FACTORED)


@module(entry="run", target=cpu.Target())
class FactoredToCompact:
    @func
    def run(x: Tensor[(64,), "f32", _FACTORED, "rmem"]):
        return tf.bitcast(x, _COMPACT)


@module(entry="run", target=cpu.Target())
class Identity:
    @func
    def run(x: Tensor[(64,), "f32"]):
        return x


@module(entry="run", target=cpu.Target())
class SwizzleAdded:
    @func
    def run(x: Tensor[(64,), "f32", _COMPACT, "rmem"]):
        return tf.bitcast(x, ComposedLayout(Swizzle(1, 0, 2), 0, _COMPACT))


@module(entry="run", target=cpu.Target())
class NotComposable:
    @func
    def run(x: Tensor[(6,), "f32", Layout(((2, 3),), ((1, 2),)), "rmem"]):
        return tf.bitcast(x, Layout(((2, 3),), ((3, 1),)))
