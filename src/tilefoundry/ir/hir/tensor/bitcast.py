"""HIR ``Bitcast`` Op: reinterpret a tensor's bytes under a new shape and layout."""

from __future__ import annotations

from dataclasses import replace
from math import lcm, prod

import isl

from tilefoundry import core
from tilefoundry.interfaces import access, autodiff, cost, evaluator, typeinfer
from tilefoundry.ir import dim, expr, pattern, types
from tilefoundry.ir import utils as ir_utils
from tilefoundry.ir.types import int_tuple, layout_algebra


@expr.register_op(name="bitcast", dialect='tf', category='tensor')
class Bitcast(expr.Op):
    """Reinterpret a tensor's bytes under a new shape and layout."""

    result_rule = "stated"

    x = expr.ParamDef(kind="input", pattern=pattern.Tensor())
    layout = expr.ParamDef(kind="attribute", annotation=types.LayoutBase)


def per_copy(source, result):
    """Both ends' address layouts and the source shard when each copy is re-laid out alone."""
    held, stated = types.shard_layout_of(source), types.shard_layout_of(result)
    if held is None or stated is None or (stated.mesh, stated.attrs) != (held.mesh, held.attrs) or any(
        isinstance(attr, (types.Split, types.Partial)) for attr in held.attrs
    ):
        return source, result, None
    return ir_utils.address_layout(source), ir_utils.address_layout(result), held


def address_span(layout, end: str) -> int:
    """The reach of one end's strides; each coordinate must have its own address."""
    shard = types.shard_layout_of(layout)
    flat = types.flatten(types.plain_layout(layout if shard is None else shard.layout))
    reach = 1
    for step, extent in sorted((abs(s), e) for e, s in zip(flat.shape, flat.strides, strict=True) if e != 1):
        if step < reach:
            raise ValueError(f"{end} layout address function is not injective")
        reach = step * extent
    return reach


def unit_addresses(layout, shape: tuple, span: int) -> types.Layout:
    """Each element's address in a *shape* value, with the units *span* apart end to end."""
    shard = types.shard_layout_of(layout)
    flat = types.flatten(types.plain_layout(layout if shard is None else shard.layout))
    modes = []
    for mode, (extent, stride) in enumerate(zip(flat.shape, flat.strides, strict=True)):
        for axis, attr in enumerate(() if shard is None else shard.attrs):
            if isinstance(attr, types.Split) and attr.axis == mode:
                modes.append((shard.mesh.shape[axis], span * prod(shard.mesh.shape[axis + 1 :])))
                extent //= shard.mesh.shape[axis]
        modes.append((extent, stride))
    flat = types.Layout(*map(tuple, zip(*modes)))
    return types.unflatten(flat, int_tuple.compatible_profile(flat.shape, shape))


def source_index(source, result, source_shape: tuple, result_shape: tuple) -> types.Layout:
    """``source⁻¹ ∘ result``: result coords to the row-major source element at that address."""
    source, result, _ = per_copy(source, result)
    shards = tuple(types.shard_layout_of(layout) for layout in (source, result))
    if None not in shards:
        varying = tuple(
            tuple(axis for axis, attr in enumerate(shard.attrs) if isinstance(attr, types.Varying))
            for shard in shards
        )
        if varying[0] != varying[1]:
            raise ValueError("source and result Varying axes must match")
        source, result = map(ir_utils.filter_topologies, shards)
    wrappers = tuple(
        (end.inner, end.offset) if isinstance(end, types.ComposedLayout) else (None, 0)
        for end in (source, result)
    )
    if wrappers[0] != wrappers[1]:
        raise ValueError("source and result must have the same swizzle and offset")
    if prod(source_shape) <= 1:
        return types.Layout(tuple(result_shape), (0,) * len(result_shape))
    span = lcm(address_span(source, "source"), address_span(result, "result"))
    source = unit_addresses(source, source_shape, span)
    result = unit_addresses(result, result_shape, span)
    lowest = tuple(
        sum(min(stride, 0) * (extent - 1) for extent, stride in zip(flat.shape, flat.strides, strict=True))
        for flat in map(types.flatten, (source, result))
    )
    if lowest[0] != lowest[1]:
        raise ValueError("result layout addresses extend outside the source address set")
    index = layout_algebra.composition(layout_algebra.left_inverse(source), result)
    reached = 1
    flat = types.flatten(index)
    for stride, extent in sorted(zip(flat.strides, flat.shape, strict=True)):
        if extent != 1 and stride != reached:
            raise ValueError("the layouts do not pair each result address with one source address")
        reached *= extent
    if reached != prod(source_shape):
        raise ValueError("result layout addresses extend outside the source address set")
    modes = zip(*map(types.flatten_to_tuple, (result.shape, result.strides)), strict=True)
    for extent, stride in modes:
        mode = types.Layout((extent,), (stride,))
        inner = layout_algebra.composition(layout_algebra.left_inverse(source), mode)
        back = layout_algebra.coalesce(layout_algebra.composition(source, inner))
        if extent != 1 and back != layout_algebra.coalesce(mode):
            raise ValueError("result layout addresses extend outside the source address set")
    return types.normalize_layout(index)


def address_relation(source, result, source_shape: tuple, result_shape: tuple) -> "isl.map":
    """Each result coordinate to the source coordinate at the same address and unit."""
    index = types.flatten(source_index(source, result, source_shape, result_shape))
    if not prod(source_shape):
        domain = ", ".join(f"d{axis}" for axis in range(len(result_shape)))
        image = ", ".join(f"s{axis}" for axis in range(len(source_shape)))
        return isl.map(f"{{ [{domain}] -> [{image}] : false }}")
    digits = dim.layout_to_isl_map(result_shape, index, {}, divided=lambda _: ())
    terms = " + ".join(f"{step} * p{axis}" for axis, step in enumerate(index.strides)) or "0"
    image, inner = [], prod(source_shape)
    for extent in source_shape:
        inner //= max(extent, 1)
        image.append(f"floor(i/{inner}) mod {extent}")
    modes = ", ".join(f"p{axis}" for axis in range(len(index.shape)))
    return digits.intersect_domain(dim.shape_to_isl_set(tuple(result_shape), {})).apply_range(
        isl.map(f"{{ [{modes}] -> [i] : i = {terms} }}")
    ).apply_range(isl.map(f"{{ [i] -> [{', '.join(image)}] }}"))


def restates_attrs(source: types.TensorType, layout) -> bool:
    """Whether *layout* keeps the source's addresses and only states Varying copies equal or summed.

    This is form (ii): the address layout and the mesh stay; on each mesh axis
    the attr stays, Varying becomes Broadcast or Partial, or Broadcast becomes
    Varying. A plain end reads as Broadcast. A source offset wrapping its shard
    must be stated again around the new attrs. See [hir §1.3](docs/spec/hir.md#13-op).
    """
    stated = types.shard_layout_of(layout)
    held = types.shard_layout_of(source.layout)
    if stated is None:
        if held is None:
            return layout == source.layout
        return (
            layout == ir_utils.address_layout(source.layout)
            and all(isinstance(attr, (types.Broadcast, types.Varying)) for attr in held.attrs)
        )
    if held is None and (layout is not stated or source.layout != stated.layout):
        return False
    if held is not None and (
        held.layout != stated.layout
        or held.mesh != stated.mesh
        or layout != (stated if source.layout is held else replace(source.layout, outer=stated))
    ):
        return False
    before = ir_utils.attrs_by_axis(source, stated.mesh)
    after = ir_utils.attrs_by_axis(types.TensorType(source.shape, source.dtype, layout, source.storage))
    return all(
        before[key] == attr
        or (isinstance(before[key], types.Varying) and isinstance(attr, (types.Broadcast, types.Partial)))
        or (isinstance(before[key], types.Broadcast) and isinstance(attr, types.Varying))
        for key, attr in after.items()
    )


@typeinfer.register(Bitcast)
def _(call: expr.Call, ctx) -> types.TensorType:
    source = ctx.type_of(call.args[0])
    stated_layout = call.target.layout
    stated_type = types.TensorType(source.shape, source.dtype, stated_layout, source.storage)
    if restates_attrs(source, stated_layout):
        return stated_type
    if not expr.is_literal_shape(source.shape):
        ctx.error(call, "source tensor shape must be literal")
    varying = ir_utils.varying_axis(stated_type, source)
    if types.shard_layout_of(stated_layout) is None and varying is not None:
        ctx.error(call, f"the source is Varying on {varying[0]}; end the layout with {varying[1]}")
    source_layout, stated_layout, held = per_copy(source.layout, stated_layout)
    source = replace(source, layout=source_layout)
    sharded = isinstance(source.layout, types.ShardLayout) or isinstance(stated_layout, types.ShardLayout)
    shape = source.shape if sharded else tuple(prod(types.flatten_to_tuple(mode)) for mode in stated_layout.shape)
    result = types.TensorType(
        shape,
        source.dtype,
        stated_layout if held is None else types.ShardLayout(stated_layout, held.attrs, held.mesh),
        source.storage,
    )
    if sharded:
        if source.storage is not expr.StorageKind.RMEM:
            ctx.error(call, "sharded bitcast requires rmem storage")
        if not isinstance(source.layout, types.ShardLayout) or not isinstance(stated_layout, types.ShardLayout):
            ctx.error(call, "sharded bitcast requires ShardLayout at both ends")
        source_layout = ir_utils.filter_topologies(source.layout)
        result_layout = ir_utils.filter_topologies(stated_layout)
        if source_layout.mesh != result_layout.mesh:
            ctx.error(call, "source and result ShardLayout must use the same mesh")
    else:
        source_layout, result_layout = source.layout, stated_layout
    for end, held in (("source", source_layout), ("result", result_layout)):
        if sharded:
            inner = held.layout
            if (
                not isinstance(inner, types.Layout)
                or any(isinstance(stride, tuple) for stride in inner.strides)
            ):
                ctx.error(
                    call,
                    f"{end} rmem layout requires an inner Layout with flat stated strides: {held!r}",
                )
            if not all(isinstance(attr, (types.Split, types.Varying)) for attr in held.attrs):
                ctx.error(call, f"{end} rmem layout must contain only Split or Varying attributes")
            try:
                axes = int_tuple.mode_axes(int_tuple.compatible_profile(held.layout.shape, source.shape))
                types.split_target_axes(held, source.shape)
                extents = tuple(prod(types.flatten_to_tuple(mode)) for mode in held.layout.shape)
                if any(
                    prod(
                        extent
                        for extent, assigned in zip(extents, axes, strict=True)
                        if assigned == axis
                    )
                    != size
                    for axis, size in enumerate(source.shape)
                ):
                    raise ValueError("layout modes do not factor the logical tensor shape")
            except (IndexError, ValueError) as error:
                ctx.error(call, f"{end} ShardLayout is invalid for shape {source.shape}: {error}")
            held = held.layout
        if not isinstance(held, (types.Layout, types.ComposedLayout)) or types.shard_layout_of(held) is not None:
            ctx.error(call, f"{end} layout must be plain (without ShardLayout): {held!r}")
        if not expr.is_literal_shape(types.flatten_to_tuple(held.shape)):
            ctx.error(call, f"{end} layout shape must be literal")
    count = prod(source.shape)
    layout_count = prod(types.flatten_to_tuple(stated_layout.shape))
    if layout_count != count:
        ctx.error(call, f"element count differs: source {count}, result layout {layout_count}")
    if prod(shape) != count:
        ctx.error(call, f"element count differs: source {count}, result {prod(shape)}")
    try:
        source_index(source.layout, stated_layout, source.shape, shape)
    except ValueError as error:
        ctx.error(call, str(error))
    return result


@access.register_alias(Bitcast)
def buffer_alias(call: expr.Call, owners: "StorageOwners") -> int:
    return 0


@access.register_relation(Bitcast)
def bitcast_access(call: expr.Call, ctx) -> tuple[access.Relation, ...]:
    source = ctx.type_of(call.args[0])
    result = ctx.type_of(call)
    if restates_attrs(source, result.layout):
        rank = len(result.shape)
        return access.iterating(result.shape, (access.identity(rank), access.identity(rank)))
    relation = address_relation(source.layout, result.layout, source.shape, result.shape)
    return access.iterating(result.shape, (access.Relation(relation), access.identity(len(result.shape))))


@evaluator.register(Bitcast)
def eval_bitcast(ctx):
    """Apply the proven local mapping independently to each placement's data.

    Form (ii) keeps every value and changes only the type.
    """
    x = ctx.args[0].tensor
    if restates_attrs(x.type, ctx.result_type.layout):
        return evaluator.TensorValue(core.ShardTensor(ctx.result_type, x.tensor))
    if x.is_global:
        held = bitcast(x.tensor, x.type, ctx.result_type)
    else:
        source, result = core.local_type(x.type), core.local_type(ctx.result_type)
        held = tuple((p, bitcast(t, source, result)) for p, t in x.tensor)
    return evaluator.TensorValue(core.ShardTensor(ctx.result_type, held))


def bitcast(data, source, result):
    """*data* of type *source* read through the layout of *result*."""
    index = types.flatten(source_index(source.layout, result.layout, source.shape, result.shape))
    flat = data.contiguous().view(-1)
    return flat.as_strided(index.shape, index.strides).reshape(result.shape).clone()


@cost.register(Bitcast)
def bitcast_cost(call: expr.Call, ctx: cost.Context) -> cost.Cost:
    return cost.Cost({}, cost.idle(call))


@autodiff.register(Bitcast)
def _(call: expr.Call, cotangent: expr.Expr, ctx: autodiff.Context) -> tuple:
    """Form (ii) only: the gradient read back with the source's attrs.

    Broadcast to Varying is implicit, so a Reshard back to the source's layout
    moves nothing.
    """
    source = ctx.type_of(call.args[0])
    if not restates_attrs(source, call.target.layout):
        raise ValueError("a Bitcast that changes the layout has no autodiff rule")
    wanted = autodiff.gradient_layout(source.layout)
    held = ctx.type_of(cotangent)
    if (held.layout, held.storage) == (wanted, source.storage):
        return (cotangent,)
    return (ctx.call("reshard", cotangent, layout=types.normalize_layout(wanted), storage=source.storage),)


__all__ = ["Bitcast", "address_relation", "eval_bitcast"]
