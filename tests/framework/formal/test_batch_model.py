"""CPU execution of the actual page-assignment expression and independent CSR oracle."""
from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from hypothesis import given, settings, strategies as st
import pytest
import torch

from core.contracts.columns import Column
from core.contracts.records import AddedRow, RowDelta, StateAssign, StateOps, StateTrack
from platforms.torch_eager import TorchEagerPlatform
from worker.batch import unit as batch


class Intrinsics:
    int64 = torch.int64
    arange = staticmethod(torch.arange)
    grid = (0, 0)

    def program_id(self, axis: int) -> int:
        return self.grid[axis]

    def load(self, address: Any, mask: Any = None, other: int = 0) -> torch.Tensor:
        if mask is None:
            return self.packet[address]
        result = torch.full_like(address, other)
        keep = address[mask]
        assert (keep >= 4*self.nrows).all() and (keep < self.packet.numel()).all()
        result[mask] = self.packet[keep].to(result.dtype)
        return result

    def store(self, address: Any, value: Any, mask: Any) -> None:
        keep = address[mask]
        assert (keep >= self.stride).all() and (keep < self.flat.numel()).all()
        assert not self.written.intersection(keep.tolist())
        self.written.update(keep.tolist())
        self.flat[keep] = value[mask].to(self.flat.dtype)

    def __call__(self, table: torch.Tensor, packet: torch.Tensor, nrows: int, longest: int, size: int) -> None:
        self.packet, self.nrows = packet, nrows
        self.flat, self.stride = table.view(-1), table.stride(0)
        self.written: set[int] = set()
        for y in range(nrows):
            for x in range((longest*size+511)//512):
                self.grid = x, y
                self.kernel(0, 0, self.stride, nrows, size, 512)
        assert len(self.written) == sum(packet[3:4*nrows:4].tolist())*size

    kernel: Any


@lru_cache(maxsize=1)
def page_kernel() -> Intrinsics:
    # Keep the body, including its masks and int64 promotion, exactly as shipped.
    file = Path(batch.__file__).with_name("page_assignment.py")
    tree = ast.parse(file.read_text())
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_assign")
    fn.decorator_list = []
    tree.body = [fn]
    tl = Intrinsics()
    scope: dict[str, Any] = {"tl": tl}
    exec(compile(tree, str(file), "exec"), scope)
    tl.kernel = scope["_assign"]
    return tl


@settings(max_examples=90, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 2), st.lists(st.integers(0, 200), max_size=10)),
                min_size=1, max_size=8),
       st.integers(0, 3), st.integers(0, 3), st.sampled_from(["u8", "i32", "i64"]),
       st.sampled_from([1, 3, 16, 64, 128]))
def test_csr_expansion(spans: list[tuple[int, list[int]]], prefix: int, suffix: int, dtype: str, size: int) -> None:
    ids = [99]*prefix
    offsets = [prefix]
    rows = []
    reference: dict[int, list[int]] = {0: [], 1: [], 2: []}
    for row, values in spans:
        rows.append(row)
        ids.extend(values)
        offsets.append(len(ids))
        reference[row].extend(values)
    ids.extend([100]*suffix)
    assign = StateAssign(batch.DEFAULT_PAGED_KIND, Column.of("i32", rows), Column.of("i32", offsets),
                         Column.of(cast(Any, dtype), ids))
    for fast in (False, True):
        for triton in (False, True):
            b = batch.PersistentBatch(TorchEagerPlatform(), 3, size*160, size)
            b.fast_assign_ring = fast
            b.triton_all_page_assign = triton
            b._assign_pages_fn = page_kernel() if triton else None
            b.apply(RowDelta([AddedRow(i, i+10) for i in range(3)], full=True), StateOps(assign=[assign]))
            b.apply(RowDelta(), StateOps(assign=[assign]))
            table = b.tensors["req_to_token"]
            assert table[0].count_nonzero().item() == 0
            for row, values in reference.items():
                wanted = [(p+1)*size + j for p in values*2 for j in range(size)]
                assert b.rows[row].ids.get(batch.DEFAULT_PAGED_KIND, []) == values*2
                assert table[row+1, :len(wanted)].tolist() == wanted
                assert table[row+1, len(wanted):].count_nonzero().item() == 0
            b.free()


@pytest.mark.parametrize("row,offsets", [(-1, [0, 1]), (1, [0, 1]), (0, [0]), (0, [2, 1]),
                                         (0, [-1, 0]), (0, [0, 4]), (0, [0, 3])])
def test_rejected_csr_does_not_publish_partial_rows(row: int, offsets: list[int]) -> None:
    b = batch.PersistentBatch(TorchEagerPlatform(), 1, 7, 4)
    b.apply(RowDelta([AddedRow(0, 77)], full=True), StateOps())
    bad = StateAssign(batch.DEFAULT_PAGED_KIND, Column.of("i32", [row]), Column.of("i32", offsets),
                      Column.of("i32", [1, 2, 3]))
    with pytest.raises(ValueError):
        b.apply(RowDelta([AddedRow(0, 88)], full=True), StateOps(assign=[bad]))
    assert b.rows[0].request == 77 and not b.rows[0].ids
    assert not b.tensors["req_to_token"].count_nonzero()
    b.free()


def test_slot_assignment_preserves_all_tracking_kinds() -> None:
    b = batch.PersistentBatch(TorchEagerPlatform(), 2, 16, 4)
    b.prepare(["slot-a", "slot-b"])
    rows = Column.of("i32", [0])
    assignments = [StateAssign(kind, rows, Column.of("i32", [0, 1]), Column.of("i32", [0]))
                   for kind in ("slot-a", "slot-b")]
    track = StateTrack("slot-a", rows, Column.of("i32", [2]), Column.of("i32", [-8]))
    b.apply(RowDelta([AddedRow(0, 10)], full=True), StateOps(assign=assignments, track=[track]))
    assert b.track_grid() == 8
    assert b.tensors["slots.slot-b"].tolist() == [0, 1, 0]
    conflict = StateTrack("slot-b", rows, Column.of("i32", [1]), Column.of("i32", [-4]))
    b.apply(RowDelta(), StateOps(track=[track, conflict]))
    with pytest.raises(ValueError, match="inconsistent"):
        b.track_grid()
    b.free()
