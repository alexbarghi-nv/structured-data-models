# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast
from weakref import WeakKeyDictionary

import torch.distributed as dist
from torch.distributed import ProcessGroup

_GROUPS: WeakKeyDictionary[
    ProcessGroup, dict[tuple[int, ...], ProcessGroup]
] = WeakKeyDictionary()


def _subgroup(parent: ProcessGroup, ranks: list[int]) -> ProcessGroup:
    """Reuse a rank's row or feature group for the distributed session."""
    if len(ranks) == dist.get_world_size(parent):
        return parent
    groups = _GROUPS.setdefault(parent, {})
    key = tuple(ranks)
    if key not in groups:
        groups[key] = cast(
            ProcessGroup,
            dist.new_group(
                ranks=ranks,
                backend=dist.get_backend(parent),
                use_local_synchronization=True,
            ),
        )
    return groups[key]


class RowPartition:
    """A contiguous context-row partition over a caller-owned process group."""

    def __init__(
        self, group: ProcessGroup | None = None, *, feature_parts: int = 1
    ) -> None:
        parent = dist.group.WORLD if group is None else group
        assert parent is not None
        self.group = parent
        self.rank = dist.get_rank(parent)
        self.world_size = dist.get_world_size(parent)
        ranks = dist.get_process_group_ranks(parent)
        self.source = ranks[0]
        if feature_parts < 1 or self.world_size % feature_parts:
            raise ValueError(
                "feature_parts must evenly divide the parent group size"
            )
        self.feature_parts = feature_parts
        self.row_parts = self.world_size // feature_parts
        self.row_rank, self.feature_rank = divmod(self.rank, feature_parts)
        first = self.row_rank * feature_parts
        self.readout_source = ranks[first]
        self.row_group = parent
        self.feature_group = None
        if feature_parts > 1:
            self.feature_group = _subgroup(
                parent, ranks[first : first + feature_parts]
            )
            if self.row_parts > 1:
                self.row_group = _subgroup(
                    parent, ranks[self.feature_rank :: feature_parts]
                )

    def rows(self, length: int) -> tuple[int, int]:
        """Return the rows shared by this rank's feature group."""
        return self.bounds(length, self.row_rank, self.row_parts)

    def features(self, length: int) -> tuple[int, int]:
        """Return the feature positions computed by this rank."""
        return self.bounds(length, self.feature_rank, self.feature_parts)

    def context(self, length: int) -> tuple[int, int]:
        """ICL always divides context rows across the entire parent group."""
        return self.bounds(length, self.rank, self.world_size)

    @staticmethod
    def bounds(length: int, rank: int, parts: int) -> tuple[int, int]:
        """Contiguous balanced partition, preserving global sequence order."""
        return length * rank // parts, length * (rank + 1) // parts
