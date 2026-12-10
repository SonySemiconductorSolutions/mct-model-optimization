# Copyright 2026 Sony Semiconductor Solutions, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import pytest
import torch
from torch import nn

from model_compression_toolkit.core.common import Graph
from model_compression_toolkit.core.common.substitutions.apply_substitutions import substitute
from model_compression_toolkit.core.pytorch.graph_substitutions.substitutions.residual_collapsing import \
    pytorch_residual_collapsing
from model_compression_toolkit.core.pytorch.pytorch_implementation import PytorchImplementation

IN_CHANNELS = 4


class ResidualConvModel(nn.Module):
    """Model with chained residual connections, y = x + conv(x), around separate convolutions."""

    def __init__(self, groups: int, num_residuals: int):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(IN_CHANNELS, IN_CHANNELS, 3, padding=1, groups=groups) for _ in range(num_residuals)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = x + conv(x)
        return x


def _representative_data_gen():
    yield [torch.randn(1, IN_CHANNELS, 8, 8)]


def _collapse_residual(groups: int, num_residuals: int) -> Graph:
    """Reads a residual model into a graph and applies the residual collapsing substitution on it."""
    graph = PytorchImplementation().model_reader(ResidualConvModel(groups, num_residuals).eval(), _representative_data_gen)
    return substitute(graph, [pytorch_residual_collapsing()])


def _count_add_nodes(graph: Graph) -> int:
    return sum(node.is_match_type(torch.add) for node in graph.nodes)


def _count_collapsed_nodes(graph: Graph) -> int:
    return sum(node.name.endswith("_collapsed") for node in graph.nodes)


NUM_RESIDUALS = pytest.mark.parametrize("num_residuals", [1, 2], ids=["single_residual", "chained_residual"])
class TestResidualCollapsingGroupedConv:
    """Tests that the residual addition is collapsed only into non-grouped convolutions."""

    @NUM_RESIDUALS
    def test_add_is_collapsed_for_non_grouped_conv(self, num_residuals: int):
        graph = _collapse_residual(groups=1, num_residuals=num_residuals)

        assert _count_add_nodes(graph) == 0
        assert _count_collapsed_nodes(graph) == num_residuals

    @NUM_RESIDUALS
    @pytest.mark.parametrize("groups", [2, IN_CHANNELS], ids=["grouped", "depthwise"])
    def test_add_is_kept_for_grouped_conv(self, groups: int, num_residuals: int):
        graph = _collapse_residual(groups=groups, num_residuals=num_residuals)

        assert _count_add_nodes(graph) == num_residuals
        assert _count_collapsed_nodes(graph) == 0
